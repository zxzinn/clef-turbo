"""Phase 1 benchmark: FP8 Varlen Unpadded Packing + Hybrid GDN/KV Prefix State Caching."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import statistics
import time
from typing import Any

import torch

from _common import (
    DEFAULT_HF_CACHE,
    DEFAULT_WORK_DIR,
    compact_summary_entry,
    compute_decision_flip_rate,
    ensure_colab_packages,
    load_cached_data,
    make_systemone_request,
    prepare_shared_data,
    run_batched_inference,
    run_single_case,
    run_stage_subprocess,
    warmup_model,
)
from clef_turbo.eval import apply_derived_long_context_answer, score_all_and_original68
from clef_turbo.prefix_cache import HybridPrefixCache
from clef_turbo.runtime import load_optimized_clef, probe_qwen35_kernels, systemone_batch
from clef_turbo.train import clear_cuda_memory
from clef_turbo.varlen import _has_fla_impl_in_closure, _unpack_base_and_text_models, varlen_forward_clef

WORK_DIR = DEFAULT_WORK_DIR / "phase1"
RESULTS_SUBDIR = WORK_DIR / "stages"
MINITRON_24L_REPO = "zxzinn/clef-flash-minitron-24l"
BASE_9B_ALIAS = "clef-flash"
MINITRON_24L_ALIAS = "clef-flash-minitron-24l"


def _disk_free_gb(path: Path = Path("/tmp")) -> float:
    usage = shutil.disk_usage(str(path))
    return round(usage.free / (1024**3), 2)


def _records_per_cu(num_cases: int, wall_s: float, cu_per_hr: float) -> float | None:
    if wall_s <= 0 or cu_per_hr <= 0:
        return None
    cu_used = cu_per_hr * (wall_s / 3600.0)
    return round(num_cases / cu_used, 1) if cu_used > 0 else None


def _count_non_finite_probs(records_out: list[dict[str, Any]]) -> int:
    bad = 0
    for rec in records_out:
        if rec.get("error"):
            bad += 1
            continue
        for ans in rec.get("response", {}).get("answers", {}).values():
            if "noul" in ans and not torch.isfinite(torch.tensor(float(ans["noul"]))):
                bad += 1
            for v in ans.get("probabilities", {}).values():
                if not torch.isfinite(torch.tensor(float(v))):
                    bad += 1
    return bad


def _percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def _run_diagnostic_4way(
    clef: Any,
    processor: Any,
    joint_mod: Any,
    cases_v4: list[dict[str, Any]],
    b1_all_records: list[dict[str, Any]],
    *,
    model_alias: str,
) -> dict[str, Any]:
    """4-way FP8 batch diagnostic on 16 text cases isolating [B, L, D] vs right-padding vs [1, T] varlen."""
    diag_cases = [c for c in cases_v4 if not c.get("images") and c["cohort"] != "long_context_needle"][:16]
    b1_map = {r["id"]: r for r in b1_all_records}
    b1_diag = [b1_map[c["id"]] for c in diag_cases]
    scored_b1 = score_all_and_original68(diag_cases, b1_diag)["all_100"]["overall"]

    # (a) Right-padded b=4 (pack_varlen=False) in 4 groups of 4
    padded_records: list[dict[str, Any]] = []
    # (c) Varlen packed [1, T] b=4 (pack_varlen=True) in 4 groups of 4
    varlen_records: list[dict[str, Any]] = []
    # (d1) Equal-length clone b=4: [enc_i] * 4 ([4, L_i] with all-1s mask, zero padding!)
    eq_clone_records: list[dict[str, Any]] = []
    # (d2) Distinct truncated [4, L_eq] hidden-state check against [1, L_eq] b=1
    dev = next(clef.parameters()).device
    _, _, text_model = _unpack_base_and_text_models(clef.language_model)
    trunc_max_hidden_diffs: list[float] = []
    trunc_non_finite = 0

    for g_idx in range(0, len(diag_cases), 4):
        grp = diag_cases[g_idx : g_idx + 4]
        reqs = [make_systemone_request(c, model_alias) for c in grp]

        with torch.inference_mode():
            pad_resps = systemone_batch(clef, processor, joint_mod, reqs, pack_varlen=False)
            var_resps = systemone_batch(clef, processor, joint_mod, reqs, pack_varlen=True)

            for c, pr, vr in zip(grp, pad_resps, var_resps):
                padded_records.append({"id": c["id"], "latency_ms": 0.0, "response": pr})
                varlen_records.append({"id": c["id"], "latency_ms": 0.0, "response": vr})

            # Equal-length 4x clone (identical sequence repeated x4 -> [4, L_i] unpadded)
            for c, req in zip(grp, reqs):
                clone_resp = systemone_batch(clef, processor, joint_mod, [req, req, req, req], pack_varlen=False)[0]
                eq_clone_records.append({"id": c["id"], "latency_ms": 0.0, "response": clone_resp})

            # Distinct sequences truncated to common min length L_eq -> [4, L_eq] vs 4x [1, L_eq]
            encs = [joint_mod.encode_record(processor.tokenizer, req, max_length=16384, processor=None) for req in reqs]
            l_eq = min(len(e.input_ids) for e in encs)
            ids_4 = torch.tensor([list(e.input_ids[:l_eq]) for e in encs], dtype=torch.long, device=dev)
            mask_4 = torch.ones_like(ids_4)
            h_b4 = text_model(input_ids=ids_4, attention_mask=mask_4, use_cache=False, return_dict=True).last_hidden_state
            if not torch.isfinite(h_b4).all():
                trunc_non_finite += int((~torch.isfinite(h_b4)).sum().item())
            for idx in range(len(grp)):
                h_b1 = text_model(
                    input_ids=ids_4[idx : idx + 1],
                    attention_mask=mask_4[idx : idx + 1],
                    use_cache=False,
                    return_dict=True,
                ).last_hidden_state
                diff = float((h_b4[idx : idx + 1].float() - h_b1.float()).abs().max().item())
                trunc_max_hidden_diffs.append(diff)

    def _diag_entry(cand_recs: list[dict[str, Any]]) -> dict[str, Any]:
        ov = score_all_and_original68(diag_cases, cand_recs)["all_100"]["overall"]
        flips = compute_decision_flip_rate(diag_cases, b1_diag, cand_recs)
        return {
            "exact": f"{ov['case_exact']}/{ov['cases']}",
            "decisions": f"{ov['decisions_correct']}/{ov['decisions']}",
            "decision_accuracy": ov["decision_accuracy"],
            "non_finite_count": _count_non_finite_probs(cand_recs),
            "flips_vs_b1": flips["all_100"]["flips"],
            "flip_decisions": flips["all_100"]["decisions"],
            "flip_rate": flips["all_100"]["flip_rate"],
            "max_prob_abs_diff": flips["max_prob_abs_diff"],
        }

    return {
        "cases": len(diag_cases),
        "fp8_b1_ref": {
            "exact": f"{scored_b1['case_exact']}/{scored_b1['cases']}",
            "decisions": f"{scored_b1['decisions_correct']}/{scored_b1['decisions']}",
            "decision_accuracy": scored_b1["decision_accuracy"],
            "non_finite_count": _count_non_finite_probs(b1_diag),
        },
        "equal_len_clone_unpadded_b4": _diag_entry(eq_clone_records),
        "equal_len_distinct_trunc_hidden_b4": {
            "non_finite_elements": trunc_non_finite,
            "max_hidden_abs_diff_vs_b1": round(max(trunc_max_hidden_diffs), 5) if trunc_max_hidden_diffs else None,
        },
        "right_padded_b4": _diag_entry(padded_records),
        "varlen_packed_b4": _diag_entry(varlen_records),
    }


def _run_varlen_suite(
    model_alias: str,
    model_path: str,
    cases_v4: list[dict[str, Any]],
    *,
    cu_per_hr: float,
    stage_label: str,
) -> dict[str, Any]:
    clear_cuda_memory(f"before_{stage_label}")
    torch.cuda.reset_peak_memory_stats()

    clef, processor, meta = load_optimized_clef(
        model_path,
        fast_head=True,
        drop_lm_head_weights=True,
        keep_cpu_fallback=True,
        fp8=True,
        fp8_mode="dynamic_per_row",
        compile_backbone=False,
        head_dtype=torch.float32,
        backbone_dtype=torch.bfloat16,
        device="cuda",
    )
    joint_mod = meta["joint_mod"]
    allocated_after_load_mib = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)

    # Warmup b=1 and varlen packed (both text and multimodal) before any timing
    warm = warmup_model(clef, processor, joint_mod, cases_v4, model_alias=model_alias)
    text_warm = [c for c in cases_v4 if not c.get("images") and c["cohort"] != "long_context_needle"][:2]
    mm_warm = [c for c in cases_v4 if c.get("images")][:1]
    with torch.inference_mode():
        _ = systemone_batch(clef, processor, joint_mod, [make_systemone_request(c, model_alias) for c in text_warm], pack_varlen=True)
        if mm_warm:
            _ = systemone_batch(clef, processor, joint_mod, [make_systemone_request(c, model_alias) for c in (text_warm[:1] + mm_warm)], pack_varlen=True)
    torch.cuda.synchronize()

    from transformers.models.qwen3_5 import modeling_qwen3_5 as m

    kernel_probe = probe_qwen35_kernels()
    fla_in_gdn_closure = _has_fla_impl_in_closure(m.torch_chunk_gated_delta_rule)

    # 1. fp8_b1 baseline across all 100 v4_ocr_hybrid cases
    torch.cuda.reset_peak_memory_stats()
    b1_records, b1_wall = run_batched_inference(
        clef,
        processor,
        joint_mod,
        cases_v4,
        batch_size=1,
        model_alias=model_alias,
        progress_prefix=f"{stage_label}:b1",
    )
    b1_peak_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    scored_b1 = score_all_and_original68(cases_v4, b1_records, cu_per_hr=cu_per_hr)
    b1_wall["throughput_records_per_s"] = round(len(cases_v4) / b1_wall["wall_s"], 2) if b1_wall["wall_s"] > 0 else None
    b1_wall["records_per_cu"] = _records_per_cu(len(cases_v4), b1_wall["wall_s"], cu_per_hr)
    b1_wall["peak_vram_mib"] = b1_peak_mib

    # 2. 4-Way Diagnostic on 16 text cases
    diag = _run_diagnostic_4way(clef, processor, joint_mod, cases_v4, b1_records, model_alias=model_alias)
    print(f"[{stage_label}] diagnostic={json.dumps(diag, ensure_ascii=False)}", flush=True)

    # 3. Full all_100 runs: fp8_padded_b4, fp8_varlen_b4, fp8_varlen_b8
    modes = [
        ("fp8_padded_b4", 4, False),
        ("fp8_varlen_b4", 4, True),
        ("fp8_varlen_b8", 8, True),
    ]
    runs: dict[str, Any] = {
        "fp8_b1": {
            "wall": b1_wall,
            "flips_vs_b1": {"all_100": {"flips": 0, "decisions": scored_b1["all_100"]["overall"]["decisions"], "flip_rate": 0.0}, "original_68": {"flips": 0, "decisions": scored_b1["original_68"]["overall"]["decisions"], "flip_rate": 0.0}, "max_prob_abs_diff": 0.0},
            "non_finite_count": _count_non_finite_probs(b1_records),
            "summary": compact_summary_entry(scored_b1),
        }
    }
    for name, bs, pack_flag in modes:
        clear_cuda_memory(f"before_{stage_label}_{name}")
        torch.cuda.reset_peak_memory_stats()
        recs, wall = run_batched_inference(
            clef,
            processor,
            joint_mod,
            cases_v4,
            batch_size=bs,
            max_batch_total_tokens=10000,
            model_alias=model_alias,
            progress_prefix=f"{stage_label}:{name}",
            pack_varlen=pack_flag,
        )
        peak_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        scored = score_all_and_original68(cases_v4, recs, cu_per_hr=cu_per_hr)
        flips = compute_decision_flip_rate(cases_v4, b1_records, recs)
        wall["records_per_cu"] = _records_per_cu(len(cases_v4), wall["wall_s"], cu_per_hr)
        wall["peak_vram_mib"] = peak_mib
        runs[name] = {
            "wall": wall,
            "flips_vs_b1": flips,
            "non_finite_count": _count_non_finite_probs(recs),
            "summary": compact_summary_entry(scored),
        }
        print(
            f"[{stage_label}] {name}: all_100={runs[name]['summary']['all_100']['exact']} "
            f"flips={flips['all_100']['flips']}/{flips['all_100']['decisions']} "
            f"wall={wall['wall_s']}s throughput={wall.get('throughput_records_per_s')} rec/s "
            f"rec/CU={wall['records_per_cu']} peak={peak_mib}MiB fallbacks={wall.get('fallback_batches', 0)}",
            flush=True,
        )

    out = {
        "model": model_alias,
        "allocated_after_load_mib": allocated_after_load_mib,
        "kernels_after_warmup": kernel_probe,
        "fla_in_gdn_closure": fla_in_gdn_closure,
        "warmup": warm,
        "fp8_batch_diagnostic": diag,
        "runs": runs,
    }
    del clef, processor
    gc.collect()
    clear_cuda_memory(f"after_{stage_label}")
    return out


def _longest_common_prefix_len(seqs: list[tuple[int, ...] | list[int]]) -> int:
    if not seqs:
        return 0
    min_len = min(len(s) for s in seqs)
    for i in range(min_len):
        v = seqs[0][i]
        if any(s[i] != v for s in seqs[1:]):
            return i
    return min_len


def _build_prefix_benchmark_requests(
    processor: Any,
    joint_mod: Any,
    target_prefix_tokens: int,
    *,
    num_claims: int = 20,
    model_alias: str = "clef",
) -> tuple[list[dict[str, Any]], list[Any], int]:
    """Generate 20 realistic requests sharing an exact P-token system+policy prefix."""
    clauses = [
        f"Clause {k:03d}: Enterprise travel and expense policy specifies tier-{1 + (k % 3)} reimbursement ceiling "
        f"of USD {250 + (k * 37) % 1400}, itemized receipt retention for {3 + (k % 5)} years, "
        f"multi-level manager approval above threshold {(k * 19) % 7 + 1}, and strict duplicate invoice detection across fiscal quarters."
        for k in range(1, 220)
    ]

    questions = {
        "q_approved": {
            "type": "noul",
            "instructions": "Is the claim eligible for automatic reimbursement approval under policy rules?",
        },
        "q_route": {
            "type": "choice",
            "instructions": "Select the required processing workflow for this claim.",
            "criteria": {
                "auto_approve": "Claim complies with policy limits and includes valid itemized documentation.",
                "manager_review": "Requires manager sign-off due to missing receipt or elevated spend.",
                "audit_hold": "Suspected duplicate invoice or policy violation requiring audit hold.",
            },
        },
    }

    def _make_reqs(n_clauses: int) -> list[dict[str, Any]]:
        policy_text = " ".join(clauses[:n_clauses])
        reqs: list[dict[str, Any]] = []
        for idx in range(num_claims):
            amount = 180 + idx * 45
            has_receipt = idx % 3 != 0
            duplicate = idx % 5 == 0
            reqs.append({
                "model": model_alias,
                "state": {
                    "aaa_shared_policy": policy_text,
                    "zzz_claim_event": {
                        "claim_id": f"CLM-2026-{idx + 100:04d}",
                        "amount_usd": amount,
                        "has_itemized_receipt": has_receipt,
                        "duplicate_invoice_flag": duplicate,
                        "department": ["engineering", "sales", "finance", "ops"][idx % 4],
                    },
                },
                "questions": questions,
            })
        return reqs

    # Binary search n_clauses so common token prefix sits right at target_prefix_tokens
    lo, hi = 1, len(clauses)
    best_n = 1
    best_diff = 10**9
    while lo <= hi:
        mid = (lo + hi) // 2
        probe_reqs = _make_reqs(mid)[:2]
        encs = [joint_mod.encode_record(processor.tokenizer, r, max_length=16384, processor=None) for r in probe_reqs]
        lcp = _longest_common_prefix_len([e.input_ids for e in encs])
        diff = abs(lcp - target_prefix_tokens)
        if diff < best_diff:
            best_diff = diff
            best_n = mid
        if lcp < target_prefix_tokens:
            lo = mid + 1
        else:
            hi = mid - 1

    reqs = _make_reqs(best_n)
    encs = [joint_mod.encode_record(processor.tokenizer, r, max_length=16384, processor=None) for r in reqs]
    actual_prefix_len = _longest_common_prefix_len([e.input_ids for e in encs])
    return reqs, encs, actual_prefix_len


def _eval_prefix_config(
    clef: Any,
    processor: Any,
    joint_mod: Any,
    *,
    model_alias: str,
    precision_label: str,
    target_prefixes: tuple[int, ...] = (1024, 2048, 4096),
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    dev = next(clef.parameters()).device

    # Warmup uncached + prefix cached path once before timing
    warm_reqs, warm_encs, warm_p = _build_prefix_benchmark_requests(processor, joint_mod, 512, num_claims=2, model_alias=model_alias)
    warm_cache = HybridPrefixCache(max_entries=4, min_prefix_tokens=64)
    warm_cache.register_prefix(clef, warm_encs[0].input_ids[:warm_p], device=dev)
    with torch.inference_mode():
        _ = systemone_batch(clef, processor, joint_mod, [warm_reqs[0]], prefix_cache=None)
        _ = systemone_batch(clef, processor, joint_mod, [warm_reqs[0]], prefix_cache=warm_cache)
    torch.cuda.synchronize()
    del warm_cache

    for target_p in target_prefixes:
        reqs, encs, prefix_len = _build_prefix_benchmark_requests(
            processor,
            joint_mod,
            target_p,
            num_claims=20,
            model_alias=model_alias,
        )
        prefix_ids = encs[0].input_ids[:prefix_len]
        suffix_lens = [len(e.input_ids) - prefix_len for e in encs]

        # Build lightweight pseudo-case objects for flip rate scoring
        pseudo_cases = [
            {"id": f"pfx_{target_p}_{i}", "is_original_68": False, "questions": req["questions"]}
            for i, req in enumerate(reqs)
        ]

        # Uncached 20 requests
        uncached_lats: list[float] = []
        uncached_recs: list[dict[str, Any]] = []
        torch.cuda.synchronize()
        t_unc_all0 = time.perf_counter()
        for pc, req in zip(pseudo_cases, reqs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            resp = systemone_batch(clef, processor, joint_mod, [req], prefix_cache=None)[0]
            torch.cuda.synchronize()
            uncached_lats.append((time.perf_counter() - t0) * 1000.0)
            uncached_recs.append({"id": pc["id"], "response": resp})
        uncached_wall_ms = round((time.perf_counter() - t_unc_all0) * 1000.0, 2)

        # Register prefix once
        cache = HybridPrefixCache(max_entries=8, min_prefix_tokens=64)
        torch.cuda.synchronize()
        t_reg0 = time.perf_counter()
        entry = cache.register_prefix(clef, prefix_ids, device=dev)
        torch.cuda.synchronize()
        register_ms = round((time.perf_counter() - t_reg0) * 1000.0, 2)

        # Cached 20 requests
        cached_lats: list[float] = []
        cached_recs: list[dict[str, Any]] = []
        torch.cuda.synchronize()
        t_cac_all0 = time.perf_counter()
        for pc, req in zip(pseudo_cases, reqs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            resp = systemone_batch(clef, processor, joint_mod, [req], prefix_cache=cache)[0]
            torch.cuda.synchronize()
            cached_lats.append((time.perf_counter() - t0) * 1000.0)
            cached_recs.append({"id": pc["id"], "response": resp})
        cached_wall_ms = round((time.perf_counter() - t_cac_all0) * 1000.0, 2)

        flips = compute_decision_flip_rate(pseudo_cases, uncached_recs, cached_recs)
        c_stats = cache.stats()
        unc_mean = round(statistics.mean(uncached_lats), 2)
        cac_mean = round(statistics.mean(cached_lats), 2)
        unc_p50 = _percentile(uncached_lats, 50)
        cac_p50 = _percentile(cached_lats, 50)

        gdn_bytes = sum(t.numel() * t.element_size() for t in entry.gdn_conv_states.values()) + sum(
            t.numel() * t.element_size() for t in entry.gdn_recurrent_states.values()
        )
        attn_kv_bytes = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in entry.attn_kv_states.values())
        hidden_bytes = int(entry.prefix_hidden.numel() * entry.prefix_hidden.element_size())

        rec = {
            "model": model_alias,
            "precision": precision_label,
            "target_prefix_tokens": target_p,
            "actual_prefix_tokens": prefix_len,
            "mean_suffix_tokens": round(statistics.mean(suffix_lens), 1),
            "register_ms": register_ms,
            "uncached": {"p50_ms": unc_p50, "mean_ms": unc_mean, "total_20_ms": uncached_wall_ms},
            "cached": {"p50_ms": cac_p50, "mean_ms": cac_mean, "total_20_ms": cached_wall_ms},
            "speedup_mean_x": round(unc_mean / cac_mean, 2) if cac_mean > 0 else None,
            "speedup_p50_x": round(unc_p50 / cac_p50, 2) if (unc_p50 and cac_p50 and cac_p50 > 0) else None,
            "speedup_e2e_incl_register_x": round(uncached_wall_ms / (register_ms + cached_wall_ms), 2),
            "parity": {
                "flips": flips["all_100"]["flips"],
                "decisions": flips["all_100"]["decisions"],
                "max_prob_abs_diff": flips["max_prob_abs_diff"],
            },
            "cache_stats": {
                **c_stats,
                "gdn_state_mb": round(gdn_bytes / (1024 * 1024), 2),
                "attn_kv_mb": round(attn_kv_bytes / (1024 * 1024), 2),
                "prefix_hidden_mb": round(hidden_bytes / (1024 * 1024), 2),
            },
        }
        print(
            f"[prefix:{model_alias}:{precision_label}] P={prefix_len} S~{rec['mean_suffix_tokens']}: "
            f"uncached={unc_mean}ms cached={cac_mean}ms ({rec['speedup_mean_x']}x) "
            f"flips={rec['parity']['flips']}/{rec['parity']['decisions']} max_diff={rec['parity']['max_prob_abs_diff']} "
            f"vram={c_stats['total_vram_mb']}MB (GDN={rec['cache_stats']['gdn_state_mb']}MB KV={rec['cache_stats']['attn_kv_mb']}MB)",
            flush=True,
        )
        results.append(rec)
    return results


def stage_setup() -> None:
    RESULTS_SUBDIR.mkdir(parents=True, exist_ok=True)
    ensure_colab_packages(need_train=False, need_fla=True)
    env_meta = prepare_shared_data(DEFAULT_WORK_DIR, models=(BASE_9B_ALIAS,))

    from huggingface_hub import snapshot_download

    print(f"[clef-turbo:setup] Downloading/verifying {MINITRON_24L_REPO}...", flush=True)
    path_24l = snapshot_download(
        repo_id=MINITRON_24L_REPO,
        cache_dir=str(DEFAULT_HF_CACHE),
    )
    model_paths_file = DEFAULT_WORK_DIR / "model_paths.json"
    model_paths = json.loads(model_paths_file.read_text(encoding="utf-8"))
    model_paths[MINITRON_24L_ALIAS] = str(path_24l)
    model_paths_file.write_text(json.dumps(model_paths, indent=2), encoding="utf-8")

    env_meta["model_paths"] = model_paths
    env_meta["disk_free_gb"] = _disk_free_gb()
    (DEFAULT_WORK_DIR / "env_meta.json").write_text(json.dumps(env_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS_SUBDIR / "setup.json").write_text(json.dumps(env_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[clef-turbo:setup] Ready. disk_free_gb={env_meta['disk_free_gb']}", flush=True)


def stage_varlen_9b() -> None:
    RESULTS_SUBDIR.mkdir(parents=True, exist_ok=True)
    data = load_cached_data(DEFAULT_WORK_DIR)
    cases_v4 = data["cases_by_arm"]["v4_ocr_hybrid"]
    cu_per_hr = data["env_meta"]["cu_per_hr"]
    out = _run_varlen_suite(
        BASE_9B_ALIAS,
        data["model_paths"][BASE_9B_ALIAS],
        cases_v4,
        cu_per_hr=cu_per_hr,
        stage_label="varlen_9b",
    )
    out["disk_free_gb"] = _disk_free_gb()
    (RESULTS_SUBDIR / "varlen_9b.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


def stage_varlen_24l() -> None:
    RESULTS_SUBDIR.mkdir(parents=True, exist_ok=True)
    data = load_cached_data(DEFAULT_WORK_DIR)
    cases_v4 = data["cases_by_arm"]["v4_ocr_hybrid"]
    cu_per_hr = data["env_meta"]["cu_per_hr"]
    out = _run_varlen_suite(
        MINITRON_24L_ALIAS,
        data["model_paths"][MINITRON_24L_ALIAS],
        cases_v4,
        cu_per_hr=cu_per_hr,
        stage_label="varlen_24l",
    )
    out["disk_free_gb"] = _disk_free_gb()
    (RESULTS_SUBDIR / "varlen_24l.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


def stage_prefix_bench() -> None:
    RESULTS_SUBDIR.mkdir(parents=True, exist_ok=True)
    data = load_cached_data(DEFAULT_WORK_DIR)
    all_entries: list[dict[str, Any]] = []

    configs = [
        (MINITRON_24L_ALIAS, data["model_paths"][MINITRON_24L_ALIAS], "bf16", False),
        (MINITRON_24L_ALIAS, data["model_paths"][MINITRON_24L_ALIAS], "fp8", True),
        (BASE_9B_ALIAS, data["model_paths"][BASE_9B_ALIAS], "bf16", False),
    ]
    for alias, mpath, prec, use_fp8 in configs:
        clear_cuda_memory(f"prefix_before_{alias}_{prec}")
        clef, processor, meta = load_optimized_clef(
            mpath,
            fast_head=True,
            drop_lm_head_weights=True,
            keep_cpu_fallback=True,
            fp8=use_fp8,
            fp8_mode="dynamic_per_row",
            compile_backbone=False,
            head_dtype=torch.float32,
            backbone_dtype=torch.bfloat16,
            device="cuda",
        )
        entries = _eval_prefix_config(
            clef,
            processor,
            meta["joint_mod"],
            model_alias=alias,
            precision_label=prec,
            target_prefixes=(1024, 2048, 4096),
        )
        all_entries.extend(entries)
        del clef, processor
        gc.collect()
        clear_cuda_memory(f"prefix_after_{alias}_{prec}")

    out = {"results": all_entries, "disk_free_gb": _disk_free_gb()}
    (RESULTS_SUBDIR / "prefix_bench.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 Varlen FP8 + HybridPrefixCache Colab benchmark.")
    parser.add_argument(
        "--stage",
        default="all",
        choices=("setup", "varlen_9b", "varlen_24l", "prefix_bench", "all"),
    )
    args = parser.parse_args()

    stage_fns = {
        "setup": stage_setup,
        "varlen_9b": stage_varlen_9b,
        "varlen_24l": stage_varlen_24l,
        "prefix_bench": stage_prefix_bench,
    }
    if args.stage != "all":
        stage_fns[args.stage]()
        return

    for s in ("setup", "varlen_9b", "varlen_24l", "prefix_bench"):
        run_stage_subprocess(__file__, s)

    combined = {
        s: json.loads((RESULTS_SUBDIR / f"{s}.json").read_text(encoding="utf-8"))
        for s in ("setup", "varlen_9b", "varlen_24l", "prefix_bench")
    }
    out_path = WORK_DIR / "phase1_varlen_prefix.json"
    out_path.write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[phase1] Wrote combined results to {out_path}", flush=True)
    print("===PHASE1_JSON_START===")
    print(json.dumps(combined, ensure_ascii=False, indent=2))
    print("===PHASE1_JSON_END===")


if __name__ == "__main__":
    main()
