"""Shared staged subprocess, HF cache, dataset preparation, and inference utilities for Colab benchmarks."""

from __future__ import annotations

import copy
import gc
import importlib
import importlib.util
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from typing import Any

import torch

from clef_turbo.eval import (
    ARMS,
    MODEL_CATALOG,
    apply_derived_long_context_answer,
    assert_zero_leakage,
    build_arm_cases,
    build_hard_multimodal_cases,
    build_hard_text_cases,
    build_train_val_datasets,
    detect_cu_per_hr,
    enrich_train_val_multimodal_with_ocr,
    run_ocr_on_splits,
    score_all_and_original68,
)
from clef_turbo.head import (
    ClefTurboModel,
    FastJointSchemaHead,
    Fp32HeadBoundary,
    TemperatureCalibrator,
    drop_lm_head,
)
from clef_turbo.runtime import (
    install_runtime_kernels,
    load_joint_module,
    probe_qwen35_kernels,
    quantize_backbone_fp8,
    systemone_batch,
)
from clef_turbo.train import clear_cuda_memory, max_logit_diff_py

DEFAULT_WORK_DIR = Path("/tmp/clef-work")
DEFAULT_HF_CACHE = Path("/tmp/clef-hf-cache")
DEFAULT_FONT_CACHE = Path("/tmp/clef-fonts")


def run_stage_subprocess(script_path: str | Path, stage: str, extra_args: list[str] | None = None) -> None:
    """Execute one benchmark stage in a fresh child Python process while streaming stdout."""
    cmd = [sys.executable, "-u", str(script_path), "--stage", stage, *(extra_args or [])]
    print(f"\n>>> [clef-turbo:stage] Starting {stage}: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Stage {stage!r} exited with code {rc}")
    print(f"<<< [clef-turbo:stage] Completed {stage}", flush=True)


def ensure_colab_packages(*, need_train: bool = False, need_fla: bool = True) -> dict[str, Any]:
    """Install OCR, HF, training, and optional runtime kernel packages cleanly on Colab."""
    pip_pkgs: list[str] = []
    if importlib.util.find_spec("rapidocr") is None:
        pip_pkgs.extend(["rapidocr>=3.9.0", "onnxruntime>=1.20.0"])
    if importlib.util.find_spec("PIL") is None:
        pip_pkgs.append("pillow>=10.0.0")
    if importlib.util.find_spec("safetensors") is None:
        pip_pkgs.append("safetensors>=0.4.5")
    if importlib.util.find_spec("transformers.models.qwen3_5") is None:
        pip_pkgs.append("transformers>=5.10.2")
    if need_train:
        if importlib.util.find_spec("peft") is None:
            pip_pkgs.append("peft>=0.15.0")
        if importlib.util.find_spec("bitsandbytes") is None:
            pip_pkgs.append("bitsandbytes>=0.45.0")

    installed: list[str] = []
    if pip_pkgs:
        print(f"[clef-turbo:setup] pip installing/upgrading packages: {pip_pkgs}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade", *pip_pkgs])
        importlib.invalidate_caches()
        installed.extend(pip_pkgs)

    kernel_info: dict[str, Any] | None = None
    if need_fla:
        kernel_info = install_runtime_kernels(
            install_fla=True,
            install_causal_conv1d_binary=True,
            ensure_modern_torchao=True,
            allow_source_build=False,
        )
    else:
        kernel_info = {"actions": ["deferred"], "probe": probe_qwen35_kernels()}

    return {"installed": installed, "kernels": kernel_info}


def download_models_to_cache(
    work_dir: Path,
    hf_cache: Path = DEFAULT_HF_CACHE,
    *,
    models: tuple[str, ...] = ("clef-flash", "clef-vision-0.8b"),
) -> dict[str, str]:
    """Snapshot HuggingFace model repos once into persistent local paths."""
    from huggingface_hub import snapshot_download

    work_dir.mkdir(parents=True, exist_ok=True)
    hf_cache.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for alias in models:
        spec = MODEL_CATALOG[alias]
        print(f"[clef-turbo:setup] Downloading/verifying {alias} ({spec['repo_id']}@{spec['revision']})...", flush=True)
        local = snapshot_download(
            repo_id=str(spec["repo_id"]),
            revision=spec["revision"],
            cache_dir=str(hf_cache),
        )
        paths[alias] = str(local)
    (work_dir / "model_paths.json").write_text(json.dumps(paths, indent=2), encoding="utf-8")
    return paths


def prepare_shared_data(
    work_dir: Path = DEFAULT_WORK_DIR,
    *,
    models: tuple[str, ...] = ("clef-flash", "clef-vision-0.8b"),
) -> dict[str, Any]:
    """Download model snapshots, verify zero data leakage, and cache deterministic OCR payloads."""
    work_dir.mkdir(parents=True, exist_ok=True)
    model_paths = download_models_to_cache(work_dir, models=models)

    text_cases = build_hard_text_cases()
    mm_cases, mm_err = build_hard_multimodal_cases(font_cache_dir=DEFAULT_FONT_CACHE)
    if mm_err:
        raise RuntimeError(f"Failed to generate held-out multimodal cases: {mm_err}")
    base_cases = text_cases + mm_cases

    train_cases, val_cases = build_train_val_datasets(
        seed=20261127,
        include_multimodal=True,
        font_cache_dir=DEFAULT_FONT_CACHE,
    )
    assert_zero_leakage(train_cases, val_cases, base_cases)

    t0 = time.perf_counter()
    test_ocr, tv_ocr, ocr_meta = run_ocr_on_splits(base_cases, train_cases, val_cases)
    ocr_meta["wall_s"] = round(time.perf_counter() - t0, 2)

    (work_dir / "ocr_cache.json").write_text(
        json.dumps({"test_ocr": test_ocr, "tv_ocr": tv_ocr}, ensure_ascii=False),
        encoding="utf-8",
    )
    (work_dir / "ocr_meta.json").write_text(json.dumps(ocr_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    meta = {
        "gpu_name": gpu_name,
        "cu_per_hr": detect_cu_per_hr(gpu_name),
        "test_cases": len(base_cases),
        "train_cases": len(train_cases),
        "val_cases": len(val_cases),
        "model_paths": model_paths,
        "ocr_meta": ocr_meta,
    }
    (work_dir / "env_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def load_cached_data(work_dir: Path = DEFAULT_WORK_DIR) -> dict[str, Any]:
    """Reconstruct deterministic splits and attach cached OCR prechecks in <1s per subprocess."""
    model_paths = json.loads((work_dir / "model_paths.json").read_text(encoding="utf-8"))
    ocr_cache = json.loads((work_dir / "ocr_cache.json").read_text(encoding="utf-8"))
    ocr_meta = json.loads((work_dir / "ocr_meta.json").read_text(encoding="utf-8"))
    env_meta = json.loads((work_dir / "env_meta.json").read_text(encoding="utf-8"))

    text_cases = build_hard_text_cases()
    mm_cases, mm_err = build_hard_multimodal_cases(font_cache_dir=DEFAULT_FONT_CACHE)
    if mm_err:
        raise RuntimeError(mm_err)
    base_cases = text_cases + mm_cases

    train_cases, val_cases = build_train_val_datasets(
        seed=20261127,
        include_multimodal=True,
        font_cache_dir=DEFAULT_FONT_CACHE,
    )
    assert_zero_leakage(train_cases, val_cases, base_cases)

    test_ocr = ocr_cache["test_ocr"]
    tv_ocr = ocr_cache["tv_ocr"]
    enriched_train = enrich_train_val_multimodal_with_ocr(train_cases, tv_ocr)
    enriched_val = enrich_train_val_multimodal_with_ocr(val_cases, tv_ocr)

    cases_by_arm = {arm: build_arm_cases(base_cases, arm, test_ocr) for arm in ARMS}
    return {
        "model_paths": model_paths,
        "env_meta": env_meta,
        "ocr_meta": ocr_meta,
        "base_cases": base_cases,
        "cases_by_arm": cases_by_arm,
        "train_cases": train_cases,
        "val_cases": val_cases,
        "enriched_train": enriched_train,
        "enriched_val": enriched_val,
    }


def make_systemone_request(case_dict: dict[str, Any], model_alias: str = "clef") -> dict[str, Any]:
    req: dict[str, Any] = {
        "model": model_alias,
        "state": case_dict["state"],
        "questions": case_dict.get("request_questions") or case_dict["questions"],
    }
    if case_dict.get("images"):
        req["images"] = case_dict["images"]
    return req


def run_single_case(
    model: Any,
    processor: Any,
    joint_mod: Any,
    case_dict: dict[str, Any],
    *,
    max_length: int = 16384,
    calibrator: TemperatureCalibrator | None = None,
    model_alias: str = "clef",
) -> dict[str, Any]:
    """Run one case through systemone_batch and return scored record dict."""
    cid = case_dict["id"]
    req = make_systemone_request(case_dict, model_alias)
    try:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        resp = systemone_batch(
            model,
            processor,
            joint_mod,
            [req],
            max_length=max_length,
            calibrator=calibrator,
        )[0]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if case_dict["cohort"] == "long_context_needle":
            resp = apply_derived_long_context_answer(resp)
        rec = {
            "id": cid,
            "latency_ms": lat_ms,
            "input_tokens": resp.get("usage", {}).get("input_tokens"),
            "response": resp,
        }
    except Exception as exc:
        rec = {"id": cid, "latency_ms": 0.0, "error": f"{type(exc).__name__}: {exc}"}
    if case_dict["cohort"] == "long_context_needle" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


@torch.inference_mode()
def evaluate_arms_dual_cal(
    model: Any,
    processor: Any,
    joint_mod: Any,
    cases_by_arm: dict[str, list[dict[str, Any]]],
    *,
    calibrator: TemperatureCalibrator,
    cu_per_hr: float,
    model_alias: str = "clef",
    max_length: int = 16384,
    tag: str = "",
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate v1, v3, and v4 computing both uncalibrated and temperature-calibrated metrics in ONE pass per case."""
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id or 0
    dev = next(model.parameters()).device

    def _run_pair(c: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        cid = c["id"]
        req = make_systemone_request(c, model_alias)
        try:
            has_media = bool(req.get("images") or req.get("videos"))
            enc = joint_mod.encode_record(
                processor.tokenizer,
                req,
                max_length=max_length,
                processor=processor if has_media else None,
            )
            batch = joint_mod.collate_records([enc], pad_id, dev)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            q_logits = model(batch)[0]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            raw_ans: dict[str, Any] = {}
            cal_ans: dict[str, Any] = {}
            for q, ql in zip(enc.questions, q_logits):
                p_raw = dict(zip(q.option_ids, ql.float().softmax(-1).tolist()))
                raw_ans[q.question_id] = joint_mod.systemone_answer(req["questions"][q.question_id], p_raw)
                ql_cal = calibrator.apply(ql, q.question_type)
                p_cal = dict(zip(q.option_ids, ql_cal.softmax(-1).tolist()))
                cal_ans[q.question_id] = joint_mod.systemone_answer(req["questions"][q.question_id], p_cal)

            base_resp = lambda ans: {"model": model_alias, "answers": ans, "usage": {"input_tokens": len(enc.input_ids), "output_tokens": 0}}
            raw_resp, cal_resp = base_resp(raw_ans), base_resp(cal_ans)
            if c["cohort"] == "long_context_needle":
                raw_resp = apply_derived_long_context_answer(raw_resp)
                cal_resp = apply_derived_long_context_answer(cal_resp)

            tok_n = len(enc.input_ids)
            r_rec = {"id": cid, "latency_ms": lat_ms, "input_tokens": tok_n, "response": raw_resp}
            c_rec = {"id": cid, "latency_ms": lat_ms, "input_tokens": tok_n, "response": cal_resp}
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            r_rec = {"id": cid, "latency_ms": 0.0, "error": err}
            c_rec = {"id": cid, "latency_ms": 0.0, "error": err}
        if c["cohort"] == "long_context_needle" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return r_rec, c_rec

    v3_raw_by_id: dict[str, dict[str, Any]] = {}
    v3_cal_by_id: dict[str, dict[str, Any]] = {}
    v3_cases_by_id = {c["id"]: c for c in cases_by_arm.get("v3_text_precheck", [])}
    raw_summary: dict[str, Any] = {}
    cal_summary: dict[str, Any] = {}
    v4_raw_recs: list[dict[str, Any]] = []
    v4_cal_recs: list[dict[str, Any]] = []

    for arm in ARMS:
        arm_cases = cases_by_arm[arm]
        r_list: list[dict[str, Any]] = []
        c_list: list[dict[str, Any]] = []
        reused = 0
        for c in arm_cases:
            cid = c["id"]
            if (
                arm == "v4_ocr_hybrid"
                and c["cohort"] != "hard_multimodal_doc"
                and cid in v3_raw_by_id
                and cid in v3_cases_by_id
                and v3_cases_by_id[cid]["state"] == c["state"]
                and v3_cases_by_id[cid]["request_questions"] == c["request_questions"]
            ):
                r_rec = copy.deepcopy(v3_raw_by_id[cid])
                c_rec = copy.deepcopy(v3_cal_by_id[cid])
                reused += 1
            else:
                r_rec, c_rec = _run_pair(c)
                if arm == "v3_text_precheck":
                    v3_raw_by_id[cid] = r_rec
                    v3_cal_by_id[cid] = c_rec
            r_list.append(r_rec)
            c_list.append(c_rec)

        raw_summary[arm] = compact_summary_entry(score_all_and_original68(arm_cases, r_list, cu_per_hr=cu_per_hr))
        cal_summary[arm] = compact_summary_entry(score_all_and_original68(arm_cases, c_list, cu_per_hr=cu_per_hr))
        if arm == "v4_ocr_hybrid":
            v4_raw_recs = r_list
            v4_cal_recs = c_list
        if tag:
            ov_cal = cal_summary[arm]["all_100"]
            print(f"[clef-turbo:{tag}] {arm} (cal): exact={ov_cal['exact']} dec={ov_cal['decisions']} ece={ov_cal['ece_10bin']} (reused={reused})", flush=True)

    return raw_summary, cal_summary, v4_raw_recs, v4_cal_recs


def warmup_model(
    model: Any,
    processor: Any,
    joint_mod: Any,
    cases: list[dict[str, Any]],
    *,
    model_alias: str = "clef",
    max_length: int = 16384,
) -> dict[str, Any]:
    """Warm up CUDA kernels, Triton GDN, SDPA, and optional LexicalOptionCache before timing."""
    text_sample = next((c for c in cases if c["cohort"] != "hard_multimodal_doc" and c["cohort"] != "long_context_needle"), cases[0])
    mm_sample = next((c for c in cases if c.get("images")), text_sample)
    times_ms: list[float] = []
    for sample in (text_sample, mm_sample):
        rec = run_single_case(model, processor, joint_mod, sample, max_length=max_length, model_alias=model_alias)
        if not rec.get("error"):
            times_ms.append(rec["latency_ms"])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return {"cold_warmup_ms": times_ms}


def run_batched_inference(
    model: Any,
    processor: Any,
    joint_mod: Any,
    cases: list[dict[str, Any]],
    *,
    batch_size: int = 4,
    max_batch_total_tokens: int = 10000,
    max_length: int = 16384,
    calibrator: TemperatureCalibrator | None = None,
    model_alias: str = "clef",
    progress_prefix: str = "",
    pack_varlen: bool | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run token-budgeted batched inference over mixed text/long-context/multimodal cases."""
    if batch_size <= 1:
        records = []
        for idx, c in enumerate(cases, 1):
            records.append(run_single_case(model, processor, joint_mod, c, max_length=max_length, calibrator=calibrator, model_alias=model_alias))
            if progress_prefix and idx % 25 == 0:
                print(f"[{progress_prefix}] b=1 {idx}/{len(cases)}", flush=True)
        return records, {"batch_size": 1, "batches": len(cases), "wall_s": round(sum(r["latency_ms"] for r in records) / 1000.0, 2), "fallback_batches": 0, "fallback_errors": []}

    # Sort short-to-long for tight padding efficiency, keep ID order on return, and cap long-context batching
    groups: list[list[dict[str, Any]]] = []
    short_pool = [c for c in cases if c["cohort"] != "long_context_needle"]
    long_pool = [c for c in cases if c["cohort"] == "long_context_needle"]

    def _est_tokens(c: dict[str, Any]) -> int:
        s_len = len(json.dumps(c["state"], ensure_ascii=False))
        return max(256, s_len // 2 + (800 if c.get("images") else 0))

    short_pool.sort(key=_est_tokens)
    cur_batch: list[dict[str, Any]] = []
    cur_max_tok = 0
    for c in short_pool:
        est = _est_tokens(c)
        next_max = max(cur_max_tok, est)
        if cur_batch and (len(cur_batch) >= batch_size or next_max * (len(cur_batch) + 1) > max_batch_total_tokens):
            groups.append(cur_batch)
            cur_batch = []
            cur_max_tok = 0
        cur_batch.append(c)
        cur_max_tok = max(cur_max_tok, est)
    if cur_batch:
        groups.append(cur_batch)

    # Long context ~4k tokens: group at most 2 if allowed, else 1 to prevent padding waste / OOM
    lc_bs = 1 if max_batch_total_tokens < 10000 else min(2, batch_size)
    for idx in range(0, len(long_pool), lc_bs):
        groups.append(long_pool[idx : idx + lc_bs])

    by_id: dict[str, dict[str, Any]] = {}
    fallback_errors: list[str] = []
    t_wall0 = time.perf_counter()
    for gi, grp in enumerate(groups, 1):
        reqs = [make_systemone_request(c, model_alias) for c in grp]
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            resps = systemone_batch(
                model,
                processor,
                joint_mod,
                reqs,
                max_length=max_length,
                calibrator=calibrator,
                pack_varlen=pack_varlen,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            grp_ms = (time.perf_counter() - t0) * 1000.0
            per_rec_ms = round(grp_ms / len(grp), 2)
            for c, resp in zip(grp, resps):
                if c["cohort"] == "long_context_needle":
                    resp = apply_derived_long_context_answer(resp)
                by_id[c["id"]] = {
                    "id": c["id"],
                    "latency_ms": per_rec_ms,
                    "batch_wall_ms": round(grp_ms, 2),
                    "batch_size_used": len(grp),
                    "input_tokens": resp.get("usage", {}).get("input_tokens"),
                    "response": resp,
                }
        except Exception as exc:
            fallback_errors.append(f"batch_{gi}: {type(exc).__name__}: {exc}")
            # Automatic fallback to batch=1 on any single tight-memory batch
            for c in grp:
                by_id[c["id"]] = run_single_case(
                    model,
                    processor,
                    joint_mod,
                    c,
                    max_length=max_length,
                    calibrator=calibrator,
                    model_alias=model_alias,
                )
        if grp[0]["cohort"] == "long_context_needle" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        if progress_prefix and gi % 10 == 0:
            print(f"[{progress_prefix}] b<={batch_size} batch {gi}/{len(groups)}", flush=True)

    wall_s = round(time.perf_counter() - t_wall0, 2)
    ordered = [by_id[c["id"]] for c in cases]
    return ordered, {
        "batch_size": batch_size,
        "batches": len(groups),
        "wall_s": wall_s,
        "throughput_records_per_s": round(len(cases) / wall_s, 2) if wall_s > 0 else None,
        "fallback_batches": len(fallback_errors),
        "fallback_errors": fallback_errors[:10],
    }


def compute_decision_flip_rate(
    cases: list[dict[str, Any]],
    ref_records: list[dict[str, Any]],
    cand_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare discrete per-question decisions between two runs on identical cases."""
    ref_map = {r["id"]: r for r in ref_records}
    cand_map = {r["id"]: r for r in cand_records}
    flips_all, total_all = 0, 0
    flips_68, total_68 = 0, 0
    max_prob_diff = 0.0

    def _pred_and_probs(ans: dict[str, Any], q: dict[str, Any]) -> tuple[str, list[float]]:
        if q["type"] == "noul":
            p = float(ans["noul"])
            return ("true" if p >= 0.5 else "false"), [p, 1.0 - p]
        probs = {str(k): float(v) for k, v in ans["probabilities"].items()}
        return str(ans["choice"]), [probs[str(k)] for k in sorted(probs)]

    for c in cases:
        cid = c["id"]
        rr, cr = ref_map.get(cid, {}), cand_map.get(cid, {})
        if rr.get("error") or cr.get("error"):
            continue
        is_68 = bool(c.get("is_original_68"))
        for qid, q in c["questions"].items():
            rp, rpv = _pred_and_probs(rr["response"]["answers"][qid], q)
            cp, cpv = _pred_and_probs(cr["response"]["answers"][qid], q)
            if len(rpv) == len(cpv):
                max_prob_diff = max(max_prob_diff, max(abs(a - b) for a, b in zip(rpv, cpv)))
            total_all += 1
            if rp != cp:
                flips_all += 1
            if is_68:
                total_68 += 1
                if rp != cp:
                    flips_68 += 1

    return {
        "all_100": {"flips": flips_all, "decisions": total_all, "flip_rate": round(flips_all / max(1, total_all), 4)},
        "original_68": {"flips": flips_68, "decisions": total_68, "flip_rate": round(flips_68 / max(1, total_68), 4)},
        "max_prob_abs_diff": round(max_prob_diff, 5),
    }


@torch.inference_mode()
def collect_logit_probe(
    model: Any,
    processor: Any,
    joint_mod: Any,
    cases: list[dict[str, Any]],
    *,
    max_length: int = 8192,
    model_alias: str = "clef",
) -> dict[str, list[list[float]]]:
    """Capture exact raw per-question logits on 6 representative cases for parity checks."""
    probe_cohorts = ("adversarial_security", "tw_domain_policy", "structured_routing", "long_context_needle", "hard_multimodal_doc")
    picked: list[dict[str, Any]] = []
    for ch in probe_cohorts:
        for c in cases:
            if c["cohort"] == ch and c["id"] not in {p["id"] for p in picked}:
                picked.append(c)
                if len(picked) >= (6 if ch == "hard_multimodal_doc" else 1):
                    break
    # Ensure second multimodal case if available
    if len(picked) < 6:
        for c in cases:
            if c["cohort"] == "hard_multimodal_doc" and c["id"] not in {p["id"] for p in picked}:
                picked.append(c)
                break

    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id or 0
    dev = next(model.parameters()).device
    out: dict[str, list[list[float]]] = {}
    for c in picked:
        req = make_systemone_request(c, model_alias)
        enc = joint_mod.encode_record(
            processor.tokenizer,
            req,
            max_length=max_length,
            processor=processor if req.get("images") else None,
        )
        batch = joint_mod.collate_records([enc], pad_id, dev)
        logits = model(batch)[0]
        out[c["id"]] = [lg.float().cpu().tolist() for lg in logits]
    return out


def compare_logit_probes(ref: dict[str, list[list[float]]], cand: dict[str, list[list[float]]]) -> dict[str, Any]:
    diffs: list[float] = []
    per_case: dict[str, float] = {}
    for cid, r_vals in ref.items():
        if cid in cand:
            d = max_logit_diff_py(r_vals, cand[cid])
            per_case[cid] = d
            diffs.append(d)
    return {
        "max_abs_diff": round(max(diffs), 6) if diffs else None,
        "mean_abs_diff": round(sum(diffs) / len(diffs), 6) if diffs else None,
        "per_case": per_case,
    }


def merge_lora_on_cpu_and_load_cuda(
    base_model_path: str | Path,
    export_dir: str | Path,
    *,
    fast_head: bool = True,
    drop_lm_head_weights: bool = True,
    fp8: bool = False,
    head_dtype: torch.dtype = torch.float32,
    device: str = "cuda",
) -> tuple[ClefTurboModel, Any, dict[str, Any]]:
    """Reload clean BF16 backbone on CPU (0 CUDA warmup), merge Peft adapter, move to GPU, and optimize."""
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    clear_cuda_memory("before_cpu_reload")
    base_path = Path(base_model_path)
    exp_path = Path(export_dir)
    t0 = time.perf_counter()

    cpu_backbone = Qwen3_5ForConditionalGeneration.from_pretrained(
        base_path,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    peft_cpu = PeftModel.from_pretrained(cpu_backbone, str(exp_path / "adapter"))
    merged_backbone = peft_cpu.merge_and_unload()
    del peft_cpu, cpu_backbone
    gc.collect()

    merged_backbone = merged_backbone.to(device)
    merged_backbone.config.use_cache = False

    head_cfg = json.loads((base_path / "joint_head_config.json").read_text(encoding="utf-8"))
    head_weights = exp_path / "joint_head.safetensors"
    if fast_head:
        inner_head: Any = FastJointSchemaHead(**head_cfg)
        from safetensors.torch import load_file

        inner_head.load_state_dict(load_file(str(head_weights)), strict=True)
        inner_head = inner_head.to(device=device, dtype=head_dtype)
    else:
        from safetensors.torch import load_file

        mod = load_joint_module(base_path, base_path.name)
        inner_head = mod.JointSchemaHead(**head_cfg)
        inner_head.load_state_dict(load_file(str(head_weights)), strict=True)
        inner_head = inner_head.to(device=device, dtype=head_dtype)

    wrapped_head = Fp32HeadBoundary(inner_head) if head_dtype == torch.float32 else inner_head
    lex_cache, drop_info = (
        drop_lm_head(merged_backbone, keep_cpu_fallback=True, target_device=device, cache_dtype=head_dtype)
        if drop_lm_head_weights
        else (None, None)
    )
    fp8_info = quantize_backbone_fp8(merged_backbone, mode="dynamic_per_row") if fp8 else None
    processor = AutoProcessor.from_pretrained(base_path)
    clef = ClefTurboModel(merged_backbone, wrapped_head, lexical_cache=lex_cache).eval()

    alloc = round(torch.cuda.memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    return clef, processor, {
        "load_merge_s": round(time.perf_counter() - t0, 2),
        "drop_lm_head": drop_info,
        "fp8": fp8_info,
        "allocated_vram_mib": alloc,
        "joint_mod": load_joint_module(base_path, base_path.name),
    }


def compact_summary_entry(scored: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Extract clean headline table metrics from score_all_and_original68 output."""
    ov100 = scored["all_100"]["overall"]
    ov68 = scored["original_68"]["overall"]
    lat = scored["all_100"]["latency"]
    return {
        **(extra or {}),
        "all_100": {
            "exact": f"{ov100['case_exact']}/{ov100['cases']}",
            "case_exact_accuracy": ov100["case_exact_accuracy"],
            "decisions": f"{ov100['decisions_correct']}/{ov100['decisions']}",
            "decision_accuracy": ov100["decision_accuracy"],
            "noul_brier": ov100["noul_brier"],
            "choice_multiclass_brier": ov100["choice_multiclass_brier"],
            "ece_10bin": ov100["ece_10bin"],
            "ge_90": ov100["gates"]["ge_90"],
            "cohorts": {k: {ck: v[ck] for ck in ("case_exact", "cases", "decisions_correct", "decisions", "decision_accuracy")} for k, v in scored["all_100"]["cohorts"].items()},
            "latency": lat,
        },
        "original_68": {
            "exact": f"{ov68['case_exact']}/{ov68['cases']}",
            "case_exact_accuracy": ov68["case_exact_accuracy"],
            "decisions": f"{ov68['decisions_correct']}/{ov68['decisions']}",
            "decision_accuracy": ov68["decision_accuracy"],
            "ece_10bin": ov68["ece_10bin"],
            "cohorts": {k: {ck: v[ck] for ck in ("case_exact", "cases", "decisions_correct", "decisions", "decision_accuracy")} for k, v in scored["original_68"]["cohorts"].items()},
        },
    }
