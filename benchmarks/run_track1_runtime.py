"""Track 1 benchmark: Stock vs FLA Kernels vs FastHead+DropLMHead (Batched) vs Native FP8 (+ torch.compile probe)."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import torch

from _common import (
    DEFAULT_WORK_DIR,
    collect_logit_probe,
    compact_summary_entry,
    compare_logit_probes,
    compute_decision_flip_rate,
    ensure_colab_packages,
    load_cached_data,
    prepare_shared_data,
    run_batched_inference,
    run_stage_subprocess,
    warmup_model,
)
from clef_turbo.eval import score_all_and_original68
from clef_turbo.runtime import load_optimized_clef, probe_qwen35_kernels
from clef_turbo.train import clear_cuda_memory

WORK_DIR = DEFAULT_WORK_DIR / "track1"
RESULTS_SUBDIR = WORK_DIR / "stages"


def _eval_model_on_v4(
    alias: str,
    model_path: str,
    cases_v4: list[dict[str, Any]],
    *,
    stage_label: str,
    fast_head: bool,
    drop_lm_head_weights: bool,
    fp8: bool,
    head_dtype: torch.dtype,
    cu_per_hr: float,
    batch_sizes: tuple[int, ...] = (1,),
    ref_probe: dict[str, list[list[float]]] | None = None,
    ref_b1_records: list[dict[str, Any]] | None = None,
    try_compile_probe: bool = False,
) -> dict[str, Any]:
    clear_cuda_memory(f"before_{stage_label}_{alias}")
    torch.cuda.reset_peak_memory_stats()

    clef, processor, meta = load_optimized_clef(
        model_path,
        fast_head=fast_head,
        drop_lm_head_weights=drop_lm_head_weights,
        keep_cpu_fallback=True,
        fp8=fp8,
        fp8_mode="dynamic_per_row",
        compile_backbone=False,
        head_dtype=head_dtype,
        backbone_dtype=torch.bfloat16,
        device="cuda",
    )
    joint_mod = meta["joint_mod"]
    allocated_after_load_mib = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
    warm = warmup_model(clef, processor, joint_mod, cases_v4, model_alias=alias)
    kernels_after_warmup = probe_qwen35_kernels()

    probe = collect_logit_probe(clef, processor, joint_mod, cases_v4, model_alias=alias)
    probe_diff = compare_logit_probes(ref_probe, probe) if ref_probe is not None else None

    b1_records, b1_wall = run_batched_inference(
        clef,
        processor,
        joint_mod,
        cases_v4,
        batch_size=1,
        model_alias=alias,
        progress_prefix=f"{stage_label}:{alias}",
    )
    scored_b1 = score_all_and_original68(cases_v4, b1_records, cu_per_hr=cu_per_hr)
    flips_vs_ref = compute_decision_flip_rate(cases_v4, ref_b1_records, b1_records) if ref_b1_records is not None else None

    batched_runs: dict[str, Any] = {"batch_1": {"wall": b1_wall, "summary": compact_summary_entry(scored_b1)}}
    max_tok_budget = 6500 if ("9b" in alias or "flash" in alias) and not fp8 else 12000
    for bs in batch_sizes:
        if bs <= 1:
            continue
        recs_b, wall_b = run_batched_inference(
            clef,
            processor,
            joint_mod,
            cases_v4,
            batch_size=bs,
            max_batch_total_tokens=max_tok_budget,
            model_alias=alias,
            progress_prefix=f"{stage_label}:{alias}",
        )
        scored_b = score_all_and_original68(cases_v4, recs_b, cu_per_hr=cu_per_hr)
        batched_runs[f"batch_{bs}"] = {"wall": wall_b, "summary": compact_summary_entry(scored_b)}

    compile_probe_res: dict[str, Any] | None = None
    if try_compile_probe:
        sample12 = [c for c in cases_v4 if c["cohort"] != "long_context_needle" and not c.get("images")][:12]
        eager_r, eager_w = run_batched_inference(clef, processor, joint_mod, sample12, batch_size=1, model_alias=alias)
        try:
            clef.language_model = torch.compile(clef.language_model, mode="default", dynamic=True)
            t_comp0 = time.perf_counter()
            _ = warmup_model(clef, processor, joint_mod, sample12[:3], model_alias=alias)
            comp_r, comp_w = run_batched_inference(clef, processor, joint_mod, sample12, batch_size=1, model_alias=alias)
            compile_probe_res = {
                "status": "ok",
                "mode": "default_dynamic",
                "warmup_s": round(time.perf_counter() - t_comp0, 2),
                "compiled_mean_ms": round(statistics.mean([r["latency_ms"] for r in comp_r]), 2),
                "eager_mean_ms": round(statistics.mean([r["latency_ms"] for r in eager_r]), 2),
                "compiled_wall_s": comp_w["wall_s"],
                "eager_wall_s": eager_w["wall_s"],
            }
        except Exception as exc:
            compile_probe_res = {"status": f"failed: {type(exc).__name__}: {exc}"}

    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    lex_stats = clef.lexical_cache.stats() if clef.lexical_cache is not None else None
    out = {
        "model": alias,
        "stage": stage_label,
        "load_s": meta["load_s"],
        "allocated_after_load_mib": allocated_after_load_mib,
        "peak_vram_mib": peak_vram_mib,
        "drop_lm_head": meta["drop_lm_head"],
        "lexical_cache_stats": lex_stats,
        "fp8": meta["fp8"],
        "kernels_after_warmup": kernels_after_warmup,
        "warmup": warm,
        "probe_diff_vs_ref": probe_diff,
        "flips_vs_ref": flips_vs_ref,
        "batched": batched_runs,
        "compile_probe": compile_probe_res,
    }
    del clef, processor
    gc.collect()
    clear_cuda_memory(f"after_{stage_label}_{alias}")
    return out, probe, b1_records


def stage_setup() -> None:
    RESULTS_SUBDIR.mkdir(parents=True, exist_ok=True)
    # Defer FLA/torchao upgrade until after S0 runs unpatched stock PyTorch kernels!
    ensure_colab_packages(need_train=False, need_fla=False)
    env_meta = prepare_shared_data(WORK_DIR, models=("clef-flash", "clef-vision-0.8b"))
    (RESULTS_SUBDIR / "setup.json").write_text(json.dumps(env_meta, ensure_ascii=False, indent=2), encoding="utf-8")


def stage_s0_stock() -> None:
    data = load_cached_data(WORK_DIR)
    cases_v4 = data["cases_by_arm"]["v4_ocr_hybrid"]
    cu_per_hr = data["env_meta"]["cu_per_hr"]

    out_9b, probe_9b, recs_9b = _eval_model_on_v4(
        "clef-flash",
        data["model_paths"]["clef-flash"],
        cases_v4,
        stage_label="S0_stock_bf16",
        fast_head=False,
        drop_lm_head_weights=False,
        fp8=False,
        head_dtype=torch.bfloat16,
        cu_per_hr=cu_per_hr,
        batch_sizes=(1, 4),
    )
    # Also record fp32-head stock probe (pure mathematical parity reference without bf16 head quantization)
    clef_fp32, proc_fp32, meta_fp32 = load_optimized_clef(
        data["model_paths"]["clef-flash"],
        fast_head=False,
        drop_lm_head_weights=False,
        fp8=False,
        head_dtype=torch.float32,
        backbone_dtype=torch.bfloat16,
        device="cuda",
    )
    probe_9b_fp32 = collect_logit_probe(clef_fp32, proc_fp32, meta_fp32["joint_mod"], cases_v4, model_alias="clef-flash")
    del clef_fp32, proc_fp32
    clear_cuda_memory("s0_probe_fp32")

    out_08b, probe_08b, recs_08b = _eval_model_on_v4(
        "clef-vision-0.8b",
        data["model_paths"]["clef-vision-0.8b"],
        cases_v4,
        stage_label="S0_stock_bf16",
        fast_head=False,
        drop_lm_head_weights=False,
        fp8=False,
        head_dtype=torch.bfloat16,
        cu_per_hr=cu_per_hr,
        batch_sizes=(1, 4),
    )

    (WORK_DIR / "ref_probes.json").write_text(
        json.dumps({"clef-flash-fp32head": probe_9b_fp32, "clef-flash-stock": probe_9b, "clef-vision-0.8b-stock": probe_08b}),
        encoding="utf-8",
    )
    (WORK_DIR / "ref_s0_records.json").write_text(
        json.dumps({"clef-flash": recs_9b, "clef-vision-0.8b": recs_08b}, ensure_ascii=False),
        encoding="utf-8",
    )
    (RESULTS_SUBDIR / "s0_stock.json").write_text(
        json.dumps({"clef-flash": out_9b, "clef-vision-0.8b": out_08b}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def stage_install_kernels() -> None:
    res = ensure_colab_packages(need_train=False, need_fla=True)
    (RESULTS_SUBDIR / "install_kernels.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


def stage_s1_fla() -> None:
    data = load_cached_data(WORK_DIR)
    cases_v4 = data["cases_by_arm"]["v4_ocr_hybrid"]
    cu_per_hr = data["env_meta"]["cu_per_hr"]
    probes = json.loads((WORK_DIR / "ref_probes.json").read_text(encoding="utf-8"))
    ref_recs = json.loads((WORK_DIR / "ref_s0_records.json").read_text(encoding="utf-8"))

    out_9b, _, _ = _eval_model_on_v4(
        "clef-flash",
        data["model_paths"]["clef-flash"],
        cases_v4,
        stage_label="S1_fla_kernels",
        fast_head=False,
        drop_lm_head_weights=False,
        fp8=False,
        head_dtype=torch.bfloat16,
        cu_per_hr=cu_per_hr,
        batch_sizes=(1, 4),
        ref_probe=probes["clef-flash-stock"],
        ref_b1_records=ref_recs["clef-flash"],
    )
    out_08b, _, _ = _eval_model_on_v4(
        "clef-vision-0.8b",
        data["model_paths"]["clef-vision-0.8b"],
        cases_v4,
        stage_label="S1_fla_kernels",
        fast_head=False,
        drop_lm_head_weights=False,
        fp8=False,
        head_dtype=torch.bfloat16,
        cu_per_hr=cu_per_hr,
        batch_sizes=(1, 4),
        ref_probe=probes["clef-vision-0.8b-stock"],
        ref_b1_records=ref_recs["clef-vision-0.8b"],
    )
    (RESULTS_SUBDIR / "s1_fla.json").write_text(
        json.dumps({"clef-flash": out_9b, "clef-vision-0.8b": out_08b}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def stage_s2_fast_head() -> None:
    data = load_cached_data(WORK_DIR)
    cases_v4 = data["cases_by_arm"]["v4_ocr_hybrid"]
    cu_per_hr = data["env_meta"]["cu_per_hr"]
    probes = json.loads((WORK_DIR / "ref_probes.json").read_text(encoding="utf-8"))
    ref_recs = json.loads((WORK_DIR / "ref_s0_records.json").read_text(encoding="utf-8"))

    out_9b, probe_9b_fast, recs_9b_s2 = _eval_model_on_v4(
        "clef-flash",
        data["model_paths"]["clef-flash"],
        cases_v4,
        stage_label="S2_fast_head_drop_lm_head",
        fast_head=True,
        drop_lm_head_weights=True,
        fp8=False,
        head_dtype=torch.float32,
        cu_per_hr=cu_per_hr,
        batch_sizes=(1, 4, 8),
        ref_probe=probes["clef-flash-fp32head"],
        ref_b1_records=ref_recs["clef-flash"],
    )
    out_08b, probe_08b_fast, recs_08b_s2 = _eval_model_on_v4(
        "clef-vision-0.8b",
        data["model_paths"]["clef-vision-0.8b"],
        cases_v4,
        stage_label="S2_fast_head_drop_lm_head",
        fast_head=True,
        drop_lm_head_weights=True,
        fp8=False,
        head_dtype=torch.float32,
        cu_per_hr=cu_per_hr,
        batch_sizes=(1, 4, 8),
        ref_probe=probes["clef-vision-0.8b-stock"],
        ref_b1_records=ref_recs["clef-vision-0.8b"],
    )

    probes["clef-flash-s2"] = probe_9b_fast
    probes["clef-vision-0.8b-s2"] = probe_08b_fast
    (WORK_DIR / "ref_probes.json").write_text(json.dumps(probes), encoding="utf-8")
    (WORK_DIR / "ref_s2_records.json").write_text(
        json.dumps({"clef-flash": recs_9b_s2, "clef-vision-0.8b": recs_08b_s2}, ensure_ascii=False),
        encoding="utf-8",
    )
    (RESULTS_SUBDIR / "s2_fast_head.json").write_text(
        json.dumps({"clef-flash": out_9b, "clef-vision-0.8b": out_08b}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def stage_s3_fp8() -> None:
    data = load_cached_data(WORK_DIR)
    cases_v4 = data["cases_by_arm"]["v4_ocr_hybrid"]
    cu_per_hr = data["env_meta"]["cu_per_hr"]
    probes = json.loads((WORK_DIR / "ref_probes.json").read_text(encoding="utf-8"))
    s2_recs = json.loads((WORK_DIR / "ref_s2_records.json").read_text(encoding="utf-8"))

    out_9b, _, _ = _eval_model_on_v4(
        "clef-flash",
        data["model_paths"]["clef-flash"],
        cases_v4,
        stage_label="S3_fp8_dynamic",
        fast_head=True,
        drop_lm_head_weights=True,
        fp8=True,
        head_dtype=torch.float32,
        cu_per_hr=cu_per_hr,
        batch_sizes=(1, 4, 8),
        ref_probe=probes["clef-flash-s2"],
        ref_b1_records=s2_recs["clef-flash"],
        try_compile_probe=True,
    )
    out_08b, _, _ = _eval_model_on_v4(
        "clef-vision-0.8b",
        data["model_paths"]["clef-vision-0.8b"],
        cases_v4,
        stage_label="S3_fp8_dynamic",
        fast_head=True,
        drop_lm_head_weights=True,
        fp8=True,
        head_dtype=torch.float32,
        cu_per_hr=cu_per_hr,
        batch_sizes=(1, 4, 8),
        ref_probe=probes["clef-vision-0.8b-s2"],
        ref_b1_records=s2_recs["clef-vision-0.8b"],
        try_compile_probe=True,
    )
    (RESULTS_SUBDIR / "s3_fp8.json").write_text(
        json.dumps({"clef-flash": out_9b, "clef-vision-0.8b": out_08b}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="clef-turbo Track 1 runtime benchmark")
    parser.add_argument("--stage", default="all", choices=("all", "setup", "s0_stock", "install_kernels", "s1_fla", "s2_fast_head", "s3_fp8"))
    args = parser.parse_args()

    stage_map = {
        "setup": stage_setup,
        "s0_stock": stage_s0_stock,
        "install_kernels": stage_install_kernels,
        "s1_fla": stage_s1_fla,
        "s2_fast_head": stage_s2_fast_head,
        "s3_fp8": stage_s3_fp8,
    }
    if args.stage != "all":
        stage_map[args.stage]()
        return

    t0 = time.perf_counter()
    for st in ("setup", "s0_stock", "install_kernels", "s1_fla", "s2_fast_head", "s3_fp8"):
        run_stage_subprocess(__file__, st)

    combined = {
        "track": "track1_runtime_fp8",
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "setup": json.loads((RESULTS_SUBDIR / "setup.json").read_text(encoding="utf-8")),
        "install_kernels": json.loads((RESULTS_SUBDIR / "install_kernels.json").read_text(encoding="utf-8")),
        "s0_stock": json.loads((RESULTS_SUBDIR / "s0_stock.json").read_text(encoding="utf-8")),
        "s1_fla": json.loads((RESULTS_SUBDIR / "s1_fla.json").read_text(encoding="utf-8")),
        "s2_fast_head": json.loads((RESULTS_SUBDIR / "s2_fast_head.json").read_text(encoding="utf-8")),
        "s3_fp8": json.loads((RESULTS_SUBDIR / "s3_fp8.json").read_text(encoding="utf-8")),
    }
    print("===TRACK1_JSON_START===")
    print(json.dumps(combined, ensure_ascii=False))
    print("===TRACK1_JSON_END===")


if __name__ == "__main__":
    main()
