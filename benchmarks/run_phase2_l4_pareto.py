"""Colab L4 (SM89) hardware-FP8 verification for upgraded zxzinn/clef-flash-minitron-24l (v2)."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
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
    run_stage_subprocess,
    warmup_model,
)
from clef_turbo.eval import score_all_and_original68
from clef_turbo.runtime import load_optimized_clef, probe_qwen35_kernels, quantize_backbone_fp8, systemone_batch
from clef_turbo.train import clear_cuda_memory

WORK_DIR = DEFAULT_WORK_DIR / "pareto_l4"
RESULTS_SUBDIR = WORK_DIR / "stages"
MINITRON_24L_REPO = "zxzinn/clef-flash-minitron-24l"
MINITRON_24L_ALIAS = "clef-flash-minitron-24l"


def _records_per_cu(num_cases: int, wall_s: float, cu_per_hr: float) -> float | None:
    if wall_s <= 0 or cu_per_hr <= 0:
        return None
    cu_used = cu_per_hr * (wall_s / 3600.0)
    return round(num_cases / cu_used, 1) if cu_used > 0 else None


def stage_setup() -> None:
    RESULTS_SUBDIR.mkdir(parents=True, exist_ok=True)
    pkg_info = ensure_colab_packages(need_train=False, need_fla=True)
    env_meta = prepare_shared_data(WORK_DIR, models=())

    from huggingface_hub import snapshot_download

    print(f"[pareto_l4:setup] Downloading {MINITRON_24L_REPO}...", flush=True)
    local_24l = snapshot_download(
        repo_id=MINITRON_24L_REPO,
        cache_dir=str(DEFAULT_HF_CACHE),
    )
    model_paths_file = WORK_DIR / "model_paths.json"
    model_paths = {MINITRON_24L_ALIAS: str(local_24l)}
    model_paths_file.write_text(json.dumps(model_paths, indent=2), encoding="utf-8")
    env_meta["model_paths"] = model_paths
    (WORK_DIR / "env_meta.json").write_text(json.dumps(env_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS_SUBDIR / "setup.json").write_text(
        json.dumps({"packages": pkg_info, "env_meta": env_meta}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def stage_eval_l4() -> None:
    RESULTS_SUBDIR.mkdir(parents=True, exist_ok=True)
    data = load_cached_data(WORK_DIR)
    cases_v4 = data["cases_by_arm"]["v4_ocr_hybrid"]
    cu_per_hr = data["env_meta"]["cu_per_hr"]
    model_path = data["model_paths"][MINITRON_24L_ALIAS]

    clear_cuda_memory("before_pareto_l4")
    torch.cuda.reset_peak_memory_stats()
    clef, processor, meta = load_optimized_clef(
        model_path,
        fast_head=True,
        drop_lm_head_weights=True,
        keep_cpu_fallback=True,
        fp8=False,
        head_dtype=torch.float32,
        backbone_dtype=torch.bfloat16,
        device="cuda",
    )
    joint_mod = meta["joint_mod"]
    bf16_alloc_mib = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
    warmup_model(clef, processor, joint_mod, cases_v4, model_alias=MINITRON_24L_ALIAS)
    kernels = probe_qwen35_kernels()

    # 1. bf16_b1
    torch.cuda.reset_peak_memory_stats()
    bf16_recs, bf16_wall = run_batched_inference(
        clef,
        processor,
        joint_mod,
        cases_v4,
        batch_size=1,
        model_alias=MINITRON_24L_ALIAS,
        progress_prefix="l4:bf16_b1",
    )
    bf16_peak_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    bf16_wall["throughput_records_per_s"] = round(len(cases_v4) / bf16_wall["wall_s"], 2) if bf16_wall["wall_s"] > 0 else None
    bf16_wall["records_per_cu"] = _records_per_cu(len(cases_v4), bf16_wall["wall_s"], cu_per_hr)
    bf16_wall["peak_vram_mib"] = bf16_peak_mib
    scored_bf16 = score_all_and_original68(cases_v4, bf16_recs, cu_per_hr=cu_per_hr)
    print(f"[l4] bf16_b1: all_100={scored_bf16['all_100']['overall']['case_exact']}/100 ({scored_bf16['all_100']['overall']['decisions_correct']}/228) orig68={scored_bf16['original_68']['overall']['case_exact']}/68 wall={bf16_wall['wall_s']}s", flush=True)

    # 2. In-place dynamic_per_row FP8
    fp8_info = quantize_backbone_fp8(clef.language_model, mode="dynamic_per_row")
    fp8_alloc_mib = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
    warmup_model(clef, processor, joint_mod, cases_v4, model_alias=MINITRON_24L_ALIAS)
    text_warm = [c for c in cases_v4 if not c.get("images") and c["cohort"] != "long_context_needle"][:2]
    mm_warm = [c for c in cases_v4 if c.get("images")][:1]
    with torch.inference_mode():
        _ = systemone_batch(clef, processor, joint_mod, [make_systemone_request(c, MINITRON_24L_ALIAS) for c in text_warm], pack_varlen=True)
        if mm_warm:
            _ = systemone_batch(clef, processor, joint_mod, [make_systemone_request(c, MINITRON_24L_ALIAS) for c in (text_warm[:1] + mm_warm)], pack_varlen=True)
    torch.cuda.synchronize()

    # fp8_b1
    torch.cuda.reset_peak_memory_stats()
    fp8_b1_recs, fp8_b1_wall = run_batched_inference(
        clef,
        processor,
        joint_mod,
        cases_v4,
        batch_size=1,
        model_alias=MINITRON_24L_ALIAS,
        progress_prefix="l4:fp8_b1",
    )
    fp8_b1_peak_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    fp8_b1_wall["throughput_records_per_s"] = round(len(cases_v4) / fp8_b1_wall["wall_s"], 2) if fp8_b1_wall["wall_s"] > 0 else None
    fp8_b1_wall["records_per_cu"] = _records_per_cu(len(cases_v4), fp8_b1_wall["wall_s"], cu_per_hr)
    fp8_b1_wall["peak_vram_mib"] = fp8_b1_peak_mib
    scored_fp8_b1 = score_all_and_original68(cases_v4, fp8_b1_recs, cu_per_hr=cu_per_hr)
    print(f"[l4] fp8_b1: all_100={scored_fp8_b1['all_100']['overall']['case_exact']}/100 ({scored_fp8_b1['all_100']['overall']['decisions_correct']}/228) orig68={scored_fp8_b1['original_68']['overall']['case_exact']}/68 wall={fp8_b1_wall['wall_s']}s", flush=True)

    # fp8_varlen_b4
    torch.cuda.reset_peak_memory_stats()
    fp8_vb4_recs, fp8_vb4_wall = run_batched_inference(
        clef,
        processor,
        joint_mod,
        cases_v4,
        batch_size=4,
        max_batch_total_tokens=10000,
        model_alias=MINITRON_24L_ALIAS,
        progress_prefix="l4:fp8_varlen_b4",
        pack_varlen=True,
    )
    fp8_vb4_peak_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    fp8_vb4_wall["records_per_cu"] = _records_per_cu(len(cases_v4), fp8_vb4_wall["wall_s"], cu_per_hr)
    fp8_vb4_wall["peak_vram_mib"] = fp8_vb4_peak_mib
    scored_fp8_vb4 = score_all_and_original68(cases_v4, fp8_vb4_recs, cu_per_hr=cu_per_hr)
    flips_vb4_vs_fp8_b1 = compute_decision_flip_rate(cases_v4, fp8_b1_recs, fp8_vb4_recs)
    flips_vb4_vs_bf16_b1 = compute_decision_flip_rate(cases_v4, bf16_recs, fp8_vb4_recs)
    print(f"[l4] fp8_varlen_b4: all_100={scored_fp8_vb4['all_100']['overall']['case_exact']}/100 flips_vs_fp8_b1={flips_vb4_vs_fp8_b1['all_100']['flips']}/228 wall={fp8_vb4_wall['wall_s']}s", flush=True)

    out = {
        "model": MINITRON_24L_REPO,
        "gpu_name": data["env_meta"]["gpu_name"],
        "cu_per_hr": cu_per_hr,
        "kernels": kernels,
        "bf16_allocated_mib": bf16_alloc_mib,
        "fp8_allocated_mib": fp8_alloc_mib,
        "fp8": fp8_info,
        "runs": {
            "bf16_b1": {"wall": bf16_wall, "summary": compact_summary_entry(scored_bf16)},
            "fp8_b1": {
                "wall": fp8_b1_wall,
                "flips_vs_bf16_b1": compute_decision_flip_rate(cases_v4, bf16_recs, fp8_b1_recs),
                "summary": compact_summary_entry(scored_fp8_b1),
            },
            "fp8_varlen_b4": {
                "wall": fp8_vb4_wall,
                "flips_vs_fp8_b1": flips_vb4_vs_fp8_b1,
                "flips_vs_bf16_b1": flips_vb4_vs_bf16_b1,
                "summary": compact_summary_entry(scored_fp8_vb4),
            },
        },
    }
    (RESULTS_SUBDIR / "eval_l4.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    del clef, processor
    gc.collect()
    clear_cuda_memory("after_pareto_l4")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify upgraded zxzinn/clef-flash-minitron-24l (v2) on Colab L4 SM89.")
    parser.add_argument("--stage", default="all", choices=("all", "setup", "eval_l4"))
    args = parser.parse_args()
    if args.stage == "setup":
        stage_setup()
        return
    if args.stage == "eval_l4":
        stage_eval_l4()
        return

    t0 = time.perf_counter()
    for st in ("setup", "eval_l4"):
        run_stage_subprocess(__file__, st)
    combined = {
        "track": "phase2_pareto_l4_24l_v2",
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "setup": json.loads((RESULTS_SUBDIR / "setup.json").read_text(encoding="utf-8")),
        "eval_l4": json.loads((RESULTS_SUBDIR / "eval_l4.json").read_text(encoding="utf-8")),
    }
    (WORK_DIR / "phase2_pareto_l4.json").write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
    print("===PHASE2_L4_JSON_START===")
    print(json.dumps(combined, ensure_ascii=False))
    print("===PHASE2_L4_JSON_END===")


if __name__ == "__main__":
    main()
