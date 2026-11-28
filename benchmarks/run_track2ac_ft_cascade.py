"""Track 2A (9B QLoRA OCR+RefKL) + Track 2C (0.8B BF16 Unfrozen Vision + KD) + Confidence Cascade."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
from typing import Any

import torch

from _common import (
    DEFAULT_WORK_DIR,
    collect_logit_probe,
    compact_summary_entry,
    compare_logit_probes,
    ensure_colab_packages,
    evaluate_arms_dual_cal,
    load_cached_data,
    make_systemone_request,
    merge_lora_on_cpu_and_load_cuda,
    prepare_shared_data,
    run_single_case,
    run_stage_subprocess,
    warmup_model,
)
from clef_turbo.cascade import sweep_cascade_thresholds
from clef_turbo.eval import augment_record, evaluate_arms_with_reuse, score_all_and_original68, score_arm_predictions
from clef_turbo.head import FastJointSchemaHead, TemperatureCalibrator, drop_lm_head
from clef_turbo.runtime import load_joint_module, load_optimized_clef, quantize_backbone_fp8
from clef_turbo.train import clear_cuda_memory, max_logit_diff_py, train_and_merge_clef

WORK_DIR = DEFAULT_WORK_DIR / "track2ac"
RESULTS_SUBDIR = WORK_DIR / "stages"


def _eval_three_arms_calibrated(
    clef: Any,
    processor: Any,
    joint_mod: Any,
    cases_by_arm: dict[str, list[dict[str, Any]]],
    *,
    cu_per_hr: float,
    calibrator: TemperatureCalibrator,
    model_alias: str,
    tag: str,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    warmup_model(clef, processor, joint_mod, cases_by_arm["v4_ocr_hybrid"], model_alias=model_alias)
    return evaluate_arms_dual_cal(
        clef,
        processor,
        joint_mod,
        cases_by_arm,
        calibrator=calibrator,
        cu_per_hr=cu_per_hr,
        model_alias=model_alias,
        tag=tag,
    )


def stage_setup() -> None:
    RESULTS_SUBDIR.mkdir(parents=True, exist_ok=True)
    pkg_info = ensure_colab_packages(need_train=True, need_fla=True)
    env_meta = prepare_shared_data(WORK_DIR, models=("clef-flash", "clef-vision-0.8b"))
    (RESULTS_SUBDIR / "setup.json").write_text(
        json.dumps({"packages": pkg_info, "env_meta": env_meta}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


@torch.inference_mode()
def stage_extract_teacher() -> None:
    data = load_cached_data(WORK_DIR)
    cu_per_hr = data["env_meta"]["cu_per_hr"]
    model_path = data["model_paths"]["clef-flash"]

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
    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id or 0
    dev = next(clef.parameters()).device

    warmup_model(clef, processor, joint_mod, data["enriched_train"], model_alias="clef-flash")

    # 1. Extract frozen 9B base logits over all 216 train cases (for both Ref-KL anchor & 0.8B KD!)
    t0 = time.perf_counter()
    teacher_logits: dict[str, dict[str, dict[str, float]]] = {}
    for idx, c in enumerate(data["enriched_train"], 1):
        req = {"model": "clef-flash", "state": c["state"], "questions": c["questions"]}
        if c.get("images"):
            req["images"] = c["images"]
        enc = joint_mod.encode_record(
            processor.tokenizer,
            req,
            max_length=8192,
            processor=processor if c.get("images") else None,
        )
        batch = joint_mod.collate_records([enc], pad_id, dev)
        logits_rec = clef(batch)[0]
        rec_map: dict[str, dict[str, float]] = {}
        for q, ql in zip(enc.questions, logits_rec):
            rec_map[q.question_id] = dict(zip(q.option_ids, [round(float(x), 5) for x in ql.float().cpu().tolist()]))
        teacher_logits[c["id"]] = rec_map
        if idx % 36 == 0:
            print(f"[track2:teacher_extract] {idx}/{len(data['enriched_train'])}", flush=True)
    extract_s = round(time.perf_counter() - t0, 2)
    (WORK_DIR / "teacher_9b_logits.json").write_text(json.dumps(teacher_logits), encoding="utf-8")

    # 2. Evaluate Stock 9B base across all 3 arms for exact machine apples-to-apples comparison
    base_scores, _ = evaluate_arms_with_reuse(
        data["cases_by_arm"],
        lambda c: run_single_case(clef, processor, joint_mod, c, model_alias="clef-flash"),
        cu_per_hr=cu_per_hr,
        tag="base_9b",
    )
    (RESULTS_SUBDIR / "base_9b.json").write_text(
        json.dumps(
            {
                "extract_s": extract_s,
                "train_cases_extracted": len(teacher_logits),
                "allocated_vram_mib": round(torch.cuda.memory_allocated() / (1024 * 1024), 1),
                "arms": {arm: compact_summary_entry(base_scores[arm]) for arm in base_scores},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    del clef, processor
    clear_cuda_memory("after_extract_teacher")


def stage_train_9b() -> None:
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

    data = load_cached_data(WORK_DIR)
    model_path = Path(data["model_paths"]["clef-flash"])
    teacher_logits = json.loads((WORK_DIR / "teacher_9b_logits.json").read_text(encoding="utf-8"))

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    backbone = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_path,
        quantization_config=bnb_cfg,
        device_map={"": "cuda"},
    )
    backbone.config.use_cache = False
    head = FastJointSchemaHead.from_pretrained(
        model_path, device="cuda", dtype=torch.float32
    )
    processor = AutoProcessor.from_pretrained(model_path)
    joint_mod = load_joint_module(model_path, "clef-flash")

    ref_logits_replay = {
        c["id"]: teacher_logits[c["id"]]
        for c in data["enriched_train"]
        if c.get("cohort") == "general_replay" and c["id"] in teacher_logits
    }
    export_dir = WORK_DIR / "export_9b"
    res = train_and_merge_clef(
        backbone,
        head,
        processor,
        joint_mod,
        data["enriched_train"],
        data["enriched_val"],
        export_dir,
        augment_fn=augment_record,
        score_fn=score_arm_predictions,
        epochs=3,
        grad_accum=8,
        lora_r=32,
        lora_alpha=64,
        lora_lr=8e-5,
        head_lr=3e-5,
        brier_weight=1.0,
        label_smoothing=0.02,
        kd_weight=0.0,
        ref_kl_weight=0.15,
        ref_logits=ref_logits_replay,
        include_visual_merger=False,
        unfreeze_last_n_vision_blocks=0,
        gradient_checkpointing=True,
        max_length=8192,
        seed=20261127,
        model_alias="clef-flash",
        cu_per_hr=data["env_meta"]["cu_per_hr"],
        merge_on_cpu=True,
    )
    (RESULTS_SUBDIR / "train_9b_meta.json").write_text(json.dumps(res["meta"], ensure_ascii=False, indent=2), encoding="utf-8")


def stage_eval_9b() -> None:
    data = load_cached_data(WORK_DIR)
    cu_per_hr = data["env_meta"]["cu_per_hr"]
    model_path = Path(data["model_paths"]["clef-flash"])
    export_dir = WORK_DIR / "export_9b"
    train_meta = json.loads((RESULTS_SUBDIR / "train_9b_meta.json").read_text(encoding="utf-8"))
    calibrator = TemperatureCalibrator.from_dict(train_meta["calibrator"])

    clef, processor, load_meta = merge_lora_on_cpu_and_load_cuda(
        model_path,
        export_dir,
        fast_head=True,
        drop_lm_head_weights=True,
        fp8=False,
    )
    joint_mod = load_meta["joint_mod"]

    # Verify exact pre-merge vs CPU-merged parity on val[0]
    p_c = data["enriched_val"][0]
    p_enc = joint_mod.encode_record(
        processor.tokenizer,
        make_systemone_request(p_c, "clef-flash"),
        max_length=8192,
        processor=processor if p_c.get("images") else None,
    )
    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id or 0
    with torch.inference_mode():
        post_logits = [x.float().cpu().tolist() for x in clef(joint_mod.collate_records([p_enc], pad_id, next(clef.parameters()).device))[0]]
    merge_diff = max_logit_diff_py(train_meta["pre_merge_logits_py"], post_logits)

    raw_arms, cal_arms, _, v4_cal_recs = _eval_three_arms_calibrated(
        clef,
        processor,
        joint_mod,
        data["cases_by_arm"],
        cu_per_hr=cu_per_hr,
        calibrator=calibrator,
        model_alias="clef-flash",
        tag="9b_ft",
    )

    # Quantize already-merged 9B FT backbone in place (no duplicate CPU reload/merge!)
    fp8_info = quantize_backbone_fp8(clef.language_model, mode="dynamic_per_row")
    fp8_vram_mib = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
    warmup_model(clef, processor, joint_mod, data["cases_by_arm"]["v4_ocr_hybrid"], model_alias="clef-flash")
    fp8_recs = [
        run_single_case(clef, processor, joint_mod, c, calibrator=calibrator, model_alias="clef-flash")
        for c in data["cases_by_arm"]["v4_ocr_hybrid"]
    ]
    fp8_scored = compact_summary_entry(
        score_all_and_original68(data["cases_by_arm"]["v4_ocr_hybrid"], fp8_recs, cu_per_hr=cu_per_hr),
        extra={"vram_mib": fp8_vram_mib, "fp8": fp8_info},
    )

    (WORK_DIR / "eval_9b_ft_v4_cal_records.json").write_text(json.dumps(v4_cal_recs, ensure_ascii=False), encoding="utf-8")
    (RESULTS_SUBDIR / "eval_9b.json").write_text(
        json.dumps(
            {
                "merge_max_abs_diff": merge_diff,
                "allocated_vram_mib": load_meta["allocated_vram_mib"],
                "calibrator": calibrator.to_dict(),
                "raw": raw_arms,
                "calibrated": cal_arms,
                "calibrated_fp8_v4": fp8_scored,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def stage_train_eval_08b() -> None:
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    data = load_cached_data(WORK_DIR)
    cu_per_hr = data["env_meta"]["cu_per_hr"]
    model_path = Path(data["model_paths"]["clef-vision-0.8b"])
    teacher_logits = json.loads((WORK_DIR / "teacher_9b_logits.json").read_text(encoding="utf-8"))

    # First evaluate un-tuned base 0.8B on all 3 arms for direct comparison
    clef_base, proc_base, meta_base = load_optimized_clef(
        model_path,
        fast_head=True,
        drop_lm_head_weights=True,
        keep_cpu_fallback=True,
        fp8=False,
        head_dtype=torch.float32,
        backbone_dtype=torch.bfloat16,
        device="cuda",
    )
    warmup_model(clef_base, proc_base, meta_base["joint_mod"], data["cases_by_arm"]["v4_ocr_hybrid"], model_alias="clef-vision-0.8b")
    base_08b_scores, _ = evaluate_arms_with_reuse(
        data["cases_by_arm"],
        lambda c: run_single_case(clef_base, proc_base, meta_base["joint_mod"], c, model_alias="clef-vision-0.8b"),
        cu_per_hr=cu_per_hr,
        tag="base_08b",
    )
    del clef_base, proc_base
    clear_cuda_memory("before_train_08b")

    # Full BF16 0.8B with unfrozen visual.merger + last 2 vision blocks + 9B KD + Replay Ref-KL
    backbone = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map={"": "cuda"},
    )
    backbone.config.use_cache = False
    head = FastJointSchemaHead.from_pretrained(
        model_path, device="cuda", dtype=torch.float32
    )
    processor = AutoProcessor.from_pretrained(model_path)
    joint_mod = load_joint_module(model_path, "clef-vision-0.8b")

    ref_logits_replay = {
        c["id"]: teacher_logits[c["id"]]
        for c in data["enriched_train"]
        if c.get("cohort") == "general_replay" and c["id"] in teacher_logits
    }
    export_dir = WORK_DIR / "export_08b"
    train_res = train_and_merge_clef(
        backbone,
        head,
        processor,
        joint_mod,
        data["enriched_train"],
        data["enriched_val"],
        export_dir,
        augment_fn=augment_record,
        score_fn=score_arm_predictions,
        epochs=4,
        grad_accum=8,
        lora_r=32,
        lora_alpha=64,
        lora_lr=1e-4,
        head_lr=5e-5,
        brier_weight=1.0,
        label_smoothing=0.02,
        kd_weight=0.35,
        kd_temp=2.0,
        ref_kl_weight=0.10,
        teacher_logits=teacher_logits,
        ref_logits=ref_logits_replay,
        include_visual_merger=True,
        unfreeze_last_n_vision_blocks=2,
        gradient_checkpointing=False,
        max_length=8192,
        seed=20261127,
        model_alias="clef-vision-0.8b",
        cu_per_hr=cu_per_hr,
        merge_on_cpu=False,
    )
    merged_clef = train_res["merged_model"]
    assert merged_clef is not None
    lex_08b, _ = drop_lm_head(merged_clef.language_model, keep_cpu_fallback=True, target_device="cuda", cache_dtype=torch.float32)
    merged_clef.lexical_cache = lex_08b
    calibrator = train_res["calibrator"]

    raw_arms, cal_arms, _, v4_cal_recs = _eval_three_arms_calibrated(
        merged_clef,
        processor,
        joint_mod,
        data["cases_by_arm"],
        cu_per_hr=cu_per_hr,
        calibrator=calibrator,
        model_alias="clef-vision-0.8b",
        tag="08b_ft",
    )

    (WORK_DIR / "eval_08b_ft_v4_cal_records.json").write_text(json.dumps(v4_cal_recs, ensure_ascii=False), encoding="utf-8")
    (RESULTS_SUBDIR / "eval_08b.json").write_text(
        json.dumps(
            {
                "base_arms": {arm: compact_summary_entry(base_08b_scores[arm]) for arm in base_08b_scores},
                "train_meta": {k: v for k, v in train_res["meta"].items() if k != "pre_merge_logits_py"},
                "calibrator": calibrator.to_dict(),
                "raw": raw_arms,
                "calibrated": cal_arms,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def stage_cascade() -> None:
    data = load_cached_data(WORK_DIR)
    cases_v4 = data["cases_by_arm"]["v4_ocr_hybrid"]
    cu_per_hr = data["env_meta"]["cu_per_hr"]
    fast_recs = json.loads((WORK_DIR / "eval_08b_ft_v4_cal_records.json").read_text(encoding="utf-8"))
    strong_recs = json.loads((WORK_DIR / "eval_9b_ft_v4_cal_records.json").read_text(encoding="utf-8"))

    curve = sweep_cascade_thresholds(
        cases_v4,
        fast_recs,
        strong_recs,
        thresholds=(0.70, 0.80, 0.85, 0.90, 0.95, 0.98),
        cu_per_hr=cu_per_hr,
    )
    (RESULTS_SUBDIR / "cascade.json").write_text(json.dumps(curve, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="clef-turbo Track 2A + 2C + Cascade benchmark")
    parser.add_argument(
        "--stage",
        default="all",
        choices=("all", "setup", "extract_teacher", "train_9b", "eval_9b", "train_eval_08b", "cascade"),
    )
    args = parser.parse_args()

    stage_map = {
        "setup": stage_setup,
        "extract_teacher": stage_extract_teacher,
        "train_9b": stage_train_9b,
        "eval_9b": stage_eval_9b,
        "train_eval_08b": stage_train_eval_08b,
        "cascade": stage_cascade,
    }
    if args.stage != "all":
        stage_map[args.stage]()
        return

    t0 = time.perf_counter()
    for st in ("setup", "extract_teacher", "train_9b", "eval_9b", "train_eval_08b", "cascade"):
        run_stage_subprocess(__file__, st)

    combined = {
        "track": "track2ac_ft_cascade",
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "setup": json.loads((RESULTS_SUBDIR / "setup.json").read_text(encoding="utf-8")),
        "base_9b": json.loads((RESULTS_SUBDIR / "base_9b.json").read_text(encoding="utf-8")),
        "train_9b_meta": {
            k: v
            for k, v in json.loads((RESULTS_SUBDIR / "train_9b_meta.json").read_text(encoding="utf-8")).items()
            if k != "pre_merge_logits_py"
        },
        "eval_9b": json.loads((RESULTS_SUBDIR / "eval_9b.json").read_text(encoding="utf-8")),
        "eval_08b": json.loads((RESULTS_SUBDIR / "eval_08b.json").read_text(encoding="utf-8")),
        "cascade": json.loads((RESULTS_SUBDIR / "cascade.json").read_text(encoding="utf-8")),
    }
    print("===TRACK2AC_JSON_START===")
    print(json.dumps(combined, ensure_ascii=False))
    print("===TRACK2AC_JSON_END===")


if __name__ == "__main__":
    main()
