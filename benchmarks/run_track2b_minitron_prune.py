"""Track 2B benchmark: Hybrid-aware Minitron 3:1 Depth Pruning (32 -> 24 layers, ~6.9B) + KD + Hidden Alignment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import shutil
import time
from typing import Any

import torch

from _common import (
    DEFAULT_WORK_DIR,
    compact_summary_entry,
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
from clef_turbo.eval import augment_record, score_all_and_original68, score_arm_predictions
from clef_turbo.head import FastJointSchemaHead, TemperatureCalibrator, drop_lm_head
from clef_turbo.prune import profile_group_sensitivity, prune_hybrid_groups
from clef_turbo.runtime import load_joint_module, load_optimized_clef, quantize_backbone_fp8
from clef_turbo.train import clear_cuda_memory, extract_pooled_question_features, max_logit_diff_py, train_and_merge_clef

WORK_DIR = DEFAULT_WORK_DIR / "track2b"
RESULTS_SUBDIR = WORK_DIR / "stages"


def stage_setup() -> None:
    RESULTS_SUBDIR.mkdir(parents=True, exist_ok=True)
    pkg_info = ensure_colab_packages(need_train=True, need_fla=True)
    env_meta = prepare_shared_data(WORK_DIR, models=("clef-flash",))
    (RESULTS_SUBDIR / "setup.json").write_text(
        json.dumps({"packages": pkg_info, "env_meta": env_meta}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


@torch.inference_mode()
def stage_profile_and_prune() -> None:
    data = load_cached_data(WORK_DIR)
    cu_per_hr = data["env_meta"]["cu_per_hr"]
    orig_path = Path(data["model_paths"]["clef-flash"])

    # Keep lm_head intact initially so pruned_base checkpoint saves full output embeddings cleanly
    clef, processor, meta = load_optimized_clef(
        orig_path,
        fast_head=True,
        drop_lm_head_weights=False,
        fp8=False,
        head_dtype=torch.float32,
        backbone_dtype=torch.bfloat16,
        device="cuda",
    )
    joint_mod = meta["joint_mod"]
    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id or 0
    dev = next(clef.parameters()).device

    warmup_model(clef, processor, joint_mod, data["enriched_train"], model_alias="clef-flash")

    # 1. Extract frozen 9B teacher logits + 4096-dim pooled hidden features on 216 train cases
    t0 = time.perf_counter()
    teacher_logits: dict[str, dict[str, dict[str, float]]] = {}
    teacher_hidden_cpu: dict[str, torch.Tensor] = {}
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
        logits_rec, last_hidden = clef.forward_with_features(batch)
        logits_rec = logits_rec[0]
        rec_map: dict[str, dict[str, float]] = {}
        for q, ql in zip(enc.questions, logits_rec):
            rec_map[q.question_id] = dict(zip(q.option_ids, [round(float(x), 5) for x in ql.float().cpu().tolist()]))
        teacher_logits[c["id"]] = rec_map
        teacher_hidden_cpu[c["id"]] = extract_pooled_question_features(last_hidden, enc, len(enc.input_ids)).to(torch.bfloat16).cpu()
        if idx % 36 == 0:
            print(f"[track2b:teacher_hidden] {idx}/{len(data['enriched_train'])}", flush=True)

    (WORK_DIR / "teacher_9b_logits.json").write_text(json.dumps(teacher_logits), encoding="utf-8")
    torch.save(teacher_hidden_cpu, str(WORK_DIR / "teacher_9b_hidden.pt"))
    extract_s = round(time.perf_counter() - t0, 2)

    # 2. Minitron group sensitivity profiling on 30 val cases (groups 1..6; protect g=0 and g=7)
    t_prof0 = time.perf_counter()
    sensitivity = profile_group_sensitivity(
        clef,
        processor,
        joint_mod.encode_record,
        joint_mod.collate_records,
        data["enriched_val"],
        protect_first=1,
        protect_last=1,
        max_length=8192,
    )
    prof_s = round(time.perf_counter() - t_prof0, 2)
    drop_2 = [r["group_index"] for r in sensitivity[:2]]
    print(f"[track2b:sensitivity] ranked={sensitivity} -> dropping groups {drop_2}", flush=True)

    # 3. Physically prune 32 -> 24 layers preserving 3:1 GDN:Attn ratio and save pruned BF16 base checkpoint
    prune_info = prune_hybrid_groups(clef.language_model, drop_2)
    pruned_dir = WORK_DIR / "pruned_base"
    shutil.rmtree(pruned_dir, ignore_errors=True)
    pruned_dir.mkdir(parents=True, exist_ok=True)
    clef.language_model.save_pretrained(pruned_dir)
    processor.save_pretrained(pruned_dir)
    for fname in ("joint_head_config.json", "joint_head.safetensors", "joint_schema_model.py"):
        shutil.copy2(orig_path / fname, pruned_dir / fname)

    # Verify reloaded pruned config layer_types & count explicitly
    cfg_saved = json.loads((pruned_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg_saved = cfg_saved.get("text_config", cfg_saved)
    assert int(text_cfg_saved["num_hidden_layers"]) == 24, f"Expected 24 layers, got {text_cfg_saved['num_hidden_layers']}"
    assert len(text_cfg_saved["layer_types"]) == 24

    # 4. Drop LM head before evaluating Pruned 24-layer Zero-Shot on v4_ocr_hybrid
    lex_cache, drop_info = drop_lm_head(clef.language_model, keep_cpu_fallback=True, target_device="cuda", cache_dtype=torch.float32)
    clef.lexical_cache = lex_cache
    warmup_model(clef, processor, joint_mod, data["cases_by_arm"]["v4_ocr_hybrid"], model_alias="clef-pruned-6.9b")
    zs_v4 = [
        run_single_case(clef, processor, joint_mod, c, model_alias="clef-pruned-6.9b")
        for c in data["cases_by_arm"]["v4_ocr_hybrid"]
    ]
    zs_scored = compact_summary_entry(
        score_all_and_original68(data["cases_by_arm"]["v4_ocr_hybrid"], zs_v4, cu_per_hr=cu_per_hr),
        extra={
            "vram_mib": round(torch.cuda.memory_allocated() / (1024 * 1024), 1),
            "drop_lm_head": drop_info,
        },
    )

    (RESULTS_SUBDIR / "profile_and_prune.json").write_text(
        json.dumps(
            {
                "extract_s": extract_s,
                "profile_s": prof_s,
                "sensitivity": sensitivity,
                "prune_info": prune_info,
                "zero_shot_v4": zs_scored,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    del clef, processor
    clear_cuda_memory("after_profile_and_prune")


def stage_recover_train() -> None:
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

    data = load_cached_data(WORK_DIR)
    pruned_dir = WORK_DIR / "pruned_base"
    teacher_logits = json.loads((WORK_DIR / "teacher_9b_logits.json").read_text(encoding="utf-8"))
    teacher_hidden_cpu = torch.load(str(WORK_DIR / "teacher_9b_hidden.pt"), map_location="cpu")

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    backbone = Qwen3_5ForConditionalGeneration.from_pretrained(
        pruned_dir,
        quantization_config=bnb_cfg,
        device_map={"": "cuda"},
    )
    backbone.config.use_cache = False
    head = FastJointSchemaHead.from_pretrained(
        pruned_dir, device="cuda", dtype=torch.float32
    )
    processor = AutoProcessor.from_pretrained(pruned_dir)
    joint_mod = load_joint_module(pruned_dir, "clef-pruned-6.9b")

    def _augment_preserve_q_order(case: dict[str, Any], rng: random.Random) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
        rec, opt_map = augment_record(case, rng)
        orig_qids = [qid for qid in case["questions"].keys() if qid in rec["questions"]]
        rec["questions"] = {qid: rec["questions"][qid] for qid in orig_qids}
        rec["expected"] = {qid: rec["expected"][qid] for qid in orig_qids}
        return rec, opt_map

    ref_logits_replay = {
        c["id"]: teacher_logits[c["id"]]
        for c in data["enriched_train"]
        if c.get("cohort") == "general_replay" and c["id"] in teacher_logits
    }
    export_dir = WORK_DIR / "export_pruned"
    res = train_and_merge_clef(
        backbone,
        head,
        processor,
        joint_mod,
        data["enriched_train"],
        data["enriched_val"],
        export_dir,
        augment_fn=_augment_preserve_q_order,
        score_fn=score_arm_predictions,
        epochs=3,
        grad_accum=8,
        lora_r=32,
        lora_alpha=64,
        lora_lr=8e-5,
        head_lr=3e-5,
        brier_weight=1.0,
        label_smoothing=0.02,
        kd_weight=0.35,
        kd_temp=2.0,
        ref_kl_weight=0.10,
        hidden_align_weight=0.25,
        teacher_logits=teacher_logits,
        ref_logits=ref_logits_replay,
        teacher_hidden_cpu=teacher_hidden_cpu,
        include_visual_merger=False,
        unfreeze_last_n_vision_blocks=0,
        gradient_checkpointing=True,
        max_length=8192,
        seed=20261127,
        model_alias="clef-pruned-6.9b",
        cu_per_hr=data["env_meta"]["cu_per_hr"],
        merge_on_cpu=True,
    )
    (RESULTS_SUBDIR / "recover_train_meta.json").write_text(json.dumps(res["meta"], ensure_ascii=False, indent=2), encoding="utf-8")


def stage_eval_pruned() -> None:
    data = load_cached_data(WORK_DIR)
    cu_per_hr = data["env_meta"]["cu_per_hr"]
    pruned_dir = WORK_DIR / "pruned_base"
    export_dir = WORK_DIR / "export_pruned"
    train_meta = json.loads((RESULTS_SUBDIR / "recover_train_meta.json").read_text(encoding="utf-8"))
    calibrator = TemperatureCalibrator.from_dict(train_meta["calibrator"])

    clef, processor, load_meta = merge_lora_on_cpu_and_load_cuda(
        pruned_dir,
        export_dir,
        fast_head=True,
        drop_lm_head_weights=True,
        fp8=False,
    )
    joint_mod = load_meta["joint_mod"]

    p_c = data["enriched_val"][0]
    p_enc = joint_mod.encode_record(
        processor.tokenizer,
        make_systemone_request(p_c, "clef-pruned-6.9b"),
        max_length=8192,
        processor=processor if p_c.get("images") else None,
    )
    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id or 0
    with torch.inference_mode():
        post_logits = [x.float().cpu().tolist() for x in clef(joint_mod.collate_records([p_enc], pad_id, next(clef.parameters()).device))[0]]
    merge_diff = max_logit_diff_py(train_meta["pre_merge_logits_py"], post_logits)

    warmup_model(clef, processor, joint_mod, data["cases_by_arm"]["v4_ocr_hybrid"], model_alias="clef-pruned-6.9b")
    raw_summary, cal_summary, _, cal_v4_recs = evaluate_arms_dual_cal(
        clef,
        processor,
        joint_mod,
        data["cases_by_arm"],
        calibrator=calibrator,
        cu_per_hr=cu_per_hr,
        model_alias="clef-pruned-6.9b",
        tag="pruned_6.9b",
    )

    # Quantize already-merged 24-layer recovered model in place (no duplicate CPU reload/merge!)
    fp8_info = quantize_backbone_fp8(clef.language_model, mode="dynamic_per_row")
    fp8_vram_mib = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
    warmup_model(clef, processor, joint_mod, data["cases_by_arm"]["v4_ocr_hybrid"], model_alias="clef-pruned-6.9b")
    fp8_recs = [
        run_single_case(clef, processor, joint_mod, c, calibrator=calibrator, model_alias="clef-pruned-6.9b")
        for c in data["cases_by_arm"]["v4_ocr_hybrid"]
    ]
    fp8_scored = compact_summary_entry(
        score_all_and_original68(data["cases_by_arm"]["v4_ocr_hybrid"], fp8_recs, cu_per_hr=cu_per_hr),
        extra={"vram_mib": fp8_vram_mib, "fp8": fp8_info},
    )

    (WORK_DIR / "eval_pruned_v4_cal_records.json").write_text(json.dumps(cal_v4_recs, ensure_ascii=False), encoding="utf-8")
    (RESULTS_SUBDIR / "eval_pruned.json").write_text(
        json.dumps(
            {
                "merge_max_abs_diff": merge_diff,
                "allocated_vram_mib": load_meta["allocated_vram_mib"],
                "calibrator": calibrator.to_dict(),
                "raw": raw_summary,
                "calibrated": cal_summary,
                "calibrated_fp8_v4": fp8_scored,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="clef-turbo Track 2B Minitron 3:1 Depth Pruning benchmark")
    parser.add_argument(
        "--stage",
        default="all",
        choices=("all", "setup", "profile_and_prune", "recover_train", "eval_pruned"),
    )
    args = parser.parse_args()

    stage_map = {
        "setup": stage_setup,
        "profile_and_prune": stage_profile_and_prune,
        "recover_train": stage_recover_train,
        "eval_pruned": stage_eval_pruned,
    }
    if args.stage != "all":
        stage_map[args.stage]()
        return

    t0 = time.perf_counter()
    for st in ("setup", "profile_and_prune", "recover_train", "eval_pruned"):
        run_stage_subprocess(__file__, st)

    combined = {
        "track": "track2b_minitron_prune",
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "setup": json.loads((RESULTS_SUBDIR / "setup.json").read_text(encoding="utf-8")),
        "profile_and_prune": json.loads((RESULTS_SUBDIR / "profile_and_prune.json").read_text(encoding="utf-8")),
        "recover_train_meta": {
            k: v
            for k, v in json.loads((RESULTS_SUBDIR / "recover_train_meta.json").read_text(encoding="utf-8")).items()
            if k != "pre_merge_logits_py"
        },
        "eval_pruned": json.loads((RESULTS_SUBDIR / "eval_pruned.json").read_text(encoding="utf-8")),
    }
    print("===TRACK2B_JSON_START===")
    print(json.dumps(combined, ensure_ascii=False))
    print("===TRACK2B_JSON_END===")


if __name__ == "__main__":
    main()
