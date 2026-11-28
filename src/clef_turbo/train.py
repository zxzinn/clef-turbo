"""Unified LoRA + fp32 JointSchemaHead fine-tuning with masked teacher KD, Ref-KL, hidden alignment, and calibration."""

from __future__ import annotations

import gc
import math
from pathlib import Path
import random
import re
import shutil
import statistics
import sys
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .head import ClefTurboModel, Fp32HeadBoundary, TemperatureCalibrator

DEFAULT_LORA_EXCLUDE = (r"(^|\.)visual\.", r"(^|\.)lm_head$", r"(^|\.)mtp\.")


def _is_linear_like(module: Any) -> bool:
    if module.__class__.__name__ in ("Linear4bit", "Linear8bitLt"):
        return True
    if isinstance(module, nn.Linear):
        return True
    return bool(getattr(module, "_is_linear_mock", False))


def discover_lora_targets(
    model: Any,
    *,
    scope: str = "language_model",
    include_suffixes: list[str] | None = None,
    include_visual_merger: bool = False,
    unfreeze_last_n_vision_blocks: int = 0,
    exclude_patterns: tuple[str, ...] = DEFAULT_LORA_EXCLUDE,
) -> list[str]:
    """Select text-decoder Linears and optionally visual.merger + last N vision blocks while protecting lm_head/mtp."""
    all_named = [(name, mod) for name, mod in model.named_modules() if _is_linear_like(mod)]

    # Discover max vision block index when requested
    allowed_vision_prefixes: tuple[str, ...] = ()
    if unfreeze_last_n_vision_blocks > 0:
        block_indices: set[int] = set()
        for name, _ in all_named:
            m = re.search(r"(?:^|\.)visual\.blocks\.(\d+)\.", name)
            if m:
                block_indices.add(int(m.group(1)))
        if block_indices:
            max_idx = max(block_indices)
            cutoff = max_idx - unfreeze_last_n_vision_blocks + 1
            allowed_vision_prefixes = tuple(f"visual.blocks.{i}." for i in range(cutoff, max_idx + 1))

    names: list[str] = []
    for name, _ in all_named:
        if any(re.search(pat, name) for pat in (r"(^|\.)lm_head$", r"(^|\.)mtp\.")):
            continue
        is_vis = (".visual." in f".{name}.") or name.startswith("visual.")
        if is_vis:
            is_merger = (".visual.merger." in f".{name}.") or name.startswith("visual.merger.")
            is_last_block = any(pref in name for pref in allowed_vision_prefixes)
            if not ((include_visual_merger and is_merger) or is_last_block):
                continue
        else:
            if scope and f"{scope}." not in f"{name}." and not name.startswith(scope):
                # Allow fallback only if caller passed empty scope or non-standard naming
                continue
            if any(re.search(pat, name) for pat in exclude_patterns if "visual" not in pat):
                continue
        if include_suffixes and name.split(".")[-1] not in include_suffixes:
            continue
        names.append(name)

    if not names and scope:
        return discover_lora_targets(
            model,
            scope="",
            include_suffixes=include_suffixes,
            include_visual_merger=include_visual_merger,
            unfreeze_last_n_vision_blocks=unfreeze_last_n_vision_blocks,
            exclude_patterns=exclude_patterns,
        )
    if not names:
        raise RuntimeError("No LoRA target modules found")
    return names


def targets_regex(names: list[str]) -> str:
    return r"^(?:" + "|".join(re.escape(n) for n in names) + r")$"


def summarize_targets(names: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for n in names:
        if ".visual.merger." in f".{n}.":
            prefix = "visual.merger."
        elif ".visual.blocks." in f".{n}.":
            prefix = "visual.blocks."
        elif ".linear_attn." in n:
            prefix = "linear_attn."
        elif ".self_attn." in n:
            prefix = "self_attn."
        elif ".mlp." in n:
            prefix = "mlp."
        else:
            prefix = ""
        key = prefix + n.split(".")[-1]
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def compute_clef_loss(
    student_logits: torch.Tensor,
    target_idx: int,
    *,
    teacher_logits: list[float] | torch.Tensor | None = None,
    ref_logits: list[float] | torch.Tensor | None = None,
    student_hidden: torch.Tensor | None = None,
    teacher_hidden: torch.Tensor | None = None,
    label_smoothing: float = 0.02,
    brier_weight: float = 1.0,
    kd_weight: float = 0.35,
    kd_temp: float = 2.0,
    ref_kl_weight: float = 0.0,
    hidden_align_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute CE + Brier + masked teacher KD + anti-forgetting Reference KL + optional 4096-dim hidden cosine align."""
    logits_f = student_logits.float()
    t = torch.tensor([target_idx], device=logits_f.device, dtype=torch.long)
    ce = F.cross_entropy(logits_f.unsqueeze(0), t, label_smoothing=label_smoothing)
    probs = logits_f.softmax(-1)
    onehot = F.one_hot(t[0], probs.shape[-1]).float()
    brier = ((probs - onehot) ** 2).sum()

    loss = ce + brier_weight * brier
    kd_val = 0.0
    kd_used = False
    if teacher_logits is not None and kd_weight > 0.0:
        t_ten = torch.as_tensor(teacher_logits, device=logits_f.device, dtype=torch.float32)
        if t_ten.numel() == logits_f.numel() and int(t_ten.argmax().item()) == target_idx:
            t_probs = (t_ten / kd_temp).softmax(-1)
            s_logp = F.log_softmax(logits_f / kd_temp, dim=-1)
            kd_loss = F.kl_div(s_logp, t_probs, reduction="sum") * (kd_temp * kd_temp)
            loss = loss + kd_weight * kd_loss
            kd_val = float(kd_loss.item())
            kd_used = True

    ref_kl_val = 0.0
    if ref_logits is not None and ref_kl_weight > 0.0:
        r_ten = torch.as_tensor(ref_logits, device=logits_f.device, dtype=torch.float32)
        if r_ten.numel() == logits_f.numel():
            r_probs = r_ten.softmax(-1)
            s_logp = F.log_softmax(logits_f, dim=-1)
            r_kl = F.kl_div(s_logp, r_probs, reduction="sum")
            loss = loss + ref_kl_weight * r_kl
            ref_kl_val = float(r_kl.item())

    h_val = 0.0
    if student_hidden is not None and teacher_hidden is not None and hidden_align_weight > 0.0:
        s_h = student_hidden.float().view(-1, student_hidden.shape[-1])
        t_h = teacher_hidden.to(device=s_h.device, dtype=torch.float32).view(-1, teacher_hidden.shape[-1])
        h_loss = (1.0 - F.cosine_similarity(s_h, t_h, dim=-1)).mean()
        loss = loss + hidden_align_weight * h_loss
        h_val = float(h_loss.item())

    return loss, {
        "ce": float(ce.item()),
        "brier": float(brier.item()),
        "kd": kd_val,
        "kd_used": kd_used,
        "ref_kl": ref_kl_val,
        "hidden_align": h_val,
    }


def extract_pooled_question_features(last_hidden: torch.Tensor, enc_record: Any, seq_len: int) -> torch.Tensor:
    """Pool normalized global + question spans from last_hidden_state `[1 + Q, H]` for hidden-state KD."""
    seq_h = F.layer_norm(last_hidden[0, :seq_len].float(), (last_hidden.shape[-1],))
    vecs = [seq_h[-1]]
    for q in enc_record.questions:
        s, e = q.question_span
        vecs.append(seq_h[s:e].mean(dim=0))
    return torch.stack(vecs, dim=0)


def clear_cuda_memory(tag: str = "") -> tuple[float, float]:
    gc.collect()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.synchronize()
        alloc = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
        resv = round(torch.cuda.memory_reserved() / (1024 * 1024), 1)
    else:
        alloc, resv = 0.0, 0.0
    if tag:
        print(f"[clef-turbo:mem] Post-{tag}: allocated={alloc} MiB, reserved={resv} MiB", file=sys.stderr, flush=True)
    return alloc, resv


def max_logit_diff_py(a: list[list[float]], b: list[list[float]]) -> float:
    return round(max(abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb)), 6)


def train_and_merge_clef(
    backbone: nn.Module,
    head: nn.Module,
    processor: Any,
    joint_mod: Any,
    train_cases: list[dict[str, Any]],
    val_cases: list[dict[str, Any]],
    export_dir: Path,
    *,
    augment_fn: Any,
    score_fn: Any,
    epochs: int = 3,
    grad_accum: int = 8,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_lr: float = 8e-5,
    head_lr: float = 3e-5,
    brier_weight: float = 1.0,
    label_smoothing: float = 0.02,
    kd_weight: float = 0.0,
    kd_temp: float = 2.0,
    ref_kl_weight: float = 0.0,
    hidden_align_weight: float = 0.0,
    teacher_logits: dict[str, dict[str, dict[str, float]]] | None = None,
    ref_logits: dict[str, dict[str, dict[str, float]]] | None = None,
    teacher_hidden_cpu: dict[str, torch.Tensor] | None = None,
    include_visual_merger: bool = False,
    unfreeze_last_n_vision_blocks: int = 0,
    gradient_checkpointing: bool = False,
    max_length: int = 8192,
    seed: int = 20261127,
    model_alias: str = "clef",
    cu_per_hr: float = 0.0,
    merge_on_cpu: bool = False,
    unquantized_bf16_backbone: nn.Module | None = None,
) -> dict[str, Any]:
    """Attach LoRA + fp32 head, train with best val checkpoint, fit TemperatureCalibrator, export, and merge."""
    from peft import LoraConfig, PeftModel, get_peft_model
    from safetensors.torch import save_file

    dev = next(backbone.parameters()).device
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id or 0

    head = head.to(device=dev, dtype=torch.float32)
    fp32_head = Fp32HeadBoundary(head)

    for p in backbone.parameters():
        p.requires_grad_(False)
    lora_targets = discover_lora_targets(
        backbone,
        scope="language_model",
        include_visual_merger=include_visual_merger,
        unfreeze_last_n_vision_blocks=unfreeze_last_n_vision_blocks,
    )
    breakdown = summarize_targets(lora_targets)
    print(f"[clef-turbo:train] LoRA targets ({len(lora_targets)} modules): {breakdown}", file=sys.stderr, flush=True)

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=targets_regex(lora_targets),
        bias="none",
    )
    peft_model = get_peft_model(backbone, lora_cfg)
    for _, p in peft_model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    for p in head.parameters():
        p.requires_grad_(True)

    def _make_inputs_require_grad(_mod: Any, _inp: Any, output: Any) -> None:
        if torch.is_grad_enabled() and isinstance(output, torch.Tensor) and output.is_floating_point():
            output.requires_grad_(True)

    hooks = [peft_model.get_input_embeddings().register_forward_hook(_make_inputs_require_grad)]
    base_for_vis = peft_model.get_base_model() if hasattr(peft_model, "get_base_model") else peft_model
    vis_mod = getattr(getattr(base_for_vis, "model", base_for_vis), "visual", None)
    if (include_visual_merger or unfreeze_last_n_vision_blocks > 0) and vis_mod is not None:
        patch_emb = getattr(vis_mod, "patch_embed", None)
        if patch_emb is not None:
            hooks.append(patch_emb.register_forward_hook(_make_inputs_require_grad))

    train_model = ClefTurboModel(peft_model, fp32_head)
    lora_params = [p for p in peft_model.parameters() if p.requires_grad]
    head_params = [p for p in head.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": lora_lr},
            {"params": head_params, "lr": head_lr},
        ],
        weight_decay=0.01,
    )
    steps_per_ep = math.ceil(len(train_cases) / grad_accum)
    total_steps = steps_per_ep * epochs
    warmup_steps = min(10, max(2, total_steps // 8))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return (step_idx + 1) / max(1, warmup_steps)
        prog = (step_idx - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    t_logits = teacher_logits or {}
    r_logits = ref_logits or {}
    t_hidden = teacher_hidden_cpu or {}

    def eval_val(*, return_samples: bool = False) -> tuple[dict[str, Any], list[tuple[torch.Tensor, int, int]]]:
        if gradient_checkpointing:
            peft_model.gradient_checkpointing_disable()
        train_model.eval()
        v_losses, v_ces, v_brs = [], [], []
        v_records: list[dict[str, Any]] = []
        cal_samples: list[tuple[torch.Tensor, int, int]] = []
        with torch.inference_mode():
            for c in val_cases:
                req: dict[str, Any] = {"model": model_alias, "state": c["state"], "questions": c["questions"]}
                if c.get("images"):
                    req["images"] = c["images"]
                enc = joint_mod.encode_record(
                    processor.tokenizer,
                    req,
                    max_length=max_length,
                    processor=processor if c.get("images") else None,
                )
                batch = joint_mod.collate_records([enc], pad_id, dev)
                logits_list = train_model(batch)[0]
                qls, qcs, qbs = [], [], []
                answers: dict[str, Any] = {}
                for q, ql in zip(enc.questions, logits_list):
                    exp_s = str(c["expected"][q.question_id])
                    t_idx = q.option_ids.index(exp_s)
                    if return_samples:
                        cal_samples.append((ql.detach().float().cpu(), t_idx, q.question_type))
                    lv, stats = compute_clef_loss(
                        ql,
                        t_idx,
                        label_smoothing=label_smoothing,
                        brier_weight=brier_weight,
                    )
                    qls.append(float(lv.item()))
                    qcs.append(stats["ce"])
                    qbs.append(stats["brier"])
                    probs = dict(zip(q.option_ids, ql.float().softmax(-1).tolist()))
                    answers[q.question_id] = joint_mod.systemone_answer(c["questions"][q.question_id], probs)
                v_losses.append(statistics.mean(qls))
                v_ces.append(statistics.mean(qcs))
                v_brs.append(statistics.mean(qbs))
                v_records.append({"id": c["id"], "latency_ms": 0.0, "input_tokens": len(enc.input_ids), "response": {"model": model_alias, "answers": answers}})
        scored = score_fn(val_cases, v_records, cu_per_hr=cu_per_hr)
        ov = scored["overall"]
        metrics = {
            "val_loss": round(statistics.mean(v_losses), 4),
            "val_ce": round(statistics.mean(v_ces), 4),
            "val_brier_loss": round(statistics.mean(v_brs), 4),
            "val_case_exact_accuracy": ov["case_exact_accuracy"],
            "val_decision_accuracy": ov["decision_accuracy"],
            "val_ece_10bin": ov["ece_10bin"],
            "val_ge_90_coverage": ov["gates"]["ge_90"]["coverage"],
            "val_ge_90_errors": ov["gates"]["ge_90"]["error_count"],
        }
        return metrics, cal_samples

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    aug_rng = random.Random(seed + 99)
    train_rng = random.Random(seed + 7)
    history: list[dict[str, Any]] = []
    best_snapshot: dict[str, Any] | None = None
    best_epoch = 0
    total_tokens = 0
    global_step = 0
    t_train0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        order = list(range(len(train_cases)))
        train_rng.shuffle(order)
        if gradient_checkpointing:
            peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        train_model.train()

        ep_losses, ep_ces, ep_brs, ep_kds, ep_refs, ep_hids = [], [], [], [], [], []
        ep_tokens = 0
        for chunk_start in range(0, len(order), grad_accum):
            chunk = order[chunk_start : chunk_start + grad_accum]
            optimizer.zero_grad(set_to_none=True)
            chunk_n = len(chunk)
            chunk_losses: list[float] = []
            for idx in chunk:
                orig = train_cases[idx]
                rec, opt_map = augment_fn(orig, aug_rng)
                cid = orig["id"]
                req: dict[str, Any] = {"model": model_alias, "state": rec["state"], "questions": rec["questions"]}
                if rec.get("images"):
                    req["images"] = rec["images"]
                enc = joint_mod.encode_record(
                    processor.tokenizer,
                    req,
                    max_length=max_length,
                    processor=processor if rec.get("images") else None,
                )
                tok_n = len(enc.input_ids)
                ep_tokens += tok_n
                total_tokens += tok_n

                batch = joint_mod.collate_records([enc], pad_id, dev)
                if hidden_align_weight > 0.0 and cid in t_hidden:
                    logits_list, last_hidden = train_model.forward_with_features(batch)
                    s_pool = extract_pooled_question_features(last_hidden, enc, len(enc.input_ids))
                    t_pool = t_hidden[cid]
                else:
                    logits_list = train_model(batch)
                    s_pool = None
                    t_pool = None
                logits_rec = logits_list[0]

                qls, qcs, qbs, qkds, qrfs, qhs = [], [], [], [], [], []
                t_map_rec = t_logits.get(cid, {})
                r_map_rec = r_logits.get(cid, {})
                is_replay = orig.get("cohort") == "general_replay"
                for q_i, (q, ql) in enumerate(zip(enc.questions, logits_rec)):
                    exp_s = str(rec["expected"][q.question_id])
                    t_idx = q.option_ids.index(exp_s)
                    rev = opt_map.get(q.question_id, {})

                    def _align_vec(src_rec_map: dict[str, dict[str, float]]) -> list[float] | None:
                        qmap = src_rec_map.get(q.question_id)
                        if not qmap:
                            return None
                        try:
                            return [float(qmap[rev.get(str(o), str(o))]) for o in q.option_ids]
                        except KeyError:
                            return None

                    t_vec = _align_vec(t_map_rec) if kd_weight > 0.0 else None
                    # Apply ref_kl anchor especially on general_replay (or any case when ref_logits provided without explicit replay filter)
                    r_vec = _align_vec(r_map_rec) if (ref_kl_weight > 0.0 and (is_replay or not t_logits)) else None
                    use_h_s = s_pool[0 : 1 + 0] if s_pool is not None else None
                    # Compute global+question hidden alignment once on question 0
                    s_h_arg = s_pool if (q_i == 0 and s_pool is not None) else None
                    t_h_arg = t_pool if (q_i == 0 and t_pool is not None) else None

                    qloss, st = compute_clef_loss(
                        ql,
                        t_idx,
                        teacher_logits=t_vec,
                        ref_logits=r_vec,
                        student_hidden=s_h_arg,
                        teacher_hidden=t_h_arg,
                        label_smoothing=label_smoothing,
                        brier_weight=brier_weight,
                        kd_weight=kd_weight,
                        kd_temp=kd_temp,
                        ref_kl_weight=ref_kl_weight,
                        hidden_align_weight=hidden_align_weight,
                    )
                    qls.append(qloss)
                    qcs.append(st["ce"])
                    qbs.append(st["brier"])
                    if st["kd_used"]:
                        qkds.append(st["kd"])
                    if st["ref_kl"] > 0.0:
                        qrfs.append(st["ref_kl"])
                    if st["hidden_align"] > 0.0:
                        qhs.append(st["hidden_align"])

                rec_loss = torch.stack(qls).mean()
                if not torch.isfinite(rec_loss):
                    raise RuntimeError(f"Non-finite loss at ep={epoch} step={global_step + 1}")
                (rec_loss / float(chunk_n)).backward()
                chunk_losses.append(float(rec_loss.item()))
                ep_losses.append(float(rec_loss.item()))
                ep_ces.append(statistics.mean(qcs))
                ep_brs.append(statistics.mean(qbs))
                ep_kds.append(statistics.mean(qkds) if qkds else 0.0)
                ep_refs.append(statistics.mean(qrfs) if qrfs else 0.0)
                ep_hids.append(statistics.mean(qhs) if qhs else 0.0)
                del rec_loss, qls, logits_list, batch

            grad_norm = float(torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0))
            optimizer.step()
            scheduler.step()
            global_step += 1
            if global_step % 8 == 0 or chunk_start + grad_accum >= len(order):
                print(
                    f"[clef-turbo:train] ep={epoch}/{epochs} step={global_step}/{total_steps} "
                    f"loss={statistics.mean(chunk_losses):.4f} grad_norm={grad_norm:.3f}",
                    file=sys.stderr,
                    flush=True,
                )

        torch.cuda.synchronize()
        ep_s = round(time.perf_counter() - ep_t0, 2)
        val_m, _ = eval_val(return_samples=False)
        entry = {
            "epoch": epoch,
            "steps_done": global_step,
            "train_loss": round(statistics.mean(ep_losses), 4),
            "train_ce": round(statistics.mean(ep_ces), 4),
            "train_brier": round(statistics.mean(ep_brs), 4),
            "train_kd": round(statistics.mean(ep_kds), 4),
            "train_ref_kl": round(statistics.mean(ep_refs), 4),
            "train_hidden_align": round(statistics.mean(ep_hids), 4),
            "train_tokens": ep_tokens,
            "epoch_s": ep_s,
            **val_m,
        }
        history.append(entry)
        print(f"[clef-turbo:val] {entry}", file=sys.stderr, flush=True)

        key_cur = (entry["val_loss"], -(entry["val_decision_accuracy"] or 0.0))
        if best_snapshot is None or key_cur < best_snapshot["score_key"]:
            best_epoch = epoch
            best_snapshot = {
                "score_key": key_cur,
                "lora": {n: p.detach().cpu().clone() for n, p in peft_model.named_parameters() if p.requires_grad},
                "head": {k: v.detach().float().cpu().clone() for k, v in head.state_dict().items()},
            }

    torch.cuda.synchronize()
    train_wall_s = round(time.perf_counter() - t_train0, 2)
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)

    assert best_snapshot is not None
    for n, p in peft_model.named_parameters():
        if n in best_snapshot["lora"]:
            p.data.copy_(best_snapshot["lora"][n].to(device=p.device, dtype=p.dtype))
    head.load_state_dict({k: v.to(device=dev, dtype=torch.float32) for k, v in best_snapshot["head"].items()}, strict=True)
    best_snapshot.clear()

    for h in hooks:
        h.remove()
    if gradient_checkpointing:
        peft_model.gradient_checkpointing_disable()
    optimizer.zero_grad(set_to_none=True)
    _, cal_samples = eval_val(return_samples=True)
    calibrator = TemperatureCalibrator.fit(cal_samples, brier_weight=brier_weight)

    shutil.rmtree(export_dir, ignore_errors=True)
    export_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(export_dir / "adapter")
    save_file({k: v.detach().float().contiguous().cpu() for k, v in head.state_dict().items()}, str(export_dir / "joint_head.safetensors"))

    parity_c = val_cases[0]
    p_req: dict[str, Any] = {"model": model_alias, "state": parity_c["state"], "questions": parity_c["questions"]}
    if parity_c.get("images"):
        p_req["images"] = parity_c["images"]
    p_enc = joint_mod.encode_record(
        processor.tokenizer,
        p_req,
        max_length=max_length,
        processor=processor if parity_c.get("images") else None,
    )
    p_batch = joint_mod.collate_records([p_enc], pad_id, dev)
    with torch.inference_mode():
        pre_merge_logits_py = [x.float().cpu().tolist() for x in train_model(p_batch)[0]]
    del p_batch, train_model, optimizer, lora_params, head_params

    merge_max_abs_diff: float | None = None
    if not merge_on_cpu:
        merged_backbone = peft_model.merge_and_unload()
        del peft_model
        merged_clef = ClefTurboModel(merged_backbone, fp32_head).eval()
        p_batch2 = joint_mod.collate_records([p_enc], pad_id, dev)
        with torch.inference_mode():
            post_merge_logits_py = [x.float().cpu().tolist() for x in merged_clef(p_batch2)[0]]
        del p_batch2
        merge_max_abs_diff = max_logit_diff_py(pre_merge_logits_py, post_merge_logits_py)
    else:
        # Caller frees quantized GPU model first, then reloads clean BF16 backbone on CPU and merges export_dir
        del peft_model, fp32_head, head
        clear_cuda_memory("before_cpu_merge")
        merged_clef = None

    meta = {
        "best_epoch": best_epoch,
        "epochs": epochs,
        "optimizer_steps": global_step,
        "lora_target_modules": len(lora_targets),
        "lora_target_breakdown": breakdown,
        "peak_train_vram_mib": peak_vram_mib,
        "train_wall_s": train_wall_s,
        "total_train_tokens": total_tokens,
        "tokens_per_s": round(total_tokens / train_wall_s, 1) if train_wall_s > 0 else None,
        "merge_max_abs_diff": merge_max_abs_diff,
        "pre_merge_logits_py": pre_merge_logits_py,
        "calibrator": calibrator.to_dict(),
        "export_dir": str(export_dir),
        "epochs_history": history,
    }
    return {"merged_model": merged_clef, "calibrator": calibrator, "meta": meta}
