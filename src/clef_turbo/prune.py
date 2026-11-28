"""Hybrid-aware Minitron depth pruning for Qwen3.5 (3x GatedDeltaNet + 1x FullAttention groups)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _resolve_text_model_and_cfg(backbone: Any) -> tuple[Any, Any]:
    base = backbone.get_base_model() if hasattr(backbone, "get_base_model") else backbone
    root = base.model if hasattr(base, "model") else base
    text_model = root.language_model if hasattr(root, "language_model") else root
    cfg = getattr(text_model, "config", None) or getattr(backbone.config, "text_config", backbone.config)
    return text_model, cfg


def group_hybrid_layers(layer_types: list[str], group_size: int = 4) -> list[list[int]]:
    """Group contiguous 3:1 hybrid layers ([linear_attention x3, full_attention]) so ratio stays invariant."""
    if not layer_types or len(layer_types) % group_size != 0:
        raise ValueError(f"Expected layer count divisible by {group_size}, got {len(layer_types)}")
    groups: list[list[int]] = []
    for start in range(0, len(layer_types), group_size):
        grp = list(range(start, start + group_size))
        pattern = [layer_types[i] for i in grp]
        if pattern[-1] != "full_attention" or any(p != "linear_attention" for p in pattern[:-1]):
            raise ValueError(f"Group at {start} is not 3x linear_attention + 1x full_attention: {pattern}")
        groups.append(grp)
    return groups


@torch.inference_mode()
def profile_group_sensitivity(
    clef_model: Any,
    processor: Any,
    encode_record_fn: Any,
    collate_records_fn: Any,
    calib_cases: list[dict[str, Any]],
    *,
    protect_first: int = 1,
    protect_last: int = 1,
    max_length: int = 8192,
) -> list[dict[str, Any]]:
    """Measure per-group output KL divergence & decision flips by temporary residual bypass hooks."""
    backbone = clef_model.language_model
    text_model, cfg = _resolve_text_model_and_cfg(backbone)
    groups = group_hybrid_layers(list(cfg.layer_types))
    dev = next(clef_model.parameters()).device
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id or 0

    encoded_batches: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for c in calib_cases:
        req: dict[str, Any] = {"model": "clef", "state": c["state"], "questions": c.get("request_questions") or c["questions"]}
        if c.get("images"):
            req["images"] = c["images"]
        enc = encode_record_fn(
            processor.tokenizer,
            req,
            max_length=max_length,
            processor=processor if c.get("images") else None,
        )
        batch = collate_records_fn([enc], pad_id, dev)
        encoded_batches.append((c, batch))

    base_outputs: list[list[torch.Tensor]] = []
    for _, batch in encoded_batches:
        logits = clef_model(batch)[0]
        base_outputs.append([lg.float().detach() for lg in logits])

    candidates = [g for g in range(protect_first, len(groups) - protect_last)]
    results: list[dict[str, Any]] = []

    def _make_bypass_hook():
        def _hook(_mod: Any, args: tuple[Any, ...], output: Any) -> Any:
            residual_in = args[0]
            if isinstance(output, tuple):
                return (residual_in, *output[1:])
            return residual_in

        return _hook

    for g_idx in candidates:
        handles = [text_model.layers[li].register_forward_hook(_make_bypass_hook()) for li in groups[g_idx]]
        try:
            kls: list[float] = []
            flips = 0
            total_q = 0
            for idx, (_, batch) in enumerate(encoded_batches):
                logits_p = clef_model(batch)[0]
                for b_lg, p_lg in zip(base_outputs[idx], logits_p):
                    p_lg_f = p_lg.float()
                    t_probs = b_lg.softmax(-1)
                    s_logp = F.log_softmax(p_lg_f, dim=-1)
                    kl = float(F.kl_div(s_logp, t_probs, reduction="sum").item())
                    if math.isfinite(kl):
                        kls.append(kl)
                    if int(b_lg.argmax().item()) != int(p_lg_f.argmax().item()):
                        flips += 1
                    total_q += 1
            results.append({
                "group_index": g_idx,
                "layer_indices": groups[g_idx],
                "mean_kl": round(sum(kls) / max(1, len(kls)), 6),
                "max_kl": round(max(kls) if kls else 0.0, 6),
                "decision_flips": flips,
                "total_questions": total_q,
                "flip_rate": round(flips / max(1, total_q), 4),
            })
        finally:
            for h in handles:
                h.remove()

    results.sort(key=lambda r: (r["mean_kl"], r["flip_rate"], r["group_index"]))
    return results


def prune_hybrid_groups(backbone: Any, drop_group_indices: list[int]) -> dict[str, Any]:
    """Physically drop selected 4-layer hybrid groups and re-index layers/attentions/configs."""
    text_model, cfg = _resolve_text_model_and_cfg(backbone)
    old_types = list(cfg.layer_types)
    groups = group_hybrid_layers(old_types)

    drop_set = set(drop_group_indices)
    if any(g < 0 or g >= len(groups) for g in drop_set):
        raise ValueError(f"drop_group_indices {drop_group_indices} out of range 0..{len(groups) - 1}")
    if len(drop_set) >= len(groups):
        raise ValueError("Cannot drop all hybrid groups")

    before_params = sum(p.numel() for p in backbone.parameters())
    before_layers = len(text_model.layers)

    kept_indices = [li for g_idx, grp in enumerate(groups) if g_idx not in drop_set for li in grp]
    kept_modules: list[nn.Module] = []
    for new_idx, old_idx in enumerate(kept_indices):
        layer = text_model.layers[old_idx]
        if hasattr(layer, "layer_idx"):
            layer.layer_idx = new_idx
        for sub_name in ("self_attn", "linear_attn"):
            sub = getattr(layer, sub_name, None)
            if sub is not None and hasattr(sub, "layer_idx"):
                sub.layer_idx = new_idx
        kept_modules.append(layer)

    text_model.layers = nn.ModuleList(kept_modules)
    new_types = [old_types[i] for i in kept_indices]

    cfg.num_hidden_layers = len(kept_modules)
    cfg.layer_types = new_types
    if hasattr(backbone, "config") and hasattr(backbone.config, "text_config"):
        backbone.config.text_config.num_hidden_layers = len(kept_modules)
        backbone.config.text_config.layer_types = new_types

    after_params = sum(p.numel() for p in backbone.parameters())
    return {
        "dropped_groups": sorted(drop_set),
        "kept_original_layers": kept_indices,
        "layers_before": before_layers,
        "layers_after": len(kept_modules),
        "params_before": before_params,
        "params_after": after_params,
        "params_reduction_pct": round((before_params - after_params) * 100.0 / max(1, before_params), 2),
        "new_layer_types": new_types,
    }
