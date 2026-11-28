"""Varlen unpadded sequence packing for Qwen3.5 hybrid (GatedDeltaNet + FullAttention) and FP8 batching."""

from __future__ import annotations

from contextlib import contextmanager
import functools
from typing import Any, Iterator

import torch
import torch.nn.functional as F

_VARLEN_PATCHED = False


def has_fp8_weights(module: Any) -> bool:
    """Return True when module parameters contain torchao Float8 / quantized tensor wrappers."""
    for p in module.parameters():
        tname = type(p.data).__name__ if hasattr(p, "data") else type(p).__name__
        if "Float8" in tname or "AffineQuantized" in tname:
            return True
    return False


def build_block_diagonal_causal_mask(
    lengths: list[int],
    *,
    device: torch.device | str,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Build `[1, 1, T, T]` boolean block-diagonal causal mask (True = allowed) for packed segments."""
    total = sum(lengths)
    if total == 0:
        return torch.zeros((1, 1, 0, 0), device=device, dtype=torch.bool)
    doc_ids = torch.empty(total, device=device, dtype=torch.long)
    offset = 0
    for seg_id, seg_len in enumerate(lengths):
        doc_ids[offset : offset + seg_len] = seg_id
        offset += seg_len
    pos = torch.arange(total, device=device, dtype=torch.long)
    same_doc = doc_ids.unsqueeze(1) == doc_ids.unsqueeze(0)
    causal = pos.unsqueeze(1) >= pos.unsqueeze(0)
    mask = same_doc & causal
    if dtype is not None and dtype != torch.bool:
        neg_inf = torch.finfo(dtype).min
        return torch.where(mask, torch.zeros((1, 1, total, total), device=device, dtype=dtype), neg_inf)
    return mask.unsqueeze(0).unsqueeze(0)


def build_suffix_causal_mask(
    prefix_len: int,
    suffix_len: int,
    *,
    device: torch.device | str,
) -> torch.Tensor:
    """Build `[1, 1, suffix_len, prefix_len + suffix_len]` boolean mask for prefix-cached suffix passes."""
    q_idx = torch.arange(suffix_len, device=device).unsqueeze(1) + prefix_len
    k_idx = torch.arange(prefix_len + suffix_len, device=device).unsqueeze(0)
    return (k_idx <= q_idx).unsqueeze(0).unsqueeze(0)


def _has_fla_impl_in_closure(fn: Any) -> bool:
    """Return True if modeling_qwen3_5's chunk_gated_delta_rule actually dispatches to FLA Triton kernels."""
    seen: set[int] = set()
    stack = [fn]
    while stack:
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        if "fla." in str(getattr(cur, "__module__", "")):
            return True
        for cell in getattr(cur, "__closure__", None) or ():
            try:
                val = cell.cell_contents
            except ValueError:
                continue
            if callable(val) or hasattr(val, "__closure__"):
                stack.append(val)
    return False


def patch_qwen35_varlen_kernels() -> None:
    """Idempotently make Qwen3.5 conv1d & GDN varlen-safe for cu_seqlens across CPU/PyTorch & GPU/FLA."""
    global _VARLEN_PATCHED
    if _VARLEN_PATCHED:
        return

    from transformers.models.qwen3_5 import modeling_qwen3_5 as m

    orig_conv1d = m.causal_conv1d_fn
    orig_gdn = m.torch_chunk_gated_delta_rule
    fla_bound = _has_fla_impl_in_closure(orig_gdn)

    @functools.wraps(orig_conv1d)
    def _varlen_causal_conv1d_fn(
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        activation: str | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        cu = kwargs.pop("cu_seq_lens_q", None)
        if cu is None:
            cu = kwargs.pop("cu_seqlens", None)
        out = orig_conv1d(hidden_states, weight, bias, activation=activation, **kwargs)
        if cu is not None and len(cu) > 2 and hidden_states.shape[0] == 1:
            k_width = int(weight.shape[-1])
            boundary_w = max(0, k_width - 1)
            if boundary_w > 0:
                cu_list = cu.tolist() if isinstance(cu, torch.Tensor) else list(cu)
                out = out.clone()
                for seg_i in range(1, len(cu_list) - 1):
                    start = int(cu_list[seg_i])
                    end = int(cu_list[seg_i + 1])
                    seg_len = end - start
                    if seg_len <= 0:
                        continue
                    fix_len = min(boundary_w, seg_len)
                    fixed = orig_conv1d(
                        hidden_states[:, :, start : start + fix_len],
                        weight,
                        bias,
                        activation=activation,
                        **kwargs,
                    )
                    out[:, :, start : start + fix_len] = fixed
        return out

    @functools.wraps(orig_gdn)
    def _varlen_chunk_gdn(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        chunk_size: int = 64,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        cu = kwargs.get("cu_seqlens")
        if cu is not None and not fla_bound:
            cu_list = cu.tolist() if isinstance(cu, torch.Tensor) else list(cu)
            if len(cu_list) > 2:
                if initial_state is not None or output_final_state:
                    raise RuntimeError("PyTorch varlen fallback expects initial_state=None and output_final_state=False")
                inner_kw = {k: v for k, v in kwargs.items() if k != "cu_seqlens"}
                parts: list[torch.Tensor] = []
                for seg_i in range(len(cu_list) - 1):
                    s, e = int(cu_list[seg_i]), int(cu_list[seg_i + 1])
                    if e <= s:
                        continue
                    seg_out, _ = orig_gdn(
                        query[:, s:e],
                        key[:, s:e],
                        value[:, s:e],
                        g[:, s:e],
                        beta[:, s:e],
                        chunk_size=chunk_size,
                        initial_state=None,
                        output_final_state=False,
                        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                        **inner_kw,
                    )
                    parts.append(seg_out)
                return torch.cat(parts, dim=1), None
        # FLA native Triton kernel path: drop chunk_size if signature differs cleanly via hub_kernels wrapper
        if cu is not None and not isinstance(cu, torch.Tensor):
            kwargs = {**kwargs, "cu_seqlens": torch.tensor(cu, dtype=torch.int32, device=query.device)}
        elif cu is not None and (cu.device != query.device or cu.dtype not in (torch.int32, torch.int64)):
            kwargs = {**kwargs, "cu_seqlens": cu.to(device=query.device, dtype=torch.int32)}
        return orig_gdn(
            query,
            key,
            value,
            g=g,
            beta=beta,
            chunk_size=chunk_size,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            **kwargs,
        )

    m.causal_conv1d_fn = _varlen_causal_conv1d_fn
    m.torch_chunk_gated_delta_rule = _varlen_chunk_gdn
    _VARLEN_PATCHED = True


@contextmanager
def varlen_kernels_active() -> Iterator[None]:
    """Ensure Qwen3.5 varlen kernel patches are enabled before packed forward."""
    patch_qwen35_varlen_kernels()
    yield


def _unpack_base_and_text_models(language_model: Any) -> tuple[Any, Any, Any]:
    base_model = language_model.get_base_model() if hasattr(language_model, "get_base_model") else language_model
    mm_model = base_model.model if hasattr(base_model, "model") else base_model
    text_model = mm_model.language_model if hasattr(mm_model, "language_model") else mm_model
    return base_model, mm_model, text_model


@torch.inference_mode()
def varlen_forward_clef(
    clef_model: Any,
    encoded_records: list[Any],
    *,
    device: torch.device | str | None = None,
) -> list[list[torch.Tensor]]:
    """Pack multiple heterogeneous Clef EncodedRecords into one unpadded [1, T] sequence cleanly."""
    if not encoded_records:
        return []

    dev = torch.device(device) if device is not None else next(clef_model.parameters()).device
    base_model, mm_model, text_model = _unpack_base_and_text_models(clef_model.language_model)

    if len(encoded_records) == 1 and not encoded_records[0].media:
        enc = encoded_records[0]
        ids_1d = torch.tensor(enc.input_ids, dtype=torch.long, device=dev).unsqueeze(0)
        mask_1d = torch.ones_like(ids_1d)
        outputs = text_model(input_ids=ids_1d, attention_mask=mask_1d, use_cache=False, return_dict=True)
        emb_arg = (
            clef_model.lexical_cache
            if getattr(clef_model, "lexical_cache", None) is not None
            else base_model.get_output_embeddings().weight
        )
        return clef_model.head(outputs.last_hidden_state, ids_1d, mask_1d, [enc], emb_arg)

    lengths = [len(enc.input_ids) for enc in encoded_records]
    any_media = any(bool(enc.media) for enc in encoded_records)

    embed_layer = base_model.get_input_embeddings()
    all_ids = [torch.tensor(enc.input_ids, dtype=torch.long, device=dev) for enc in encoded_records]

    embeds_parts: list[torch.Tensor] = []
    pos_parts: list[torch.Tensor] = []
    for enc, seg_ids in zip(encoded_records, all_ids):
        seg_len = len(enc.input_ids)
        ids_2d = seg_ids.unsqueeze(0)
        text_pos = torch.arange(seg_len, device=dev, dtype=torch.long).view(1, 1, -1)

        if any_media:
            seg_emb = embed_layer(ids_2d)
            if enc.media:
                pix = enc.media.get("pixel_values")
                grid_thw = enc.media.get("image_grid_thw")
                mm_types_raw = enc.media.get("mm_token_type_ids")
                if pix is not None and grid_thw is not None:
                    img_feats = mm_model.get_image_features(
                        pix.to(dev),
                        grid_thw.to(dev),
                        return_dict=True,
                    ).pooler_output
                    img_embeds = torch.cat(img_feats, dim=0).to(seg_emb.device, seg_emb.dtype)
                    img_mask, _ = mm_model.get_placeholder_mask(ids_2d, inputs_embeds=seg_emb, image_features=img_embeds)
                    seg_emb = seg_emb.masked_scatter(img_mask, img_embeds)
                if mm_types_raw is not None and grid_thw is not None:
                    mm_types = torch.zeros((1, seg_len), dtype=torch.long, device=dev)
                    offset = int(enc.media.get("token_offset", 0))
                    mm_vals = torch.as_tensor(mm_types_raw, dtype=torch.long, device=dev)
                    mm_types[0, offset : offset + len(mm_vals)] = mm_vals
                    pos_3d, _ = mm_model.get_rope_index(
                        ids_2d,
                        image_grid_thw=grid_thw.to(dev),
                        mm_token_type_ids=mm_types,
                    )
                    pos_4d = torch.cat([text_pos, pos_3d.to(dev)], dim=0)
                else:
                    pos_4d = text_pos.expand(4, 1, -1)
            else:
                pos_4d = text_pos.expand(4, 1, -1)
            embeds_parts.append(seg_emb)
        else:
            pos_4d = text_pos.expand(4, 1, -1)
        pos_parts.append(pos_4d)

    cu_seqlens = torch.tensor([0] + [sum(lengths[: i + 1]) for i in range(len(lengths))], dtype=torch.int32, device=dev)
    packed_pos = torch.cat(pos_parts, dim=2)
    block_mask = build_block_diagonal_causal_mask(lengths, device=dev)
    attn_mapping = {"full_attention": block_mask, "linear_attention": None}

    with varlen_kernels_active():
        if any_media:
            packed_embeds = torch.cat(embeds_parts, dim=1)
            outputs = text_model(
                inputs_embeds=packed_embeds,
                position_ids=packed_pos,
                attention_mask=attn_mapping,
                use_cache=False,
                return_dict=True,
                cu_seq_lens_q=cu_seqlens,
            )
        else:
            packed_ids = torch.cat(all_ids, dim=0).unsqueeze(0)
            outputs = text_model(
                input_ids=packed_ids,
                position_ids=packed_pos,
                attention_mask=attn_mapping,
                use_cache=False,
                return_dict=True,
                cu_seq_lens_q=cu_seqlens,
            )

    last_hidden = outputs.last_hidden_state
    emb_arg = (
        clef_model.lexical_cache
        if getattr(clef_model, "lexical_cache", None) is not None
        else base_model.get_output_embeddings().weight
    )

    results: list[list[torch.Tensor]] = []
    offset = 0
    for enc, seg_ids, seg_len in zip(encoded_records, all_ids, lengths):
        seg_hidden = last_hidden[:, offset : offset + seg_len]
        seg_mask = torch.ones((1, seg_len), dtype=torch.long, device=dev)
        logits_rec = clef_model.head(seg_hidden, seg_ids.unsqueeze(0), seg_mask, [enc], emb_arg)[0]
        results.append(logits_rec)
        offset += seg_len
    return results
