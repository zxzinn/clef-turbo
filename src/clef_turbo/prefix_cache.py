"""Hybrid GatedDeltaNet (conv+recurrent state) + FullAttention KV Prefix State Caching for Clef."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import torch

from .varlen import _unpack_base_and_text_models, build_suffix_causal_mask


@dataclass
class PrefixStateEntry:
    """Immutable snapshot of Qwen3.5 hybrid cache states and hidden prefix activations."""

    prefix_ids: tuple[int, ...]
    prefix_len: int
    prefix_hidden: torch.Tensor
    gdn_conv_states: dict[int, torch.Tensor]
    gdn_recurrent_states: dict[int, torch.Tensor]
    attn_kv_states: dict[int, tuple[torch.Tensor, torch.Tensor]]
    mrope_delta: int = 0
    vram_bytes: int = 0


def _tensor_bytes(t: torch.Tensor | None) -> int:
    return int(t.numel() * t.element_size()) if t is not None else 0


def snapshot_hybrid_cache(
    cache: Any,
    prefix_ids: tuple[int, ...],
    prefix_hidden: torch.Tensor,
    *,
    mrope_delta: int = 0,
) -> PrefixStateEntry:
    """Deep-clone every linear-attention conv/recurrent state and full-attention KV state."""
    from transformers.cache_utils import LinearAttentionCacheLayerMixin

    gdn_conv: dict[int, torch.Tensor] = {}
    gdn_rec: dict[int, torch.Tensor] = {}
    attn_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    total_bytes = _tensor_bytes(prefix_hidden)

    for idx, layer in enumerate(cache.layers):
        if isinstance(layer, LinearAttentionCacheLayerMixin):
            c = layer.conv_states[0]
            r = layer.recurrent_states[0]
            if c is not None:
                c_copy = c.detach().clone()
                gdn_conv[idx] = c_copy
                total_bytes += _tensor_bytes(c_copy)
            if r is not None:
                r_copy = r.detach().clone()
                gdn_rec[idx] = r_copy
                total_bytes += _tensor_bytes(r_copy)
        else:
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if k is not None and v is not None and k.numel() > 0:
                k_copy = k.detach().clone()
                v_copy = v.detach().clone()
                attn_kv[idx] = (k_copy, v_copy)
                total_bytes += _tensor_bytes(k_copy) + _tensor_bytes(v_copy)

    return PrefixStateEntry(
        prefix_ids=tuple(prefix_ids),
        prefix_len=len(prefix_ids),
        prefix_hidden=prefix_hidden.detach().clone(),
        gdn_conv_states=gdn_conv,
        gdn_recurrent_states=gdn_rec,
        attn_kv_states=attn_kv,
        mrope_delta=int(mrope_delta),
        vram_bytes=total_bytes,
    )


def restore_hybrid_cache(entry: PrefixStateEntry, text_config: Any) -> Any:
    """Materialize a fresh DynamicCache populated with isolated clones of cached prefix states."""
    from transformers import DynamicCache
    from transformers.cache_utils import LinearAttentionCacheLayerMixin

    cache = DynamicCache(config=text_config)
    for idx, layer in enumerate(cache.layers):
        if isinstance(layer, LinearAttentionCacheLayerMixin):
            conv = entry.gdn_conv_states.get(idx)
            rec = entry.gdn_recurrent_states.get(idx)
            if conv is not None:
                c_clone = conv.clone()
                layer.conv_states[0] = c_clone
                layer.conv_kernel_size[0] = int(c_clone.shape[-1])
                layer.is_conv_states_initialized[0] = True
                layer.has_previous_state[0] = True
                layer.device = c_clone.device
                layer.dtype = c_clone.dtype
            if rec is not None:
                r_clone = rec.clone()
                layer.recurrent_states[0] = r_clone
                layer.is_recurrent_states_initialized[0] = True
                layer.has_previous_state[0] = True
                if layer.device is None:
                    layer.device = r_clone.device
                    layer.dtype = r_clone.dtype
        elif idx in entry.attn_kv_states:
            k, v = entry.attn_kv_states[idx]
            layer.lazy_initialization(k.clone(), v.clone())
            layer.keys = k.clone()
            layer.values = v.clone()
    return cache


class HybridPrefixCache:
    """LRU cache storing Qwen3.5 GDN+Attn recurrent/KV snapshots for shared policy/document prefixes."""

    def __init__(self, *, max_entries: int = 16, min_prefix_tokens: int = 64) -> None:
        self.max_entries = int(max_entries)
        self.min_prefix_tokens = int(min_prefix_tokens)
        self._entries: OrderedDict[tuple[int, ...], PrefixStateEntry] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.tokens_saved = 0

    def _put(self, entry: PrefixStateEntry) -> None:
        key = entry.prefix_ids
        if key in self._entries:
            self._entries.move_to_end(key)
        self._entries[key] = entry
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    @torch.inference_mode()
    def register_prefix(
        self,
        clef_model: Any,
        prefix_ids: tuple[int, ...] | list[int],
        *,
        media: dict[str, Any] | None = None,
        device: torch.device | str | None = None,
    ) -> PrefixStateEntry:
        """Prefill a prompt prefix once and snapshot every layer's conv, GDN recurrent, and KV state."""
        from transformers import DynamicCache

        ids_tup = tuple(int(x) for x in prefix_ids)
        if ids_tup in self._entries and not media:
            self._entries.move_to_end(ids_tup)
            return self._entries[ids_tup]

        dev = torch.device(device) if device is not None else next(clef_model.parameters()).device
        _, mm_model, text_model = _unpack_base_and_text_models(clef_model.language_model)
        cache = DynamicCache(config=text_model.config)
        ids_2d = torch.tensor(ids_tup, dtype=torch.long, device=dev).unsqueeze(0)
        mask_2d = torch.ones_like(ids_2d)
        mrope_delta = 0

        if media and media.get("pixel_values") is not None:
            out = mm_model(
                input_ids=ids_2d,
                attention_mask=mask_2d,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
                **{k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in media.items() if k != "token_offset"},
            )
            if getattr(mm_model, "rope_deltas", None) is not None:
                mrope_delta = int(mm_model.rope_deltas.reshape(-1)[0].item())
        else:
            out = text_model(
                input_ids=ids_2d,
                attention_mask=mask_2d,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )

        entry = snapshot_hybrid_cache(cache, ids_tup, out.last_hidden_state, mrope_delta=mrope_delta)
        self._put(entry)
        return entry

    def match_prefix(self, input_ids: tuple[int, ...]) -> PrefixStateEntry | None:
        """Find longest cached prefix matching input_ids[:-min_suffix] strictly shorter than input_ids."""
        n = len(input_ids)
        best: PrefixStateEntry | None = None
        for entry in reversed(self._entries.values()):
            p = entry.prefix_len
            if p >= self.min_prefix_tokens and p < n and input_ids[:p] == entry.prefix_ids:
                if best is None or p > best.prefix_len:
                    best = entry
        if best is not None:
            self._entries.move_to_end(best.prefix_ids)
        return best

    @torch.inference_mode()
    def forward_record(
        self,
        clef_model: Any,
        enc_record: Any,
        *,
        device: torch.device | str | None = None,
    ) -> list[torch.Tensor]:
        """Run forward pass reusing cached prefix state if matched, falling back to full prefill."""
        dev = torch.device(device) if device is not None else next(clef_model.parameters()).device
        base_model, _, text_model = _unpack_base_and_text_models(clef_model.language_model)
        emb_arg = (
            clef_model.lexical_cache
            if getattr(clef_model, "lexical_cache", None) is not None
            else base_model.get_output_embeddings().weight
        )

        ids_tup = tuple(int(x) for x in enc_record.input_ids)
        ids_2d = torch.tensor(ids_tup, dtype=torch.long, device=dev).unsqueeze(0)
        full_mask = torch.ones_like(ids_2d)

        entry = None if enc_record.media else self.match_prefix(ids_tup)
        if entry is None:
            self.misses += 1
            if enc_record.media:
                from joint_schema_model import collate_records

                pad_id = 0
                batch = collate_records([enc_record], pad_id, dev)
                return clef_model(batch)[0]
            out = text_model(input_ids=ids_2d, attention_mask=full_mask, use_cache=False, return_dict=True)
            return clef_model.head(out.last_hidden_state, ids_2d, full_mask, [enc_record], emb_arg)[0]

        self.hits += 1
        self.tokens_saved += entry.prefix_len

        p_len = entry.prefix_len
        s_len = len(ids_tup) - p_len
        suffix_ids = ids_2d[:, p_len:]
        restored_cache = restore_hybrid_cache(entry, text_model.config)
        pos_1d = torch.arange(s_len, device=dev, dtype=torch.long) + p_len + entry.mrope_delta
        pos_ids = pos_1d.view(1, 1, -1).expand(4, 1, -1)
        suffix_mask = build_suffix_causal_mask(p_len, s_len, device=dev)

        out = text_model(
            input_ids=suffix_ids,
            position_ids=pos_ids,
            attention_mask={"full_attention": suffix_mask, "linear_attention": None},
            past_key_values=restored_cache,
            use_cache=True,
            return_dict=True,
        )
        full_hidden = torch.cat([entry.prefix_hidden.to(dev), out.last_hidden_state], dim=1)
        return clef_model.head(full_hidden, ids_2d, full_mask, [enc_record], emb_arg)[0]

    def stats(self) -> dict[str, Any]:
        total_bytes = sum(e.vram_bytes for e in self._entries.values())
        return {
            "entries": len(self._entries),
            "hits": self.hits,
            "misses": self.misses,
            "tokens_saved": self.tokens_saved,
            "total_vram_mb": round(total_bytes / (1024 * 1024), 2),
        }
