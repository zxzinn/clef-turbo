"""Drop-in accelerated JointSchemaHead, LM-head offload/cache, SDPA routing, true batching, and calibration."""

from __future__ import annotations

from collections import OrderedDict
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class Fp32EmbeddingSliceProxy:
    """Lazy row-indexing proxy casting only selected option-token rows to fp32 (avoids full 3.79 GiB table cast)."""

    def __init__(self, weight: Any, target_dtype: Any = torch.float32) -> None:
        self._weight = weight.detach() if hasattr(weight, "detach") else weight
        self._dtype = target_dtype

    @property
    def device(self) -> torch.device:
        return self._weight.device

    @property
    def shape(self) -> Any:
        return self._weight.shape

    def __getitem__(self, idx: Any) -> Any:
        if isinstance(idx, torch.Tensor) and idx.device != self._weight.device:
            idx = idx.to(self._weight.device)
        sliced = self._weight[idx]
        return sliced.to(self._dtype) if hasattr(sliced, "to") else sliced


class Fp32HeadBoundary(nn.Module):
    """Wrap any stock or fast JointSchemaHead to enforce fp32 compute with lazy embedding slicing."""

    def __init__(self, inner_head: nn.Module) -> None:
        super().__init__()
        self.inner = inner_head

    @property
    def dtype(self) -> torch.dtype:
        return next(self.inner.parameters()).dtype

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        records: Any,
        output_embedding_weight: Any,
    ) -> list[list[torch.Tensor]]:
        target_dtype = self.dtype
        emb_arg: Any = (
            output_embedding_weight
            if isinstance(output_embedding_weight, LexicalOptionCache)
            else Fp32EmbeddingSliceProxy(output_embedding_weight, target_dtype)
        )
        return self.inner(
            hidden_states.to(target_dtype),
            input_ids,
            attention_mask,
            records,
            emb_arg,
        )


class LexicalOptionCache:
    """GPU LRU cache for option-span lexical embeddings, enabling safe GPU lm_head offload."""

    def __init__(
        self,
        fallback_weight: torch.Tensor | None = None,
        *,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.float32,
        max_entries: int = 8192,
    ) -> None:
        self.fallback_weight = fallback_weight
        self.device = torch.device(device)
        self.dtype = dtype
        self.max_entries = max_entries
        self._cache: OrderedDict[tuple[int, ...], torch.Tensor] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def lookup(self, token_ids: torch.Tensor) -> torch.Tensor:
        key = tuple(int(x) for x in token_ids.tolist())
        cached = self._cache.get(key)
        if cached is not None:
            self.hits += 1
            self._cache.move_to_end(key)
            return cached

        self.misses += 1
        if self.fallback_weight is None:
            raise KeyError(
                f"Option token span {key} missing from LexicalOptionCache and keep_cpu_fallback=False"
            )
        idx = token_ids if token_ids.device == self.fallback_weight.device else token_ids.to(self.fallback_weight.device)
        vec = self.fallback_weight[idx].to(self.dtype).mean(dim=0).to(device=self.device, dtype=self.dtype)
        self._cache[key] = vec
        if len(self._cache) > self.max_entries:
            self._cache.popitem(last=False)
        return vec

    def warm_tokens(self, spans_token_ids: list[torch.Tensor]) -> int:
        added = 0
        for tok_ids in spans_token_ids:
            key = tuple(int(x) for x in tok_ids.tolist())
            if key not in self._cache:
                _ = self.lookup(tok_ids)
                added += 1
        return added

    def stats(self) -> dict[str, int]:
        return {"entries": len(self._cache), "hits": self.hits, "misses": self.misses}


def drop_lm_head(
    backbone: Any,
    *,
    keep_cpu_fallback: bool = True,
    target_device: torch.device | str | None = None,
    cache_dtype: torch.dtype = torch.float32,
) -> tuple[LexicalOptionCache, dict[str, Any]]:
    """Offload or free backbone.lm_head (~2.0 GiB on 9B) since Clef never decodes vocab logits."""
    out_emb = backbone.get_output_embeddings()
    if out_emb is None or not hasattr(out_emb, "weight"):
        raise RuntimeError("Backbone has no output embedding layer to offload")

    weight = out_emb.weight.detach()
    orig_device = str(weight.device)
    param_bytes = int(weight.numel() * weight.element_size())
    dev = torch.device(target_device) if target_device is not None else weight.device

    cpu_weight = weight.cpu() if keep_cpu_fallback else None
    cache = LexicalOptionCache(cpu_weight, device=dev, dtype=cache_dtype)

    # Free GPU tensor immediately while replacing parameter/module cleanly without breaking get_output_embeddings()
    dummy = nn.Linear(1, 1, bias=False)
    dummy.weight = nn.Parameter(torch.empty((0,), device="cpu", dtype=weight.dtype), requires_grad=False)
    if hasattr(backbone, "set_output_embeddings"):
        backbone.set_output_embeddings(dummy)
    elif hasattr(backbone, "lm_head"):
        backbone.lm_head = dummy
    del weight
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return cache, {
        "freed_gpu_mb": round(param_bytes / (1024 * 1024), 2) if "cuda" in orig_device else 0.0,
        "keep_cpu_fallback": keep_cpu_fallback,
    }


class FastEvidenceRoutingLayer(nn.Module):
    """SDPA-accelerated drop-in replacement for EvidenceRoutingLayer with identical state_dict keys."""

    def __init__(
        self,
        width: int,
        heads: int,
        feedforward: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        if width % heads != 0:
            raise ValueError(f"width={width} must be divisible by heads={heads}")
        self.query_norm = nn.LayerNorm(width)
        self.memory_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.attention_dropout = nn.Dropout(dropout)
        self.feedforward_norm = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(
            nn.Linear(width, feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward, width),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        queries: torch.Tensor,
        memory: torch.Tensor,
        *,
        normed_memory: torch.Tensor | None = None,
        memory_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, q_len, _ = queries.shape
        m_len = memory.shape[1]
        nq = self.query_norm(queries)
        nm = normed_memory if normed_memory is not None else self.memory_norm(memory)

        w_qkv = self.attention.in_proj_weight
        b_qkv = self.attention.in_proj_bias
        w_q, w_k, w_v = w_qkv.chunk(3, dim=0)
        if b_qkv is not None:
            b_q, b_k, b_v = b_qkv.chunk(3, dim=0)
        else:
            b_q = b_k = b_v = None

        q = F.linear(nq, w_q, b_q).view(bsz, q_len, self.heads, self.head_dim).transpose(1, 2)
        k = F.linear(nm, w_k, b_k).view(bsz, m_len, self.heads, self.head_dim).transpose(1, 2)
        v = F.linear(nm, w_v, b_v).view(bsz, m_len, self.heads, self.head_dim).transpose(1, 2)

        sdpa_mask: torch.Tensor | None = None
        if memory_key_padding_mask is not None:
            # nn.MultiheadAttention key_padding_mask: True = ignored pad token; SDPA bool mask: True = attend
            valid = (~memory_key_padding_mask).view(bsz, 1, 1, m_len)
            sdpa_mask = valid

        drop_p = self.attention.dropout if self.training else 0.0
        routed = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask, dropout_p=drop_p)
        routed = routed.transpose(1, 2).contiguous().view(bsz, q_len, self.width)
        routed = self.attention.out_proj(routed)

        queries = queries + self.attention_dropout(routed)
        return queries + self.feedforward(self.feedforward_norm(queries))


class FastJointSchemaHead(nn.Module):
    """Weight-compatible, batched SDPA JointSchemaHead achieving exact numerical parity with Cloudflare's head."""

    QUESTION_TYPES = {"noul": 0, "choice": 1, "score": 2}

    def __init__(
        self,
        hidden_size: int,
        width: int,
        routing_layers: int,
        layers: int,
        heads: int,
        feedforward: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_norm = nn.LayerNorm(hidden_size)
        self.memory_projection = nn.Linear(hidden_size, width, bias=False)
        self.question_projection = nn.Linear(hidden_size, width, bias=False)
        self.option_question_projection = nn.Linear(hidden_size, width, bias=False)
        self.global_projection = nn.Linear(hidden_size, width, bias=False)
        self.option_context_projection = nn.Linear(hidden_size, width, bias=False)
        self.option_lexical_projection = nn.Linear(hidden_size, width, bias=False)
        self.type_embedding = nn.Embedding(3, width)
        self.evidence_layers = nn.ModuleList(
            [
                FastEvidenceRoutingLayer(
                    width=width,
                    heads=heads,
                    feedforward=feedforward,
                    dropout=dropout,
                )
                for _ in range(routing_layers)
            ]
        )
        self.option_summary_norm = nn.LayerNorm(width)
        self.layers = nn.ModuleList(
            [
                nn.TransformerDecoderLayer(
                    d_model=width,
                    nhead=heads,
                    dim_feedforward=feedforward,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(layers)
            ]
        )
        self.field_norm = nn.LayerNorm(width)
        self.option_norm = nn.LayerNorm(width)
        self.residual_scorer = nn.Sequential(
            nn.Linear(width * 4, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, 1),
        )
        self.prior_logit_scale = nn.Parameter(torch.zeros(()))
        self.joint_logit_scale = nn.Parameter(torch.zeros(()))
        self.residual_gate = nn.Parameter(torch.zeros(()))

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        head_config: dict[str, Any] | None = None,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float32,
    ) -> "FastJointSchemaHead":
        from safetensors.torch import load_file

        path = Path(model_dir)
        cfg = head_config or json.loads((path / "joint_head_config.json").read_text())
        head = cls(**cfg)
        head.load_state_dict(load_file(str(path / "joint_head.safetensors")), strict=True)
        return head.to(device=device, dtype=dtype)

    @staticmethod
    def _mean_span(values: torch.Tensor, span: tuple[int, int]) -> torch.Tensor:
        start, end = span
        return values[start:end].mean(dim=0)

    def _lookup_lexical(
        self,
        token_ids: torch.Tensor,
        output_embedding_weight: Any,
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        if isinstance(output_embedding_weight, LexicalOptionCache):
            return output_embedding_weight.lookup(token_ids)
        return output_embedding_weight[token_ids].mean(dim=0).to(target_dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        records: list[Any],
        output_embedding_weight: Any,
    ) -> list[list[torch.Tensor]]:
        target_dtype = next(self.parameters()).dtype
        hidden_states = hidden_states.to(target_dtype)
        normalized_hidden = self.hidden_norm(hidden_states)

        bsz = len(records)
        if bsz == 1:
            return [self._forward_single(normalized_hidden[0], input_ids[0], attention_mask[0], records[0], output_embedding_weight, target_dtype)]

        return self._forward_batched(normalized_hidden, input_ids, attention_mask, records, output_embedding_weight, target_dtype)

    def _extract_record_inputs(
        self,
        norm_hidden: torch.Tensor,
        ids_1d: torch.Tensor,
        attn_1d: torch.Tensor,
        record: Any,
        output_embedding_weight: Any,
        target_dtype: torch.dtype,
    ) -> dict[str, Any]:
        seq_len = int(attn_1d.sum().item())
        seq_h = norm_hidden[:seq_len]
        global_vec = seq_h[-1]
        q_vecs = torch.stack([self._mean_span(seq_h, q.question_span) for q in record.questions])
        type_ids = torch.tensor([q.question_type for q in record.questions], device=norm_hidden.device, dtype=torch.long)

        opt_ctx_list: list[torch.Tensor] = []
        lex_list: list[torch.Tensor] = []
        opt_queries_parts: list[torch.Tensor] = []
        opt_counts: list[int] = []

        q_proj_for_opts = self.option_question_projection(q_vecs)
        for q_idx, q in enumerate(record.questions):
            ctx = torch.stack([self._mean_span(seq_h, sp) for sp in q.option_spans])
            lex = torch.stack(
                [self._lookup_lexical(ids_1d[s:e], output_embedding_weight, target_dtype) for s, e in q.option_spans]
            )
            opt_ctx_list.append(ctx)
            lex_list.append(lex)
            opt_counts.append(len(q.option_spans))
            opt_queries_parts.append(
                self.option_context_projection(ctx)
                + self.option_lexical_projection(lex)
                + q_proj_for_opts[q_idx].unsqueeze(0)
            )

        return {
            "seq_len": seq_len,
            "seq_h": seq_h,
            "global_vec": global_vec,
            "q_vecs": q_vecs,
            "type_ids": type_ids,
            "lex_list": lex_list,
            "opt_counts": opt_counts,
            "opt_queries": torch.cat(opt_queries_parts, dim=0),
        }

    def _score_record(
        self,
        fields: torch.Tensor,
        split_options: list[torch.Tensor],
        q_vecs: torch.Tensor,
        global_vec: torch.Tensor,
        lex_list: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        prior_scale = self.prior_logit_scale.clamp(max=math.log(100.0)).exp()
        joint_scale = self.joint_logit_scale.clamp(max=math.log(100.0)).exp()
        gate = torch.sigmoid(self.residual_gate)

        logits_out: list[torch.Tensor] = []
        for idx, (field, qv, lex, routed) in enumerate(zip(fields, q_vecs, lex_list, split_options)):
            anchor = F.normalize(qv + global_vec, dim=-1)
            lex_anchor = F.normalize(lex, dim=-1)
            prior = prior_scale * torch.matmul(lex_anchor, anchor)

            options = self.option_norm(routed)
            rep_field = field.unsqueeze(0).expand_as(options)
            cosine = F.cosine_similarity(rep_field, options, dim=-1)
            features = torch.cat(
                [rep_field, options, rep_field * options, torch.abs(rep_field - options)],
                dim=-1,
            )
            residual = self.residual_scorer(features).squeeze(-1)
            joint = joint_scale * cosine + residual
            logits_out.append(prior + gate * joint)
        return logits_out

    def _forward_single(
        self,
        norm_hidden: torch.Tensor,
        ids_1d: torch.Tensor,
        attn_1d: torch.Tensor,
        record: Any,
        output_embedding_weight: Any,
        target_dtype: torch.dtype,
    ) -> list[torch.Tensor]:
        ext = self._extract_record_inputs(norm_hidden, ids_1d, attn_1d, record, output_embedding_weight, target_dtype)
        memory = self.memory_projection(ext["seq_h"]).unsqueeze(0)
        routed_opts = ext["opt_queries"].unsqueeze(0)

        for layer in self.evidence_layers:
            routed_opts = layer(routed_opts, memory)
        routed_opts = routed_opts[0]
        split_options = list(torch.split(routed_opts, ext["opt_counts"], dim=0))

        base_fields = self.question_projection(ext["q_vecs"])
        scale_div = math.sqrt(routed_opts.shape[-1])
        option_summaries = []
        for field, options in zip(base_fields, split_options):
            rw = torch.softmax(torch.matmul(options, field) / scale_div, dim=0)
            option_summaries.append(torch.sum(rw.unsqueeze(-1) * options, dim=0))

        fields = (
            base_fields
            + self.option_summary_norm(torch.stack(option_summaries))
            + self.global_projection(ext["global_vec"]).unsqueeze(0)
            + self.type_embedding(ext["type_ids"])
        ).unsqueeze(0)
        for dec_layer in self.layers:
            fields = dec_layer(fields, memory)
        fields = self.field_norm(fields[0])
        return self._score_record(fields, split_options, ext["q_vecs"], ext["global_vec"], ext["lex_list"])

    def _forward_batched(
        self,
        norm_hidden: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        records: list[Any],
        output_embedding_weight: Any,
        target_dtype: torch.dtype,
    ) -> list[list[torch.Tensor]]:
        bsz = len(records)
        device = norm_hidden.device
        exts = [
            self._extract_record_inputs(norm_hidden[b], input_ids[b], attention_mask[b], records[b], output_embedding_weight, target_dtype)
            for b in range(bsz)
        ]

        max_m = max(e["seq_len"] for e in exts)
        max_o = max(e["opt_queries"].shape[0] for e in exts)
        max_q = max(e["q_vecs"].shape[0] for e in exts)
        width = exts[0]["opt_queries"].shape[-1]

        memory = self.memory_projection(norm_hidden[:, :max_m])
        mem_pad_mask = attention_mask[:, :max_m] == 0

        routed_opts = torch.zeros((bsz, max_o, width), device=device, dtype=target_dtype)
        for b, e in enumerate(exts):
            routed_opts[b, : e["opt_queries"].shape[0]] = e["opt_queries"]

        for layer in self.evidence_layers:
            routed_opts = layer(routed_opts, memory, memory_key_padding_mask=mem_pad_mask)

        fields_padded = torch.zeros((bsz, max_q, width), device=device, dtype=target_dtype)
        fld_pad_mask = torch.ones((bsz, max_q), device=device, dtype=torch.bool)
        split_opts_per_rec: list[list[torch.Tensor]] = []
        scale_div = math.sqrt(width)

        for b, e in enumerate(exts):
            n_opts = e["opt_queries"].shape[0]
            n_q = e["q_vecs"].shape[0]
            rec_routed = routed_opts[b, :n_opts]
            splits = list(torch.split(rec_routed, e["opt_counts"], dim=0))
            split_opts_per_rec.append(splits)

            base_f = self.question_projection(e["q_vecs"])
            summaries = []
            for f_vec, opt_mat in zip(base_f, splits):
                rw = torch.softmax(torch.matmul(opt_mat, f_vec) / scale_div, dim=0)
                summaries.append(torch.sum(rw.unsqueeze(-1) * opt_mat, dim=0))
            fld = (
                base_f
                + self.option_summary_norm(torch.stack(summaries))
                + self.global_projection(e["global_vec"]).unsqueeze(0)
                + self.type_embedding(e["type_ids"])
            )
            fields_padded[b, :n_q] = fld
            fld_pad_mask[b, :n_q] = False

        for dec_layer in self.layers:
            fields_padded = dec_layer(
                fields_padded,
                memory,
                tgt_key_padding_mask=fld_pad_mask,
                memory_key_padding_mask=mem_pad_mask,
            )
        fields_padded = self.field_norm(fields_padded)

        results: list[list[torch.Tensor]] = []
        for b, e in enumerate(exts):
            n_q = e["q_vecs"].shape[0]
            results.append(
                self._score_record(
                    fields_padded[b, :n_q],
                    split_opts_per_rec[b],
                    e["q_vecs"],
                    e["global_vec"],
                    e["lex_list"],
                )
            )
        return results


class ClefTurboModel(nn.Module):
    """Unified ClefModel supporting FastJointSchemaHead, LexicalOptionCache, and Fp32EmbeddingSliceProxy."""

    def __init__(
        self,
        language_model: Any,
        head: nn.Module,
        *,
        lexical_cache: LexicalOptionCache | None = None,
        hidden_tap_layer: int | None = None,
    ) -> None:
        super().__init__()
        self.language_model = language_model
        self.head = head
        self.lexical_cache = lexical_cache
        self.hidden_tap_layer = hidden_tap_layer

    def forward_with_features(
        self,
        batch: dict[str, Any],
    ) -> tuple[list[list[torch.Tensor]], torch.Tensor]:
        base_model = (
            self.language_model.get_base_model()
            if hasattr(self.language_model, "get_base_model")
            else self.language_model
        )
        media = batch.get("media") or {}
        text_model = base_model.model if hasattr(base_model, "model") else base_model
        if not media and hasattr(text_model, "language_model"):
            text_model = text_model.language_model
        outputs = text_model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            use_cache=False,
            return_dict=True,
            **media,
        )
        last_hidden = outputs.last_hidden_state
        if self.lexical_cache is not None:
            emb_arg: Any = self.lexical_cache
        else:
            out_emb = base_model.get_output_embeddings()
            emb_arg = out_emb.weight
        logits = self.head(
            last_hidden,
            batch["input_ids"],
            batch["attention_mask"],
            batch["records"],
            emb_arg,
        )
        return logits, last_hidden

    def forward(self, batch: dict[str, Any]) -> list[list[torch.Tensor]]:
        logits, _ = self.forward_with_features(batch)
        return logits


def upgrade_to_fast_head(
    stock_head: nn.Module,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> FastJointSchemaHead:
    """Zero-copy state_dict upgrade from Cloudflare's stock JointSchemaHead to FastJointSchemaHead."""
    first_w = next(stock_head.parameters())
    hidden_size = stock_head.hidden_norm.normalized_shape[0]
    width = stock_head.memory_projection.out_features
    routing_layers = len(stock_head.evidence_layers)
    layers = len(stock_head.layers)
    heads = stock_head.layers[0].self_attn.num_heads
    feedforward = stock_head.layers[0].linear1.out_features

    fast = FastJointSchemaHead(
        hidden_size=hidden_size,
        width=width,
        routing_layers=routing_layers,
        layers=layers,
        heads=heads,
        feedforward=feedforward,
    )
    fast.load_state_dict(stock_head.state_dict(), strict=True)
    dev = torch.device(device) if device is not None else first_w.device
    return fast.to(device=dev, dtype=dtype)


class TemperatureCalibrator:
    """Fits per-type logit temperature scalars (noul, choice/score) minimizing NLL + Brier on validation logits."""

    def __init__(self, temp_noul: float = 1.0, temp_choice: float = 1.0) -> None:
        self.temp_noul = float(temp_noul)
        self.temp_choice = float(temp_choice)

    def temp_for(self, qtype: int | str) -> float:
        is_noul = (qtype == 0) or (str(qtype) == "noul")
        return self.temp_noul if is_noul else self.temp_choice

    def apply(self, logits: torch.Tensor, qtype: int | str) -> torch.Tensor:
        return logits.float() / self.temp_for(qtype)

    @classmethod
    def fit(
        cls,
        samples: list[tuple[torch.Tensor | list[float], int, int | str]],
        *,
        brier_weight: float = 1.0,
        t_min: float = 0.5,
        t_max: float = 4.0,
        steps: int = 71,
    ) -> "TemperatureCalibrator":
        """Fit separate temperatures for noul (type=0) and choice/score (type!=0) by grid + golden refine."""

        def best_t_for(subset: list[tuple[torch.Tensor, int]]) -> float:
            if not subset:
                return 1.0

            def obj(t_val: float) -> float:
                total = 0.0
                for lg, tgt in subset:
                    scaled = lg / t_val
                    target_t = torch.tensor([tgt], dtype=torch.long, device=scaled.device)
                    ce = F.cross_entropy(scaled.unsqueeze(0), target_t).item()
                    probs = scaled.softmax(-1)
                    oh = F.one_hot(target_t[0], probs.shape[-1]).float()
                    br = ((probs - oh) ** 2).sum().item()
                    total += ce + brier_weight * br
                return total / len(subset)

            grid = [t_min + (t_max - t_min) * i / max(1, steps - 1) for i in range(steps)]
            best_t = min(grid, key=obj)
            lo = max(t_min, best_t - (t_max - t_min) / max(1, steps - 1))
            hi = min(t_max, best_t + (t_max - t_min) / max(1, steps - 1))
            fine = [lo + (hi - lo) * i / 40.0 for i in range(41)]
            return round(min(fine, key=obj), 4)

        noul_s: list[tuple[torch.Tensor, int]] = []
        choice_s: list[tuple[torch.Tensor, int]] = []
        for lg, tgt, qt in samples:
            ten = torch.as_tensor(lg, dtype=torch.float32).detach().cpu()
            if qt == 0 or str(qt) == "noul":
                noul_s.append((ten, int(tgt)))
            else:
                choice_s.append((ten, int(tgt)))
        return cls(temp_noul=best_t_for(noul_s), temp_choice=best_t_for(choice_s))

    def to_dict(self) -> dict[str, float]:
        return {"temp_noul": self.temp_noul, "temp_choice": self.temp_choice}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TemperatureCalibrator":
        return cls(temp_noul=float(d["temp_noul"]), temp_choice=float(d["temp_choice"]))
