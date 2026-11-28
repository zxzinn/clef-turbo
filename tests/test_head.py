"""Real PyTorch parity & functional tests for FastJointSchemaHead, LexicalOptionCache, drop_lm_head, TemperatureCalibrator."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clef_turbo.head import (  # noqa: E402
    FastJointSchemaHead,
    Fp32EmbeddingSliceProxy,
    Fp32HeadBoundary,
    LexicalOptionCache,
    TemperatureCalibrator,
    drop_lm_head,
    upgrade_to_fast_head,
)


@dataclass(frozen=True)
class _Q:
    question_id: str
    question_type: int
    question_span: tuple[int, int]
    option_spans: tuple[tuple[int, int], ...]
    option_ids: tuple[str, ...]


@dataclass(frozen=True)
class _Rec:
    input_ids: tuple[int, ...]
    questions: tuple[_Q, ...]
    record_id: str


class _ReferenceEvidenceRoutingLayer(nn.Module):
    def __init__(self, width: int, heads: int, feedforward: int, dropout: float = 0.0) -> None:
        super().__init__()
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

    def forward(self, queries: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        nq = self.query_norm(queries)
        routed, _ = self.attention(nq, self.memory_norm(memory), self.memory_norm(memory), need_weights=False)
        queries = queries + self.attention_dropout(routed)
        return queries + self.feedforward(self.feedforward_norm(queries))


class _ReferenceJointSchemaHead(nn.Module):
    """Exact copy of Cloudflare JointSchemaHead math for numerical parity verification."""

    def __init__(self, hidden_size: int, width: int, routing_layers: int, layers: int, heads: int, feedforward: int) -> None:
        super().__init__()
        self.hidden_norm = nn.LayerNorm(hidden_size)
        self.memory_projection = nn.Linear(hidden_size, width, bias=False)
        self.question_projection = nn.Linear(hidden_size, width, bias=False)
        self.option_question_projection = nn.Linear(hidden_size, width, bias=False)
        self.global_projection = nn.Linear(hidden_size, width, bias=False)
        self.option_context_projection = nn.Linear(hidden_size, width, bias=False)
        self.option_lexical_projection = nn.Linear(hidden_size, width, bias=False)
        self.type_embedding = nn.Embedding(3, width)
        self.evidence_layers = nn.ModuleList([_ReferenceEvidenceRoutingLayer(width, heads, feedforward) for _ in range(routing_layers)])
        self.option_summary_norm = nn.LayerNorm(width)
        self.layers = nn.ModuleList([nn.TransformerDecoderLayer(d_model=width, nhead=heads, dim_feedforward=feedforward, dropout=0.0, activation="gelu", batch_first=True, norm_first=True) for _ in range(layers)])
        self.field_norm = nn.LayerNorm(width)
        self.option_norm = nn.LayerNorm(width)
        self.residual_scorer = nn.Sequential(nn.Linear(width * 4, width), nn.GELU(), nn.Dropout(0.0), nn.Linear(width, 1))
        self.prior_logit_scale = nn.Parameter(torch.tensor(0.8))
        self.joint_logit_scale = nn.Parameter(torch.tensor(1.2))
        self.residual_gate = nn.Parameter(torch.tensor(0.5))

    @staticmethod
    def _mean_span(values: torch.Tensor, span: tuple[int, int]) -> torch.Tensor:
        return values[span[0] : span[1]].mean(dim=0)

    def forward(self, hidden_states, input_ids, attention_mask, records, output_embedding_weight):
        results = []
        norm_h = self.hidden_norm(hidden_states)
        for bi, rec in enumerate(records):
            slen = int(attention_mask[bi].sum().item())
            sh = norm_h[bi, :slen]
            mem = self.memory_projection(sh).unsqueeze(0)
            gvec = sh[-1]
            qvecs = torch.stack([self._mean_span(sh, q.question_span) for q in rec.questions])
            tids = torch.tensor([q.question_type for q in rec.questions], device=hidden_states.device)
            opt_ctxs, lex_opts, opt_cnts = [], [], []
            for q in rec.questions:
                opt_ctxs.append(torch.stack([self._mean_span(sh, sp) for sp in q.option_spans]))
                lex_opts.append(torch.stack([output_embedding_weight[input_ids[bi, s:e]].mean(dim=0) for s, e in q.option_spans]))
                opt_cnts.append(len(q.option_spans))
            oqs = [self.option_context_projection(c) + self.option_lexical_projection(l) + self.option_question_projection(qvecs[i]).unsqueeze(0) for i, (c, l) in enumerate(zip(opt_ctxs, lex_opts))]
            ro = torch.cat(oqs, dim=0).unsqueeze(0)
            for layer in self.evidence_layers:
                ro = layer(ro, mem)
            ro = ro[0]
            splits = list(torch.split(ro, opt_cnts, dim=0))
            base_f = self.question_projection(qvecs)
            osums = [torch.sum(torch.softmax(torch.matmul(opts, f) / math.sqrt(opts.shape[-1]), dim=0).unsqueeze(-1) * opts, dim=0) for f, opts in zip(base_f, splits)]
            flds = (base_f + self.option_summary_norm(torch.stack(osums)) + self.global_projection(gvec).unsqueeze(0) + self.type_embedding(tids)).unsqueeze(0)
            for layer in self.layers:
                flds = layer(flds, mem)
            flds = self.field_norm(flds[0])
            rec_logits = []
            for fld, q, lex, routed in zip(flds, rec.questions, lex_opts, splits):
                anc = F.normalize(qvecs[len(rec_logits)] + gvec, dim=-1)
                la = F.normalize(lex, dim=-1)
                prior = self.prior_logit_scale.clamp(max=math.log(100.0)).exp() * torch.matmul(la, anc)
                opts = self.option_norm(routed)
                rf = fld.unsqueeze(0).expand_as(opts)
                cos = F.cosine_similarity(rf, opts, dim=-1)
                feat = torch.cat([rf, opts, rf * opts, torch.abs(rf - opts)], dim=-1)
                res = self.residual_scorer(feat).squeeze(-1)
                joint = self.joint_logit_scale.clamp(max=math.log(100.0)).exp() * cos + res
                rec_logits.append(prior + torch.sigmoid(self.residual_gate) * joint)
            results.append(rec_logits)
        return results


class _FakeBackbone(nn.Module):
    def __init__(self, vocab: int, hidden: int) -> None:
        super().__init__()
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, mod):
        self.lm_head = mod


class HeadTests(unittest.TestCase):
    def test_fast_head_exact_parity_single_and_heterogeneous_batch(self) -> None:
        torch.manual_seed(42)
        h_dim, width, vocab = 64, 32, 200
        ref = _ReferenceJointSchemaHead(h_dim, width, routing_layers=2, layers=2, heads=4, feedforward=64).eval()
        fast = upgrade_to_fast_head(ref, device="cpu", dtype=torch.float32).eval()
        self.assertIsInstance(fast, FastJointSchemaHead)

        emb = torch.randn(vocab, h_dim)
        recs = [
            _Rec(tuple(range(1, 26)), (_Q("q1", 0, (4, 8), ((9, 12), (13, 16)), ("true", "false")), _Q("q2", 1, (17, 20), ((20, 22), (22, 24), (24, 25)), ("a", "b", "c"))), "r0"),
            _Rec(tuple(range(10, 48)), (_Q("q1", 1, (5, 11), ((12, 16), (17, 21), (22, 26), (27, 31)), ("w", "x", "y", "z")),), "r1"),
            _Rec(tuple(range(20, 39)), (_Q("q1", 0, (2, 5), ((6, 9), (10, 13)), ("true", "false")), _Q("q2", 2, (13, 15), ((15, 16), (16, 17), (17, 18)), ("0", "1", "2"))), "r2"),
        ]
        max_len = max(len(r.input_ids) for r in recs)
        ids = torch.zeros((len(recs), max_len), dtype=torch.long)
        mask = torch.zeros((len(recs), max_len), dtype=torch.long)
        hidden = torch.randn((len(recs), max_len, h_dim), dtype=torch.float32)
        for bi, r in enumerate(recs):
            ids[bi, : len(r.input_ids)] = torch.tensor(r.input_ids)
            mask[bi, : len(r.input_ids)] = 1

        with torch.inference_mode():
            # 1. Single-record exact parity
            for bi in range(len(recs)):
                out_ref = ref(hidden[bi : bi + 1, : len(recs[bi].input_ids)], ids[bi : bi + 1, : len(recs[bi].input_ids)], mask[bi : bi + 1, : len(recs[bi].input_ids)], [recs[bi]], emb)[0]
                out_fast1 = fast(hidden[bi : bi + 1, : len(recs[bi].input_ids)], ids[bi : bi + 1, : len(recs[bi].input_ids)], mask[bi : bi + 1, : len(recs[bi].input_ids)], [recs[bi]], emb)[0]
                for lr, lf in zip(out_ref, out_fast1):
                    self.assertFalse(torch.isnan(lf).any())
                    self.assertLess(float((lr - lf).abs().max()), 1e-4)

            # 2. Heterogeneous batched forward parity vs reference
            out_ref_b = ref(hidden, ids, mask, recs, emb)
            out_fast_b = fast(hidden, ids, mask, recs, emb)
            for rec_r, rec_f in zip(out_ref_b, out_fast_b):
                for lr, lf in zip(rec_r, rec_f):
                    self.assertFalse(torch.isnan(lf).any())
                    self.assertLess(float((lr - lf).abs().max()), 1e-4)

    def test_drop_lm_head_and_lexical_cache_zero_drift(self) -> None:
        torch.manual_seed(7)
        bb = _FakeBackbone(128, 32)
        orig_w = bb.lm_head.weight.detach().clone()
        fast = FastJointSchemaHead(32, 16, 1, 1, 2, 32).eval()
        bound = Fp32HeadBoundary(fast)

        cache, info = drop_lm_head(bb, keep_cpu_fallback=True, target_device="cpu")
        self.assertIsInstance(cache, LexicalOptionCache)
        self.assertTrue(info["keep_cpu_fallback"])
        self.assertEqual(bb.get_output_embeddings().weight.numel(), 0)

        rec = _Rec(tuple(range(1, 20)), (_Q("q1", 0, (2, 5), ((6, 9), (10, 14)), ("true", "false")),), "c0")
        hidden = torch.randn(1, 19, 32)
        ids = torch.tensor([rec.input_ids])
        mask = torch.ones_like(ids)
        with torch.inference_mode():
            l_orig = bound(hidden, ids, mask, [rec], orig_w)[0][0]
            l_miss = bound(hidden, ids, mask, [rec], cache)[0][0]
            l_hit = bound(hidden, ids, mask, [rec], cache)[0][0]
        self.assertLess(float((l_orig - l_miss).abs().max()), 1e-5)
        self.assertLess(float((l_orig - l_hit).abs().max()), 1e-5)
        self.assertEqual(cache.stats(), {"entries": 2, "hits": 2, "misses": 2})

        # Also test strict edge mode (keep_cpu_fallback=False) raises on uncached span
        cache_strict, _ = drop_lm_head(_FakeBackbone(64, 16), keep_cpu_fallback=False, target_device="cpu")
        with self.assertRaises(KeyError):
            cache_strict.lookup(torch.tensor([1, 2, 3]))

    def test_temperature_calibrator_reduces_nll_on_overconfident_logits(self) -> None:
        samples = [
            (torch.tensor([5.0, -5.0]), 0, 0),
            (torch.tensor([5.0, -5.0]), 1, 0),  # overconfident mistake
            (torch.tensor([4.0, -4.0]), 0, 0),
            (torch.tensor([4.0, -1.0, -2.0]), 0, 1),
            (torch.tensor([3.0, 2.0, -1.0]), 1, 1),
        ]
        cal = TemperatureCalibrator.fit(samples)
        self.assertGreater(cal.temp_noul, 1.0)
        reloaded = TemperatureCalibrator.from_dict(cal.to_dict())
        self.assertEqual(reloaded.temp_noul, cal.temp_noul)


if __name__ == "__main__":
    unittest.main()
