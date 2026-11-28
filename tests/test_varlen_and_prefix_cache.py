"""Offline tests for varlen unpadded packing & HybridPrefixCache on a real tiny Qwen3.5 model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clef_turbo.head import ClefTurboModel, FastJointSchemaHead, Fp32HeadBoundary
from clef_turbo.prefix_cache import HybridPrefixCache
from clef_turbo.varlen import varlen_forward_clef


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
    media: dict | None = None


def _build_tiny_qwen35_clef() -> ClefTurboModel:
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    torch.manual_seed(42)
    text_cfg = {
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "full_attention_interval": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 16,
        "partial_rotary_factor": 0.25,
        "max_position_embeddings": 1024,
        "tie_word_embeddings": False,
        "use_cache": True,
    }
    cfg = Qwen3_5Config(text_config=text_cfg, tie_word_embeddings=False)
    backbone = Qwen3_5ForConditionalGeneration(cfg).eval()
    # Non-zero layer norm offsets & weights to exercise real non-trivial dynamics
    with torch.no_grad():
        for name, param in backbone.named_parameters():
            if "norm" in name and param.ndim == 1 and "A_log" not in name:
                param.normal_(0.0, 0.1)
    head = FastJointSchemaHead(hidden_size=64, width=32, routing_layers=1, layers=1, heads=4, feedforward=64).eval()
    return ClefTurboModel(backbone, Fp32HeadBoundary(head)).eval()


class VarlenAndPrefixCacheTests(unittest.TestCase):
    def test_varlen_packing_exact_parity_vs_single_record(self) -> None:
        clef = _build_tiny_qwen35_clef()
        r0 = _Rec(
            input_ids=tuple((i * 7 + 5) % 240 + 1 for i in range(19)),
            questions=(_Q("q0", 0, (2, 5), ((6, 8), (9, 11)), ("true", "false")),),
            record_id="var-0",
        )
        r1 = _Rec(
            input_ids=tuple((i * 11 + 17) % 240 + 1 for i in range(31)),
            questions=(
                _Q("q0", 1, (3, 7), ((8, 12), (13, 17), (18, 22)), ("a", "b", "c")),
                _Q("q1", 0, (22, 25), ((25, 27), (27, 29)), ("true", "false")),
            ),
            record_id="var-1",
        )
        r2 = _Rec(
            input_ids=tuple((i * 13 + 31) % 240 + 1 for i in range(25)),
            questions=(_Q("q0", 2, (4, 8), ((9, 12), (13, 16), (17, 20), (21, 24)), ("0", "1", "2", "3")),),
            record_id="var-2",
        )

        recs = [r0, r1, r2]
        with torch.inference_mode():
            single_outs = [varlen_forward_clef(clef, [r])[0] for r in recs]
            packed_outs = varlen_forward_clef(clef, recs)

        self.assertEqual(len(packed_outs), 3)
        max_diff = 0.0
        for s_rec, p_rec in zip(single_outs, packed_outs):
            self.assertEqual(len(s_rec), len(p_rec))
            for sl, pl in zip(s_rec, p_rec):
                self.assertFalse(torch.isnan(pl).any())
                max_diff = max(max_diff, float((sl.float() - pl.float()).abs().max().item()))
        self.assertLess(max_diff, 1e-4)

    def test_hybrid_prefix_cache_exact_parity_and_immutability(self) -> None:
        clef = _build_tiny_qwen35_clef()
        prefix = tuple((i * 5 + 3) % 240 + 1 for i in range(32))
        suffix_a = tuple((i * 9 + 41) % 240 + 1 for i in range(14))
        suffix_b = tuple((i * 13 + 87) % 240 + 1 for i in range(18))

        rec_a = _Rec(
            input_ids=prefix + suffix_a,
            questions=(
                _Q("q0", 0, (32, 35), ((36, 39), (40, 43)), ("true", "false")),
                _Q("q1", 1, (4, 9), ((34, 37), (38, 41), (42, 45)), ("low", "med", "high")),
            ),
            record_id="pref-a",
        )
        rec_b = _Rec(
            input_ids=prefix + suffix_b,
            questions=(_Q("q0", 0, (33, 38), ((39, 43), (44, 48)), ("true", "false")),),
            record_id="pref-b",
        )

        cache = HybridPrefixCache(max_entries=4, min_prefix_tokens=16)
        entry = cache.register_prefix(clef, prefix)
        snap_conv0 = entry.gdn_conv_states[0].clone()
        snap_rec0 = entry.gdn_recurrent_states[0].clone()
        snap_k3 = entry.attn_kv_states[3][0].clone()

        with torch.inference_mode():
            uncached_a = varlen_forward_clef(clef, [rec_a])[0]
            uncached_b = varlen_forward_clef(clef, [rec_b])[0]

            cached_a = cache.forward_record(clef, rec_a)
            # Ensure first suffix pass did not mutate cached states before second suffix runs
            self.assertEqual(float((entry.gdn_conv_states[0] - snap_conv0).abs().max().item()), 0.0)
            self.assertEqual(float((entry.gdn_recurrent_states[0] - snap_rec0).abs().max().item()), 0.0)
            self.assertEqual(float((entry.attn_kv_states[3][0] - snap_k3).abs().max().item()), 0.0)

            cached_b = cache.forward_record(clef, rec_b)

        for ref, got in ((uncached_a, cached_a), (uncached_b, cached_b)):
            for rl, gl in zip(ref, got):
                self.assertFalse(torch.isnan(gl).any())
                self.assertLess(float((rl.float() - gl.float()).abs().max().item()), 1e-4)

        stats = cache.stats()
        self.assertEqual(stats["hits"], 2)
        self.assertEqual(stats["misses"], 0)
        self.assertEqual(stats["tokens_saved"], 64)
        self.assertEqual(stats["entries"], 1)


if __name__ == "__main__":
    unittest.main()
