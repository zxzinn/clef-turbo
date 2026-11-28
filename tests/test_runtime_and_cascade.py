"""Tests for runtime FP8 filter alignment guards, kernel probe, and Cascade Pareto curve."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clef_turbo.cascade import ConfidenceCascade, sweep_cascade_thresholds  # noqa: E402
from clef_turbo.eval import build_hard_text_cases  # noqa: E402
from clef_turbo.runtime import DEFAULT_FP8_EXCLUDE, _fp8_filter_fn, probe_qwen35_kernels  # noqa: E402


class RuntimeAndCascadeTests(unittest.TestCase):
    def test_fp8_filter_respects_exclusions_scope_and_mod16_alignment(self) -> None:
        stats = {"quantized": 0, "skipped_scope": 0, "skipped_excluded": 0, "skipped_alignment": 0}
        fn = _fp8_filter_fn(DEFAULT_FP8_EXCLUDE, "language_model", stats)
        self.assertTrue(fn(nn.Linear(64, 64), "model.language_model.layers.0.mlp.gate_proj"))
        self.assertFalse(fn(nn.Linear(64, 10), "model.language_model.layers.0.linear_attn.in_proj_a"))  # out=10 not % 16
        self.assertFalse(fn(nn.Linear(64, 64), "model.visual.blocks.0.attn.qkv"))
        self.assertFalse(fn(nn.Linear(64, 64), "other_module.proj"))
        self.assertEqual(stats, {"quantized": 1, "skipped_scope": 1, "skipped_excluded": 1, "skipped_alignment": 1})

        probe = probe_qwen35_kernels()
        self.assertIn("torch_version", probe)
        self.assertIn("fla_installed", probe)

    def test_confidence_cascade_and_pareto_sweep(self) -> None:
        cases = build_hard_text_cases()[:4]
        # Case 0, 1: fast confident & right; Case 2: fast uncertain & wrong; Case 3: fast uncertain & right
        fast_recs, strong_recs = [], []
        for idx, c in enumerate(cases):
            fast_ans, strong_ans = {}, {}
            for qid, q in c["questions"].items():
                exp = str(c["expected"][qid])
                wrong = "false" if exp == "true" else "true"
                if q["type"] == "noul":
                    p = (0.96 if exp == "true" else 0.04) if idx < 2 else (0.20 if (idx == 2 and exp == "true") else (0.80 if idx == 2 else (0.72 if exp == "true" else 0.28)))
                    fast_ans[qid] = {"type": "noul", "noul": p}
                    strong_ans[qid] = {"type": "noul", "noul": 0.99 if exp == "true" else 0.01}
                else:
                    opts = list(q["criteria"].keys())
                    wrong_c = next(o for o in opts if o != exp)
                    pick = wrong_c if idx == 2 else exp
                    conf = 0.96 if idx < 2 else 0.72
                    probs = {o: (conf if o == pick else round((1.0 - conf) / max(1, len(opts) - 1), 4)) for o in opts}
                    fast_ans[qid] = {"type": "choice", "choice": pick, "confidence": conf, "probabilities": probs}
                    strong_probs = {o: (0.99 if o == exp else round(0.01 / max(1, len(opts) - 1), 4)) for o in opts}
                    strong_ans[qid] = {"type": "choice", "choice": exp, "confidence": 0.99, "probabilities": strong_probs}
            fast_recs.append({"id": c["id"], "latency_ms": 100.0, "input_tokens": 200, "response": {"answers": fast_ans}})
            strong_recs.append({"id": c["id"], "latency_ms": 500.0, "input_tokens": 200, "response": {"answers": strong_ans}})

        curve = sweep_cascade_thresholds(cases, fast_recs, strong_recs, thresholds=(0.60, 0.90, 0.99), cu_per_hr=2.33)
        self.assertEqual(curve[0]["fast_share"], 1.0)
        self.assertEqual(curve[0]["all_100"]["case_exact_accuracy"], 0.75)
        self.assertEqual(curve[1]["fast_share"], 0.5)
        self.assertEqual(curve[1]["all_100"]["case_exact_accuracy"], 1.0)
        self.assertEqual(curve[1]["blended_mean_ms"], 350.0)
        self.assertEqual(curve[2]["fast_share"], 0.0)
        self.assertEqual(ConfidenceCascade(0.9).min_record_confidence(fast_recs[0]["response"]), 0.96)


if __name__ == "__main__":
    unittest.main()
