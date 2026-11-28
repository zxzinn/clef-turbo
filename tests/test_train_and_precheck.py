"""Tests for visual merger/block LoRA targeting, Ref-KL/Hidden-Align losses, prechecks, and zero leakage."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clef_turbo.eval import (  # noqa: E402
    assert_zero_leakage,
    build_hard_multimodal_cases,
    build_hard_text_cases,
    build_train_val_datasets,
    enrich_train_val_multimodal_with_ocr,
    run_ocr_on_splits,
)
from clef_turbo.train import compute_clef_loss, discover_lora_targets  # noqa: E402


class _MockModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([nn.Module()])
        self.model.language_model.layers[0].linear_attn = nn.Module()
        self.model.language_model.layers[0].linear_attn.in_proj_qkv = nn.Linear(8, 8)
        self.model.visual = nn.Module()
        self.model.visual.blocks = nn.ModuleList([nn.Module() for _ in range(4)])
        for b in self.model.visual.blocks:
            b.attn = nn.Module()
            b.attn.proj = nn.Linear(8, 8)
        self.model.visual.merger = nn.Module()
        self.model.visual.merger.linear_fc1 = nn.Linear(8, 8)
        self.lm_head = nn.Linear(8, 16)


class TrainAndPrecheckTests(unittest.TestCase):
    def test_discover_lora_targets_visual_merger_and_last_vision_blocks(self) -> None:
        m = _MockModel()
        text_only = discover_lora_targets(m)
        self.assertEqual(text_only, ["model.language_model.layers.0.linear_attn.in_proj_qkv"])

        with_vis = discover_lora_targets(m, include_visual_merger=True, unfreeze_last_n_vision_blocks=2)
        self.assertEqual(
            with_vis,
            [
                "model.language_model.layers.0.linear_attn.in_proj_qkv",
                "model.visual.blocks.2.attn.proj",
                "model.visual.blocks.3.attn.proj",
                "model.visual.merger.linear_fc1",
            ],
        )

    def test_compute_clef_loss_with_ref_kl_and_hidden_align(self) -> None:
        s = torch.tensor([0.2, 2.5, -0.5], requires_grad=True)
        sh = torch.randn(3, 16, requires_grad=True)
        th = sh.detach().clone()
        loss, stats = compute_clef_loss(
            s,
            1,
            teacher_logits=[0.1, 3.0, -1.0],
            ref_logits=[0.2, 2.0, 0.0],
            student_hidden=sh,
            teacher_hidden=th,
            ref_kl_weight=0.2,
            hidden_align_weight=0.5,
        )
        self.assertTrue(stats["kd_used"])
        self.assertGreater(stats["ref_kl"], 0.0)
        self.assertAlmostEqual(stats["hidden_align"], 0.0, places=5)
        loss.backward()
        self.assertTrue(torch.isfinite(s.grad).all())

    @unittest.skipUnless(
        importlib.util.find_spec("PIL") is not None and importlib.util.find_spec("rapidocr") is not None,
        "PIL/rapidocr required",
    )
    def test_full_100_cases_and_rapidocr_pipeline(self) -> None:
        test_all = build_hard_text_cases()
        mm_test, err = build_hard_multimodal_cases()
        self.assertIsNone(err)
        test_all.extend(mm_test)
        self.assertEqual(len(test_all), 100)
        self.assertEqual(sum(len(c["questions"]) for c in test_all), 228)

        tr, va = build_train_val_datasets(include_multimodal=True)
        test_ocr, tv_ocr, summary = run_ocr_on_splits(test_all, tr, va)
        self.assertEqual(summary["images"], 60)
        self.assertEqual(len(test_ocr), 18)
        tr_e = enrich_train_val_multimodal_with_ocr(tr, tv_ocr)
        va_e = enrich_train_val_multimodal_with_ocr(va, tv_ocr)
        assert_zero_leakage(tr_e, va_e, test_all)


if __name__ == "__main__":
    unittest.main()
