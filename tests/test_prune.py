"""Tests for hybrid 3:1 group detection, forward-bypass sensitivity hooks, and layer re-indexing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import unittest

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clef_turbo.prune import group_hybrid_layers, profile_group_sensitivity, prune_hybrid_groups  # noqa: E402


class _MockSub(nn.Module):
    def __init__(self, layer_idx: int, scale: float) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.proj = nn.Linear(8, 8, bias=False)
        nn.init.eye_(self.proj.weight)
        with torch.no_grad():
            self.proj.weight.mul_(scale)


class _MockDecoderLayer(nn.Module):
    def __init__(self, layer_idx: int, block_type: str, scale: float) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.block_type = block_type
        if block_type == "linear_attention":
            self.linear_attn = _MockSub(layer_idx, scale)
        else:
            self.self_attn = _MockSub(layer_idx, scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sub = self.linear_attn if self.block_type == "linear_attention" else self.self_attn
        return x + sub.proj(x)


class _MockTextCfg:
    def __init__(self, layer_types: list[str]) -> None:
        self.num_hidden_layers = len(layer_types)
        self.layer_types = list(layer_types)


class _MockBackbone(nn.Module):
    def __init__(self, layer_types: list[str], scales: list[float]) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"text_config": _MockTextCfg(layer_types)})()
        self.language_model = nn.Module()
        self.language_model.config = self.config.text_config
        self.language_model.layers = nn.ModuleList(
            [_MockDecoderLayer(i, lt, scales[i]) for i, lt in enumerate(layer_types)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.language_model.layers:
            x = layer(x)
        return x


class _MockClefModel(nn.Module):
    def __init__(self, bb: _MockBackbone) -> None:
        super().__init__()
        self.language_model = bb
        self.classifier = nn.Linear(8, 2)

    def forward(self, batch: dict[str, torch.Tensor]) -> list[list[torch.Tensor]]:
        h = self.language_model(batch["input_ids"].float())
        return [[self.classifier(h[:, 0])[0]]]


class PruneTests(unittest.TestCase):
    def test_group_hybrid_layers_and_prune_reindexing(self) -> None:
        lt = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 3
        groups = group_hybrid_layers(lt)
        self.assertEqual(groups, [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])

        with self.assertRaises(ValueError):
            group_hybrid_layers(["linear_attention"] * 4)

        bb = _MockBackbone(lt, [0.1] * 12)
        rep = prune_hybrid_groups(bb, [1])
        self.assertEqual(rep["layers_before"], 12)
        self.assertEqual(rep["layers_after"], 8)
        self.assertEqual(bb.config.text_config.num_hidden_layers, 8)
        self.assertEqual(bb.config.text_config.layer_types, ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2)
        for new_i, layer in enumerate(bb.language_model.layers):
            self.assertEqual(layer.layer_idx, new_i)
            sub = getattr(layer, "linear_attn", None) or getattr(layer, "self_attn")
            self.assertEqual(sub.layer_idx, new_i)

        y = bb(torch.ones(1, 4, 8))
        self.assertEqual(tuple(y.shape), (1, 4, 8))

    def test_profile_group_sensitivity_ranks_near_identity_group_lowest(self) -> None:
        lt = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 4
        # Group 1 has tiny weights (low KL impact), Group 2 has larger weights (high KL impact)
        scales = [0.2] * 4 + [0.001] * 4 + [0.5] * 4 + [0.2] * 4
        bb = _MockBackbone(lt, scales)
        clef = _MockClefModel(bb).eval()

        tok = type("Tok", (), {"pad_token_id": 0, "eos_token_id": 0})()
        proc = type("Proc", (), {"tokenizer": tok})()
        calib = [{"id": "c1", "state": {}, "questions": {"q": {"type": "noul"}}, "expected": {"q": "true"}}]
        prof = profile_group_sensitivity(
            clef,
            proc,
            lambda _t, _r, **_kw: "enc",
            lambda _e, _p, _d: {"input_ids": torch.ones(1, 2, 8)},
            calib,
        )
        self.assertEqual([r["group_index"] for r in prof], [1, 2])
        self.assertLess(prof[0]["mean_kl"], prof[1]["mean_kl"])


if __name__ == "__main__":
    unittest.main()
