"""Offline tests for ClefServingEngine (/v1/systemone engine, prechecks, prefix cache, cascade, metrics)."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clef_turbo.server import ClefServingEngine, create_app
from clef_turbo.varlen import _VARLEN_PATCHED


@dataclass(frozen=True)
class _FakeQ:
    question_id: str
    question_type: int
    question_span: tuple[int, int]
    option_spans: tuple[tuple[int, int], ...]
    option_ids: tuple[str, ...]


@dataclass(frozen=True)
class _FakeRec:
    input_ids: tuple[int, ...]
    questions: tuple[_FakeQ, ...]
    record_id: str
    media: dict | None = None


class _FakeTok:
    pad_token_id = 0
    eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) % 200 + 1 for c in text]


class _FakeProc:
    tokenizer = _FakeTok()


class _FakeJoint:
    @staticmethod
    def encode_record(tok: _FakeTok, req: dict, max_length: int = 16384, processor: object = None) -> _FakeRec:
        state_s = repr(req["state"])
        ids = tuple(tok.encode(state_s)[:120])
        qs = []
        for qid, q in req["questions"].items():
            opts = ("true", "false") if q["type"] == "noul" else tuple(q["criteria"].keys())
            qs.append(_FakeQ(qid, 0 if q["type"] == "noul" else 1, (1, 3), tuple((3 + i, 5 + i) for i in range(len(opts))), opts))
        return _FakeRec(ids, tuple(qs), "rec")

    @staticmethod
    def collate_records(records: list[_FakeRec], pad_id: int, device: torch.device) -> dict:
        max_l = max(len(r.input_ids) for r in records)
        ids = torch.zeros((len(records), max_l), dtype=torch.long)
        mask = torch.zeros((len(records), max_l), dtype=torch.long)
        for bi, r in enumerate(records):
            ids[bi, : len(r.input_ids)] = torch.tensor(r.input_ids)
            mask[bi, : len(r.input_ids)] = 1
        return {"input_ids": ids, "attention_mask": mask, "records": records, "media": {}}

    @staticmethod
    def systemone_answer(q: dict, probs: dict[str, float]) -> dict:
        if q["type"] == "noul":
            return {"type": "noul", "noul": round(probs["true"], 4)}
        ch = max(probs, key=probs.__getitem__)
        return {"type": "choice", "choice": ch, "confidence": round(probs[ch], 4), "probabilities": probs}


class _MockModel(torch.nn.Module):
    def __init__(self, logits_val: list[float]) -> None:
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))
        self.language_model = torch.nn.Linear(2, 2)
        self.logits_val = logits_val

    def forward(self, batch: dict) -> list[list[torch.Tensor]]:
        out = []
        for rec in batch["records"]:
            out.append([torch.tensor(self.logits_val[: len(q.option_ids)], dtype=torch.float32) for q in rec.questions])
        return out


class _PrefixMockCache:
    def __init__(self) -> None:
        self.hits = 0
        self.tokens_saved = 0

    def register_prefix(self, model: object, ids: list[int]) -> object:
        return type("_E", (), {"prefix_len": len(ids), "vram_bytes": 1024 * 1024})()

    def match_prefix(self, ids: tuple[int, ...]) -> object | None:
        return None

    def forward_record(self, model: _MockModel, enc: _FakeRec, device: object = None) -> list[torch.Tensor]:
        self.hits += 1
        self.tokens_saved += len(enc.input_ids) // 2
        return model({"records": [enc]})[0]

    def stats(self) -> dict:
        return {"entries": 1, "hits": self.hits, "misses": 0, "tokens_saved": self.tokens_saved, "total_vram_mb": 1.0}


class ServerTests(unittest.TestCase):
    def test_serving_engine_prechecks_cascade_batch_and_metrics(self) -> None:
        # Fast model returns high confidence on req0 (escalate=False via monkeypatched state/logits) or low conf on req1
        class _SelectiveFast(_MockModel):
            def forward(self, batch: dict) -> list[list[torch.Tensor]]:
                res = []
                for rec in batch["records"]:
                    # Check length/content proxy: req0 longer invoice valid -> high conf; req1 -> uncertain
                    lg = [5.0, -5.0] if len(rec.input_ids) > 55 else [0.1, 0.0]
                    res.append([torch.tensor(lg, dtype=torch.float32) for _ in rec.questions])
                return res

        fast_m = _SelectiveFast([0.0, 0.0])
        strong_m = _MockModel([-4.0, 4.0])
        pc = _PrefixMockCache()
        seen_prechecks: list[bool] = []
        orig_encode = _FakeJoint.encode_record

        class _InspectJoint(_FakeJoint):
            @staticmethod
            def encode_record(tok: _FakeTok, req: dict, max_length: int = 16384, processor: object = None) -> _FakeRec:
                seen_prechecks.append("deterministic_prechecks" in req["state"])
                return orig_encode(tok, req, max_length, processor)

        engine = ClefServingEngine(
            strong_m,
            _FakeProc(),
            _InspectJoint(),
            fast_model=fast_m,
            cascade_tau=0.90,
            prefix_cache=pc,  # type: ignore[arg-type]
            pack_varlen=False,
            precheck_mode="json",
        )
        reg = engine.register_prefix("Policy prefix text")
        self.assertEqual(reg["vram_mb"], 1.0)

        reqs = [
            {
                "model": "clef",
                "state": {"invoice_no": "INV-1", "subtotal": 1000, "tax": 50, "total": 1050, "extra": "x" * 40},
                "questions": {"ok": {"type": "noul", "instructions": "Valid?"}},
            },
            {
                "model": "clef",
                "state": {"note": "short"},
                "questions": {"ok": {"type": "noul", "instructions": "Valid?"}},
            },
        ]
        resps = engine.infer_batch(reqs)
        self.assertEqual(len(resps), 2)
        self.assertTrue(seen_prechecks[0])
        self.assertFalse(resps[0]["cascade"]["escalated"])
        self.assertTrue(resps[1]["cascade"]["escalated"])

        m = engine.metrics()
        self.assertEqual(m["requests_total"], 2)
        self.assertEqual(m["batch_requests_total"], 1)
        self.assertEqual(m["cascade_fast_accepted"], 1)
        self.assertEqual(m["cascade_escalated"], 1)
        self.assertEqual(m["prefix_cache"]["hits"], 1)

        if importlib.util.find_spec("fastapi") is None:
            with self.assertRaises(ImportError) as ctx:
                create_app(engine)
            self.assertIn("clef-turbo[server]", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
