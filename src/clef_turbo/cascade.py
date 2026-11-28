"""Calibrated confidence cascade & empirical Pareto frontier evaluator."""

from __future__ import annotations

import copy
import statistics
from typing import Any

from .eval import percentile, score_all_and_original68


class ConfidenceCascade:
    """Two-tier decision router: accept fast model when min question confidence >= tau, else escalate."""

    def __init__(self, tau: float = 0.90) -> None:
        self.tau = float(tau)

    @staticmethod
    def min_record_confidence(response: dict[str, Any]) -> float:
        answers = response.get("answers") or {}
        confs: list[float] = []
        for ans in answers.values():
            if ans.get("type") == "noul":
                p = float(ans["noul"])
                confs.append(max(p, 1.0 - p))
            elif "confidence" in ans:
                confs.append(float(ans["confidence"]))
            elif "probabilities" in ans:
                confs.append(max(float(v) for v in ans["probabilities"].values()))
        return min(confs) if confs else 0.0

    def combine_pair(
        self,
        fast_rec: dict[str, Any],
        strong_rec: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        if fast_rec.get("error"):
            combined = copy.deepcopy(strong_rec)
            combined["latency_ms"] = round(float(fast_rec.get("latency_ms", 0.0)) + float(strong_rec.get("latency_ms", 0.0)), 2)
            combined["escalated"] = True
            return combined, True

        min_conf = self.min_record_confidence(fast_rec["response"])
        if min_conf >= self.tau:
            combined = copy.deepcopy(fast_rec)
            combined["escalated"] = False
            combined["fast_min_conf"] = round(min_conf, 4)
            return combined, False

        combined = copy.deepcopy(strong_rec)
        combined["latency_ms"] = round(float(fast_rec.get("latency_ms", 0.0)) + float(strong_rec.get("latency_ms", 0.0)), 2)
        combined["escalated"] = True
        combined["fast_min_conf"] = round(min_conf, 4)
        return combined, True

    def combine_records(
        self,
        cases: list[dict[str, Any]],
        fast_records: list[dict[str, Any]],
        strong_records: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        fast_map = {r["id"]: r for r in fast_records}
        strong_map = {r["id"]: r for r in strong_records}
        out: list[dict[str, Any]] = []
        esc_count = 0
        for c in cases:
            cid = c["id"]
            rec, esc = self.combine_pair(fast_map[cid], strong_map[cid])
            out.append(rec)
            esc_count += int(esc)

        lats = [float(r["latency_ms"]) for r in out if not r.get("error")]
        return out, {
            "tau": self.tau,
            "total_cases": len(cases),
            "fast_accepted": len(cases) - esc_count,
            "escalated": esc_count,
            "fast_share": round((len(cases) - esc_count) / max(1, len(cases)), 4),
            "escalated_share": round(esc_count / max(1, len(cases)), 4),
            "blended_p50_ms": percentile(lats, 50),
            "blended_p95_ms": percentile(lats, 95),
            "blended_mean_ms": round(statistics.mean(lats), 1) if lats else None,
        }


def sweep_cascade_thresholds(
    cases: list[dict[str, Any]],
    fast_records: list[dict[str, Any]],
    strong_records: list[dict[str, Any]],
    *,
    thresholds: tuple[float, ...] = (0.70, 0.80, 0.85, 0.90, 0.95, 0.98),
    cu_per_hr: float = 0.0,
) -> list[dict[str, Any]]:
    """Compute full accuracy / calibration / blended latency Pareto curve across confidence thresholds."""
    curve: list[dict[str, Any]] = []
    for tau in thresholds:
        casc = ConfidenceCascade(tau=tau)
        blended, routing_stats = casc.combine_records(cases, fast_records, strong_records)
        scored = score_all_and_original68(cases, blended, cu_per_hr=cu_per_hr)
        ov100 = scored["all_100"]["overall"]
        ov68 = scored["original_68"]["overall"]
        mean_ms = routing_stats["blended_mean_ms"]
        rpcu = round((1000.0 / mean_ms) * 3600.0 / cu_per_hr, 0) if (mean_ms and mean_ms > 0 and cu_per_hr > 0) else None
        curve.append({
            **routing_stats,
            "blended_records_per_cu": rpcu,
            "all_100": {
                "case_exact_accuracy": ov100["case_exact_accuracy"],
                "decision_accuracy": ov100["decision_accuracy"],
                "ece_10bin": ov100["ece_10bin"],
                "noul_brier": ov100["noul_brier"],
                "choice_multiclass_brier": ov100["choice_multiclass_brier"],
            },
            "original_68": {
                "case_exact_accuracy": ov68["case_exact_accuracy"],
                "decision_accuracy": ov68["decision_accuracy"],
                "ece_10bin": ov68["ece_10bin"],
            },
        })
    return curve
