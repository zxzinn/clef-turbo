"""Production /v1/systemone HTTP server & engine (OCR prechecks, prefix cache, varlen FP8 batching, cascade)."""

from __future__ import annotations

import argparse
from collections import deque
import copy
import time
from typing import Any

from .cascade import ConfidenceCascade
from .eval import percentile
from .head import TemperatureCalibrator
from .precheck import build_ocr_precheck_payload, precheck_claim_json, run_rapidocr_on_image
from .prefix_cache import HybridPrefixCache
from .runtime import load_optimized_clef, systemone_batch


def _enrich_request_prechecks(
    req: dict[str, Any],
    *,
    mode: str,
    ocr_engine: Any = None,
) -> dict[str, Any]:
    if mode == "none":
        return req
    out = copy.copy(req)
    state = copy.deepcopy(req.get("state", {}))
    if isinstance(state, dict) and "deterministic_prechecks" not in state:
        has_claim_fields = any(k in state for k in ("subtotal", "tax", "total", "buyer_tax_id", "invoice_no", "vendor_country"))
        if has_claim_fields:
            state["deterministic_prechecks"] = precheck_claim_json(state)
    if mode == "ocr_hybrid" and ocr_engine is not None and req.get("images") and isinstance(state, dict):
        if "ocr_deterministic_prechecks" not in state:
            raw_ocr = run_rapidocr_on_image(ocr_engine, req["images"][0])
            state["ocr_deterministic_prechecks"] = build_ocr_precheck_payload(req["images"][0], raw_ocr)
    out["state"] = state
    return out


class ClefServingEngine:
    """Framework-agnostic Clef inference engine with cascade, varlen batching, prefix cache, and prechecks."""

    def __init__(
        self,
        strong_model: Any,
        strong_processor: Any,
        strong_joint_mod: Any,
        *,
        fast_model: Any = None,
        fast_processor: Any = None,
        fast_joint_mod: Any = None,
        strong_calibrator: TemperatureCalibrator | None = None,
        fast_calibrator: TemperatureCalibrator | None = None,
        cascade_tau: float = 0.85,
        prefix_cache: HybridPrefixCache | None = None,
        pack_varlen: bool | None = True,
        precheck_mode: str = "json",
        ocr_engine: Any = None,
        max_length: int = 16384,
    ) -> None:
        if precheck_mode not in ("none", "json", "ocr_hybrid"):
            raise ValueError(f"Unsupported precheck_mode: {precheck_mode!r}")
        self.strong_model = strong_model
        self.strong_processor = strong_processor
        self.strong_joint_mod = strong_joint_mod
        self.strong_calibrator = strong_calibrator

        self.fast_model = fast_model
        self.fast_processor = fast_processor or strong_processor
        self.fast_joint_mod = fast_joint_mod or strong_joint_mod
        self.fast_calibrator = fast_calibrator

        self.cascade = ConfidenceCascade(tau=cascade_tau) if fast_model is not None else None
        self.prefix_cache = prefix_cache
        self.pack_varlen = pack_varlen
        self.precheck_mode = precheck_mode
        self._ocr_engine = ocr_engine
        self.max_length = max_length

        self.requests_total = 0
        self.batch_requests_total = 0
        self.cascade_fast_accepted = 0
        self.cascade_escalated = 0
        self._latencies_ms: deque[float] = deque(maxlen=512)

    def _ensure_ocr_engine(self) -> Any:
        if self.precheck_mode != "ocr_hybrid":
            return None
        if self._ocr_engine is None:
            from rapidocr import RapidOCR

            self._ocr_engine = RapidOCR(params={"Global.log_level": "error"})
        return self._ocr_engine

    def register_prefix(self, text_prefix: str) -> dict[str, Any]:
        """Tokenize and snapshot a shared system/policy/document prefix into HybridPrefixCache."""
        if self.prefix_cache is None:
            self.prefix_cache = HybridPrefixCache()
        tok = self.strong_processor.tokenizer
        ids = tok.encode(text_prefix, add_special_tokens=False)
        entry = self.prefix_cache.register_prefix(self.strong_model, ids)
        return {
            "prefix_tokens": entry.prefix_len,
            "vram_mb": round(entry.vram_bytes / (1024 * 1024), 2),
            "cache": self.prefix_cache.stats(),
        }

    def infer_one(self, request: dict[str, Any]) -> dict[str, Any]:
        return self.infer_batch([request])[0]

    def infer_batch(self, requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not requests:
            return []
        t0 = time.perf_counter()
        ocr_eng = self._ensure_ocr_engine()
        reqs = [_enrich_request_prechecks(r, mode=self.precheck_mode, ocr_engine=ocr_eng) for r in requests]

        if len(reqs) > 1:
            self.batch_requests_total += 1
        self.requests_total += len(reqs)

        if self.cascade is None or self.fast_model is None:
            resps = systemone_batch(
                self.strong_model,
                self.strong_processor,
                self.strong_joint_mod,
                reqs,
                max_length=self.max_length,
                calibrator=self.strong_calibrator,
                pack_varlen=self.pack_varlen,
                prefix_cache=self.prefix_cache,
            )
        else:
            fast_resps = systemone_batch(
                self.fast_model,
                self.fast_processor,
                self.fast_joint_mod,
                reqs,
                max_length=self.max_length,
                calibrator=self.fast_calibrator,
                pack_varlen=self.pack_varlen,
            )
            esc_indices: list[int] = []
            esc_reqs: list[dict[str, Any]] = []
            resps: list[dict[str, Any] | None] = [None] * len(reqs)
            for idx, (req, f_resp) in enumerate(zip(reqs, fast_resps)):
                if self.cascade.min_record_confidence(f_resp) >= self.cascade.tau:
                    self.cascade_fast_accepted += 1
                    f_out = copy.copy(f_resp)
                    f_out["cascade"] = {"tier": "fast", "escalated": False}
                    resps[idx] = f_out
                else:
                    self.cascade_escalated += 1
                    esc_indices.append(idx)
                    esc_reqs.append(req)
            if esc_reqs:
                strong_resps = systemone_batch(
                    self.strong_model,
                    self.strong_processor,
                    self.strong_joint_mod,
                    esc_reqs,
                    max_length=self.max_length,
                    calibrator=self.strong_calibrator,
                    pack_varlen=self.pack_varlen,
                    prefix_cache=self.prefix_cache,
                )
                for idx, s_resp in zip(esc_indices, strong_resps):
                    s_out = copy.copy(s_resp)
                    s_out["cascade"] = {"tier": "strong", "escalated": True}
                    resps[idx] = s_out

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_req_ms = round(elapsed_ms / len(reqs), 2)
        for _ in reqs:
            self._latencies_ms.append(per_req_ms)
        return [r for r in resps if r is not None]

    def metrics(self) -> dict[str, Any]:
        lats = list(self._latencies_ms)
        return {
            "requests_total": self.requests_total,
            "batch_requests_total": self.batch_requests_total,
            "cascade_enabled": self.cascade is not None,
            "cascade_tau": self.cascade.tau if self.cascade is not None else None,
            "cascade_fast_accepted": self.cascade_fast_accepted,
            "cascade_escalated": self.cascade_escalated,
            "precheck_mode": self.precheck_mode,
            "pack_varlen": self.pack_varlen,
            "prefix_cache": self.prefix_cache.stats() if self.prefix_cache is not None else None,
            "latency_p50_ms": percentile(lats, 50),
            "latency_p95_ms": percentile(lats, 95),
        }


def create_app(engine: ClefServingEngine) -> Any:
    """Create FastAPI ASGI application exposing /healthz, /v1/metrics, /v1/systemone, and /v1/prefix/register."""
    try:
        from fastapi import Body, FastAPI
    except ImportError as exc:
        raise ImportError("FastAPI is required for create_app(). Install via `pip install \"clef-turbo[server]\"`.") from exc

    app = FastAPI(title="clef-turbo SystemOne Server", version="0.1.0")

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/metrics")
    def get_metrics() -> dict[str, Any]:
        return engine.metrics()

    @app.post("/v1/systemone")
    def post_systemone(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        return engine.infer_one(payload)

    @app.post("/v1/systemone/batch")
    def post_systemone_batch(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        reqs = list(payload.get("requests") or [])
        return {"responses": engine.infer_batch(reqs)}

    @app.post("/v1/prefix/register")
    def post_register_prefix(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        return engine.register_prefix(str(payload["prefix_text"]))

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Clef SystemOne models with clef-turbo optimizations.")
    parser.add_argument("--model", default="zxzinn/clef-flash-minitron-24l")
    parser.add_argument("--fast-model", default="")
    parser.add_argument("--fp8", action="store_true")
    parser.add_argument("--tau", type=float, default=0.85)
    parser.add_argument("--precheck-mode", default="json", choices=("none", "json", "ocr_hybrid"))
    parser.add_argument("--prefix-cache-entries", type=int, default=16)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    try:
        import uvicorn
    except ImportError as exc:
        raise ImportError("uvicorn is required to launch the server. Install `pip install \"clef-turbo[server]\"`.") from exc

    strong_model, strong_proc, strong_meta = load_optimized_clef(args.model, fp8=args.fp8)
    fast_model, fast_proc, fast_meta = (
        load_optimized_clef(args.fast_model, fp8=False) if args.fast_model else (None, None, None)
    )
    pcache = HybridPrefixCache(max_entries=args.prefix_cache_entries) if args.prefix_cache_entries > 0 else None
    engine = ClefServingEngine(
        strong_model,
        strong_proc,
        strong_meta["joint_mod"],
        fast_model=fast_model,
        fast_processor=fast_proc,
        fast_joint_mod=fast_meta["joint_mod"] if fast_meta else None,
        cascade_tau=args.tau,
        prefix_cache=pcache,
        pack_varlen=True,
        precheck_mode=args.precheck_mode,
    )
    uvicorn.run(create_app(engine), host=args.host, port=args.port)
