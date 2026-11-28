"""clef-turbo: Low-level runtime, OCR precheck, pruning, calibration, and cascade optimizations for Clef."""

from __future__ import annotations

from .cascade import ConfidenceCascade, sweep_cascade_thresholds
from .head import (
    ClefTurboModel,
    FastEvidenceRoutingLayer,
    FastJointSchemaHead,
    Fp32EmbeddingSliceProxy,
    Fp32HeadBoundary,
    LexicalOptionCache,
    TemperatureCalibrator,
    drop_lm_head,
    upgrade_to_fast_head,
)
from .precheck import (
    build_ocr_precheck_payload,
    compute_image_sharpness,
    detect_black_occlusion_box,
    extract_invoice_fields_from_ocr,
    precheck_claim_json,
    run_rapidocr_on_image,
)
from .prune import (
    group_hybrid_layers,
    profile_group_sensitivity,
    prune_hybrid_groups,
)
from .runtime import (
    install_runtime_kernels,
    load_optimized_clef,
    probe_qwen35_kernels,
    quantize_backbone_fp8,
    systemone_batch,
)

__all__ = [
    "ClefTurboModel",
    "ConfidenceCascade",
    "FastEvidenceRoutingLayer",
    "FastJointSchemaHead",
    "Fp32EmbeddingSliceProxy",
    "Fp32HeadBoundary",
    "LexicalOptionCache",
    "TemperatureCalibrator",
    "build_ocr_precheck_payload",
    "compute_image_sharpness",
    "detect_black_occlusion_box",
    "drop_lm_head",
    "extract_invoice_fields_from_ocr",
    "group_hybrid_layers",
    "install_runtime_kernels",
    "load_optimized_clef",
    "precheck_claim_json",
    "probe_qwen35_kernels",
    "profile_group_sensitivity",
    "prune_hybrid_groups",
    "quantize_backbone_fp8",
    "run_rapidocr_on_image",
    "sweep_cascade_thresholds",
    "systemone_batch",
    "upgrade_to_fast_head",
]
