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
from .prefix_cache import (
    HybridPrefixCache,
    PrefixStateEntry,
    restore_hybrid_cache,
    snapshot_hybrid_cache,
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
from .server import ClefServingEngine, create_app
from .varlen import (
    build_block_diagonal_causal_mask,
    has_fp8_weights,
    patch_qwen35_varlen_kernels,
    varlen_forward_clef,
)

__all__ = [
    "ClefServingEngine",
    "ClefTurboModel",
    "ConfidenceCascade",
    "FastEvidenceRoutingLayer",
    "FastJointSchemaHead",
    "Fp32EmbeddingSliceProxy",
    "Fp32HeadBoundary",
    "HybridPrefixCache",
    "LexicalOptionCache",
    "PrefixStateEntry",
    "TemperatureCalibrator",
    "build_block_diagonal_causal_mask",
    "build_ocr_precheck_payload",
    "compute_image_sharpness",
    "create_app",
    "detect_black_occlusion_box",
    "drop_lm_head",
    "extract_invoice_fields_from_ocr",
    "group_hybrid_layers",
    "has_fp8_weights",
    "install_runtime_kernels",
    "load_optimized_clef",
    "patch_qwen35_varlen_kernels",
    "precheck_claim_json",
    "probe_qwen35_kernels",
    "profile_group_sensitivity",
    "prune_hybrid_groups",
    "quantize_backbone_fp8",
    "restore_hybrid_cache",
    "run_rapidocr_on_image",
    "snapshot_hybrid_cache",
    "sweep_cascade_thresholds",
    "systemone_batch",
    "upgrade_to_fast_head",
    "varlen_forward_clef",
]
