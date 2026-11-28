"""Runtime kernels (FLA / causal_conv1d / SDPA), native FP8 quantization, and optimized batched loader."""

from __future__ import annotations

import copy
import importlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

import torch
import torch.nn as nn

from .head import (
    ClefTurboModel,
    FastJointSchemaHead,
    Fp32HeadBoundary,
    LexicalOptionCache,
    TemperatureCalibrator,
    drop_lm_head,
)
from .varlen import has_fp8_weights, varlen_forward_clef

DEFAULT_FP8_EXCLUDE = (r"(^|\.)visual\.", r"(^|\.)lm_head$", r"(^|\.)mtp\.")


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return None


def probe_qwen35_kernels() -> dict[str, Any]:
    """Inspect active CUDA/Triton kernel availability for Qwen3.5 GatedDeltaNet + SDPA + torchao."""
    fla_spec = importlib.util.find_spec("fla")
    cc1d_spec = importlib.util.find_spec("causal_conv1d")
    torchao_ver = _pkg_version("torchao")

    fla_gdn_ok = False
    if fla_spec is not None:
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401

            fla_gdn_ok = True
        except Exception:
            fla_gdn_ok = False

    cc1d_fn_ok = False
    if cc1d_spec is not None:
        try:
            from causal_conv1d import causal_conv1d_fn  # noqa: F401

            cc1d_fn_ok = True
        except Exception:
            cc1d_fn_ok = False

    transformers_bound = {}
    if "transformers.models.qwen3_5.modeling_qwen3_5" in sys.modules:
        m = sys.modules["transformers.models.qwen3_5.modeling_qwen3_5"]
        for fn_name in ("chunk_gated_delta_rule", "causal_conv1d_fn", "torch_chunk_gated_delta_rule"):
            fn = getattr(m, fn_name, None)
            if fn is not None:
                transformers_bound[fn_name] = getattr(fn, "__module__", repr(fn))

    cuda_info: dict[str, Any] = {"cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        cuda_info.update({
            "device_name": torch.cuda.get_device_name(0),
            "sm": f"{major}{minor}",
            "fp8_hardware_supported": (major, minor) >= (8, 9),
            "flash_sdp_enabled": torch.backends.cuda.flash_sdp_enabled(),
            "mem_efficient_sdp_enabled": torch.backends.cuda.mem_efficient_sdp_enabled(),
        })

    return {
        "torch_version": torch.__version__,
        "fla_installed": fla_spec is not None,
        "fla_chunk_gdn_ready": fla_gdn_ok,
        "causal_conv1d_installed": cc1d_spec is not None,
        "causal_conv1d_fn_ready": cc1d_fn_ok,
        "torchao_version": torchao_ver,
        "transformers_bound": transformers_bound,
        **cuda_info,
    }


def _ver_tuple(ver_str: str) -> tuple[int, ...]:
    base = ver_str.split("+")[0]
    return tuple(int(m.group(0)) for p in base.split(".")[:3] if (m := re.match(r"^\d+", p)) is not None)


def install_runtime_kernels(
    *,
    install_fla: bool = True,
    install_causal_conv1d_binary: bool = True,
    ensure_modern_torchao: bool = True,
    allow_source_build: bool = False,
) -> dict[str, Any]:
    """Install fast pure-Triton FLA kernels, prebuilt causal-conv1d (if wheel exists), and torchao>=0.16."""
    actions: list[str] = []

    if ensure_modern_torchao:
        ver = _pkg_version("torchao")
        if ver is None or _ver_tuple(ver) < (0, 16, 0):
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "torchao>=0.16.0"])
            for key in [k for k in sys.modules if k == "torchao" or k.startswith("torchao.")]:
                sys.modules.pop(key, None)
            importlib.invalidate_caches()
            actions.append(f"upgraded_torchao_from_{ver}_to_{_pkg_version('torchao')}")

    if install_fla and importlib.util.find_spec("fla") is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "flash-linear-attention>=0.4.0"])
        importlib.invalidate_caches()
        actions.append(f"installed_fla_{_pkg_version('flash-linear-attention')}")

    if install_causal_conv1d_binary and importlib.util.find_spec("causal_conv1d") is None:
        try:
            cmd = [sys.executable, "-m", "pip", "install", "-q"]
            if not allow_source_build:
                cmd.append("--only-binary=:all:")
            cmd.append("causal-conv1d")
            subprocess.check_call(cmd)
            importlib.invalidate_caches()
            actions.append(f"installed_causal_conv1d_{_pkg_version('causal-conv1d')}")
        except Exception as exc:
            actions.append(f"skipped_causal_conv1d_no_wheel: {type(exc).__name__}")

    return {"actions": actions, "probe": probe_qwen35_kernels()}


def _fp8_filter_fn(
    exclude_patterns: tuple[str, ...],
    scope: str,
    stats: dict[str, int],
):
    def _fn(module: nn.Module, fqn: str) -> bool:
        if not isinstance(module, nn.Linear):
            return False
        if any(re.search(pat, fqn) for pat in exclude_patterns):
            stats["skipped_excluded"] += 1
            return False
        if scope and f"{scope}." not in f"{fqn}." and not fqn.startswith(scope):
            stats["skipped_scope"] += 1
            return False
        if module.in_features % 16 != 0 or module.out_features % 16 != 0:
            stats["skipped_alignment"] += 1
            return False
        stats["quantized"] += 1
        return True

    return _fn


def quantize_backbone_fp8(
    backbone: nn.Module,
    *,
    mode: str = "dynamic_per_row",
    exclude_patterns: tuple[str, ...] = DEFAULT_FP8_EXCLUDE,
    scope: str = "language_model",
) -> dict[str, Any]:
    """Quantize language_model Tensor-Core Linear projections to FP8 while keeping head/vision/lm_head untouched."""
    from torchao.quantization import (
        Float8DynamicActivationFloat8WeightConfig,
        Float8WeightOnlyConfig,
        quantize_,
    )

    per_row_cls = None
    try:
        from torchao.quantization import PerRow

        per_row_cls = PerRow
    except ImportError:
        try:
            from torchao.quantization.granularity import PerRow

            per_row_cls = PerRow
        except ImportError:
            per_row_cls = None

    hw_fp8_ok = True
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        hw_fp8_ok = (major, minor) >= (8, 9)

    chosen_mode = mode
    if not hw_fp8_ok or mode == "weight_only":
        cfg: Any = Float8WeightOnlyConfig()
        chosen_mode = "weight_only"
    elif mode == "dynamic_per_row" and per_row_cls is not None:
        try:
            cfg = Float8DynamicActivationFloat8WeightConfig(granularity=per_row_cls())
        except TypeError:
            cfg = Float8DynamicActivationFloat8WeightConfig()
            chosen_mode = "dynamic_per_tensor"
    else:
        cfg = Float8DynamicActivationFloat8WeightConfig()
        chosen_mode = "dynamic_per_tensor"

    vram_before = round(torch.cuda.memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    stats = {"quantized": 0, "skipped_scope": 0, "skipped_excluded": 0, "skipped_alignment": 0}
    quantize_(backbone, cfg, filter_fn=_fp8_filter_fn(exclude_patterns, scope, stats))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    vram_after = round(torch.cuda.memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0

    return {
        "mode": chosen_mode,
        "torchao_version": _pkg_version("torchao"),
        **stats,
        "vram_before_mib": vram_before,
        "vram_after_mib": vram_after,
    }


def load_joint_module(model_dir: str | Path, alias: str = "clef") -> Any:
    path = Path(model_dir)
    mod_name = f"clef_turbo_joint_{alias.replace('-', '_').replace('.', '_')}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, path / "joint_schema_model.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot locate joint_schema_model.py in {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_optimized_clef(
    model_id_or_path: str | Path,
    *,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    fast_head: bool = True,
    drop_lm_head_weights: bool = True,
    keep_cpu_fallback: bool = True,
    fp8: bool = False,
    fp8_mode: str = "dynamic_per_row",
    compile_backbone: bool = False,
    head_dtype: torch.dtype = torch.float32,
    backbone_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
) -> tuple[ClefTurboModel, Any, dict[str, Any]]:
    """Load any Clef release or fine-tuned folder with FastJointSchemaHead, LM-head offload, and optional FP8."""
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForImageTextToText, AutoProcessor, Qwen3_5ForConditionalGeneration

    local_path = Path(model_id_or_path)
    if not local_path.is_dir():
        dl_kwargs: dict[str, Any] = {}
        if revision:
            dl_kwargs["revision"] = revision
        if cache_dir:
            dl_kwargs["cache_dir"] = str(cache_dir)
        local_path = Path(snapshot_download(repo_id=str(model_id_or_path), **dl_kwargs))

    t0 = time.perf_counter()
    try:
        backbone = Qwen3_5ForConditionalGeneration.from_pretrained(
            local_path,
            dtype=backbone_dtype,
            low_cpu_mem_usage=True,
            device_map={"": device},
        )
    except Exception:
        backbone = AutoModelForImageTextToText.from_pretrained(
            local_path,
            dtype=backbone_dtype,
            low_cpu_mem_usage=True,
            device_map={"": device},
        )
    backbone.config.use_cache = False
    head_cfg = json.loads((local_path / "joint_head_config.json").read_text())

    if fast_head:
        inner_head: nn.Module = FastJointSchemaHead.from_pretrained(local_path, head_cfg, device=device, dtype=head_dtype)
    else:
        from safetensors.torch import load_file

        mod = load_joint_module(local_path, local_path.name)
        inner_head = mod.JointSchemaHead(**head_cfg)
        inner_head.load_state_dict(load_file(str(local_path / "joint_head.safetensors")), strict=True)
        inner_head = inner_head.to(device=device, dtype=head_dtype)

    fp32_head = Fp32HeadBoundary(inner_head) if head_dtype == torch.float32 else inner_head

    lexical_cache: LexicalOptionCache | None = None
    lm_drop_info: dict[str, Any] | None = None
    if drop_lm_head_weights:
        lexical_cache, lm_drop_info = drop_lm_head(
            backbone,
            keep_cpu_fallback=keep_cpu_fallback,
            target_device=device,
            cache_dtype=head_dtype,
        )

    fp8_info: dict[str, Any] | None = None
    if fp8:
        fp8_info = quantize_backbone_fp8(backbone, mode=fp8_mode)

    if compile_backbone and hasattr(torch, "compile"):
        backbone = torch.compile(backbone, mode="reduce-overhead")

    processor = AutoProcessor.from_pretrained(local_path)
    joint_mod = load_joint_module(local_path, local_path.name)
    clef = ClefTurboModel(backbone, fp32_head, lexical_cache=lexical_cache).eval()
    load_s = round(time.perf_counter() - t0, 2)

    meta = {
        "local_path": str(local_path),
        "load_s": load_s,
        "fast_head": fast_head,
        "drop_lm_head": lm_drop_info,
        "fp8": fp8_info,
        "compiled": compile_backbone,
        "joint_mod": joint_mod,
        "kernels": probe_qwen35_kernels(),
    }
    return clef, processor, meta


@torch.inference_mode()
def systemone_batch(
    model: Any,
    processor: Any,
    joint_mod: Any,
    requests: list[dict[str, Any]],
    *,
    max_length: int = 16384,
    max_image_pixels: int | None = None,
    calibrator: TemperatureCalibrator | None = None,
    pack_varlen: bool | None = None,
    prefix_cache: Any = None,
) -> list[dict[str, Any]]:
    """Run true batched (optionally varlen-packed or prefix-cached) SystemOne forward pass."""
    if not requests:
        return []

    encoded_records = []
    for idx, req in enumerate(requests):
        req_local = req
        if max_image_pixels is not None and req.get("images") and not req.get("media_kwargs"):
            req_local = copy.copy(req)
            req_local["media_kwargs"] = {"max_pixels": max_image_pixels}
        # Only pass processor if request carries images/videos to keep text batching crisp
        has_media = bool(req_local.get("images") or req_local.get("videos"))
        enc = joint_mod.encode_record(
            processor.tokenizer,
            req_local,
            max_length=max_length,
            processor=processor if has_media else None,
        )
        encoded_records.append(enc)

    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id or 0
    device = next(model.parameters()).device

    use_varlen = (
        len(encoded_records) > 1
        and (has_fp8_weights(model.language_model) if pack_varlen is None else bool(pack_varlen))
    )
    if prefix_cache is not None and len(encoded_records) == 1:
        batch_logits = [prefix_cache.forward_record(model, encoded_records[0], device=device)]
    elif prefix_cache is not None:
        # Prefix hits reuse cached conv/recurrent/KV states cleanly; remaining misses share varlen/padded batch
        results_slot: list[list[torch.Tensor] | None] = [None] * len(encoded_records)
        miss_indices: list[int] = []
        miss_encs: list[Any] = []
        for idx, enc in enumerate(encoded_records):
            if not enc.media and prefix_cache.match_prefix(tuple(int(x) for x in enc.input_ids)) is not None:
                results_slot[idx] = prefix_cache.forward_record(model, enc, device=device)
            else:
                miss_indices.append(idx)
                miss_encs.append(enc)
        if miss_encs:
            if len(miss_encs) > 1 and use_varlen:
                miss_logits = varlen_forward_clef(model, miss_encs, device=device)
            elif len(miss_encs) == 1:
                miss_logits = [prefix_cache.forward_record(model, miss_encs[0], device=device)]
            else:
                miss_logits = model(joint_mod.collate_records(miss_encs, pad_id, device))
            for idx, ml in zip(miss_indices, miss_logits):
                results_slot[idx] = ml
        batch_logits = [r for r in results_slot if r is not None]
    elif use_varlen:
        batch_logits = varlen_forward_clef(model, encoded_records, device=device)
    else:
        batch = joint_mod.collate_records(encoded_records, pad_id, device)
        batch_logits = model(batch)

    responses: list[dict[str, Any]] = []
    for req, enc, q_logits in zip(requests, encoded_records, batch_logits):
        questions = req["questions"]
        answers = {}
        for q, ql in zip(enc.questions, q_logits):
            ql_adj = calibrator.apply(ql, q.question_type) if calibrator is not None else ql.float()
            probs = dict(zip(q.option_ids, ql_adj.softmax(-1).tolist()))
            answers[q.question_id] = joint_mod.systemone_answer(questions[q.question_id], probs)
        responses.append({
            "model": req["model"],
            "answers": answers,
            "usage": {"input_tokens": len(enc.input_ids), "output_tokens": 0},
        })
    return responses
