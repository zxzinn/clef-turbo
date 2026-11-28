"""Local CPU Minitron 3:1 pruning + Pure-PyTorch LoRA merge + Hugging Face model card generator."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import re
import shutil
import sys
from typing import Any

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
BENCH_DIR = ROOT / "benchmarks"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from clef_turbo.eval import MODEL_CATALOG
from clef_turbo.head import ClefTurboModel, FastJointSchemaHead, Fp32HeadBoundary
from clef_turbo.prune import prune_hybrid_groups
from clef_turbo.runtime import load_joint_module
from clef_turbo.train import max_logit_diff_py
from distill_minitron_24l_general import _make_parity_probe_cases


def merge_lora_tensors_into_backbone(
    backbone: torch.nn.Module,
    adapter_config: dict[str, Any],
    adapter_state: dict[str, torch.Tensor],
) -> int:
    """Merge PEFT LoRA A/B weights cleanly into base Linear weights in pure PyTorch (no peft needed)."""
    alpha = float(adapter_config["lora_alpha"])
    rank = int(adapter_config["r"])
    scaling = alpha / float(rank)

    # Group pairs: canonical module prefix -> {"A": tensor, "B": tensor}
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, ten in adapter_state.items():
        clean = key
        for pref in ("base_model.model.", "base_model."):
            if clean.startswith(pref):
                clean = clean[len(pref) :]
                break
        m = re.match(r"^(.*)\.lora_([AB])(?:\.default)?\.weight$", clean)
        if m is None:
            raise KeyError(f"Unrecognized adapter key format: {key}")
        mod_path, ab = m.group(1), m.group(2)
        pairs.setdefault(mod_path, {})[ab] = ten

    mod_map = dict(backbone.named_modules())
    merged_count = 0
    with torch.no_grad():
        for mod_path, ab_map in pairs.items():
            if "A" not in ab_map or "B" not in ab_map:
                raise KeyError(f"Incomplete LoRA pair for module {mod_path}: {list(ab_map)}")
            mod = mod_map.get(mod_path)
            if mod is None or not hasattr(mod, "weight"):
                raise KeyError(f"Module {mod_path!r} not found in pruned backbone")
            a = ab_map["A"].float()
            b = ab_map["B"].float()
            delta = (b @ a) * scaling
            if delta.shape != mod.weight.shape:
                raise ValueError(f"Shape mismatch on {mod_path}: delta {delta.shape} != weight {mod.weight.shape}")
            mod.weight.data.copy_((mod.weight.data.float() + delta).to(mod.weight.dtype))
            merged_count += 1
    return merged_count


def render_model_card(repo_id: str, metrics: dict[str, Any], merged_layers: int) -> str:
    prune_info = metrics["extract_and_prune"]["prune_info"]
    zs_val = metrics["extract_and_prune"]["zero_shot_general_val"]
    zs_real = metrics["extract_and_prune"].get("zero_shot_val_real_100")
    ev = metrics["eval_gen"]
    gv_bf16 = ev["general_val_bf16"]
    gv_fp8 = ev["general_val_fp8"]
    gr_bf16 = ev.get("general_val_real_100_bf16")
    gr_fp8 = ev.get("general_val_real_100_fp8")
    b100 = ev["zero_shot_100_bf16"]["v4_ocr_hybrid"]
    f100 = ev["zero_shot_100_fp8_v4"]
    fp8_mode = f100.get("fp8", {}).get("mode", "dynamic_per_row")
    gpu_name = metrics["setup"]["env_meta"]["gpu_name"]
    t_meta = metrics["distill_train_meta"]
    drop_groups = list(metrics["drop_groups"])
    n_groups_kept = merged_layers // 4
    params_b = prune_info["params_after"] / 1e9
    red_pct = round((9.41 - params_b) * 100.0 / 9.41, 2)
    train_n = metrics["setup"].get("corpus_meta", {}).get("train_count") or metrics["setup"].get("distill_train_count", 360)
    epochs_n = t_meta["epochs"]

    real_val_section = ""
    if zs_real and gr_bf16:
        real_val_section = f"""
### 2. Unseen Public Multi-Domain Benchmark (`{gr_bf16['total']}` Decisions across MultiNLI / SQuAD v2 / AG News / SciQ)

| Variant | Decision Agreement vs 9B Teacher | Mean KL vs 9B | Max Prob Diff |
| :--- | :---: | ---: | ---: |
| **Pruned {merged_layers}L Zero-Shot** | {zs_real['agreement_rate']*100:.2f}% ({zs_real['agreed']}/{zs_real['total']}) | {zs_real['mean_kl']} | {zs_real['max_prob_abs_diff']} |
| **Distilled {merged_layers}L BF16** | **{gr_bf16['agreement_rate']*100:.2f}% ({gr_bf16['agreed']}/{gr_bf16['total']})** | **{gr_bf16['mean_kl']}** | {gr_bf16['max_prob_abs_diff']} |
| **Distilled {merged_layers}L + `{fp8_mode}`** | **{gr_fp8['agreement_rate']*100:.2f}% ({gr_fp8['agreed']}/{gr_fp8['total']})** | **{gr_fp8['mean_kl']}** | {gr_fp8['max_prob_abs_diff']} |
"""

    ood_num = "3" if real_val_section else "2"
    return f"""---
license: apache-2.0
base_model:
  - Cloudflare/clef-flash
library_name: transformers
tags:
  - cloudflare-clef
  - qwen3_5
  - decision-model
  - pruning
  - minitron
  - distillation
  - systemone
language:
  - en
  - zh
---

# {repo_id}

A **{merged_layers}-layer (`{params_b:.2f}B` total parameters, `-{red_pct}%` vs `9.41B`)** hybrid-aware **Minitron `3:1` depth-pruned** and **general-domain distilled** derivative of [`Cloudflare/clef-flash`](https://huggingface.co/Cloudflare/clef-flash), produced with [`clef-turbo`](https://github.com/zxzinn/clef-turbo).

## Highlights

- **Exact `3:1` Hybrid Invariant**: Pruned decoder groups `{drop_groups}` -> **`{merged_layers}` decoder layers** (`{n_groups_kept}x [3x GatedDeltaNet + 1x FullAttention]`), preserving full `4096`-dim [`FastJointSchemaHead`](https://github.com/zxzinn/clef-turbo) compatibility.
- **Unlabeled General-Domain Distillation (Zero Benchmark Leakage)**: Distilled over `{epochs_n}` epochs (`{t_meta['total_train_tokens']:,}` tokens) across **`{train_n:,}` unlabeled multi-domain training records** (public MultiNLI, SQuAD v2, AG News, SciQ + multilingual accounting/security/routing/long-contract/OCR-multimodal cards across `noul`, `choice`, and `score`) using pure `9B` teacher logit KL + `4096`-dim hidden-state cosine alignment (`assert_zero_leakage` verified against held-out benchmarks).
- **Varlen FP8 + Hybrid Prefix Cache Ready**: Quantizing linear layers inside `language_model` to native per-row FP8 (`torchao`, SM89+) works at `batch>=1` via `clef-turbo` varlen packing (`cu_seqlens`), and shared system/policy prefixes reuse cached `GDN` recurrent/conv states + `FullAttention` KV via `HybridPrefixCache`.

## Verified Evaluation Metrics (Colab {gpu_name})

### 1. Held-Out Unseen General Domain (`60` cases across `noul` / `choice` / `score` / multimodal) — Teacher Agreement

| Variant | Decision Agreement vs 9B Teacher | Mean KL vs 9B | `noul` Agreement | `choice` Agreement | `score` Agreement | Max Prob Diff |
| :--- | :---: | ---: | :---: | :---: | :---: | ---: |
| **Pruned {merged_layers}L Zero-Shot** | {zs_val['agreement_rate']*100:.2f}% ({zs_val['agreed']}/{zs_val['total']}) | {zs_val['mean_kl']} | {zs_val['by_type']['noul']['agreed']}/{zs_val['by_type']['noul']['total']} | {zs_val['by_type']['choice']['agreed']}/{zs_val['by_type']['choice']['total']} | {zs_val['by_type']['score']['agreed']}/{zs_val['by_type']['score']['total']} | {zs_val['max_prob_abs_diff']} |
| **Distilled {merged_layers}L BF16** | **{gv_bf16['agreement_rate']*100:.2f}% ({gv_bf16['agreed']}/{gv_bf16['total']})** | **{gv_bf16['mean_kl']}** | {gv_bf16['by_type']['noul']['agreed']}/{gv_bf16['by_type']['noul']['total']} | {gv_bf16['by_type']['choice']['agreed']}/{gv_bf16['by_type']['choice']['total']} | {gv_bf16['by_type']['score']['agreed']}/{gv_bf16['by_type']['score']['total']} | {gv_bf16['max_prob_abs_diff']} |
| **Distilled {merged_layers}L + `{fp8_mode}` (`b=1`)** | **{gv_fp8['agreement_rate']*100:.2f}% ({gv_fp8['agreed']}/{gv_fp8['total']})** | **{gv_fp8['mean_kl']}** | {gv_fp8['by_type']['noul']['agreed']}/{gv_fp8['by_type']['noul']['total']} | {gv_fp8['by_type']['choice']['agreed']}/{gv_fp8['by_type']['choice']['total']} | {gv_fp8['by_type']['score']['agreed']}/{gv_fp8['by_type']['score']['total']} | {gv_fp8['max_prob_abs_diff']} |
{real_val_section}
### {ood_num}. Strictly Out-of-Domain `all_100` & `original_68` Benchmark (`v4_ocr_hybrid`, Zero Hard Labels Seen)

| Variant | VRAM (MiB) | `all_100` Exact (`decisions`) | `original_68` Exact (`decisions`) | ECE (`10bin`) |
| :--- | ---: | :---: | :---: | ---: |
| **Distilled {merged_layers}L BF16** | {ev['bf16_vram_mib']} | {b100['all_100']['exact']} (`{b100['all_100']['decisions']}`) | {b100['original_68']['exact']} (`{b100['original_68']['decisions']}`) | {b100['all_100']['ece_10bin']} |
| **Distilled {merged_layers}L + `{fp8_mode}` (`b=1`)** | **{f100['vram_mib']}** | {f100['all_100']['exact']} (`{f100['all_100']['decisions']}`) | {f100['original_68']['exact']} (`{f100['original_68']['decisions']}`) | {f100['all_100']['ece_10bin']} |

## Usage

### Drop-in via `clef-turbo` (Varlen FP8 + `HybridPrefixCache` + `FastJointSchemaHead`)

```bash
pip install "clef-turbo[all] @ git+https://github.com/zxzinn/clef-turbo.git"
```

```python
from clef_turbo import HybridPrefixCache, load_optimized_clef, systemone_batch

model, processor, meta = load_optimized_clef(
    "{repo_id}",
    fast_head=True,
    drop_lm_head_weights=True,  # frees unused 248k-vocab lm_head via LexicalOptionCache
    fp8=True,                   # SM89+ per-row FP8; systemone_batch auto-packs varlen batches!
    device="cuda",
)

resp = systemone_batch(
    model,
    processor,
    meta["joint_mod"],
    [
        {{
            "model": "{repo_id}",
            "state": {{"invoice": "INV-101", "subtotal": 1000, "tax": 50, "total": 1050}},
            "questions": {{"valid": {{"type": "noul", "instructions": "Does subtotal + tax match total?"}}}},
        }}
    ],
    pack_varlen=True,  # unpadded cu_seqlens packing eliminates FP8 multi-request NaN/flips
)[0]
```

### Stock `joint_schema_model.py` Loader (Zero Extra Dependencies)

Because the `{merged_layers}`-layer Qwen3.5 `config.json` and `joint_schema_model.py` follow the standard Clef contract, `load_clef_model("{repo_id}")` works out of the box.

## Attribution & License

Derivative of `Cloudflare/clef-flash` (`Apache-2.0`). Released under the **Apache License 2.0**.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge general Minitron LoRA weights locally and prepare HF folder.")
    parser.add_argument("--bundle-dir", required=True, help="Directory with adapter_config.json, adapter_model.safetensors, joint_head.safetensors, metrics.json")
    parser.add_argument("--base-cache", default="/tmp/clef-hf-base-cache", help="HuggingFace cache directory for Cloudflare/clef-flash")
    parser.add_argument("--out-dir", default="/tmp/clef-hf-release/clef-flash-minitron-24l", help="Output Hugging Face folder")
    parser.add_argument("--repo-id", default="zxzinn/clef-flash-minitron-24l", help="Target HF repo ID for model card")
    parser.add_argument("--max-parity-diff", type=float, default=0.15, help="Max allowed logit diff on CPU parity check")
    args = parser.parse_args()

    bundle_dir = Path(args.bundle_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    base_cache = Path(args.base_cache).resolve()
    base_cache.mkdir(parents=True, exist_ok=True)

    spec = MODEL_CATALOG["clef-flash"]
    print(f"[merge] Resolving base snapshot {spec['repo_id']}@{spec['revision']}...", flush=True)
    try:
        base_path = Path(
            snapshot_download(
                repo_id=str(spec["repo_id"]),
                revision=spec["revision"],
                cache_dir=str(base_cache),
                local_files_only=True,
            )
        )
    except Exception:
        base_path = Path(
            snapshot_download(
                repo_id=str(spec["repo_id"]),
                revision=spec["revision"],
                cache_dir=str(base_cache),
            )
        )

    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    drop_groups = list(metrics["drop_groups"])
    adapter_cfg = json.loads((bundle_dir / "adapter_config.json").read_text(encoding="utf-8"))
    adapter_state = load_file(str(bundle_dir / "adapter_model.safetensors"))

    print("[merge] Loading base BF16 model on CPU...", flush=True)
    backbone = Qwen3_5ForConditionalGeneration.from_pretrained(base_path, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    prune_stats = prune_hybrid_groups(backbone, drop_groups)
    print(f"[merge] Pruned 3:1 hybrid layers: {prune_stats['layers_before']} -> {prune_stats['layers_after']}", flush=True)

    merged_n = merge_lora_tensors_into_backbone(backbone, adapter_cfg, adapter_state)
    print(f"[merge] Merged {merged_n} LoRA linear modules in pure PyTorch.", flush=True)
    del adapter_state
    gc.collect()

    # CPU parity check against Colab CUDA BF16 probe logits
    head_cfg = json.loads((base_path / "joint_head_config.json").read_text(encoding="utf-8"))
    head = FastJointSchemaHead(**head_cfg)
    head.load_state_dict(load_file(str(bundle_dir / "joint_head.safetensors")), strict=True)
    head = head.to(device="cpu", dtype=torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(base_path)
    joint_mod = load_joint_module(base_path, "clef-minitron-24l")
    clef_cpu = ClefTurboModel(backbone, Fp32HeadBoundary(head)).eval()
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id or 0

    cpu_probe: dict[str, list[list[float]]] = {}
    with torch.inference_mode():
        for pc in _make_parity_probe_cases():
            req = {"model": args.repo_id, "state": pc["state"], "questions": pc["questions"]}
            enc = joint_mod.encode_record(tokenizer, req, max_length=4096)
            logits = clef_cpu(joint_mod.collate_records([enc], pad_id, torch.device("cpu")))[0]
            cpu_probe[pc["id"]] = [lg.float().tolist() for lg in logits]

    gpu_probe = metrics["eval_gen"]["parity_probe"]
    max_diff = max(max_logit_diff_py(gpu_probe[cid], cpu_probe[cid]) for cid in cpu_probe)
    print(f"[merge] CPU vs Colab CUDA BF16 parity max_abs_diff={max_diff}", flush=True)
    if max_diff > args.max_parity_diff:
        raise RuntimeError(f"Parity check failed: {max_diff} > {args.max_parity_diff}")

    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    backbone.config.use_cache = True
    backbone.save_pretrained(out_dir, max_shard_size="4GB")
    tokenizer.save_pretrained(out_dir)
    for fname in ("joint_head_config.json", "joint_schema_model.py", "processor_config.json", "chat_template.jinja"):
        src_f = base_path / fname
        if src_f.exists():
            shutil.copy2(src_f, out_dir / fname)
    shutil.copy2(bundle_dir / "joint_head.safetensors", out_dir / "joint_head.safetensors")
    shutil.copy2(ROOT / "LICENSE", out_dir / "LICENSE")
    shutil.copy2(bundle_dir / "metrics.json", out_dir / "distillation_metrics.json")
    (out_dir / "README.md").write_text(
        render_model_card(args.repo_id, metrics, prune_stats["layers_after"]),
        encoding="utf-8",
    )
    print(f"[merge] Saved complete Hugging Face model directory to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
