# clef-turbo

[English](README.md) | [繁體中文](README.zh-TW.md)

Low-level runtime optimization, native FP8 quantization, deterministic OCR/domain prechecks, hybrid-aware Minitron depth pruning (`3:1` GDN/FullAttention), Knowledge Distillation with hidden-state cosine alignment, and calibrated confidence cascading for **Cloudflare Clef** (`Cloudflare/clef-flash` 9B) and **FluidInference Clef** (`FluidInference/clef-vision-0.8b` 0.92B) SystemOne decision models (`Apache-2.0`).

---

## Architecture Overview

```mermaid
flowchart LR
    Req["SystemOne Request<br/>(STATE + Questions + Images)"] --> Pre["Stage 0 Prechecks<br/>RapidOCR + Pixel QC + Claim Rules"]
    Pre --> Gate{"ConfidenceCascade<br/>(Optional Fast Tier)"}
    Gate -->|"0.8B min(conf) >= tau"| FastOut["Accept 0.8B Decision"]
    Gate -->|"Escalate (< tau)"| Strong["Strong Tier (9B / Pruned 6.9B)"]
    Strong --> Bb["Qwen3.5 Hybrid Backbone<br/>3:1 GDN/FullAttn + FLA Triton + Opt. FP8<br/>(lm_head offloaded via LexicalOptionCache)"]
    Bb --> Head["FastJointSchemaHead (fp32 SDPA)<br/>Single-Norm Memory + Cross-Record Batching"]
    Head --> Cal["TemperatureCalibrator<br/>(temp_noul / temp_choice)"]
    Cal --> Out["Calibrated JSON Probabilities"]
    FastOut --> Out
```

### Core Engineering Contributions

1. **`FastJointSchemaHead` + `LexicalOptionCache` (`drop_lm_head`) (`src/clef_turbo/head.py`)**
   - Pre-normalizes backbone hidden states and computes memory projection once per forward pass instead of redundantly repeating LayerNorm inside inner routing loops.
   - Replaces stock Python-loop decoding with SDPA-backed routing (`F.scaled_dot_product_attention` / PyTorch MHA fast path) and cross-record padding masks (`_forward_batched`).
   - Offloads the unused `248,320`-vocab `lm_head` matrix (`1,940.0 MiB` freed on 9B, `485.0 MiB` freed on 0.8B) since Clef never samples vocabulary tokens, serving option-token lexical embeddings from a warm GPU `LexicalOptionCache` (`43` cached option spans, `2,705` hits / `43` misses across 100 cases).
2. **Low-Level Kernel Dispatch & Native Per-Row FP8 (`src/clef_turbo/runtime.py`)**
   - Zero-compile-dependency pure-Triton `flash-linear-attention` (`0.6.0`) GatedDeltaNet kernels (`chunk_gated_delta_rule`).
   - `torchao` (`0.18.0`) `Float8DynamicActivationFloat8WeightConfig(PerRow)` quantized across linear projections inside `language_model` with modulo-16 Tensor Core alignment guards while keeping `visual.*`, `lm_head`, `mtp.*`, and `FastJointSchemaHead` in high precision (`16,472.4 -> 9,879.8 MiB` on 9B; `13,192.8 -> 8,248.3 MiB` on pruned 24-layer).
3. **Hybrid-Aware Minitron `3:1` Depth Pruning (`src/clef_turbo/prune.py`)**
   - Groups Qwen3.5's `[3x linear_attention, 1x full_attention]` blocks (`4` layers per group) so depth pruning always preserves the `3:1` hybrid ratio and `4096`-dim `JointSchemaHead` compatibility.
   - Profiles per-group KL sensitivity via zero-modification forward residual bypass hooks, removes lowest-KL groups (`[6, 5]`, layers `20–27`, reducing total params `9.41B -> 7.68B`, `-18.38%`), and recovers accuracy via `CE + Brier + 9B Teacher Logit KD + Ref-KL + 4096-dim Hidden Cosine Alignment` (`train.py`).
4. **Deterministic Stage-0 Prechecks & Vision Unfreezing (`src/clef_turbo/precheck.py`, `src/clef_turbo/train.py`)**
   - CPU `RapidOCR 3.10.0` (`p50 = 396.8–399.6 ms`) + integral-image dark redaction box detector + Laplacian edge/contrast detector + exact subtotal/VAT/total invoice arithmetic verification (`precheck_claim_json`).
   - For `0.8B`, unfreezes `visual.merger.*` + the last `2` vision encoder blocks alongside `language_model` LoRA + `9B` teacher KD and `Ref-KL` replay anchoring.
5. **Calibrated Confidence Cascading (`src/clef_turbo/cascade.py`)**
   - Routes confident predictions on the fast `0.8B` tier (`min_q confidence >= tau`) away from `9B`, sweeping empirical accuracy/ECE/throughput Pareto frontiers.

---

## Verified Benchmark Results (NVIDIA L4 `22.03 GiB`, `SM89`)

> **Environment**: Google Colab NVIDIA L4 (`2.33 CU/hr`), `PyTorch 2.14.1+cu130`, `flash-linear-attention 0.6.0`, `torchao 0.18.0`, `RapidOCR 3.10.0`.
> **Datasets**: Held-out `all_100` (`100` cases / `228` decisions, including `original_68` = `68` cases / `152` decisions across 6 cohorts: adversarial security, fine-grained routing, RAG hallucination, Taiwan B2B domain policy, long-context needle, and multimodal invoice/contract PNGs). Separate leakage-verified `216` train / `30` val splits (`assert_zero_leakage`).

### 1. Track 1 — Runtime Kernels, `FastJointSchemaHead`, LM-Head Offload & Native FP8 (`v4_ocr_hybrid`)

| Stage | Model | VRAM Alloc / Peak (MiB) | `all_100` Exact (`decisions`) | `orig_68` Exact | Decision Flips vs Ref | Short `p50` (ms) | Multimodal `p50` (ms) | Long `p50` (ms) | Wall (`s`) / RPS (`100` cases) |
| :--- | :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| **S0** Stock BF16 (`b=1`) | 9B | 18,180.1 / 20,009.7 | 90/100 (`212/228`) | 65/68 | — | 235.9 | 863.1 | 2,907.5 | 65.07s (`-`) |
| **S0** Stock BF16 (`b=4`) | 9B | 18,180.1 / 20,009.7 | 90/100 (`212/228`) | 65/68 | — | 364.2 | 976.6 | 2,962.1 | 70.87s (`1.41`) |
| **S1** + FLA `0.6.0` (`b=1`) | 9B | 18,180.1 / 19,290.7 | 90/100 (`212/228`) | 65/68 | `0/228` (`0.0%`) | 198.2 | 696.8 | **2,179.2** (`-25%`) | **50.86s** (`-22%`) |
| **S2** + FastHead + `drop_lm_head` (`b=1`) | 9B | **16,472.4** / 18,412.4 | 90/100 (`212/228`) | 65/68 | `0/228` (`0.0%`) | 200.2 | 699.8 | 2,218.3 | 51.49s |
| **S2** + FastHead + `drop_lm_head` (`b=4`) | 9B | 16,472.4 / 18,412.4 | 90/100 (`212/228`) | 65/68 | — | 274.9 | 776.1 | 2,237.6 | **54.03s** (`1.85`) |
| **S2** + FastHead + `drop_lm_head` (`b=8`) | 9B | 16,472.4 / 18,412.4 | 90/100 (`212/228`) | 65/68 | — | 278.2 | 776.8 | 2,253.9 | 57.48s (`1.74`) |
| **S3** + Native FP8 Per-Row (`b=1`) | 9B | **9,879.8** (`-45.7%`) | 90/100 (`211/228`) | 65/68 | `1/228` (`0.44%`) | 238.0 | 695.7 | 2,678.8 | 57.04s |
| **S0** Stock BF16 (`b=1` -> `b=4`) | 0.8B | 1,768.5 / 3,212.2 | 23/100 (`106/228`) | 15/68 | — | 114.8 -> 76.5 | 190.9 -> 140.2 | 707.5 -> 768.6 | 19.44s -> 15.34s (`6.52`) |
| **S1** + FLA `0.6.0` (`b=1`) | 0.8B | 1,768.5 / 2,663.4 | 23/100 (`105/228`) | 15/68 | `2/228` (`0.88%`) | **70.9** (`-38%`) | **98.4** (`-48%`) | **377.5** (`-47%`) | **10.66s** (`1.82x`) |
| **S2** + FastHead + `drop_lm_head` (`b=4`) | 0.8B | 1,899.4 / 2,793.2 | 22/100 (`104/228`) | 15/68 | — | **45.8** | **91.8** | 508.3 | **9.69s (`10.32 rps`)** |
| **S3** + Native FP8 Per-Row (`b=1`) | 0.8B | **1,457.4** / 2,352.3 | 22/100 (`104/228`) | 15/68 | `2/228` (`0.88%`) | 176.9 | 207.4 | 502.7 | 21.53s |

**Low-level runtime findings observed in execution:**
- **`causal-conv1d` wheel availability**: PyPI had no prebuilt wheel for PyTorch `2.14.1+cu130` (`skipped_causal_conv1d_no_wheel`), whereas `flash-linear-attention 0.6.0` installed purely via Triton and sped up 9B long-context latency by `25.0%` (`2,907.5 -> 2,179.2 ms`) and 0.8B by `46.6%` (`707.5 -> 377.5 ms`).
- **Right-padded batching under dynamic FP8**: In `S2` BF16, `FastJointSchemaHead` keeps exact `90/100 (212/228)` accuracy across `batch=1`, `batch=4`, and `batch=8` while eliminating the `S0` `b=4` wall-time slowdown (`70.87s -> 54.03s` on 9B; `15.34s -> 9.69s` on 0.8B). In `S3` `torchao` FP8 (`PerRow`), **`batch=1` is rock-solid** (`90/100`, `1/228` flip vs BF16, `9,879.8 MiB` VRAM), whereas right-padded multi-record FP8 batches degrade (`40/100` on 9B `b=4`, `19/100` on 0.8B `b=4`) and should run at `batch_size=1` (or unpadded varlen packing).
- **`torch.compile` on FP8**: `torch.compile(mode="default", dynamic=True)` compiled cleanly (`status="ok"`) with `233.41 ms` vs `233.17 ms` eager mean on 9B short text (`2.8s` vs `2.8s`) and `175.61 ms` vs `177.51 ms` on 0.8B, confirming `fla` Triton + `_scaled_mm` already remove most Python dispatch overhead.

---

### 2. Tracks 2A / 2B / 2C — Fine-Tuning, Minitron `3:1` Pruning & Vision Unfreezing (`v4_ocr_hybrid` unless noted)

| Variant | Active Params / Layers | VRAM (MiB) | `all_100` Exact (`dec`) | `orig_68` Exact (`dec`) | ECE (`10bin`) | Brier (`noul` / `choice`) | Short `p50` (ms) | MM `p50` (ms) | Long `p50` (ms) | `ge_90` Cov / Err |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| **Base 9B** (`v1_baseline`) | 9.41B / 32L | 16,481.6 | 78/100 (`192/228`) | 58/68 (`138/152`) | 0.0347 | 0.1213 / 0.2441 | 226.6 | 563.5 | 2,437.4 | 51.8% / 6 |
| **Base 9B** (`v4_ocr_hybrid`) | 9.41B / 32L | 16,481.6 | 90/100 (`212/228`) | 65/68 (`147/152`) | 0.0646 | — | 225.0 | 760.0 | 2,367.9 | — |
| **Track 2A: 9B QLoRA + RefKL** (`v1`) | 9.41B / 32L | 16,483.2 | 86/100 (`208/228`) | 63/68 (`145/152`) | 0.0304 | 0.0615 / 0.1208 | — | — | — | 85.1% / 5 |
| **Track 2A: 9B QLoRA + RefKL** (`v4` cal) | 9.41B / 32L | 16,483.2 | **98/100 (`225/228`, 98.68%)** | **68/68 (`152/152`, 100%)** | **0.0137** | **0.0116 / 0.0337** | 221.5 | 721.1 | 2,332.0 | **98.7% / 3** |
| **Track 2A: 9B FT + Native FP8** (`v4` cal) | 9.41B / 32L | **9,899.7** | **97/100 (`224/228`, 98.25%)** | **68/68 (`152/152`, 100%)** | 0.0155 | — | 242.0 | 713.1 | 2,738.0 | — |
| **Track 2B: Minitron Zero-Shot** (`v4`) | **7.68B / 24L** | 13,184.5 | 87/100 (`209/228`) | 63/68 (`145/152`) | 0.1331 | 0.0632 / 0.2370 | 178.1 | 615.1 | 1,838.8 | 24.1% / 0 |
| **Track 2B: Minitron 24L Rec.** (`v4` cal) | **7.68B / 24L** | 13,183.7 | **97/100 (`223/228`, 97.81%)** | **68/68 (`152/152`, 100%)** | 0.0154 | 0.0198 / 0.0350 | **173.3** | **569.2** | **1,781.3** | 97.4% / 3 |
| **Track 2B: Minitron 24L + FP8** (`v4` cal) | **7.68B / 24L** | **8,248.3** | **97/100 (`223/228`, 97.81%)** | **68/68 (`152/152`, 100%)** | **0.0150** | — | 186.1 | 580.1 | 2,071.7 | — |
| **Base 0.8B** (`v4_ocr_hybrid`) | 0.92B / 24L | 1,899.4 | 22/100 (`104/228`) | 15/68 (`91/152`) | — | — | 68.2 | 95.7 | 405.4 | — |
| **Track 2C: 0.8B FT (Vis+KD)** (`v4` cal) | 0.92B / 24L | 1,899.4 | **65/100 (`184/228`, 80.70%)** | **48/68 (`127/152`, 83.55%)** | 0.0646 | — | **65.0** | **82.3** | **394.5** | 33.8% / 4 |

- **Multimodal Cohort (`hard_multimodal_doc`, 18 PNGs)**: `Base 9B v1` = `9/18` (`38/54`) -> **`9B FT v4` = `18/18` (`100%`)** -> **`Minitron 24L Rec. v4` = `18/18` (`100%`)**! On `0.8B`, unfreezing `visual.merger.*` + last `2` vision blocks jumped `hard_multimodal_doc` from `5/18` -> **`15/18`** (`104/228 -> 184/228` decisions overall)!
- **Minitron `24L + FP8`** cuts serving VRAM from `18,180.1 MiB` -> **`8,248.3 MiB` (`-54.6%`)** (fits on an `8.5+ GiB` GPU) while hitting **`68/68 (100%)`** and **`97/100 (97.81%)`**!

### 3. Minitron `3:1` Hybrid Group Sensitivity Profile (Track 2B, `30` val records / `70` questions)

| Group Index | Decoder Layer Indices | Pattern | `mean_kl` | `max_kl` | Flips (`70` q) | Action |
| :---: | :---: | :--- | ---: | ---: | :---: | :--- |
| `0` | `0, 1, 2, 3` | `3x GDN + 1x Attn` | — | — | — | Protected (`protect_first=1`) |
| **`6`** | **`24, 25, 26, 27`** | **`3x GDN + 1x Attn`** | **`0.003257`** | **`0.029875`** | **`1` (`1.43%`)** | **Pruned** |
| **`5`** | **`20, 21, 22, 23`** | **`3x GDN + 1x Attn`** | **`0.015100`** | **`0.129584`** | **`2` (`2.86%`)** | **Pruned** |
| `4` | `16, 17, 18, 19` | `3x GDN + 1x Attn` | `0.201491` | `0.544463` | `10` (`14.29%`) | Kept |
| `2` | `8, 9, 10, 11` | `3x GDN + 1x Attn` | `0.322443` | `1.754947` | `24` (`34.29%`) | Kept |
| `3` | `12, 13, 14, 15` | `3x GDN + 1x Attn` | `0.322943` | `2.614131` | `25` (`35.71%`) | Kept |
| `1` | `4, 5, 6, 7` | `3x GDN + 1x Attn` | `0.500391` | `1.856601` | `30` (`42.86%`) | Kept |
| `7` | `28, 29, 30, 31` | `3x GDN + 1x Attn` | — | — | — | Protected (`protect_last=1`) |

### 4. Confidence Cascade Pareto Frontier (`0.8B FT cal -> 9B FT cal`, `v4_ocr_hybrid`)

| Threshold `tau` | `0.8B` Fast Share | Escalated to `9B` | `all_100` Exact | `all_100` Decisions | `orig_68` Exact | `ECE` (`10bin`) | Blended Mean (`ms`) | Throughput (`rec/CU` @ L4) |
| :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `0.70` | **`40.0%`** (`40/100`) | `60.0%` | `97.0%` | `98.25%` | **`100.0%`** (`68/68`) | `0.0297` | **`465.6 ms`** | **`3,318`** (`+38.8%`) |
| `0.80` | `27.0%` (`27/100`) | `73.0%` | **`98.0%`** | **`98.68%`** | **`100.0%`** (`68/68`) | `0.0157` | `543.3 ms` | `2,844` |
| **`0.85`** | **`22.0%`** (`22/100`) | `78.0%` | **`98.0%`** | **`98.68%`** | **`100.0%`** (`68/68`) | **`0.0128`** | **`566.3 ms`** | **`2,728`** (`+14.1%`) |
| `0.90` | `10.0%` (`10/100`) | `90.0%` | `98.0%` | `98.68%` | `100.0%` | **`0.0095`** | `607.0 ms` | `2,545` |
| `0.95` | `3.0%` (`3/100`) | `97.0%` | `98.0%` | `98.68%` | `100.0%` | `0.0127` | `629.1 ms` | `2,456` |
| `0.98` (`9B`-only) | `0.0%` (`0/100`) | `100.0%` | `98.0%` | `98.68%` | `100.0%` | `0.0137` | `646.1 ms` | `2,391` |

---

## Pretrained Hugging Face Weights (`zxzinn/clef-flash-minitron-24l`)

A ready-to-run **`24`-layer (`7.68B` total parameters)** Hybrid-Aware Minitron `3:1` depth-pruned derivative of `Cloudflare/clef-flash` (`Apache-2.0`) distilled strictly on **unlabeled multi-domain teacher supervision** (`360` train / `60` unseen general validation across `noul`, `choice`, `score`, and multimodal PNGs — zero benchmark leakage):

- **Hugging Face Model**: [zxzinn/clef-flash-minitron-24l](https://huggingface.co/zxzinn/clef-flash-minitron-24l)
- **Measured on Colab `NVIDIA A100-SXM4-40GB`**:
  - **Unseen General Validation Teacher Agreement (`60` cases / `172` questions)**: improved from `95.93%` (`165/172`, `mean_kl=0.03337`) pruned zero-shot to **`97.67%` (`168/172`, `mean_kl=0.00306`, `choice=60/60`)** in BF16 and **`98.26%` (`169/172`, `mean_kl=0.00298`, `8,249.4 MiB` VRAM)** in native per-row FP8 (`b=1`).
  - **Strictly Out-of-Domain Zero-Shot Benchmark (`v4_ocr_hybrid`, zero benchmark labels seen)**: `all_100 = 87/100 (208/228)` and `original_68 = 63/68 (145/152)` in both BF16 (`13,183.7 MiB`, `ECE=0.0718`) and native FP8 (`8,249.4 MiB`, `ECE=0.0719`), cutting `ECE` nearly in half compared to unrecovered pruned zero-shot (`0.1331`).

---

## Installation & Quickstart

```bash
pip install -e ".[all]"
```

### Optimized Inference (`FastJointSchemaHead` + `drop_lm_head` + Optional Native FP8)

```python
import torch
from clef_turbo import load_optimized_clef, systemone_batch

model, processor, meta = load_optimized_clef(
    "Cloudflare/clef-flash",
    fast_head=True,
    drop_lm_head_weights=True,  # frees 1,940 MiB VRAM via LexicalOptionCache
    fp8=True,                   # ~9.88 GiB VRAM on SM89+ (use batch=1 on FP8)
    device="cuda",
)

responses = systemone_batch(
    model,
    processor,
    meta["joint_mod"],
    [
        {
            "model": "clef-flash",
            "state": {"invoice_no": "AB-88241905", "subtotal": 50000, "tax": 2500, "total": 52500},
            "questions": {
                "valid": {"type": "noul", "instructions": "Does subtotal + tax equal total?"}
            },
        }
    ],
)
```

### Stage-0 Deterministic Prechecks + Confidence Cascade + Hybrid Minitron Pruning

```python
from clef_turbo import (
    ConfidenceCascade,
    build_ocr_precheck_payload,
    precheck_claim_json,
    profile_group_sensitivity,
    prune_hybrid_groups,
    run_rapidocr_on_image,
)

# 1. Deterministic Taiwan B2B JSON + OCR precheck
json_checks = precheck_claim_json(state_dict)
# ocr_raw = run_rapidocr_on_image(rapidocr_engine, pil_image)
# ocr_checks = build_ocr_precheck_payload(pil_image, ocr_raw)

# 2. Hybrid-aware Minitron 3:1 sensitivity + depth pruning (e.g., 32 -> 24 layers)
sensitivity = profile_group_sensitivity(
    model, processor, meta["joint_mod"].encode_record, meta["joint_mod"].collate_records, val_cases
)
prune_stats = prune_hybrid_groups(model.language_model, [sensitivity[0]["group_index"], sensitivity[1]["group_index"]])

# 3. Confidence cascading between 0.8B fast model and 9B strong model
cascade = ConfidenceCascade(tau=0.85)
blended_records, routing_summary = cascade.combine_records(cases, fast_records, strong_records)
```

---

## Reproducing Benchmarks & Running Tests

```bash
# Offline test suite (head parity, LM-head offload, Minitron pruning, FP8 filters, Cascade, RapidOCR)
python -m unittest discover -s tests -v

# Modular benchmark scripts (run on CUDA GPU)
python benchmarks/run_track1_runtime.py
python benchmarks/run_track2ac_ft_cascade.py
python benchmarks/run_track2b_minitron_prune.py

# General-purpose unlabeled distillation + local CPU LoRA merge for Hugging Face release
python benchmarks/distill_minitron_24l_general.py
python benchmarks/merge_and_prepare_hf.py --bundle-dir /tmp/clef-adapter-bundle --out-dir /tmp/clef-hf-release/clef-flash-minitron-24l

# Or bundle into a single standalone Colab runner script
python benchmarks/pack_for_colab.py --script benchmarks/run_track1_runtime.py --out /tmp/packed_track1.py
```

Raw result payloads from our Colab GPU runs are archived in [`benchmarks/results/`](benchmarks/results/).

## License

Released under the [Apache License 2.0](LICENSE).
