# clef-turbo

[English](README.md) | [繁體中文](README.zh-TW.md)

Low-level runtime optimization, unpadded varlen FP8 batching, hybrid GatedDeltaNet + FullAttention prefix state caching, `/v1/systemone` FastAPI serving, deterministic OCR/domain prechecks, hybrid-aware Minitron depth pruning (`3:1` GDN/FullAttention), scaled unlabeled multi-domain distillation (`3,200` examples), and calibrated confidence cascading for **Cloudflare Clef** (`Cloudflare/clef-flash` 9B) and **FluidInference Clef** (`FluidInference/clef-vision-0.8b` 0.92B) SystemOne decision models (`Apache-2.0`).

---

## Architecture Overview

```mermaid
flowchart LR
    Req["POST /v1/systemone(/batch)<br/>ClefServingEngine"] --> Pre["Stage 0 Prechecks<br/>RapidOCR + Pixel QC + Claim Rules"]
    Pre --> Gate{"ConfidenceCascade<br/>(Optional Fast Tier)"}
    Gate -->|"0.8B min(conf) >= tau"| FastOut["Accept 0.8B Decision"]
    Gate -->|"Escalate (< tau)"| Pfx["HybridPrefixCache<br/>O(1) GDN + FullAttn KV Snapshot"]
    Pfx -->|"Prefix Hit"| Suffix["Suffix-Only Prefill<br/>(up to 9.05x faster)"]
    Pfx -->|"Miss / Batched"| Varlen["Varlen Unpadded Packing [1, T]<br/>cu_seqlens + Boundary Conv1d Fix"]
    Varlen --> Bb["Qwen3.5 Hybrid Backbone<br/>FLA 0.6.0 Triton + Opt. SM89 FP8<br/>(lm_head offloaded via LexicalOptionCache)"]
    Suffix --> Head["FastJointSchemaHead (fp32 SDPA)<br/>Single-Norm Memory + Cross-Record Batching"]
    Bb --> Head
    Head --> Cal["TemperatureCalibrator<br/>(temp_noul / temp_choice)"]
    Cal --> Out["Calibrated JSON Probabilities"]
    FastOut --> Out
```

### Core Engineering Contributions

1. **`FastJointSchemaHead` + `LexicalOptionCache` (`drop_lm_head`) ([`src/clef_turbo/head.py`](src/clef_turbo/head.py))**
   - Pre-normalizes backbone hidden states and computes memory projection once per forward pass instead of redundantly repeating LayerNorm inside inner routing loops.
   - Replaces stock Python-loop decoding with SDPA-backed routing (`F.scaled_dot_product_attention` / PyTorch MHA fast path) and cross-record padding masks (`_forward_batched`).
   - Offloads the unused `248,320`-vocab `lm_head` matrix (`1,940.0 MiB` freed on 9B, `485.0 MiB` freed on 0.8B) since Clef never samples vocabulary tokens, serving option-token lexical embeddings from a warm GPU `LexicalOptionCache` (`43` cached option spans, `2,705` hits / `43` misses across 100 cases).
2. **Varlen Unpadded Packing & FP8 Batched Scaling Fix ([`src/clef_turbo/varlen.py`](src/clef_turbo/varlen.py), [`src/clef_turbo/runtime.py`](src/clef_turbo/runtime.py))**
   - Diagnosed and fixed the multi-request `torchao` per-row FP8 breakdown (`40/100`, `527` non-finite logits/probabilities under right padding vs `0` non-finite when equal-length unpadded): right-padding zeros (`apply_mask_to_padding_states`) corrupt `dynamic_per_row` FP8 activation scales (`NaN`/`Inf`).
   - Eliminates padding completely by packing heterogeneous text + multimodal requests into `[1, T]` with explicit `cu_seqlens` segment boundaries, recomputing boundary overlap (`kernel_size - 1`) for `causal_conv1d_fn`, forwarding `cu_seqlens` to FLA Triton `chunk_gated_delta_rule` (or segment slicing on PyTorch fallback), constructing `[1, 1, T, T]` block-diagonal causal masks for `FullAttention`, and assembling concatenated 3D mRoPE positions. Restores `90/100` (`65/68`) on 9B FP8 at `b=4` (`1/228` flips) and `b=8` (`0/228` flips, `0` non-finite).
3. **Hybrid GatedDeltaNet + FullAttention Prefix State Caching ([`src/clef_turbo/prefix_cache.py`](src/clef_turbo/prefix_cache.py))**
   - Snapshots & deep-clones shared system/policy prefix states (`DynamicCache`: **constant `O(1)` GDN conv/recurrent state** = `49.50 MB` on 9B / `37.12 MB` on 24L regardless of prefix length `P`, plus `FullAttention` KV cache and prefix hidden states) via `HybridPrefixCache`.
   - Suffix-only passes compute strictly the incremental suffix tokens using an explicit `[1, 1, S, P + S]` causal mask (`build_suffix_causal_mask`), achieving **`3.05x–9.05x` latency speedup** across `P = 1,019–4,113` tokens with `0/40` decision flips in BF16.
4. **Production `/v1/systemone` Engine & FastAPI Server ([`src/clef_turbo/server.py`](src/clef_turbo/server.py))**
   - Combines Stage-0 deterministic OCR/claim prechecks, `HybridPrefixCache`, auto-varlen FP8 batching, optional `ConfidenceCascade`, `/healthz`, `/v1/metrics`, `/v1/systemone`, `/v1/systemone/batch`, and `/v1/prefix/register` under the `clef-turbo-serve` CLI.
5. **Hybrid-Aware Minitron `3:1` Depth Pruning & Scaled Distillation ([`src/clef_turbo/prune.py`](src/clef_turbo/prune.py), [`src/clef_turbo/train.py`](src/clef_turbo/train.py))**
   - Groups Qwen3.5's `[3x linear_attention, 1x full_attention]` blocks (`4` layers per group) so depth pruning always preserves the `3:1` hybrid ratio and `4096`-dim `JointSchemaHead` compatibility.
   - Profiles per-group KL sensitivity via forward residual bypass hooks (`32L -> 24L` removing lowest-KL groups `[5, 6]`, layers `20–27`, `-18.38%` params; plus deeper `24L -> 20L` Pareto curve profiling group `[3]`) and distills on `3,200` zero-leakage multi-domain examples via pure `9B` teacher KL (`T=2.0 + T=1.0`) + `4096`-dim hidden cosine alignment.
6. **Deterministic Stage-0 Prechecks, Vision Unfreezing & Confidence Cascade ([`src/clef_turbo/precheck.py`](src/clef_turbo/precheck.py), [`src/clef_turbo/cascade.py`](src/clef_turbo/cascade.py))**
   - CPU `RapidOCR 3.10.0` (`p50 = 396.8–401.0 ms`) + integral-image dark redaction box detector + Laplacian sharpness/contrast detector + exact invoice arithmetic verification (`precheck_claim_json`), plus `ConfidenceCascade` (`0.8B -> 9B`).

---

## Verified Benchmark Results (Colab NVIDIA L4 `22.03 GiB`, `SM89`)

> **Environment**: Google Colab NVIDIA L4 (`2.33 CU/hr`, `SM 89`), `PyTorch 2.14.1+cu130`, `flash-linear-attention 0.6.0`, `torchao 0.18.0`, `RapidOCR 3.10.0`. G4 Blackwell / A100 runs are explicitly labeled where noted.
> **Evaluation Benchmark**: Held-out `all_100` (`100` cases / `228` decisions, including `original_68` = `68` cases / `152` decisions across 6 cohorts: adversarial security, fine-grained routing, RAG hallucination, Taiwan B2B domain policy, long-context needle, and multimodal invoice/contract PNGs). All training splits pass strict `assert_zero_leakage`.

### 1. Track 1 — Runtime Kernels, `FastJointSchemaHead`, LM-Head Offload & Native FP8 (`v4_ocr_hybrid`)

| Stage | Model | VRAM Alloc / Peak (MiB) | `all_100` Exact (`decisions`) | `orig_68` Exact | Decision Flips vs Ref | Short `p50` (ms) | Multimodal `p50` (ms) | Long `p50` (ms) | Wall (`s`) / RPS (`100` cases) |
| :--- | :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| **S0** Stock BF16 (`b=1`) | 9B | 18,180.1 / 20,009.7 | 90/100 (`212/228`) | 65/68 | — | 235.9 | 863.1 | 2,907.5 | 65.07s (`-`) |
| **S0** Stock BF16 (`b=4`) | 9B | 18,180.1 / 20,009.7 | 90/100 (`212/228`) | 65/68 | — | 364.2 | 976.6 | 2,962.1 | 70.87s (`1.41`) |
| **S1** + FLA `0.6.0` (`b=1`) | 9B | 18,180.1 / 19,290.7 | 90/100 (`212/228`) | 65/68 | `0/228` (`0.0%`) | 198.2 | 696.8 | **2,179.2** (`-25%`) | **50.86s** (`-22%`) |
| **S2** + FastHead + `drop_lm_head` (`b=1`) | 9B | **16,472.4** / 18,412.4 | 90/100 (`212/228`) | 65/68 | `0/228` (`0.0%`) | 200.2 | 699.8 | 2,218.3 | 51.49s |
| **S2** + FastHead + `drop_lm_head` (`b=4`) | 9B | 16,472.4 / 18,412.4 | 90/100 (`212/228`) | 65/68 | — | 274.9 | 776.1 | 2,237.6 | **54.03s** (`1.85`) |
| **S3** + Native FP8 Per-Row (`b=1`) | 9B | **9,879.8** (`-45.7%`) | 90/100 (`211/228`) | 65/68 | `1/228` (`0.44%`) | 238.0 | 695.7 | 2,678.8 | 57.04s |
| **S1** + FLA `0.6.0` (`b=1`) | 0.8B | 1,768.5 / 2,663.4 | 23/100 (`105/228`) | 15/68 | `2/228` (`0.88%`) | 70.9 | 98.4 | **377.5** (`-47%`) | 10.66s (`1.82x`) |
| **S2** + FastHead + `drop_lm_head` (`b=4`) | 0.8B | 1,899.4 / 2,793.2 | 22/100 (`104/228`) | 15/68 | — | **45.8** | **91.8** | 508.3 | **9.69s (`10.32 rps`)** |
| **S3** + Native FP8 Per-Row (`b=1`) | 0.8B | **1,457.4** / 2,352.3 | 22/100 (`104/228`) | 15/68 | `2/228` (`0.88%`) | 176.9 | 207.4 | 502.7 | 21.53s |

### 2. Phase 1 — FP8 Multi-Request Root-Cause Isolation & Varlen Packing Fix (NVIDIA L4 `SM89`)

#### 4-Way Diagnostic on `16` Text Cases (`32` Decisions)

| Condition | 9B FP8 Exact (`decisions`) | 9B Flips vs `b=1` / Non-Finite | `24L` v1 FP8 Exact (`decisions`) | `24L` v1 Flips / Non-Finite | Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`fp8_b1_ref`** | `16/16` (`32/32`) | `0` / **`0`** | `14/16` (`30/32`) | `0` / **`0`** | Clean FP8 reference |
| **`equal_len_clone_unpadded_b4`** (`[4, L]`, mask all-`1`) | **`16/16`** (`32/32`) | `0/32` / **`0`** | **`14/16`** (`30/32`) | `0/32` / **`0`** | 3D `[4, L, D]` without padding is **exact** |
| **`right_padded_b4`** (`pack_varlen=False`) | `6/16` (`20/32`) | `17/32` (`53.1%`) / **`57`** | `6/16` (`20/32`) | `15/32` (`46.9%`) / **`57`** | Zero-padded rows corrupt `dynamic_per_row` scales (`NaN`/`Inf`) |
| **`varlen_packed_b4`** (`[1, T] cu_seqlens`) | **`16/16`** (`32/32`) | `0/32` (`max Δp=0.028`) / **`0`** | **`14/16`** (`30/32`) | `0/32` (`max Δp=0.024`) / **`0`** | Eliminating padding restores exact parity |

#### Full `all_100` (`v4_ocr_hybrid`, `228` Decisions, `0` Batch Fallbacks)

| Model | Mode | Peak VRAM (MiB) | `all_100` Exact (`decisions`) | `orig_68` Exact | Flips vs `b=1` | Non-Finite Probs | Wall (`s`) | RPS / `rec/CU` @ L4 |
| :--- | :--- | ---: | :---: | :---: | :---: | ---: | ---: | :---: |
| **9B (`Cloudflare/clef-flash`)** | `fp8_b1` | 11,127.7 | 90/100 (`212/228`) | 65/68 | — | `0` | 69.47s | `1.44` / `2,224.1` |
| **9B (`Cloudflare/clef-flash`)** | `fp8_padded_b4` | 12,435.5 | 40/100 (`131/228`) | 27/68 | `91/228` (`39.9%`) | **`527`** | 88.97s | `1.12` / `1,736.6` |
| **9B (`Cloudflare/clef-flash`)** | **`fp8_varlen_b4`** | 12,502.9 | **90/100 (`213/228`)** | **65/68** | **`1/228` (`0.44%`)** | **`0`** | **68.95s** | **`1.45` / `2,240.8`** |
| **9B (`Cloudflare/clef-flash`)** | **`fp8_varlen_b8`** | 12,874.8 | **90/100 (`212/228`)** | **65/68** | **`0/228` (`0.00%`)** | **`0`** | 84.74s | `1.18` / `1,823.3` |
| **24L v2 (`minitron-24l` HF)** | `bf16_b1` | 14,005.0 | **90/100 (`212/228`)** | **65/68** | — | `0` | 52.53s | `1.90` / `2,941.3` |
| **24L v2 (`minitron-24l` HF)** | **`fp8_b1`** | **9,476.3** (`8,237.2` alloc) | **90/100 (`210/228`)** | **65/68** | `2/228` (vs BF16) | **`0`** | **45.37s** | **`2.20` / `3,405.5`** |
| **24L v2 (`minitron-24l` HF)** | **`fp8_varlen_b4`** | 10,850.8 | **90/100 (`211/228`)** | **65/68** | **`1/228` (vs FP8/BF16)** | **`0`** | 75.74s | `1.32` / `2,040.0` |

### 3. Phase 1 — `HybridPrefixCache` (GDN + FullAttn KV Prefix State Caching, NVIDIA L4 `SM89`)

Evaluated across `20` unique claims (`S ~ 268.1` suffix tokens each, `40` decisions) sharing a policy prefix of `P` tokens:

| Model / Precision | Shared Prefix `P` | Uncached Mean (ms) | Cached Mean (ms) | Suffix Speedup | E2E Incl. Register | Flips (`40` q) / `max Δp` | Prefix Cache VRAM (`GDN` / `Attn KV` / `Hidden`) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :--- |
| **24L BF16** | `1,019` | `371.88` | `121.75` | **`3.05x`** | `2.75x` | `0/40` (`0.0087`) | `68.97 MB` (`37.12` / `23.88` / `7.96 MB`) |
| **24L BF16** | `2,056` | `689.55` | `136.69` | **`5.04x`** | `4.15x` | `0/40` (`0.0100`) | `101.38 MB` (**`37.12` fixed** / `48.19` / `16.06 MB`) |
| **24L BF16** | `4,113` | `1,320.52` | `154.43` | **`8.55x`** | **`6.14x`** | `0/40` (`0.0073`) | `165.66 MB` (**`37.12` fixed** / `96.40` / `32.13 MB`) |
| **24L FP8** | `4,113` | `1,538.21` | `212.47` | **`7.24x`** | `5.45x` | `1/40` (`0.0219`) | `165.66 MB` (`37.12` / `96.40` / `32.13 MB`) |
| **9B BF16** | `1,019` | `489.10` | `159.26` | **`3.07x`** | `2.76x` | `0/40` (`0.0082`) | `89.30 MB` (`49.50` / `31.84` / `7.96 MB`) |
| **9B BF16** | `2,056` | `905.78` | `172.00` | **`5.27x`** | `4.29x` | `0/40` (`0.0206`) | `129.81 MB` (`49.50` / `64.25` / `16.06 MB`) |
| **9B BF16** | `4,113` | `1,728.49` | **`191.03`** | **`9.05x`** | **`6.37x`** | **`0/40`** (`0.0185`) | `210.16 MB` (`49.50` / `128.53` / `32.13 MB`) |

### 4. Phase 2 — Minitron `3:1` Compression Pareto Curve (`32L -> 24L v2 -> 20L -> 0.8B`) & Domain FT

| Variant | Active Params / Layers (Dropped Groups) | VRAM (MiB) | `val_v1_60` Teacher Agr. | `val_real_100` Teacher Agr. | `all_100` `v4` (`decisions`) | `orig_68` `v4` | Notes & Hardware |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: | :--- |
| **Base 9B** (`v1_baseline` -> `v4`) | `9.41B` / `32L` (`-`) | `16,481.6` | `100%` (ref) | `100%` (ref) | `78/100` -> `90/100` (`212/228`) | `58` -> `65/68` | Unpruned teacher (`L4`) |
| **Track 2A: 9B QLoRA + RefKL** (`v4` cal) | `9.41B` / `32L` (`-`) | `9,899.7` FP8 | — | — | **`98/100`** BF16 / **`97/100`** FP8 | **`68/68` (`100%`)** | Task fine-tuned (`L4`) |
| **24L Zero-Shot Pruned** | `7.68B` / `24L` (`[5, 6]`) | `13,184.5` BF16 | `95.93%`–`96.51%` | `96.33%`–`96.67%` | `87/100` (`209/228`) | `63/68` | `ECE = 0.1331` unrecovered |
| **HF `minitron-24l` v1** (`360`-ex KD) | `7.68B` / `24L` (`[5, 6]`) | `8,249.4` FP8 | `97.67%` BF16 / `98.26%` FP8 | — | `87/100` (`208/228`) | `63/68` | Initial HF release (`A100`) |
| **HF `minitron-24l` v2** (`3,200`-ex KD) | **`7.68B` / `24L` (`[5, 6]`)** | **`8,237.2` FP8** | **`98.84%` (`170/172`)** (`kl=0.00281`) | **`97.33%` (`292/300`)** (`kl=0.00335`) | **`90/100` (`212/228` BF16 / `210` FP8)** | **`65/68`** | **Ties 9B teacher zero-shot!** (`G4` + `L4`) |
| **Track 2B: `24L` Task FT** (`v4` cal) | `7.68B` / `24L` (`[5, 6]`) | **`8,248.3` FP8** | — | — | **`97/100` (`223/228`)** | **`68/68` (`100%`)** | Task fine-tuned (`L4`) |
| **Phase 2: `20L` Zero-Shot Pruned** | `6.81B` / `20L` (`[3, 5, 6]`) | — | `65.70%` (`113/172`) | `63.67%` (`191/300`) | — | — | Group `3` `kl=0.1682` (50x Group `6`) |
| **Phase 2: `20L` Distilled** (`3,200`-ex KD) | `6.81B` / `20L` (`[3, 5, 6]`) | `7,424.1` `w_only` | `84.30%` BF16 / `85.47%` `w_only` | `85.00%` (`255/300`) | `75/100` BF16 / `72/100` `w_only` | `55/68` BF16 | Pareto knee proof (`A100`) |
| **Track 2C: `0.8B` Base -> Task FT** (`v4` cal) | `0.92B` / `24L` (`-`) | `1,899.4` BF16 | — | — | `22/100` -> **`65/100` (`184/228`)** | `15` -> `48/68` | Vision unfrozen (`L4`) |

- **`minitron-24l` v2 proves `24L` (`6x [3x GDN + 1x FullAttn]`) is the optimal Minitron compression knee**: dropping groups `[5, 6]` has near-zero sensitivity (`mean_kl = 0.0033` / `0.0151`), and scaling pure unlabeled distillation to `3,200` examples (`4.02M` tokens, `val_v1_60 = 98.84%`, `val_real_100 = 97.33%` across unseen MultiNLI/SQuAD v2/AG News/SciQ) lifts out-of-domain zero-shot accuracy to **`90/100 (65/68)`** — matching the unpruned `9.41B` model at `-18.38%` parameters and **`8,237.2 MiB` FP8 VRAM (`3,405.5 rec/CU` on L4)**! Dropping a 3rd group (`[3, 5, 6]` -> `20L`, `6.81B`) encounters `50x` higher KL sensitivity (`0.1682`) and plateaus at `84.30%` agreement / `75/100` zero-shot.

### 5. Confidence Cascade Pareto Frontier (`0.8B FT cal -> 9B FT cal`, `v4_ocr_hybrid`, L4)

| Threshold `tau` | `0.8B` Fast Share | Escalated to `9B` | `all_100` Exact | `all_100` Decisions | `orig_68` Exact | `ECE` (`10bin`) | Blended Mean (`ms`) | Throughput (`rec/CU` @ L4) |
| :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `0.70` | **`40.0%`** (`40/100`) | `60.0%` | `97.0%` | `98.25%` | **`100.0%`** (`68/68`) | `0.0297` | **`465.6 ms`** | **`3,318`** (`+38.8%`) |
| **`0.85`** | **`22.0%`** (`22/100`) | `78.0%` | **`98.0%`** | **`98.68%`** | **`100.0%`** (`68/68`) | **`0.0128`** | **`566.3 ms`** | **`2,728`** (`+14.1%`) |
| `0.90` | `10.0%` (`10/100`) | `90.0%` | `98.0%` | `98.68%` | `100.0%` | **`0.0095`** | `607.0 ms` | `2,545` |
| `0.98` (`9B`-only) | `0.0%` (`0/100`) | `100.0%` | `98.0%` | `98.68%` | `100.0%` | `0.0137` | `646.1 ms` | `2,391` |

---

## Pretrained Hugging Face Weights (`zxzinn/clef-flash-minitron-24l` v2)

Ready-to-run **`24`-layer (`7.68B` parameters)** Hybrid-Aware Minitron `3:1` depth-pruned derivative of `Cloudflare/clef-flash` (`Apache-2.0`), upgraded with `3,200`-example unlabeled multi-domain distillation (`4.02M` tokens, `assert_zero_leakage` verified):

- **Hugging Face Model**: [`zxzinn/clef-flash-minitron-24l`](https://huggingface.co/zxzinn/clef-flash-minitron-24l)
- **Teacher Agreement**: **`98.84%`** (`170/172`, `mean_kl=0.00281`, `choice=60/60`, `score=45/45`) on `val_v1_60` and **`97.33%`** (`292/300`, `mean_kl=0.00335`) on unseen MultiNLI / SQuAD v2 / AG News / SciQ.
- **Zero-Shot Out-of-Domain (`v4_ocr_hybrid`, L4 `SM89`)**: **`90/100` (`212/228`), `original_68 = 65/68`** in BF16 (`13,172.9 MiB`) and **`90/100` (`210/228`), `65/68`** in native per-row FP8 (`8,237.2 MiB` alloc, `45.37s`, `3,405.5 rec/CU`); **`90/100` (`211/228`)** with `fp8_varlen_b4` (`1/228` flips).

---

## Installation, Python API & Production Server

```bash
pip install -e ".[all]"     # or .[server] for FastAPI + Uvicorn serving
```

### Varlen FP8 Batching & Hybrid Prefix State Caching

```python
from clef_turbo import HybridPrefixCache, load_optimized_clef, systemone_batch

model, processor, meta = load_optimized_clef(
    "zxzinn/clef-flash-minitron-24l",
    fast_head=True,
    drop_lm_head_weights=True,  # frees 1,940 MiB via LexicalOptionCache
    fp8=True,                   # ~8.24 GiB alloc on SM89+; auto-packs varlen batches
    device="cuda",
)

# 1. Snapshot shared system + policy prefix once across queries (GDN recurrent + FullAttn KV)
prefix_cache = HybridPrefixCache(max_entries=16, min_prefix_tokens=64)
tok = processor.tokenizer
prefix_ids = tok.encode(shared_policy_prompt, add_special_tokens=False)
prefix_cache.register_prefix(model, prefix_ids)

# 2. Automatic prefix reuse + unpadded varlen FP8 packing on multi-request batches
responses = systemone_batch(
    model,
    processor,
    meta["joint_mod"],
    requests,
    prefix_cache=prefix_cache,
    pack_varlen=True,
)
```

### Production `/v1/systemone` FastAPI Server

```bash
clef-turbo-serve \
  --model zxzinn/clef-flash-minitron-24l \
  --fast-model FluidInference/clef-vision-0.8b \
  --fp8 \
  --tau 0.85 \
  --precheck-mode ocr_hybrid \
  --port 8080
```

Endpoints exposed by [`create_app`](src/clef_turbo/server.py): `GET /healthz`, `GET /v1/metrics`, `POST /v1/systemone`, `POST /v1/systemone/batch`, and `POST /v1/prefix/register`.

---

## Reproducing Benchmarks & Running Tests

```bash
# Offline unit test suite (head parity, LM-head offload, Minitron pruning, FP8 filters, varlen, prefix cache, server, RapidOCR)
python -m unittest discover -s tests -v

# Phase 1: FP8 varlen diagnostic + b=1/4/8 + HybridPrefixCache (CUDA GPU)
python benchmarks/run_phase1_varlen_prefix.py

# Phase 2: 3,200-example unlabeled distillation (24L v2) + 20L pruning curve + L4 SM89 verification
python benchmarks/run_phase2_distill_and_20l.py --stage all_24l
python benchmarks/merge_and_prepare_hf.py --bundle-dir /path/to/bundle --out-dir /tmp/clef-hf-release/clef-flash-minitron-24l
python benchmarks/run_phase2_l4_pareto.py

# Track 1 & Track 2 core benchmarks
python benchmarks/run_track1_runtime.py
python benchmarks/run_track2ac_ft_cascade.py
python benchmarks/run_track2b_minitron_prune.py

# Pack any benchmark script into a standalone Google Colab runner
python benchmarks/pack_for_colab.py --script benchmarks/run_phase1_varlen_prefix.py --out /tmp/packed_phase1.py
```

Raw result payloads from our Colab GPU runs are archived in [`benchmarks/results/`](benchmarks/results/).

## License

Released under the [Apache License 2.0](LICENSE).
