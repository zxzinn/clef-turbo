# clef-turbo

[English](README.md) | [繁體中文](README.zh-TW.md)

針對 **Cloudflare Clef**（`Cloudflare/clef-flash` 9B）與 **FluidInference Clef**（`FluidInference/clef-vision-0.8b` 0.92B）SystemOne 結構化決策模型所打造的底層推論加速與精度最佳化開源套件（`Apache-2.0`）。涵蓋 Triton 核心、原生 FP8 量化、決定式 OCR / 領域規則預檢、保留 `3:1` 混合架構比例的 Minitron 深度剪枝、知識蒸餾 + 隱藏層對齊與信心門檻級聯（Confidence Cascade）。

---

## 系統架構

```mermaid
flowchart LR
    Req["SystemOne 請求<br/>(STATE + Questions + Images)"] --> Pre["Stage 0 決定式預檢<br/>RapidOCR + 像素遮蔽/模糊 + 規則驗證"]
    Pre --> Gate{"ConfidenceCascade<br/>(可選高速層級聯路由)"}
    Gate -->|"0.8B min(conf) >= tau"| FastOut["直接採用 0.8B 決策"]
    Gate -->|"低信心升級 (< tau)"| Strong["高階模型層 (9B / 剪枝 6.9B)"]
    Strong --> Bb["Qwen3.5 混合主幹<br/>3:1 GDN/FullAttn + FLA Triton + 原生 FP8<br/>(LexicalOptionCache 卸載 lm_head)"]
    Bb --> Head["FastJointSchemaHead (fp32 SDPA)<br/>單次 Norm + 跨請求真批次處理"]
    Head --> Cal["TemperatureCalibrator<br/>(temp_noul / temp_choice)"]
    Cal --> Out["已校準 JSON 機率輸出"]
    FastOut --> Out
```

### 核心工程最佳化

1. **`FastJointSchemaHead` + `LexicalOptionCache`（`drop_lm_head`）（[`src/clef_turbo/head.py`](src/clef_turbo/head.py)）**
   - 每個前向傳播僅計算一次 `hidden_norm` 與 `memory_projection`，消除原始頭部實作中的重複 LayerNorm 運算。
   - 以 SDPA（Scaled Dot-Product Attention）與跨請求 padding mask 實作真批次 `JointSchemaHead`（`_forward_batched`）。
   - 由於 Clef 永不生成詞表 token，將 `248,320` 詞表的 `lm_head` 權重直接釋放（9B 釋放 `1,940.0 MiB`、0.8B 釋放 `485.0 MiB`），並以常駐 GPU 的 `LexicalOptionCache` 快速查表選項字詞向量（100 題實測 `43` 筆快取、`2,705` hits / `43` misses）。
2. **底層核心調度與原生 Row-wise FP8（[`src/clef_turbo/runtime.py`](src/clef_turbo/runtime.py)）**
   - 安裝零編譯依賴的純 Triton `flash-linear-attention`（`0.6.0`）加速 Qwen3.5 GatedDeltaNet（`chunk_gated_delta_rule`）。
   - 使用 `torchao 0.18.0` `Float8DynamicActivationFloat8WeightConfig(PerRow)` 對 `language_model` 內部符合 `16` 對齊之線性投影量化至 FP8，同時排除 `visual.*`、`lm_head`、`mtp.*` 並將 `FastJointSchemaHead` 固定於 `fp32` 邊界（9B `16,472.4 -> 9,879.8 MiB`；24 層剪枝版 `13,192.8 -> 8,248.3 MiB`）。
3. **混合架構感知 Minitron `3:1` 深度剪枝（[`src/clef_turbo/prune.py`](src/clef_turbo/prune.py)）**
   - 以 `[3x linear_attention, 1x full_attention]` 為單位將 `32` 層分為 `8` 組（每組 `4` 層），確保剪枝後維持精準 `3:1` 混合架構比例與 `4096` 維 `JointSchemaHead` 完全相容。
   - 利用暫時性殘差旁路 hook 量測各組 KL 敏感度，移除 KL 最低的 `[6, 5]` 兩組（原第 `20–27` 層，總參數量 `9.41B -> 7.68B`，`-18.38%`），並透過 `CE + Brier + 9B Teacher KD + Ref-KL + 4096 維隱藏層餘弦對齊`（[`src/clef_turbo/train.py`](src/clef_turbo/train.py)）完整恢復決策表現。
4. **Stage-0 決定式預檢與 0.8B 視覺解凍訓練（[`src/clef_turbo/precheck.py`](src/clef_turbo/precheck.py)、[`src/clef_turbo/train.py`](src/clef_turbo/train.py)）**
   - CPU `RapidOCR 3.10.0`（`p50 = 396.8–399.6 ms`）結合積分圖黑塊遮蔽偵測、Laplacian 清晰度/對比度偵測與發票稅額/總計逐項算術驗算（`precheck_claim_json`）。
   - 訓練 `0.8B` 時同步解凍 `visual.merger.*` 與末 `2` 層視覺 block 加入 LoRA，並以 9B teacher 蒸餾與 `general_replay` Ref-KL 錨點防止退化。
5. **已校準信心門檻級聯（`ConfidenceCascade`）（[`src/clef_turbo/cascade.py`](src/clef_turbo/cascade.py)）**
   - 依 `TemperatureCalibrator` 校準後的最小題目信心門檻 `tau` 將簡單請求留給 `0.8B`（`>= tau`），低信心案件才升級至 `9B`，量化最佳化吞吐量 / 成本 / 精度 Pareto 前緣。

---

## Colab NVIDIA L4 (`22.03 GiB`, `SM89`) 實測數據

> **測試環境**：Google Colab NVIDIA L4（`2.33 CU/hr`）、`PyTorch 2.14.1+cu130`、`flash-linear-attention 0.6.0`、`torchao 0.18.0`、`RapidOCR 3.10.0`。
> **評測資料集**：零外洩獨立測試集 `all_100`（`100` 題 / `228` 項決策，包含完整對照基準 `original_68` = `68` 題 / `152` 項決策，橫跨 6 大難題類別：對抗安全注入、細粒度路由、RAG 幻覺偵測、台灣 B2B 財會規則、長文本針刺定位與多模態單據/合約圖檔）及獨立 `216` 訓練 / `30` 驗證集。

### 1. Track 1 — 底層核心、`FastJointSchemaHead`、卸載 `lm_head` 與原生 FP8（`v4_ocr_hybrid`）

| 階段 | 模型 | GPU 佔用 / 峰值 (MiB) | `all_100` Exact (`decisions`) | `orig_68` Exact | 決策翻轉率 vs 基準 | 短文本 `p50` (ms) | 多模態 `p50` (ms) | 長文本 `p50` (ms) | 總時間 (`s`) / RPS (`100` 題) |
| :--- | :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| **S0** 原版 BF16（`b=1`） | 9B | 18,180.1 / 20,009.7 | 90/100 (`212/228`) | 65/68 | — | 235.9 | 863.1 | 2,907.5 | 65.07s (`-`) |
| **S0** 原版 BF16（`b=4`） | 9B | 18,180.1 / 20,009.7 | 90/100 (`212/228`) | 65/68 | — | 364.2 | 976.6 | 2,962.1 | 70.87s (`1.41`) |
| **S1** + FLA `0.6.0`（`b=1`） | 9B | 18,180.1 / 19,290.7 | 90/100 (`212/228`) | 65/68 | `0/228` (`0.0%`) | 198.2 | 696.8 | **2,179.2** (`-25%`) | **50.86s** (`-22%`) |
| **S2** + FastHead + `drop_lm_head`（`b=1`） | 9B | **16,472.4** / 18,412.4 | 90/100 (`212/228`) | 65/68 | `0/228` (`0.0%`) | 200.2 | 699.8 | 2,218.3 | 51.49s |
| **S2** + FastHead + `drop_lm_head`（`b=4`） | 9B | 16,472.4 / 18,412.4 | 90/100 (`212/228`) | 65/68 | — | 274.9 | 776.1 | 2,237.6 | **54.03s** (`1.85`) |
| **S2** + FastHead + `drop_lm_head`（`b=8`） | 9B | 16,472.4 / 18,412.4 | 90/100 (`212/228`) | 65/68 | — | 278.2 | 776.8 | 2,253.9 | 57.48s (`1.74`) |
| **S3** + 原生 FP8 Per-Row（`b=1`） | 9B | **9,879.8** (`-45.7%`) | 90/100 (`211/228`) | 65/68 | `1/228` (`0.44%`) | 238.0 | 695.7 | 2,678.8 | 57.04s |
| **S0** 原版 BF16（`b=1` -> `b=4`） | 0.8B | 1,768.5 / 3,212.2 | 23/100 (`106/228`) | 15/68 | — | 114.8 -> 76.5 | 190.9 -> 140.2 | 707.5 -> 768.6 | 19.44s -> 15.34s (`6.52`) |
| **S1** + FLA `0.6.0`（`b=1`） | 0.8B | 1,768.5 / 2,663.4 | 23/100 (`105/228`) | 15/68 | `2/228` (`0.88%`) | **70.9** (`-38%`) | **98.4** (`-48%`) | **377.5** (`-47%`) | **10.66s** (`1.82x`) |
| **S2** + FastHead + `drop_lm_head`（`b=4`） | 0.8B | 1,899.4 / 2,793.2 | 22/100 (`104/228`) | 15/68 | — | **45.8** | **91.8** | 508.3 | **9.69s (`10.32 rps`)** |
| **S3** + 原生 FP8 Per-Row（`b=1`） | 0.8B | **1,457.4** / 2,352.3 | 22/100 (`104/228`) | 15/68 | `2/228` (`0.88%`) | 176.9 | 207.4 | 502.7 | 21.53s |

**實測底層發現記錄**：
- **`causal-conv1d` 預編譯套件狀態**：PyPI 尚無對應 PyTorch `2.14.1+cu130` 的預編譯 wheel（`skipped_causal_conv1d_no_wheel`），純 Triton 版 `flash-linear-attention 0.6.0` 則可直接安裝運作，並將長文本延遲降低 `25.0%`（9B：`2,907.5 -> 2,179.2 ms`）與 `46.6%`（0.8B：`707.5 -> 377.5 ms`）。
- **FP8 下的 Right-padding 批次行為**：在 BF16（`S2`）下，`FastJointSchemaHead` 於 `batch=1/4/8` 皆維持完美 `90/100 (212/228)` 並大幅修正 `S0` `b=4` 吞吐衰退（`70.87s -> 54.03s`）。而在 `torchao` 動態 `PerRow` FP8（`S3`）下，**`batch=1` 表現極度穩定**（`90/100`、僅 `1/228` 翻轉、9B 顯存降至 `9,879.8 MiB`），但帶 right-padding 的多請求 FP8 批次會造成準確率衰退（9B `b=4` 降至 `40/100`），部署 FP8 建議固定使用 `batch_size=1` 或採無 padding varlen 打包。
- **`torch.compile` 實測**：`torch.compile(mode="default", dynamic=True)` 可正常編譯執行（`status="ok"`），9B 短文本平均 `233.41 ms` 對比 eager `233.17 ms`、0.8B `175.61 ms` 對比 `177.51 ms`，主因 FLA Triton 與 `_scaled_mm` 已佔多數運算時間。

---

### 2. Track 2A / 2B / 2C — 微調、Minitron `3:1` 剪枝與 0.8B 視覺解凍（除 `v1` 標註外皆為 `v4_ocr_hybrid`）

| 模型版本 | 參數量 / 層數 | 顯存 (MiB) | `all_100` Exact (`dec`) | `orig_68` Exact (`dec`) | ECE (`10bin`) | Brier (`noul` / `choice`) | 短文本 `p50` | 多模態 `p50` | 長文本 `p50` | `ge_90` 覆蓋率 / 錯題 |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| **Base 9B**（`v1_baseline`） | 9.41B / 32L | 16,481.6 | 78/100 (`192/228`) | 58/68 (`138/152`) | 0.0347 | 0.1213 / 0.2441 | 226.6 ms | 563.5 ms | 2,437.4 ms | 51.8% / 6 |
| **Base 9B**（`v4_ocr_hybrid`） | 9.41B / 32L | 16,481.6 | 90/100 (`212/228`) | 65/68 (`147/152`) | 0.0646 | — | 225.0 ms | 760.0 ms | 2,367.9 ms | — |
| **Track 2A：9B QLoRA + RefKL**（`v1`） | 9.41B / 32L | 16,483.2 | 86/100 (`208/228`) | 63/68 (`145/152`) | 0.0304 | 0.0615 / 0.1208 | — | — | — | 85.1% / 5 |
| **Track 2A：9B QLoRA + RefKL**（`v4` 校準） | 9.41B / 32L | 16,483.2 | **98/100 (`225/228`, 98.68%)** | **68/68 (`152/152`, 100%)** | **0.0137** | **0.0116 / 0.0337** | 221.5 ms | 721.1 ms | 2,332.0 ms | **98.7% / 3** |
| **Track 2A：9B FT + 原生 FP8**（`v4` 校準） | 9.41B / 32L | **9,899.7** | **97/100 (`224/228`, 98.25%)** | **68/68 (`152/152`, 100%)** | 0.0155 | — | 242.0 ms | 713.1 ms | 2,738.0 ms | — |
| **Track 2B：Minitron 24L 零樣本**（`v4`） | **7.68B / 24L** | 13,184.5 | 87/100 (`209/228`) | 63/68 (`145/152`) | 0.1331 | 0.0632 / 0.2370 | 178.1 ms | 615.1 ms | 1,838.8 ms | 24.1% / 0 |
| **Track 2B：Minitron 24L 蒸餾恢復**（`v4` 校準） | **7.68B / 24L** | 13,183.7 | **97/100 (`223/228`, 97.81%)** | **68/68 (`152/152`, 100%)** | 0.0154 | 0.0198 / 0.0350 | **173.3 ms** | **569.2 ms** | **1,781.3 ms** | 97.4% / 3 |
| **Track 2B：Minitron 24L + 原生 FP8**（`v4` 校準） | **7.68B / 24L** | **8,248.3** | **97/100 (`223/228`, 97.81%)** | **68/68 (`152/152`, 100%)** | **0.0150** | — | 186.1 ms | 580.1 ms | 2,071.7 ms | — |
| **Base 0.8B**（`v4_ocr_hybrid`） | 0.92B / 24L | 1,899.4 | 22/100 (`104/228`) | 15/68 (`91/152`) | — | — | 68.2 ms | 95.7 ms | 405.4 ms | — |
| **Track 2C：0.8B FT（視覺解凍 + KD）**（`v4` 校準） | 0.92B / 24L | 1,899.4 | **65/100 (`184/228`, 80.70%)** | **48/68 (`127/152`, 83.55%)** | 0.0646 | — | **65.0 ms** | **82.3 ms** | **394.5 ms** | 33.8% / 4 |

- **多模態圖檔子集（`hard_multimodal_doc`, `18` 張單據/合約圖）**：`Base 9B v1` 僅 `9/18` -> **`9B FT v4` 與 `Minitron 24L 恢復版 v4` 皆達 `18/18`（`100%`）**；`0.8B` 解凍 `visual.merger.*` 與末 `2` 層視覺 block 後多模態從 `5/18` 躍升至 **`15/18`**！
- **Minitron `24L + 原生 FP8`** 將顯存需求由 `18,180.1 MiB` 壓縮至 **`8,248.3 MiB`（`-54.6%`）**，依然保持 `original_68 = 68/68 (100%)` 與 `all_100 = 97/100 (97.81%)`。

### 3. Minitron `3:1` 群組敏感度分析（Track 2B，`30` 筆驗證集 / `70` 問題）

| 群組編號 | 對應 Decoder 層索引 | 群組結構 | `mean_kl` | `max_kl` | 決策翻轉 (`70` 題) | 處理方式 |
| :---: | :---: | :--- | ---: | ---: | :---: | :--- |
| `0` | `0, 1, 2, 3` | `3x GDN + 1x Attn` | — | — | — | 保護層（`protect_first=1`） |
| **`6`** | **`24, 25, 26, 27`** | **`3x GDN + 1x Attn`** | **`0.003257`** | **`0.029875`** | **`1` (`1.43%`)** | **剪除** |
| **`5`** | **`20, 21, 22, 23`** | **`3x GDN + 1x Attn`** | **`0.015100`** | **`0.129584`** | **`2` (`2.86%`)** | **剪除** |
| `4` | `16, 17, 18, 19` | `3x GDN + 1x Attn` | `0.201491` | `0.544463` | `10` (`14.29%`) | 保留 |
| `2` | `8, 9, 10, 11` | `3x GDN + 1x Attn` | `0.322443` | `1.754947` | `24` (`34.29%`) | 保留 |
| `3` | `12, 13, 14, 15` | `3x GDN + 1x Attn` | `0.322943` | `2.614131` | `25` (`35.71%`) | 保留 |
| `1` | `4, 5, 6, 7` | `3x GDN + 1x Attn` | `0.500391` | `1.856601` | `30` (`42.86%`) | 保留 |
| `7` | `28, 29, 30, 31` | `3x GDN + 1x Attn` | — | — | — | 保護層（`protect_last=1`） |

### 4. Confidence Cascade 門檻 Pareto 前緣（`0.8B FT 校準版 -> 9B FT 校準版`，`v4_ocr_hybrid`）

| 信心門檻 `tau` | `0.8B` 直接通過率 | 升級至 `9B` 比例 | `all_100` Exact | `all_100` 決策準確率 | `orig_68` Exact | `ECE` (`10bin`) | 混合平均延遲 | 算力吞吐 (`rec/CU` @ L4) |
| :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `0.70` | **`40.0%`** (`40/100`) | `60.0%` | `97.0%` | `98.25%` | **`100.0%`** (`68/68`) | `0.0297` | **`465.6 ms`** | **`3,318`** (`+38.8%`) |
| `0.80` | `27.0%` (`27/100`) | `73.0%` | **`98.0%`** | **`98.68%`** | **`100.0%`** (`68/68`) | `0.0157` | `543.3 ms` | `2,844` |
| **`0.85`** | **`22.0%`** (`22/100`) | `78.0%` | **`98.0%`** | **`98.68%`** | **`100.0%`** (`68/68`) | **`0.0128`** | **`566.3 ms`** | **`2,728`** (`+14.1%`) |
| `0.90` | `10.0%` (`10/100`) | `90.0%` | `98.0%` | `98.68%` | `100.0%` | **`0.0095`** | `607.0 ms` | `2,545` |
| `0.95` | `3.0%` (`3/100`) | `97.0%` | `98.0%` | `98.68%` | `100.0%` | `0.0127` | `629.1 ms` | `2,456` |
| `0.98`（全 `9B`） | `0.0%` (`0/100`) | `100.0%` | `98.0%` | `98.68%` | `100.0%` | `0.0137` | `646.1 ms` | `2,391` |

---

## 預訓練開源權重（`zxzinn/clef-flash-minitron-24l`）

已將透過 **無標註跨領域純教師蒸餾**（360 訓練 / 60 未見通用驗證，橫跨 `noul`、`choice`、`score` 與多模態單據圖檔且經 `assert_zero_leakage` 確認與評測集零重疊）之 **`24` 層（總參數量 `7.68B`）** Minitron `3:1` 剪枝衍生模型發布至 Hugging Face（`Apache-2.0`）：

- **Hugging Face 模型庫**：[zxzinn/clef-flash-minitron-24l](https://huggingface.co/zxzinn/clef-flash-minitron-24l)
- **Colab `NVIDIA A100-SXM4-40GB` 實測指標**：
  - **未見跨領域教師決策一致率（`60` 筆 / `172` 問題）**：從剪枝零樣本 `95.93%`（`165/172`、`mean_kl=0.03337`）提升至 BF16 **`97.67%`（`168/172`、`mean_kl=0.00306`、`choice=60/60`）**，原生 per-row FP8（`b=1`）更達 **`98.26%`（`169/172`、`mean_kl=0.00298`、顯存 `8,249.4 MiB`）**。
  - **完全零微調跨領域遷移（`v4_ocr_hybrid` 獨立 100 題 / 原 68 題基準，未接觸任何基準標籤）**：BF16（`13,183.7 MiB`、`ECE=0.0718`）與 FP8（`8,249.4 MiB`、`ECE=0.0719`）皆保持 `all_100 = 87/100 (208/228)` 與 `original_68 = 63/68 (145/152)`，相比未恢復零樣本（`ECE=0.1331`）校準誤差幾乎砍半。

---

## 安裝與快速上手

```bash
pip install -e ".[all]"
```

### 最佳化推論（`FastJointSchemaHead` + `drop_lm_head` + 原生 FP8）

```python
import torch
from clef_turbo import load_optimized_clef, systemone_batch

model, processor, meta = load_optimized_clef(
    "Cloudflare/clef-flash",
    fast_head=True,
    drop_lm_head_weights=True,  # 透過 LexicalOptionCache 釋放 1,940 MiB 顯存
    fp8=True,                   # SM89+ 約 9.88 GiB 顯存（FP8 建議 batch=1）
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

### Stage-0 決定式預檢、Minitron 剪枝與信心級聯

```python
from clef_turbo import (
    ConfidenceCascade,
    build_ocr_precheck_payload,
    precheck_claim_json,
    profile_group_sensitivity,
    prune_hybrid_groups,
    run_rapidocr_on_image,
)

# 1. 台灣 B2B JSON 與影像 RapidOCR 決定式預檢
json_checks = precheck_claim_json(state_dict)
# ocr_raw = run_rapidocr_on_image(rapidocr_engine, pil_image)
# ocr_checks = build_ocr_precheck_payload(pil_image, ocr_raw)

# 2. 保留 3:1 比例之 Minitron 敏感度排序與剪枝（例：32 -> 24 層）
sensitivity = profile_group_sensitivity(
    model, processor, meta["joint_mod"].encode_record, meta["joint_mod"].collate_records, val_cases
)
prune_stats = prune_hybrid_groups(model.language_model, [sensitivity[0]["group_index"], sensitivity[1]["group_index"]])

# 3. 0.8B -> 9B 信心門檻級聯
cascade = ConfidenceCascade(tau=0.85)
blended_records, routing_summary = cascade.combine_records(cases, fast_records, strong_records)
```

---

## 測試與重現基準

```bash
# 離線單元測試（頭部等價性、LM-head 卸載、Minitron 剪枝、FP8 過濾、級聯與 RapidOCR）
python -m unittest discover -s tests -v

# GPU 完整基準測試腳本
python benchmarks/run_track1_runtime.py
python benchmarks/run_track2ac_ft_cascade.py
python benchmarks/run_track2b_minitron_prune.py

# 無標註通用領域蒸餾 + 本機 CPU LoRA 合併發布腳本
python benchmarks/distill_minitron_24l_general.py
python benchmarks/merge_and_prepare_hf.py --bundle-dir /tmp/clef-adapter-bundle --out-dir /tmp/clef-hf-release/clef-flash-minitron-24l

# 打包為單檔獨立執行腳本（適用於 Google Colab）
python benchmarks/pack_for_colab.py --script benchmarks/run_track1_runtime.py --out /tmp/packed_track1.py
```

Colab GPU 完整實測原始 JSON 數據皆保留於 [`benchmarks/results/`](benchmarks/results/)。

## 授權條款

採用 [Apache License 2.0](LICENSE) 開源釋出。
