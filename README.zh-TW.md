# clef-turbo

[English](README.md) | [繁體中文](README.zh-TW.md)

針對 **Cloudflare Clef**（`Cloudflare/clef-flash` 9B）與 **FluidInference Clef**（`FluidInference/clef-vision-0.8b` 0.92B）SystemOne 結構化決策模型所打造的底層推論加速、無 Padding Varlen FP8 批次修復、GDN + KV 混合狀態前綴快取、`/v1/systemone` 服務引擎、決定式 OCR / 規則預檢與 Minitron `3:1` 深度剪枝蒸餾開源套件（`Apache-2.0`）。

---

## 系統架構

```mermaid
flowchart LR
    Req["POST /v1/systemone(/batch)<br/>ClefServingEngine"] --> Pre["Stage 0 決定式預檢<br/>RapidOCR + 像素遮蔽/模糊 + 規則驗證"]
    Pre --> Gate{"ConfidenceCascade<br/>(可選高速層級聯路由)"}
    Gate -->|"0.8B min(conf) >= tau"| FastOut["直接採用 0.8B 決策"]
    Gate -->|"低信心升級 (< tau)"| Pfx["HybridPrefixCache<br/>O(1) GDN 狀態 + FullAttn KV 快照"]
    Pfx -->|"前綴命中"| Suffix["僅計算 Suffix Token<br/>(延遲最高快 9.05 倍)"]
    Pfx -->|"未命中 / 多筆批次"| Varlen["Varlen 無 Padding 打包 [1, T]<br/>cu_seqlens + Conv1d 邊界重算"]
    Varlen --> Bb["Qwen3.5 混合主幹<br/>FLA 0.6.0 Triton + 原生 SM89 FP8<br/>(LexicalOptionCache 卸載 lm_head)"]
    Suffix --> Head["FastJointSchemaHead (fp32 SDPA)<br/>單次 Norm + 跨請求真批次處理"]
    Bb --> Head
    Head --> Cal["TemperatureCalibrator<br/>(temp_noul / temp_choice)"]
    Cal --> Out["已校準 JSON 機率輸出"]
    FastOut --> Out
```

### 核心工程最佳化

1. **`FastJointSchemaHead` + `LexicalOptionCache`（`drop_lm_head`）（[`src/clef_turbo/head.py`](src/clef_turbo/head.py)）**
   - 每個前向傳播僅計算一次 `hidden_norm` 與 `memory_projection`，消除原始頭部實作中的重複 LayerNorm 運算，並以 SDPA 與跨請求 padding mask 實作真批次解碼（`_forward_batched`）。
   - 將未使用的 `248,320` 詞表 `lm_head` 權重自顯存移除（9B 釋放 `1,940.0 MiB`、0.8B 釋放 `485.0 MiB`），並透過常駐 GPU 的 fp32 `LexicalOptionCache` 快速查表選項字詞向量（100 題實測 `43` 筆快取、`2,705` hits / `43` misses）。
2. **無 Padding Varlen 打包與 FP8 多請求崩潰根因修復（[`src/clef_turbo/varlen.py`](src/clef_turbo/varlen.py)、[`src/clef_turbo/runtime.py`](src/clef_turbo/runtime.py)）**
   - 透過四組對照實驗證實 `torchao` Per-Row FP8 批次失效根因：等長無 padding 批次在 `b=4` 下為 **`0` 非有限值且 `0/32` 翻轉**，但右補零 padding（`apply_mask_to_padding_states`）會使零向量 row 破壞動態 per-row 量化比例並擴散 `NaN`/`Inf`（`527` 個異常機率、`40/100`）。
   - `varlen_forward_clef` 將異質純文字與多模態請求緊實打包為單一 `[1, T]` 序列與 `cu_seqlens`：重算區段交界處（`kernel_size - 1`）的 `causal_conv1d_fn`、傳遞 `cu_seqlens` 至 FLA Triton `chunk_gated_delta_rule`（無 FLA 時自動切換區段切片）、於 `FullAttention` 建構 `[1, 1, T, T]` 區塊對角因果遮罩並組裝 3D mRoPE 位置座標。於 L4 FP8 `b=4` 與 `b=8` 下徹底恢復 **`90/100 (65/68)`**、**`0` 非有限值**與 **`0/228`（`b=8`）/ `1/228`（`b=4`）決策翻轉**。
3. **混合架構 GatedDeltaNet + FullAttention 前綴狀態快取（[`src/clef_turbo/prefix_cache.py`](src/clef_turbo/prefix_cache.py)）**
   - `HybridPrefixCache` 針對共享的系統／法規前綴快照保存 `DynamicCache`（其中 GDN 卷積與循環狀態容量對前綴長度 `P` 嚴格為 **常數 `O(1)`**：9B 固定 `49.50 MB`、24L 固定 `37.12 MB`）與 `FullAttention` KV 快取及前綴隱藏態。
   - 後續請求僅前向計算可變結尾 Suffix token（搭配明確 `[1, 1, S, P + S]` 因果遮罩），在 `P = 1,019–4,113` token 上達成 **`3.05x–9.05x` 延遲加速**且 BF16 維持 **`0/40` 翻轉**。
4. **整合式 `/v1/systemone` FastAPI 伺服引擎（[`src/clef_turbo/server.py`](src/clef_turbo/server.py)）**
   - 透過 `ClefServingEngine`、`create_app` 與 `clef-turbo-serve` CLI 整合 Stage-0 OCR／規則預檢、`HybridPrefixCache`、自動 Varlen FP8 批次與信心門檻級聯，提供 `/healthz`、`/v1/metrics`、`/v1/systemone`、`/v1/systemone/batch` 與 `/v1/prefix/register` 端點。
5. **混合架構感知 Minitron `3:1` 剪枝與大規模通用蒸餾（[`src/clef_turbo/prune.py`](src/clef_turbo/prune.py)、[`src/clef_turbo/train.py`](src/clef_turbo/train.py)）**
   - 以 `[3x linear_attention, 1x full_attention]` 為單位分組（每組 `4` 層），確保剪枝維持精準 `3:1` 比例與 `4096` 維 `JointSchemaHead` 相容性；並以 `3,200` 筆零外洩跨領域無標註樣本透過純 9B Teacher KL + 隱藏層餘弦對齊進行蒸餾恢復。
6. **決定式 Stage-0 預檢、0.8B 視覺解凍與信心門檻級聯（[`src/clef_turbo/precheck.py`](src/clef_turbo/precheck.py)、[`src/clef_turbo/cascade.py`](src/clef_turbo/cascade.py)）**
   - 結合 `RapidOCR 3.10.0`（`p50 = 396.8–401.0 ms`）、黑塊遮蔽、Laplacian 清晰度與發票稅額算術驗算（`precheck_claim_json`），以及 `ConfidenceCascade`（`0.8B -> 9B`）。

---

## Colab NVIDIA L4 (`22.03 GiB`, `SM89`) 實測數據

> **測試環境**：Google Colab NVIDIA L4（`2.33 CU/hr`，`SM 89`）、`PyTorch 2.14.1+cu130`、`flash-linear-attention 0.6.0`、`torchao 0.18.0`、`RapidOCR 3.10.0`（其餘 G4 Blackwell / A100 訓練數據皆明確標註硬體型號）。
> **評測基準**：零外洩獨立測試集 `all_100`（`100` 題 / `228` 項決策，包含完整對照基準 `original_68` = `68` 題 / `152` 項決策，橫跨 6 大難題類別：對抗安全注入、細粒度路由、RAG 幻覺偵測、台灣 B2B 財會規則、長文本針刺定位與多模態單據/合約圖檔）。

### 1. Track 1 — 底層核心、`FastJointSchemaHead`、卸載 `lm_head` 與原生 FP8（`v4_ocr_hybrid`）

| 階段 | 模型 | GPU 佔用 / 峰值 (MiB) | `all_100` Exact (`decisions`) | `orig_68` Exact | 決策翻轉率 vs 基準 | 短文本 `p50` (ms) | 多模態 `p50` (ms) | 長文本 `p50` (ms) | 總時間 (`s`) / RPS (`100` 題) |
| :--- | :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| **S0** 原版 BF16（`b=1`） | 9B | 18,180.1 / 20,009.7 | 90/100 (`212/228`) | 65/68 | — | 235.9 | 863.1 | 2,907.5 | 65.07s (`-`) |
| **S0** 原版 BF16（`b=4`） | 9B | 18,180.1 / 20,009.7 | 90/100 (`212/228`) | 65/68 | — | 364.2 | 976.6 | 2,962.1 | 70.87s (`1.41`) |
| **S1** + FLA `0.6.0`（`b=1`） | 9B | 18,180.1 / 19,290.7 | 90/100 (`212/228`) | 65/68 | `0/228` (`0.0%`) | 198.2 | 696.8 | **2,179.2** (`-25%`) | **50.86s** (`-22%`) |
| **S2** + FastHead + `drop_lm_head`（`b=1`） | 9B | **16,472.4** / 18,412.4 | 90/100 (`212/228`) | 65/68 | `0/228` (`0.0%`) | 200.2 | 699.8 | 2,218.3 | 51.49s |
| **S2** + FastHead + `drop_lm_head`（`b=4`） | 9B | 16,472.4 / 18,412.4 | 90/100 (`212/228`) | 65/68 | — | 274.9 | 776.1 | 2,237.6 | **54.03s** (`1.85`) |
| **S3** + 原生 FP8 Per-Row（`b=1`） | 9B | **9,879.8** (`-45.7%`) | 90/100 (`211/228`) | 65/68 | `1/228` (`0.44%`) | 238.0 | 695.7 | 2,678.8 | 57.04s |
| **S1** + FLA `0.6.0`（`b=1`） | 0.8B | 1,768.5 / 2,663.4 | 23/100 (`105/228`) | 15/68 | `2/228` (`0.88%`) | 70.9 | 98.4 | **377.5** (`-47%`) | 10.66s (`1.82x`) |
| **S2** + FastHead + `drop_lm_head`（`b=4`） | 0.8B | 1,899.4 / 2,793.2 | 22/100 (`104/228`) | 15/68 | — | **45.8** | **91.8** | 508.3 | **9.69s (`10.32 rps`)** |
| **S3** + 原生 FP8 Per-Row（`b=1`） | 0.8B | **1,457.4** / 2,352.3 | 22/100 (`104/228`) | 15/68 | `2/228` (`0.88%`) | 176.9 | 207.4 | 502.7 | 21.53s |

### 2. Phase 1 — FP8 多請求崩潰根因診斷與 Varlen 打包修復（NVIDIA L4 `SM89`）

#### 四組對照診斷（`16` 題純文字 / `32` 項決策）

| 測試條件 | 9B FP8 Exact (`decisions`) | 9B 翻轉數 vs `b=1` / 非有限值數 | `24L` v1 FP8 Exact (`decisions`) | `24L` v1 翻轉數 / 非有限值數 | 結論 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`fp8_b1_ref`** | `16/16` (`32/32`) | `0` / **`0`** | `14/16` (`30/32`) | `0` / **`0`** | FP8 單筆基準完全正常 |
| **`equal_len_clone_unpadded_b4`**（全 `1` Mask） | **`16/16`** (`32/32`) | `0/32` / **`0`** | **`14/16`** (`30/32`) | `0/32` / **`0`** | 無 padding 之 3D `[4, L, D]` 運算完全精準 |
| **`right_padded_b4`**（`pack_varlen=False`） | `6/16` (`20/32`) | `17/32` (`53.1%`) / **`57`** | `6/16` (`20/32`) | `15/32` (`46.9%`) / **`57`** | 右補零 row 破壞 `dynamic_per_row` 比例導致 `NaN`/`Inf` |
| **`varlen_packed_b4`**（`[1, T] cu_seqlens`） | **`16/16`** (`32/32`) | `0/32` (`max Δp=0.028`) / **`0`** | **`14/16`** (`30/32`) | `0/32` (`max Δp=0.024`) / **`0`** | 徹底消除 padding，完全恢復原生精度 |

#### 完整 `all_100` 基準（`v4_ocr_hybrid`、`228` 項決策、`0` 次批次降級回退）

| 模型 | 執行模式 | 峰值顯存 (MiB) | `all_100` Exact (`decisions`) | `orig_68` Exact | 翻轉率 vs `b=1` | 非有限機率數 | 總時間 (`s`) | RPS / `rec/CU` @ L4 |
| :--- | :--- | ---: | :---: | :---: | :---: | ---: | ---: | :---: |
| **9B (`Cloudflare/clef-flash`)** | `fp8_b1` | 11,127.7 | 90/100 (`212/228`) | 65/68 | — | `0` | 69.47s | `1.44` / `2,224.1` |
| **9B (`Cloudflare/clef-flash`)** | `fp8_padded_b4` | 12,435.5 | 40/100 (`131/228`) | 27/68 | `91/228` (`39.9%`) | **`527`** | 88.97s | `1.12` / `1,736.6` |
| **9B (`Cloudflare/clef-flash`)** | **`fp8_varlen_b4`** | 12,502.9 | **90/100 (`213/228`)** | **65/68** | **`1/228` (`0.44%`)** | **`0`** | **68.95s** | **`1.45` / `2,240.8`** |
| **9B (`Cloudflare/clef-flash`)** | **`fp8_varlen_b8`** | 12,874.8 | **90/100 (`212/228`)** | **65/68** | **`0/228` (`0.00%`)** | **`0`** | 84.74s | `1.18` / `1,823.3` |
| **24L v2 (`minitron-24l` HF)** | `bf16_b1` | 14,005.0 | **90/100 (`212/228`)** | **65/68** | — | `0` | 52.53s | `1.90` / `2,941.3` |
| **24L v2 (`minitron-24l` HF)** | **`fp8_b1`** | **9,476.3**（配置 `8,237.2`） | **90/100 (`210/228`)** | **65/68** | `2/228`（vs BF16） | **`0`** | **45.37s** | **`2.20` / `3,405.5`** |
| **24L v2 (`minitron-24l` HF)** | **`fp8_varlen_b4`** | 10,850.8 | **90/100 (`211/228`)** | **65/68** | **`1/228`（vs FP8/BF16）** | **`0`** | 75.74s | `1.32` / `2,040.0` |

### 3. Phase 1 — `HybridPrefixCache` 混合前綴狀態快取實測（NVIDIA L4 `SM89`）

以 `20` 筆不同申請案件（每筆可變結尾 `S ~ 268.1` tokens，共 `40` 項決策）共享長度 `P` token 之政策/系統前綴實測：

| 模型 / 精度 | 共享前綴 `P` | 無快取平均 (ms) | 快取平均 (ms) | 純 Suffix 加速 | 含註冊端到端加速 | 決策翻轉 (`40` 題) / `max Δp` | 快取顯存佔用 (`GDN` / `Attn KV` / `Hidden`) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :--- |
| **24L BF16** | `1,019` | `371.88` | `121.75` | **`3.05x`** | `2.75x` | `0/40` (`0.0087`) | `68.97 MB` (`37.12` / `23.88` / `7.96 MB`) |
| **24L BF16** | `2,056` | `689.55` | `136.69` | **`5.04x`** | `4.15x` | `0/40` (`0.0100`) | `101.38 MB` (**`37.12` 固定** / `48.19` / `16.06 MB`) |
| **24L BF16** | `4,113` | `1,320.52` | `154.43` | **`8.55x`** | **`6.14x`** | `0/40` (`0.0073`) | `165.66 MB` (**`37.12` 固定** / `96.40` / `32.13 MB`) |
| **24L FP8** | `4,113` | `1,538.21` | `212.47` | **`7.24x`** | `5.45x` | `1/40` (`0.0219`) | `165.66 MB` (`37.12` / `96.40` / `32.13 MB`) |
| **9B BF16** | `1,019` | `489.10` | `159.26` | **`3.07x`** | `2.76x` | `0/40` (`0.0082`) | `89.30 MB` (`49.50` / `31.84` / `7.96 MB`) |
| **9B BF16** | `2,056` | `905.78` | `172.00` | **`5.27x`** | `4.29x` | `0/40` (`0.0206`) | `129.81 MB` (`49.50` / `64.25` / `16.06 MB`) |
| **9B BF16** | `4,113` | `1,728.49` | **`191.03`** | **`9.05x`** | **`6.37x`** | **`0/40`** (`0.0185`) | `210.16 MB` (`49.50` / `128.53` / `32.13 MB`) |

### 4. Phase 2 — Minitron `3:1` 深度壓縮 Pareto 曲線（`32L -> 24L v2 -> 20L -> 0.8B`）與領域微調

| 模型版本 | 參數量 / 層數 (剪除群組) | 顯存 (MiB) | `val_v1_60` 教師一致率 | `val_real_100` 教師一致率 | `all_100` `v4` (`decisions`) | `orig_68` `v4` | 備註與實測硬體 |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: | :--- |
| **Base 9B** (`v1` -> `v4`) | `9.41B` / `32L` (`-`) | `16,481.6` | `100%` (基準) | `100%` (基準) | `78/100` -> `90/100` (`212/228`) | `58` -> `65/68` | 原版未剪枝教師（`L4`） |
| **Track 2A: 9B QLoRA + RefKL**（`v4` 校準） | `9.41B` / `32L` (`-`) | `9,899.7` FP8 | — | — | **`98/100`** BF16 / **`97/100`** FP8 | **`68/68` (`100%`)** | 領域微調版（`L4`） |
| **24L 剪枝零樣本** | `7.68B` / `24L` (`[5, 6]`) | `13,184.5` BF16 | `95.93%`–`96.51%` | `96.33%`–`96.67%` | `87/100` (`209/228`) | `63/68` | 未恢復前 `ECE = 0.1331` |
| **HF `minitron-24l` v1**（`360` 筆蒸餾） | `7.68B` / `24L` (`[5, 6]`) | `8,249.4` FP8 | `97.67%` BF16 / `98.26%` FP8 | — | `87/100` (`208/228`) | `63/68` | 初版 HF 權重（`A100`） |
| **HF `minitron-24l` v2**（`3,200` 筆蒸餾） | **`7.68B` / `24L` (`[5, 6]`)** | **`8,237.2` FP8** | **`98.84%` (`170/172`)** (`kl=0.00281`) | **`97.33%` (`292/300`)** (`kl=0.00335`) | **`90/100` (`212/228` BF16 / `210` FP8)** | **`65/68`** | **零微調追平 9B 教師！**（`G4` + `L4`） |
| **Track 2B: `24L` 領域微調**（`v4` 校準） | `7.68B` / `24L` (`[5, 6]`) | **`8,248.3` FP8** | — | — | **`97/100` (`223/228`)** | **`68/68` (`100%`)** | 領域微調版（`L4`） |
| **Phase 2: `20L` 剪枝零樣本** | `6.81B` / `20L` (`[3, 5, 6]`) | — | `65.70%` (`113/172`) | `63.67%` (`191/300`) | — | — | 群組 `3` `kl=0.1682`（群組 `6` 的 `50x`） |
| **Phase 2: `20L` 蒸餾版**（`3,200` 筆蒸餾） | `6.81B` / `20L` (`[3, 5, 6]`) | `7,424.1` `w_only` | `84.30%` BF16 / `85.47%` `w_only` | `85.00%` (`255/300`) | `75/100` BF16 / `72/100` `w_only` | `55/68` BF16 | Pareto 折衷極限點（`A100`） |
| **Track 2C: `0.8B` 原版 -> 領域微調**（`v4` 校準） | `0.92B` / `24L` (`-`) | `1,899.4` BF16 | — | — | `22/100` -> **`65/100` (`184/228`)** | `15` -> `48/68` | 解凍視覺（`L4`） |

- **`minitron-24l` v2 證實 `24L`（`6x [3x GDN + 1x FullAttn]`）為最佳壓縮甜蜜點（Knee Point）**：移除群組 `[5, 6]` 的 KL 敏感度極低（`mean_kl = 0.0033` / `0.0151`），將純無標註蒸餾擴展至 `3,200` 筆（`4.02M` token、`val_v1_60 = 98.84%`、未見公開資料集 `val_real_100 = 97.33%`）後，零微調外推基準從 `87/100` 提升至 **`90/100 (65/68)`**——全面追平未剪枝的 `9.41B` 原版教師模型，同時減少 `18.38%` 參數量並將 L4 FP8 配置顯存壓縮至 **`8,237.2 MiB`（`3,405.5 rec/CU`）**。若再多移除第 3 組（`[3, 5, 6]` -> `20L`、`6.81B`），KL 敏感度驟升 50 倍（`0.1682`），蒸餾恢復後止步於 `84.30%` / `75/100`。

### 5. Confidence Cascade 門檻 Pareto 前緣（`0.8B FT 校準版 -> 9B FT 校準版`，`v4_ocr_hybrid`、L4）

| 信心門檻 `tau` | `0.8B` 直接通過率 | 升級至 `9B` 比例 | `all_100` Exact | `all_100` 決策準確率 | `orig_68` Exact | `ECE` (`10bin`) | 混合平均延遲 | 算力吞吐 (`rec/CU` @ L4) |
| :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `0.70` | **`40.0%`** (`40/100`) | `60.0%` | `97.0%` | `98.25%` | **`100.0%`** (`68/68`) | `0.0297` | **`465.6 ms`** | **`3,318`** (`+38.8%`) |
| **`0.85`** | **`22.0%`** (`22/100`) | `78.0%` | **`98.0%`** | **`98.68%`** | **`100.0%`** (`68/68`) | **`0.0128`** | **`566.3 ms`** | **`2,728`** (`+14.1%`) |
| `0.90` | `10.0%` (`10/100`) | `90.0%` | `98.0%` | `98.68%` | `100.0%` | **`0.0095`** | `607.0 ms` | `2,545` |
| `0.98`（全 `9B`） | `0.0%` (`0/100`) | `100.0%` | `98.0%` | `98.68%` | `100.0%` | `0.0137` | `646.1 ms` | `2,391` |

---

## 預訓練開源權重（`zxzinn/clef-flash-minitron-24l` v2）

已將升級為 **`3,200` 筆零外洩跨領域無標註蒸餾**（`4.02M` tokens）之 **`24` 層（`7.68B` 參數）** Minitron `3:1` 剪枝衍生模型發布至 Hugging Face（`Apache-2.0`）：

- **Hugging Face 模型庫**：[`zxzinn/clef-flash-minitron-24l`](https://huggingface.co/zxzinn/clef-flash-minitron-24l)
- **跨領域教師一致率**：`val_v1_60` 達 **`98.84%`**（`170/172`、`mean_kl=0.00281`、`choice=60/60`、`score=45/45`）；公開 MultiNLI / SQuAD v2 / AG News / SciQ 未見測試集達 **`97.33%`**（`292/300`、`mean_kl=0.00335`）。
- **零微調外推評測（`v4_ocr_hybrid`、L4 `SM89`）**：BF16（`13,172.9 MiB`）達 **`90/100 (212/228)`、`orig_68 = 65/68`**；原生 per-row FP8（配置 **`8,237.2 MiB`**、`45.37s`、`3,405.5 rec/CU`）達 **`90/100 (210/228)`、`65/68`**；`fp8_varlen_b4` 達 **`90/100 (211/228)`、`65/68`**（僅 `1/228` 翻轉）。

---

## 安裝、Python API 與伺服端啟動

```bash
pip install -e ".[all]"     # 或使用 .[server] 安裝 FastAPI + Uvicorn 伺服端套件
```

### Varlen FP8 批次推論與混合前綴快取

```python
from clef_turbo import HybridPrefixCache, load_optimized_clef, systemone_batch

model, processor, meta = load_optimized_clef(
    "zxzinn/clef-flash-minitron-24l",
    fast_head=True,
    drop_lm_head_weights=True,  # 透過 LexicalOptionCache 釋放 1,940 MiB 顯存
    fp8=True,                   # SM89+ 約 8.24 GiB；批次會自動套用 varlen 打包
    device="cuda",
)

# 1. 對共享系統/規章前綴快照快取一次（GDN 狀態 + FullAttention KV）
prefix_cache = HybridPrefixCache(max_entries=16, min_prefix_tokens=64)
tok = processor.tokenizer
prefix_ids = tok.encode(shared_policy_prompt, add_special_tokens=False)
prefix_cache.register_prefix(model, prefix_ids)

# 2. 自動前綴重用 + 無 padding varlen FP8 批次推論
responses = systemone_batch(
    model,
    processor,
    meta["joint_mod"],
    requests,
    prefix_cache=prefix_cache,
    pack_varlen=True,
)
```

### `/v1/systemone` FastAPI 伺服端

```bash
clef-turbo-serve \
  --model zxzinn/clef-flash-minitron-24l \
  --fast-model FluidInference/clef-vision-0.8b \
  --fp8 \
  --tau 0.85 \
  --precheck-mode ocr_hybrid \
  --port 8080
```

透過 [`create_app`](src/clef_turbo/server.py) 提供：`GET /healthz`、`GET /v1/metrics`、`POST /v1/systemone`、`POST /v1/systemone/batch` 與 `POST /v1/prefix/register`。

---

## 測試與重現基準

```bash
# 離線單元測試（頭部等價性、LM-head 卸載、Minitron 剪枝、FP8 過濾、Varlen、前綴快取、伺服端、RapidOCR）
python -m unittest discover -s tests -v

# Phase 1：FP8 Varlen 診斷與 b=1/4/8 + HybridPrefixCache 基準測試（CUDA GPU）
python benchmarks/run_phase1_varlen_prefix.py

# Phase 2：3,200 筆通用蒸餾（24L v2）+ 20L 剪枝曲線 + L4 SM89 驗證
python benchmarks/run_phase2_distill_and_20l.py --stage all_24l
python benchmarks/merge_and_prepare_hf.py --bundle-dir /path/to/bundle --out-dir /tmp/clef-hf-release/clef-flash-minitron-24l
python benchmarks/run_phase2_l4_pareto.py

# Track 1 & Track 2 核心基準
python benchmarks/run_track1_runtime.py
python benchmarks/run_track2ac_ft_cascade.py
python benchmarks/run_track2b_minitron_prune.py

# 打包為單檔獨立執行腳本（適用於 Google Colab）
python benchmarks/pack_for_colab.py --script benchmarks/run_phase1_varlen_prefix.py --out /tmp/packed_phase1.py
```

Colab GPU 完整實測原始 JSON 數據皆保留於 [`benchmarks/results/`](benchmarks/results/)。

## 授權條款

採用 [Apache License 2.0](LICENSE) 開源釋出。
