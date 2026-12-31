# 判斷審查意見裡的幻覺屬於哪一種

輸入一句論文審查意見和它談到的論文，模型判斷這句話錯在哪裡：引用、實體、數字、過度推論或時間。我微調了 30 億參數的 Qwen2.5，並記錄 17 組實驗，包括沒有用的。

**English summary.** Course assignment: classify a wrong peer-review sentence into one of five hallucination types, using the paper it refers to as evidence. QLoRA fine-tuning of Qwen2.5 3B raised macro F1 from 0.286 to 0.637 on 1,777 dev rows. That is above the course's weak baseline (0.60) and below the strong one (0.65). The same dev rows were used for every choice, and no test score was recorded. Some of the code was written with Claude.

![15 次訓練的 Macro F1。最高是第 12 組的 0.6367，介於課程弱基準 0.60 和強基準 0.65 之間](assets/all-runs.png)

| Macro F1（1,777 筆驗證資料） | |
|---|---|
| 第一個正確的版本 | 0.286 |
| 課程弱基準 | 0.60 |
| **最好的一組** | **0.637** |
| 課程強基準 | 0.65 |

**Macro F1** 是先算每個類別的 F1（同時看抓得準和抓得全），再平均。少數類別和多數類別一樣重要。這裡最大的類別有 1,910 筆訓練資料，最小的「時間」只有 130 筆，相差約 15 倍。

**我做的**：資料處理、檢索、訓練與評估流程、實驗設計和紀錄。題目、資料、類別和指定的模型由課程提供。有 7 個開發 commit 標明和 Claude 共同完成，部分實驗由自動排程腳本依序執行。

## 做法

![審查意見和從論文找出的相關段落一起交給 Qwen2.5 3B 加 QLoRA，輸出五種幻覺之一](assets/how-it-works.jpg)

1. **找證據**：論文太長，放不進提示詞。先用向量找 10 段相關的，再用重排模型留下 5 段。
2. **微調**：QLoRA 先把模型壓成 4 位元，再訓練一小組外加的矩陣，單張 16 GB 顯示卡就能跑。
3. **處理不平均**：少數類別答錯時 loss 比較重。權重用「頻率倒數的平方根」。
4. **回答**：模型寫出類別名稱，程式再轉成編號。

## 結果

### 哪些改動有用

| 實驗 | 改了什麼 | Macro F1 | 和當時最好的相比 |
|---|---|---|---|
| 03 | 新的提示詞，步數 300 增加到 1,500 | 0.500 | +0.194 |
| 06 | 加上檢索和重排，步數加倍 | 0.540 | +0.040 |
| 07 | 五條分類規則的提示詞、類別加權、步數再加倍 | 0.594 | +0.054 |
| 12 | LoRA 加大到 64、降低學習率、步數 8,000 | 0.637 | +0.033 |

每一次都同時改了幾件事，所以**不能說是哪一項帶來進步**。

### 哪些沒有用

| 做法 | Macro F1 | 比較對象 |
|---|---|---|
| 直接給模型更長的論文內容（04） | 0.400 | 03 的 0.500 |
| 更強的類別加權，加上難例提示詞（08） | 0.581 | 07 的 0.594 |
| 先寫理由再回答，換更大的檢索模型（17） | 0.605 | 12 的 0.637 |
| 先抽出說法、再找證據、再分類 | 0.625 | 12 的 0.637 |
| 多個模型投票 | 0.60 到 0.63 | 12 的 0.637 |

另外兩個結果值得注意：

- **檢索不一定有幫助。** 第 07 組的模型改用「論文開頭直接截斷」當證據，得到 0.601，比檢索加重排的 0.594 還高。當時的錯誤分析也認為，模型常看句子表面的字，而不是對照證據。
- **束搜尋（beam search）的結果不能用。** 紀錄是 0.280，大幅下降。整理時我發現腳本同時禁止重複三個字的片段，而提示詞裡已經有「Final Answer:」，等於擋住了正確的輸出格式。這個實驗需要重做。

完整紀錄和更正：[docs/experiments.md](docs/experiments.md)

## 執行

不需要 GPU 和資料的部分：

```bash
pip install -r ../requirements-test.txt
cd classifier
python -m pytest -q
```

訓練需要 NVIDIA GPU 和 `classifier/requirements.txt`，資料放在 `data/`：

- `train.csv`、`dev.csv`（欄位 `id, paper_id, text, label`）和 `test.csv`（沒有 `label`）
- `paper_evidence/<split>/<paper_id>.pdf`

```bash
cd classifier
python prepare_data.py --help
python train.py --config configs/exp_12_r64_lr7e5_long.yaml
python eval_run.py --config configs/final.yaml inference.adapter_path=../runs/exp_12_r64_lr7e5_long/adapter
```

訓練和推論在整理時沒有執行，因為沒有 GPU、資料和權重。

## 限制

- **所有選擇都看同一份驗證資料**，所以 0.637 會偏高。測試集的分數沒有留下來。
- 每組只跑一個隨機種子。0.6367 和 0.6370 這種差距沒有意義。
- 原始預測檔不在 repo，所以這裡的分數來自當時的實驗報告，無法重新計算。
- 「加大到 r=128」的實驗因為路徑錯誤沒有跑起來，所以不知道有沒有用。
- `classes.json` 的類別說明已經改寫成我自己的話。說明會放進提示詞，要完全重現原本的分數，需要用課程的原文。

## 公開前改了什麼

- 驗證指標的名稱對不上，用預設設定訓練到最後會出錯，已修正。
- 訓練後的預測失敗時，以前只印警告，現在會回報失敗。
- 測試用的 PDF 換成自己產生的假論文，原本是別人的論文。
- 拿掉繳交打包工具（和它的 2 個測試）、自動排程腳本和幾個一次性的檢查腳本。

## 來源

模型：[Qwen2.5-3B-Instruct 的 4 位元版本](https://huggingface.co/unsloth/Qwen2.5-3B-Instruct-bnb-4bit)（[原模型](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)用 Qwen Research License）、[all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)、[ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2)。方法：[QLoRA](https://arxiv.org/abs/2305.14314)。套件：Unsloth、TRL、PEFT、Transformers。
