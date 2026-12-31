# 用 LoRA 微調 Llama 3.2 1B 回答病理選擇題

給一題病理學選擇題和四個選項，模型回答哪一個是對的。我用 LoRA 微調一個 10 億參數的模型，並用自動搜尋試了 200 多組設定。

**English summary.** Course assignment: fine-tune Llama 3.2 1B Instruct with LoRA on 8,100 pathology multiple-choice questions. The best run reached 77% on validation, but that is the maximum of 269 runs, each checked on only 200 questions. The median run reached 72%, and a 3-fold check averaged 71.7%. Always guessing the most common answer gives 33.5%. No score for the untuned model or the held-out Kaggle test was recorded.

![左：262 次訓練的最好正確率分布，多數在 0.70 到 0.75，最高 0.77 只有一次。右：第 2 輪後訓練 loss 繼續下降，驗證 loss 上升](assets/results.png)

| | 正確率 |
|---|---|
| 一律猜最常見的答案 | 33.5% |
| 三折交叉驗證的平均（標準差 3.7 點） | 71.7% |
| 各次訓練最好一輪的中位數 | 72.0% |
| 最好的一次 | **77.0%** |

**能合理說的是「大約 72%」，不是 77%。** 原因有兩個：

- 每次只用驗證集的前 200 題計分。以 77% 來算，95% 信賴區間大約是正負 6 個百分點。
- 77% 是從 269 次訓練裡挑最高的，會偏向運氣好的那一次。

**我做的**：資料切分、三種提示詞、LoRA 訓練與評估流程、超參數搜尋。題目和資料由課程提供。repo 裡有給 AI 寫程式工具看的說明檔，但沒有記錄哪些程式是 AI 寫的。

## 做法

![病理題目和四個選項進入 Llama 3.2 1B，只訓練 rank 16 的 LoRA，輸出一個選項](assets/how-it-works.jpg)

（圖上的 A 到 D 是示意，程式裡的選項是 0 到 3。）

- **LoRA**：原本的權重不動，只在旁邊加一小組可以訓練的矩陣。這裡的大小（rank）是 16，加在注意力層和前饋層。
- **只對答案算 loss**：提示詞的部分遮掉，模型只學最後那個數字。
- **資料**：9,000 題，按答案比例分成 8,100 題訓練、900 題驗證。我檢查過，兩邊沒有題目文字完全相同的題目。
- **搜尋**：用 W&B 的貝氏搜尋調學習率、輪數、批次大小、長度、提示詞和隨機種子。四份設定在 `configs/`。

## 從紀錄看到什麼

- **第 2 輪之後就過擬合。** 262 次完整訓練裡，183 次的驗證 loss 在第 2 輪最低，之後上升。正確率還會再升一點，所以挑出來的模型多半是第 3 到第 5 輪。
- **分數起伏很大。** 三折的結果是 75.0%、66.5%、73.5%，最高和最低差了 8.5 個百分點。
- **「推理」提示詞不會寫出推理。** `cot` 模式只要求模型在心裡想，輸出仍然只有一個數字。它和一般的思維鏈提示不同。

## 執行

需要 Python 3.11。不需要模型和資料的部分：

```bash
pip install -r requirements.txt
python -m pytest -q
python main.py plot-metrics --metrics-path results/best_run.jsonl --output-path curves.png
```

訓練需要 NVIDIA GPU、Hugging Face 上 Llama 3.2 的使用權限，以及兩個檔案：`dataset/dataset.csv`（欄位 `question_id, question, opa, opb, opc, opd, ans`，`ans` 是 0 到 3）和 `dataset/benchmark.csv`（沒有 `ans` 的測試題）。課程資料沒有放在這裡。

```bash
python main.py prepare-data
python main.py train-baseline --prompt-mode few_shot --epochs 5 --batch-size 4 --max-length 256 --learning-rate 2.2e-5
python main.py evaluate
```

訓練和評估在整理時沒有執行，因為沒有 GPU 和模型權重；`prepare-data` 用假資料測過。最好那一次的完整超參數沒有存在 repo 裡，所以上面的設定只是同一個範圍內的例子。

## 紀錄檔

| 檔案 | 內容 |
|---|---|
| `results/metrics.jsonl` | 269 次訓練、1,312 筆逐輪紀錄。沒有寫設定，所以不能反查哪一次用了什麼參數 |
| `results/best_run.jsonl` | 其中正確率 0.77 的那一次 |
| `results/global_best.json` | 存下模型的那一次，正確率是 0.765，不是 0.77 |
| `results/cv_summary.jsonl` | 三折交叉驗證。當時的程式沒有留下來 |

## 限制

- 沒有量過微調前的模型。因此不能說微調帶來多少進步。
- 沒有留下 Kaggle 測試集的分數。
- `few_shot` 提示詞裡的示範題來自訓練資料，沒有出現在驗證集。
- 調參數和報告成績用的是同一份驗證資料。
- 不能當作醫療建議使用。

## 公開前改了什麼

- 拿掉「多數決」。原本每題問 3 次再投票，但解碼方式是固定的，3 次答案一定相同，只是多花 3 倍時間。
- 說明文字原本寫 80/20 切分，程式實際是 90/10，已改正。
- 新增 `tests/`，並從紀錄中取出 `best_run.jsonl`。

## 來源

模型是 Meta 的 [Llama 3.2 1B Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct)（Llama 3.2 Community License）。方法來自 [LoRA](https://arxiv.org/abs/2106.09685)。使用 PyTorch、Transformers、PEFT 和 Weights & Biases。
