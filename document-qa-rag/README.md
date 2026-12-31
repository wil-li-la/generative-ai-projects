# 用檢索回答論文問題（RAG）

給一篇自然語言處理論文和一個問題，程式先找出最相關的原文段落，再讓 Llama 3.2 3B 只根據那段原文回答。

**English summary.** Course assignment: answer questions about NLP papers and hand in the supporting passage. Tuning raised the local evidence score (ROUGE-L overlap) from 0.355 to 0.390, on the same 100 public papers used for tuning. The course's own scoring returned at most 0.248 for earlier versions, below its strong baseline of 0.262, and the result for the final version was not recorded. Halfway through, the local scoring formula turned out to be wrong. Fixing it reversed the main design choice, from 40 passages per question to one. Most of the code was written with OpenAI Codex.

![同一套檢索設定，舊算法的分數隨段落數上升，新算法的分數隨段落數下降；K 等於 3 時舊 0.391、新 0.247](assets/two-formulas.png)

| 在哪裡量的 | 版本 | 證據分數 |
|---|---|---|
| 本機，100 篇公開論文 | 完整的混合檢索，交 1 段 | 0.355 |
| 本機，100 篇公開論文 | **最後的設定，交 1 段** | **0.390** |
| 課程回傳 | 較早的版本 | 0.233 |
| 課程回傳 | 中間的版本，交 2 段 | 0.248 |
| 課程回傳 | 最後的設定 | 沒有留下紀錄 |

課程的弱基準是 0.212，強基準是 0.262。**本機的 0.390 不能直接拿來說「超過強基準」**：回傳的分數一直比本機低，例如同一份較早的答案，本機算 0.381，課程回傳 0.233。

**誰做的**：原本的 38 個 commit 裡有 37 個的作者是 Codex，也就是說大部分程式由 AI 寫成。題目、資料和評分方式由課程提供。

## 兩種算法給出相反的結論

證據分數比的是交出去的段落和標準答案段落有多像（ROUGE-L，看兩段文字有多少相同順序的字）。交 K 段時，要怎麼平均？

| | 舊算法（coverage） | 新算法（precision） |
|---|---|---|
| 問的是 | 每段標準答案，有沒有被找到 | 交出的每一段，有沒有用 |
| 多交一段 | 分數不會變低 | 不相關的段落會拉低分數 |
| 這樣調出來的 K | 40 | 1 |

一開始本機用舊算法，K 從 7 加到 40、再改切塊大小，分數從 0.459 升到 0.642。看起來進步很多，其實主要是算法獎勵多交。

後來課程回傳的分數是 K=2 得 0.2479、K=3 得 0.2241。除了 K 以外設定相同，段落變多，分數卻變低。舊算法不可能出現這種結果。換成新算法之後，最好的選擇變成只交 1 段。

所以 **0.642 和 0.390 不能相比**。`runs/summary.csv` 的 `formula` 欄標出每一列用哪一種算法。

## 做法

![問題先改寫，再同時用 BM25 和向量搜尋論文段落，合併排名後重排，最後由 Llama 3.2 3B 回答並附上原文](assets/how-it-works.jpg)

這是完整的設計。**最後的設定關掉了「改寫問法」和「BM25」**，因為在新算法下，關掉的分數比較高。

1. **切塊**：把論文切成約 450 字元的段落，前後重疊 90 字元。
2. **向量搜尋**：把問題和段落轉成向量，找意思接近的（embeddinggemma-300m）。
3. **重排**：用另一個較慢但較準的模型，重新評估前 30 段（bge-reranker-v2-m3）。最後的分數有 15% 來自重排、85% 來自原本的排名。
4. **回答**：把最好的 1 段交給 Llama 3.2 3B，透過本機的 Ollama 執行。

## 有幫助的，沒有幫助的

全部用新算法，每段 450 字元。

| 改動 | 分數 | |
|---|---|---|
| 混合檢索（改寫＋BM25＋向量），重排占 50%，交 1 段 | 0.355 | 起點 |
| 只用向量，不看重排分數 | 0.350 | |
| 只用向量，重排占 15% | **0.390** | 採用 |
| 只用向量，完全聽重排的 | 0.348 | 比各占一部分差 |
| 只用向量，重排占 30%，交 2 段 | 0.303 | 多一段就下降 |
| 只用向量，重排占 30%，交 3 段 | 0.274 | 再下降 |
| 依分數自動決定交幾段（5 種門檻） | 0.251 到 0.346 | 都輸給固定交 1 段 |

重排占比 10%、12%、15%、17%、20% 的分數是 0.374、0.383、0.390、0.388、0.381。差距很小，又只有 100 篇，15% 是否真的最好並不確定。

看全部紀錄：`python bench.py list`

## 執行

```bash
pip install -r requirements.txt
python -m pytest -q
python bench.py list
```

完整流程還需要 [Ollama](https://ollama.com)、`ollama pull llama3.2:3b`，以及 Hugging Face 上 embeddinggemma 的使用權限（設定環境變數 `HF_TOKEN`）。

```bash
python main.py --dataset data/public_dataset.json --output predictions.json
python scoring.py predictions.json --dataset data/public_dataset.json
```

資料是一個 JSON 陣列，每筆有 `title`、`full_text`、`question`，評分時還要有 `evidence`（標準答案段落的陣列）。課程資料沒有放在這裡。整理時只執行了測試和 `bench.py list`，沒有下載模型跑完整流程。

## 限制

- 0.390 是在調參數用的 100 篇上量的，會偏高。最後一版在課程那邊的分數沒有留下來。當時只在 commit 裡預估大約 0.32，沒有證實。
- 沒有正式記錄最後設定的**答案正確率**。只給模型 1 段原文，可能讓證據分數變好、答案變差，這件事沒有驗證。
- 課程的分數看字面重疊，不看意思。換句話說的好證據會被扣分。
- 每題都已經知道要看哪一篇論文，所以這裡沒有處理「從很多文件裡找」的問題。

## 公開前改了什麼

- `summary.csv` 加上 `formula` 欄，`bench.py list` 不再把兩種算法混在一起排名。
- Ollama 沒開時，程式會用證據的第一句當答案。以前不會提示，現在會印出警告。
- 拿掉課程提供的評分程式、用小模型評答案的腳本、沒用到的套件，並改掉含學號的檔名。

## 來源

模型：[Llama 3.2 3B](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)、[embeddinggemma-300m](https://huggingface.co/google/embeddinggemma-300m)、[bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)。套件：sentence-transformers、rank-bm25、rouge-score。
