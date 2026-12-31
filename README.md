# 生成式 AI 課程的四個專案

2026 年春季一門生成式 AI 課的四份作業：微調小型語言模型、用檢索回答論文問題、判斷幻覺種類、從頭訓練圖像生成模型。每個資料夾可以單獨看，都有自己的 README、測試和實驗紀錄。

**English summary.** Four course projects from spring 2026: LoRA fine-tuning for pathology multiple-choice questions, retrieval-augmented question answering over papers, classifying hallucination types in peer reviews, and a class-conditional diffusion model trained from scratch. Each README gives the main result, the runs that failed, and how far the number can be trusted. AI coding tools were used, and they wrote much of the retrieval project. Course data, model weights and generated images are not included.

| 專案 | 做什麼 | 主要結果 | 看數字前要知道 |
|---|---|---|---|
| [病理選擇題](pathology-qa-lora/) | 用 LoRA 微調 Llama 3.2 1B，回答四選一題目 | 最高 77%，各次訓練的中位數 72%；一律猜最多的答案是 33.5% | 只用 200 題驗證，77% 是 269 次裡最高的一次 |
| [論文問答](document-qa-rag/) | 先從論文找出相關段落，再讓 Llama 3.2 3B 回答 | 本機的證據分數從 0.355 調到 0.390 | 是在調參數用的 100 篇上量的。課程回傳過的分數最高只有 0.248，強基準是 0.262；最後一版的回傳分數沒有留下 |
| [幻覺分類](hallucination-classifier/) | 微調 Qwen2.5 3B，把審查意見裡的錯誤分成五種 | Macro F1 從 0.286 到 0.637 | 沒有到課程強基準 0.65 |
| [條件圖像生成](conditional-diffusion/) | 從頭訓練擴散模型，畫「動物＋物品」 | FID 40.15；課程最高一級是 49.25 以下 | 自己量的，沒有留下排行榜分數 |

## 三個最值得看的地方

1. **分數的算法錯了，結論就會相反。** 論文問答專案一開始用錯評分公式，一路把交出的段落加到 40 段。對照課程回傳的分數後發現算法不對，改成只交 1 段。[兩種算法的比較](document-qa-rag/README.md#兩種算法給出相反的結論)
2. **連真實照片都拿到很差的分數，那就是尺壞了。** 圖像生成專案的 FID 一開始高得不合理。拿真的訓練圖去量也得到 335，才發現特徵抽取器和參考檔不是同一套。[紀錄](conditional-diffusion/docs/adr/0002-fid-uses-pytorch-fid-inception.md)
3. **失敗的實驗都留著。** 幻覺分類專案列出 15 次有結果的訓練，其中 8 次沒有超過當時最好的成績。[全部的結果](hallucination-classifier/README.md#結果)

## 快速檢查

不需要 GPU、資料或模型權重。Python 3.11。下面的指令會裝 PyTorch，約需 1 GB 空間。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-test.txt
./run_tests.sh
```

這些測試檢查資料處理、檢索、評分和模型形狀。它們不會重現表格裡的分數，因為那需要課程資料和 GPU。

圖表由 `python tools/make_charts.py` 從紀錄畫出來。

## 哪些是我做的，哪些不是

- 題目、資料、評分方式和基準分數由課程提供，沒有放在這裡。各 README 用自己的話說明任務。
- AI 寫程式工具參與了這些專案。論文問答的 38 個 commit 裡，37 個的作者是 Codex。幻覺分類有 7 個開發 commit 標明和 Claude 共同完成。另外兩個專案也留有給 AI 工具看的說明檔，但沒有記錄哪些程式是它寫的。
- 公開前的整理也用了 AI：改檔名、刪除課程資料、修正幾個錯誤、補測試和重寫 README。各 README 的「公開前改了什麼」有列出來。

## 授權

還沒有選授權條款。模型和套件各有自己的授權，列在各 README 的「來源」。
