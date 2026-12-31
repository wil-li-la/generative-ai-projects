# 從頭訓練擴散模型，畫「動物＋物品」

指定一種動物和一種物品，模型畫出一張 64×64 的圖，例如「鯊魚＋球鞋」。模型沒有用任何預訓練的生成權重。我還用相近大小的模型比較了兩種架構和兩種訓練方法。

**English summary.** Course assignment: train a class-conditional image generator from scratch on 4,799 images covering 100 animal and object pairs. The submitted model is a 62.5M-parameter UNet trained as a v-prediction DDPM. It scored FID 40.15 and CLIP-T 0.2771, both inside the course's top tier (49.25 or lower, 0.2703 or higher). I measured these scores myself; no leaderboard result was recorded. In a two-by-two comparison, UNet beat a similar-sized transformer. The training set may only be used for the course, so no images are shown.

![四種組合在 1 萬到 4 萬步的 FID。4 萬步時 UNet 加 flow matching 是 53.8，UNet 加 DDPM 是 59.6，DiT 加 DDPM 是 73.5，DiT 加 flow matching 是 83.2](assets/four-combinations.png)

| | FID（越低越好） | CLIP-T（越高越好） |
|---|---|---|
| 課程最高一級的門檻 | 49.25 以下 | 0.2703 以上 |
| **交出的模型，2,000 張** | **40.15** | **0.2771** |
| 真的訓練圖，當作參考 | 24.3 | 0.2736 |

- **FID** 比較兩批圖的整體特徵有多接近。
- **CLIP-T** 用另一個模型 CLIP 判斷圖和文字「a cat and a pizza」有多符合。生成圖的分數比真圖還高，可見它只能粗略判斷內容對不對，不代表畫得比真圖好。

**我做的**：模型、擴散和取樣、訓練、評分與比較實驗，沒有用 diffusers 之類的現成流程。題目、資料、參考統計檔和評分門檻由課程提供。原本的 repo 有給 Claude Code 看的說明檔，但沒有記錄哪些程式是 AI 寫的。

## 為什麼這裡沒有圖

訓練圖只能用在那門課，所以沒有放。生成的圖是否可以公開還沒有確認，因此也先不放。

## 做法

![UNet 的四層：64×64 有 96 個通道、32×32 有 192 個、16×16 和 8×8 各有 384 個。動物、物品和時間步送進每一層](assets/unet.png)

1. **加雜訊再學著去掉**：訓練時把圖混入不同份量的雜訊，模型學會往乾淨的圖走。
2. **給條件**：動物和物品各有一個可學習的向量，合起來調整每一層。10 種動物和 10 種物品共 100 種組合。
3. **加強條件**：訓練時有 10% 的機會拿掉條件。畫圖時同時算「有條件」和「沒條件」，再往有條件的方向放大 4 倍（classifier-free guidance）。
4. **用平均後的權重**：另外保存一份訓練過程的移動平均（EMA）。
5. **取樣**：從純雜訊開始，用 DDIM 走 100 步。

交出的模型是 UNet 加 DDPM，在第 5 萬步取平均後的權重。

## 兩個關鍵的發現

**評分用的尺不對。** 一開始 FID 大約 370，差得不合理。我改拿真的訓練圖去量，結果也有 335。查下去發現，課程附的參考檔是用 `pytorch-fid` 的特徵算的，評分程式卻用 torchvision 的特徵。換成同一套之後，真圖是 24.3。[完整紀錄](docs/adr/0002-fid-uses-pytorch-fid-inception.md)

**要評的是平均後的權重。** 第 4 萬步的 CLIP-T 卡在 0.266，調整放大倍率也過不了門檻。到第 5 萬步改評平均後的權重，FID 是 40.1、CLIP-T 是 0.276，兩項都過。紀錄裡原始權重的數字是 45 和 0.266，但這和第 4 萬步的數字相同，可能不是同一步量的。所以進步裡也可能有多訓練 1 萬步的功勞。

## 哪一種組合比較好

4 萬步時，每種各畫 1,000 張估計：

| FID / CLIP-T | DDPM | flow matching |
|---|---|---|
| **UNet**（卷積，6,249 萬個參數） | 59.6 / 0.2666 | **53.8 / 0.2669** |
| **DiT**（transformer，6,321 萬個參數） | 73.5 / 0.2483 | 83.2 / 0.2540 |

- **UNet 比 DiT 好**，在兩種訓練方法下都是。這裡只有 4,799 張圖。
- **flow matching 在 UNet 上比較好，但這個比較不完全公平。** UNet 加 DDPM 用的是 25 萬步的學習率排程，在第 4 萬步時學習率還很高；其他三組記錄為 4 萬步的訓練。flow matching 取樣時呼叫模型的次數也大約是兩倍。
- **交出的不是表格裡最好的組合。** UNet 加 DDPM 先達到課程最高一級，所以就交了它，flow matching 是之後才比較的。

每種組合只跑一次，沒有重複不同的隨機種子。[逐步的紀錄](docs/experiments.md)

## 執行

```bash
pip install -r requirements.txt
python -m pytest -q
```

測試用隨機權重在 CPU 上檢查：參數數量、四種組合都能算 loss 和取樣，以及模型完全正確時，取樣能還原原圖。

訓練和評分需要 NVIDIA GPU，還有課程的 `data/train.csv`、`data/generate.csv`、訓練圖和 `ref/` 參考檔。這些都沒有放在這裡，所以整理時沒有重跑分數。

```bash
python src/train.py --out outputs/unet_ddpm
python src/generate.py --weights outputs/unet_ddpm/model.pth --steps 100 --guidance 4.0 --seed 42
python src/eval_local.py --image_dir generated_images
```

`model.pth` 會隨訓練更新，內容是平均後的權重。原本的結果在第 5 萬步取出，不是跑完預設的 25 萬步。

## 限制

- 分數是自己量的。當時決定第一次上傳後要和排行榜核對，但沒有留下結果。
- 放大倍率、取樣步數和停止的時間點，都是看著同一份參考檔挑的。
- 沒有檢查模型是不是記住了訓練圖。
- 模型只認得這 100 種組合，不能輸入任意文字。

## 公開前改了什麼

- `generate.py` 可以選四種組合，也能在 CPU 上執行。以前只支援交出的那一種。
- 評分程式的說明原本寫「和排行榜完全一樣」，但用的特徵並不同，已改正。
- 原本 README 的訓練指令（3 萬步、批次 128）和實際跑法（批次 64、第 5 萬步）不符，已改正。
- 新增 `tests/`，拿掉課程檔案和打包工具。

## 來源

架構與方法參考 [ADM](https://arxiv.org/abs/2105.05233)、[DiT](https://arxiv.org/abs/2212.09748)、[SiT](https://arxiv.org/abs/2401.08740)、[v-prediction](https://arxiv.org/abs/2202.00512)、[classifier-free guidance](https://arxiv.org/abs/2207.12598) 和 [DDIM](https://arxiv.org/abs/2010.02502)。評分用 [pytorch-fid](https://github.com/mseitzer/pytorch-fid) 和 [open_clip](https://github.com/mlfoundations/open_clip)。
