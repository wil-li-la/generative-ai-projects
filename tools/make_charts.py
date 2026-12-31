"""Draw the README charts from the recorded results in this repo.

Run from anywhere: python tools/make_charts.py   (needs matplotlib)
The pathology and RAG charts read the result files. The other two use numbers
copied from the experiment logs, because no raw result files were kept.
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, GREY = "#191919", "#666666", "#e6e6e6", "#b5b5b5"
plt.rcParams.update({
    "font.family": ["PingFang TC", "Noto Sans TC", "Heiti TC", "sans-serif"],
    "font.size": 12, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID,
    "axes.titlesize": 13, "axes.titleweight": "medium", "axes.titlelocation": "left",
    "axes.unicode_minus": False,
})


def save(fig, path):
    fig.savefig(ROOT / path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def load_runs():
    """Split metrics.jsonl into runs; a new run starts at epoch 1."""
    runs = []
    for line in open(ROOT / "pathology-qa-lora/results/metrics.jsonl"):
        row = json.loads(line)
        if row["epoch"] == 1:
            runs.append([])
        runs[-1].append(row)
    return [r for r in runs if len(r) >= 4]


def pathology():
    runs = load_runs()
    best = [max(e["val_accuracy"] for e in r) for r in runs]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"wspace": 0.25})
    bins = [0.6 + 0.01 * i - 0.0025 for i in range(19)]
    a.hist(best, bins=bins, color=BLUE, rwidth=0.88)
    a.set_title(f"{len(runs)} 次訓練，各自最好的正確率")
    a.set_xlabel("驗證正確率（只用前 200 題）"); a.set_ylabel("訓練次數"); a.grid(axis="x", visible=False)
    a.text(0.602, 36, "最高的 0.77 只有\n最右邊這一次", color=INK)
    epochs = range(1, 6)
    for key, color, name in (("train_loss", BLUE, "訓練 loss"), ("val_loss", ORANGE, "驗證 loss")):
        y = []
        for e in epochs:
            v = [r[e - 1][key] for r in runs if len(r) >= e and r[e - 1][key] == r[e - 1][key]]
            y.append(sum(v) / len(v))
        b.plot(epochs, y, color=color, lw=2, marker="o", ms=7, label=name)
        b.annotate(name, (5, y[-1]), xytext=(9, -4), textcoords="offset points")
    b.set_title("第 2 輪之後開始過擬合（各次訓練的平均）")
    b.set_xlabel("訓練輪數（epoch）"); b.set_ylabel("loss"); b.set_xticks(list(epochs))
    b.set_xlim(0.8, 5.9); b.set_ylim(0, 0.42)
    save(fig, "pathology-qa-lora/assets/results.png")


def rag():
    rows = list(csv.DictReader(open(ROOT / "document-qa-rag/runs/summary.csv", encoding="utf-8")))
    by_name = {r["name"]: r for r in rows}
    # Same settings (600-character chunks, hybrid, alpha 0.5); only K and the formula differ.
    groups = [("coverage", ["k3", "k5", "D_full", "k10", "k15", "k20", "k25", "k30", "k40"], BLUE,
               "舊算法：K 越大，分數越高"),
              ("precision", ["c600_k1_hybrid", "c600_k2_hybrid", "c600_k3_hybrid"], ORANGE,
               "新算法：K 越大，分數越低")]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for formula, names, color, label in groups:
        picked = [by_name[n] for n in names]
        assert all(r["formula"] == formula for r in picked)
        x = [int(r["top_k"]) for r in picked]; y = [float(r["evidence_ta"]) for r in picked]
        ax.plot(x, y, color=color, lw=2, marker="o", ms=7, label=label)
    ax.annotate("K = 3，同一套設定\n舊 0.391，新 0.247", (3, 0.319), (6, 0.28), color=INK,
                va="center", arrowprops={"arrowstyle": "-", "color": MUTED})
    ax.plot([3, 3], [0.2465, 0.3908], color=MUTED, lw=1, ls=":")
    ax.set_title("同一套檢索，兩種算法給出相反的結論")
    ax.set_xlabel("每題交出幾段原文（K）"); ax.set_ylabel("證據分數（ROUGE-L）")
    ax.set_ylim(0.2, 0.6); ax.legend(frameon=False, loc="lower right")
    save(fig, "document-qa-rag/assets/two-formulas.png")


def hallucination():
    rows = [  # docs/experiments.md, section 2; ranges use the better end
        ("01 第一個正確的版本", 0.286), ("02 少數類別多抽樣", 0.306), ("03 新提示詞＋5 倍步數", 0.500),
        ("04 給更長的論文內容", 0.400), ("05 檢索，不重排", 0.450), ("06 檢索＋重排，3000 步", 0.5399),
        ("07 分類規則提示詞＋類別加權", 0.5937), ("08 加難例提示詞＋更強加權", 0.5812), ("10 用章節加分的檢索訓練", 0.5840),
        ("11 再加抽樣", 0.6035), ("12 LoRA r=64，8000 步", 0.6367), ("13 再加抽樣", 0.6052),
        ("14 時間類別再加權", 0.6355), ("16 換回推理提示詞", 0.4773), ("17 先寫理由再回答", 0.6048)]
    fig, ax = plt.subplots(figsize=(10, 6))
    best = max(v for _, v in rows)
    for i, (name, v) in enumerate(rows):
        ax.barh(i, v, height=0.68, color=BLUE if v == best else GREY)
        ax.text(v - 0.008, i, f"{v:.4f}", va="center", ha="right", fontsize=11,
                color="white" if v == best else INK)
    ax.set_yticks(range(len(rows)), [n for n, _ in rows], color=INK); ax.invert_yaxis()
    for x, name in ((0.60, "課程弱基準 0.60"), (0.65, "強基準 0.65")):
        ax.axvline(x, color=ORANGE, lw=1.5, ls="--")
        ax.text(x, -0.9, name, ha="right" if x < 0.62 else "left", fontsize=11)
    ax.set_xlim(0, 0.74); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Macro F1（同一份 1,777 筆驗證資料）")
    save(fig, "hallucination-classifier/assets/all-runs.png")


def diffusion():
    steps = [10, 20, 30, 40]  # docs/experiments.md, H1 to H4
    arms = [("UNet＋DDPM（交出的做法）", [94.7, 70.5, 62.9, 59.6], BLUE),
            ("UNet＋flow matching", [87.1, 62.4, 56.4, 53.8], ORANGE),
            ("DiT＋DDPM", [103.0, 93.3, 76.6, 73.5], AQUA),
            ("DiT＋flow matching", [124.7, 87.1, 89.3, 83.2], YELLOW)]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for name, y, color in arms:
        ax.plot(steps, y, color=color, lw=2, marker="o", ms=7)
        ax.annotate(f"{name} {y[-1]}", (40, y[-1]), xytext=(10, -4), textcoords="offset points")
    ax.set_title("四種組合的 FID（越低越像真圖，1,000 張估計）")
    ax.set_xlabel("訓練步數（千步）"); ax.set_ylabel("FID"); ax.set_xticks(steps)
    ax.set_xlim(8, 54); ax.set_ylim(40, 130)
    save(fig, "conditional-diffusion/assets/four-combinations.png")


def unet_drawing():
    """Channel counts of the model that was trained: base 96, multipliers 1, 2, 4, 4."""
    fig, ax = plt.subplots(figsize=(10, 6.2)); ax.axis("off")
    ax.set_xlim(0, 100); ax.set_ylim(0, 62)

    def box(x, y, w, h, title, sub, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc=color, ec="none"))
        ax.text(x + w / 2, y + h * (0.66 if sub else 0.5), title, ha="center", va="center", fontsize=17)
        if sub:
            ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=13)

    def arrow(p, q, dashed=False):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=18, lw=2.2, color=INK,
                                     ls=(0, (4, 3)) if dashed else "-", shrinkA=0, shrinkB=0))

    levels = [("64×64", 96), ("32×32", 192), ("16×16", 384)]
    for i, (size, ch) in enumerate(levels):
        y = 47 - 12 * i; x = 3 + 8 * i
        box(x, y, 23, 9, size, f"{ch} 通道", "#ffd042"); box(100 - x - 23, y, 23, 9, size, f"{ch} 通道", "#ffd042")
        arrow((x + 24, y + 4.5), (100 - x - 24, y + 4.5), dashed=True)
        arrow((x + 15, y - 0.3), (x + 18, y - 2.8)); arrow((100 - x - 18, y - 2.8), (100 - x - 15, y - 0.3))
    box(27, 11, 46, 9, "8×8", "384 通道", "#ffd042")
    box(5, 0, 90, 7.5, "條件：動物＋物品＋時間步，送進每一層", None, "#f78fb3")
    arrow((50, 7.8), (50, 10.7))
    ax.text(14.5, 59, "加雜訊的圖", ha="center", fontsize=16); ax.text(85.5, 59, "預測的去雜訊方向", ha="center", fontsize=16)
    save(fig, "conditional-diffusion/assets/unet.png")


if __name__ == "__main__":
    pathology(); rag(); hallucination(); diffusion(); unet_drawing()
