"""Diagnostics for the CLIP-T target: (1) the ceiling = CLIP-T of REAL training
images vs their true prompts; (2) CLIP-T of generated images across guidance."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
import torch, open_clip
from PIL import Image
from data import read_csv

dev = "cuda"
model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai")
model = model.to(dev).eval()
tok = open_clip.get_tokenizer("ViT-B-32-quickgelu")


@torch.no_grad()
def clipt(image_dir, rows, prompt_fn):
    sims = []
    B = 128
    for i in range(0, len(rows), B):
        chunk = rows[i:i + B]
        imgs = torch.stack([preprocess(Image.open(os.path.join(image_dir, r["id"])).convert("RGB"))
                            for r in chunk]).to(dev)
        toks = tok([prompt_fn(r) for r in chunk]).to(dev)
        ie = model.encode_image(imgs); ie /= ie.norm(dim=-1, keepdim=True)
        te = model.encode_text(toks); te /= te.norm(dim=-1, keepdim=True)
        sims.append((ie * te).sum(-1).cpu())
    return float(torch.cat(sims).mean())


if __name__ == "__main__":
    # 1. real-image ceiling
    train = read_csv("data/train.csv")
    pf = lambda r: f"a {r['animal']} and a {r['object']}"
    print(f"CEILING  real train images : CLIP-T = {clipt('data/trainset', train, pf):.4f}")
    # 2. generated dirs passed as args: dir=guidance label
    for arg in sys.argv[1:]:
        label, d = arg.split("=")
        gen = read_csv("data/generate.csv")
        print(f"GEN g={label:>4} ({d}): CLIP-T = {clipt(d, gen, lambda r: r['prompt']):.4f}")
