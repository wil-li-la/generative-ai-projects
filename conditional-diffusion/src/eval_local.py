"""Local scoring: FID and CLIP-T.

FID: pytorch-fid InceptionV3 features against the course's test_mu/test_sigma.
CLIP-T: open_clip ViT-B-32-quickgelu/openai, mean cosine(image, prompt) over
generate.csv. Whether the leaderboard uses the same extractor was not recorded."""
import argparse
import glob
import os

import numpy as np
import torch

import sys; sys.path.insert(0, os.path.dirname(__file__))
from data import read_csv

# NOTE: the scoring script supplied by the course computes FID with torchvision
# inception_v3(fc=Identity), but the provided test_mu/test_sigma were computed
# with the canonical pytorch-fid InceptionV3 (verified: real-vs-ref FID = 24.3
# and corr=0.995 with pytorch-fid, vs 335 / corr=0.055 with torchvision). The
# course thresholds (49-90) match pytorch-fid. So we score with pytorch-fid.
# See docs/adr/0002.

FID_TIERS = [(49.2545, 100), (58.0755, 90), (75.0642, 80), (90.0142, 70)]   # <=
CLIPT_TIERS = [(0.2703, 100), (0.2618, 90), (0.2536, 80), (0.2170, 70)]      # >=


def fid_tier(f):
    for thr, pct in FID_TIERS:
        if f <= thr:
            return pct
    return 0


def clipt_tier(c):
    for thr, pct in CLIPT_TIERS:
        if c >= thr:
            return pct
    return 0


def compute_fid(image_dir, ref_dir, device):
    """FID with the canonical pytorch-fid InceptionV3 (matches the provided
    reference stats)."""
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    from PIL import Image
    from scipy import linalg
    from pytorch_fid.inception import InceptionV3

    paths = glob.glob(os.path.join(image_dir, "**", "*.png"), recursive=True)
    real_mu = np.load(os.path.join(ref_dir, "test_mu.npy"))
    real_sigma = np.load(os.path.join(ref_dir, "test_sigma.npy"))

    class DS(Dataset):
        def __init__(self, p): self.p = p; self.t = transforms.ToTensor()
        def __len__(self): return len(self.p)
        def __getitem__(self, i): return self.t(Image.open(self.p[i]).convert("RGB"))

    model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()
    dl = DataLoader(DS(paths), batch_size=64, num_workers=4, pin_memory=True)
    feats = []
    with torch.no_grad():
        for b in dl:
            f = model(b.to(device))[0].squeeze(-1).squeeze(-1)
            feats.append(f.cpu().numpy())
    del model
    feats = np.concatenate(feats)
    mu, sigma = feats.mean(0), np.cov(feats, rowvar=False)
    cov, _ = linalg.sqrtm(real_sigma @ sigma, disp=False)
    if np.iscomplexobj(cov):
        cov = cov.real
    d = real_mu - mu
    return float(d @ d + np.trace(real_sigma + sigma - 2 * cov)), len(paths)


@torch.no_grad()
def compute_clipt(image_dir, csv_path, device):
    import open_clip
    from PIL import Image
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32-quickgelu", pretrained="openai")
    model = model.to(device).eval()
    tok = open_clip.get_tokenizer("ViT-B-32-quickgelu")
    rows = read_csv(csv_path)
    sims = []
    B = 256
    for i in range(0, len(rows), B):
        chunk = rows[i:i + B]
        imgs = torch.stack([preprocess(Image.open(
            os.path.join(image_dir, r["id"])).convert("RGB")) for r in chunk]).to(device)
        toks = tok([r["prompt"] for r in chunk]).to(device)
        ie = model.encode_image(imgs); ie /= ie.norm(dim=-1, keepdim=True)
        te = model.encode_text(toks); te /= te.norm(dim=-1, keepdim=True)
        sims.append((ie * te).sum(-1).cpu())
    return float(torch.cat(sims).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_dir", default="generated_images")
    ap.add_argument("--ref_dir", default="ref")
    ap.add_argument("--csv", default="data/generate.csv")
    ap.add_argument("--no_fid", action="store_true")
    args = ap.parse_args()
    dev = "cuda"

    clipt = compute_clipt(args.image_dir, args.csv, dev)
    fid, n = (None, None) if args.no_fid else compute_fid(args.image_dir, args.ref_dir, dev)

    print(f"\n=== local eval ({args.image_dir}) ===")
    if fid is not None:
        print(f"images        : {n}")
        print(f"FID           : {fid:.4f}   -> tier {fid_tier(fid)}%")
    print(f"CLIP-T        : {clipt:.4f}   -> tier {clipt_tier(clipt)}%")
    if fid is not None:
        grade = 0.5 * fid_tier(fid) + 0.5 * clipt_tier(clipt)
        pf = (90.0142 - fid) / (90.0142 - 49.2545)
        pc = (clipt - 0.2170) / (0.2703 - 0.2170)
        print(f"tier-grade    : {grade:.1f}%")
        print(f"combined proxy: {0.5*pf + 0.5*pc:.3f}  (pF={pf:.2f} pC={pc:.2f})")


if __name__ == "__main__":
    main()
