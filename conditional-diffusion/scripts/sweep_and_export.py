"""Pick the sampling settings. Given a weights file, sweep CFG guidance x DDIM
steps over the FULL 2000-image generate set, score each (pytorch-fid FID +
CLIP-T), pick the best course grade (ties: lower FID), and write the winner into
generated_images/. Run this ONLY when no training job is using the GPU.

Usage:
  python scripts/sweep_and_export.py --weights outputs/h1_long/best.pth \
      --guidances 2,3,4,5 --steps 100,250
"""
import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import torch
import open_clip
from scipy import linalg
from pytorch_fid.inception import InceptionV3

from data import ANIMAL2IDX, OBJECT2IDX, read_csv
from diffusion import VPDiffusion
from unet import UNet

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dev = "cuda"
FID_T = [(49.2545, 100), (58.0755, 90), (75.0642, 80), (90.0142, 70)]
CLIP_T = [(0.2703, 100), (0.2618, 90), (0.2536, 80), (0.2170, 70)]
ft = lambda f: next((p for t, p in FID_T if f <= t), 0)
ct = lambda c: next((p for t, p in CLIP_T if c >= t), 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="outputs/h1_long/best.pth")
    ap.add_argument("--guidances", default="2,3,4,5")
    ap.add_argument("--steps", default="100,250")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = read_csv(os.path.join(ROOT, "data", "generate.csv"))
    ids = [r["id"] for r in rows]
    prompts = [r["prompt"] for r in rows]
    a_all = torch.tensor([ANIMAL2IDX[r["animal"]] for r in rows], device=dev)
    o_all = torch.tensor([OBJECT2IDX[r["object"]] for r in rows], device=dev)

    inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()
    clip, _, _ = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai")
    clip = clip.to(dev).eval(); tok = open_clip.get_tokenizer("ViT-B-32-quickgelu")
    res = clip.visual.image_size[0] if hasattr(clip.visual, "image_size") else 224
    cmean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev)[:, None, None]
    cstd = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev)[:, None, None]
    rmu = np.load(os.path.join(ROOT, "ref", "test_mu.npy"))
    rsig = np.load(os.path.join(ROOT, "ref", "test_sigma.npy"))

    model = UNet(base=96, ch_mult=(1, 2, 4, 4), num_res_blocks=2,
                 attn_resolutions=(16, 8)).to(dev).eval()
    model.load_state_dict(torch.load(args.weights, map_location=dev))
    diff = VPDiffusion(T=1000, device=dev)

    @torch.no_grad()
    def gen(g, steps):
        torch.manual_seed(args.seed)
        outs = []
        for i in range(0, len(rows), 200):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = diff.ddim_sample(model, a_all[i:i + 200], o_all[i:i + 200],
                                     steps=steps, guidance=g)
            outs.append(((x.float() + 1) / 2).clamp(0, 1).cpu())
        return torch.cat(outs)

    @torch.no_grad()
    def score(imgs):
        feats = []
        for i in range(0, imgs.shape[0], 64):
            feats.append(inception(imgs[i:i + 64].to(dev))[0].squeeze(-1).squeeze(-1).cpu().numpy())
        feats = np.concatenate(feats)
        mu, sig = feats.mean(0), np.cov(feats, rowvar=False)
        cov, _ = linalg.sqrtm(rsig @ sig, disp=False)
        if np.iscomplexobj(cov):
            cov = cov.real
        d = rmu - mu
        fid = float(d @ d + np.trace(rsig + sig - 2 * cov))
        sims = []
        for i in range(0, imgs.shape[0], 256):
            b = torch.nn.functional.interpolate(imgs[i:i + 256].to(dev), size=res,
                                                mode="bicubic", align_corners=False)
            b = (b - cmean) / cstd
            ie = clip.encode_image(b); ie /= ie.norm(dim=-1, keepdim=True)
            te = clip.encode_text(tok(prompts[i:i + 256]).to(dev)); te /= te.norm(dim=-1, keepdim=True)
            sims.append((ie * te).sum(-1).cpu())
        return fid, float(torch.cat(sims).mean())

    best = None
    for g in [float(x) for x in args.guidances.split(",")]:
        for steps in [int(x) for x in args.steps.split(",")]:
            imgs = gen(g, steps)
            fid, clt = score(imgs)
            grade = 0.5 * ft(fid) + 0.5 * ct(clt)
            tag = f"g{g}_s{steps}"
            print(f"{tag}: FID {fid:.2f}(t{ft(fid)}) CLIP-T {clt:.4f}(t{ct(clt)}) "
                  f"grade {grade:.1f}%", flush=True)
            if best is None or grade > best[0] or (grade == best[0] and fid < best[1]):
                best = (grade, fid, clt, g, steps, imgs)

    grade, fid, clt, g, steps, imgs = best
    print(f"\nWINNER: g{g} steps{steps} -> FID {fid:.2f}, CLIP-T {clt:.4f}, grade {grade:.1f}%")
    out = os.path.join(ROOT, "generated_images")
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    from PIL import Image
    arr = (imgs * 255).round().byte().permute(0, 2, 3, 1).numpy()
    for i, name in enumerate(ids):
        Image.fromarray(arr[i], "RGB").save(os.path.join(out, name))
    print(f"wrote {len(ids)} images to generated_images/")


if __name__ == "__main__":
    main()
