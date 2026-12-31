"""Generate one image per row of generate.csv (columns: id, animal, object)."""
import argparse
import os

import sys; sys.path.insert(0, os.path.dirname(__file__))
import torch
from PIL import Image

from build import build_diffusion, build_model
from data import ANIMAL2IDX, OBJECT2IDX, read_csv


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="outputs/h1_unet/model.pth")
    ap.add_argument("--arch", default="unet", choices=["unet", "dit"])
    ap.add_argument("--formulation", default="ddpm", choices=["ddpm", "flow"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--csv", default="data/generate.csv")
    ap.add_argument("--out", default="generated_images")
    ap.add_argument("--steps", type=int, default=100)     # winning recipe
    ap.add_argument("--guidance", type=float, default=4.0)  # winning recipe
    ap.add_argument("--eta", type=float, default=0.0)
    ap.add_argument("--batch_size", type=int, default=250)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = args.device
    torch.manual_seed(args.seed)

    model = build_model(args.arch).to(dev).eval()
    model.load_state_dict(torch.load(args.weights, map_location=dev))
    diff = build_diffusion(args.formulation, dev)

    rows = read_csv(args.csv)
    ids = [r["id"] for r in rows]
    a_all = torch.tensor([ANIMAL2IDX[r["animal"]] for r in rows], device=dev)
    o_all = torch.tensor([OBJECT2IDX[r["object"]] for r in rows], device=dev)
    print(f"generating {len(rows)} images, guidance={args.guidance}, steps={args.steps}")

    for i in range(0, len(rows), args.batch_size):
        a = a_all[i:i + args.batch_size]; o = o_all[i:i + args.batch_size]
        with torch.autocast(torch.device(dev).type, dtype=torch.bfloat16):
            x = diff.ddim_sample(model, a, o, steps=args.steps,
                                 guidance=args.guidance, eta=args.eta)
        x = ((x.float() + 1) / 2 * 255).round().clamp(0, 255).byte()
        x = x.permute(0, 2, 3, 1).cpu().numpy()
        for j in range(x.shape[0]):
            Image.fromarray(x[j], "RGB").save(os.path.join(args.out, ids[i + j]))
        print(f"  {min(i+args.batch_size, len(rows))}/{len(rows)}", flush=True)
    print(f"saved {len(rows)} PNGs to {args.out}/")


if __name__ == "__main__":
    main()
