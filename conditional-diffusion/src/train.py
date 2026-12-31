"""Train one arm (--arch unet|dit, --formulation ddpm|flow) with classifier-free guidance dropout.
Plain PyTorch + bf16 autocast + EMA. Resumable via --resume."""
import argparse
import copy
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import sys; sys.path.insert(0, os.path.dirname(__file__))
from data import (ANIMALS, OBJECTS, ANIMAL2IDX, OBJECT2IDX, BrainrotDataset,
                  read_csv)
from build import build_model, build_diffusion

FID_T = [(49.2545, 100), (58.0755, 90), (75.0642, 80), (90.0142, 70)]
CLIP_T = [(0.2703, 100), (0.2618, 90), (0.2536, 80), (0.2170, 70)]
_ft = lambda f: next((p for t, p in FID_T if f <= t), 0)
_ct = lambda c: next((p for t, p in CLIP_T if c >= t), 0)


@torch.no_grad()
def in_process_eval(model, diff, dev, guidance=3.0, steps=50, per_pair=10):
    """Sample per_pair images for each of the 100 pairs (uniform), score
    FID (pytorch-fid) + CLIP-T. Loads scorers lazily and frees them after to
    keep training memory clean."""
    import open_clip
    from scipy import linalg
    from pytorch_fid.inception import InceptionV3
    a = torch.tensor([ANIMAL2IDX[an] for an in ANIMALS for ob in OBJECTS
                      for _ in range(per_pair)], device=dev)
    o = torch.tensor([OBJECT2IDX[ob] for an in ANIMALS for ob in OBJECTS
                      for _ in range(per_pair)], device=dev)
    prompts = [f"a {an} and a {ob}" for an in ANIMALS for ob in OBJECTS
               for _ in range(per_pair)]
    torch.manual_seed(42)
    was_training = model.training
    model.eval()
    imgs = []
    for i in range(0, a.shape[0], 200):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = diff.ddim_sample(model, a[i:i + 200], o[i:i + 200],
                                 steps=steps, guidance=guidance)
        imgs.append(((x.float() + 1) / 2).clamp(0, 1).cpu())
    if was_training:
        model.train()
    imgs = torch.cat(imgs)

    inc = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()
    feats = []
    for i in range(0, imgs.shape[0], 64):
        feats.append(inc(imgs[i:i + 64].to(dev))[0].squeeze(-1).squeeze(-1).cpu().numpy())
    del inc
    feats = np.concatenate(feats)
    mu, sig = feats.mean(0), np.cov(feats, rowvar=False)
    rmu = np.load("ref/test_mu.npy"); rsig = np.load("ref/test_sigma.npy")
    cov, _ = linalg.sqrtm(rsig @ sig, disp=False)
    if np.iscomplexobj(cov):
        cov = cov.real
    d = rmu - mu
    fid = float(d @ d + np.trace(rsig + sig - 2 * cov))

    clip, _, _ = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai")
    clip = clip.to(dev).eval(); tok = open_clip.get_tokenizer("ViT-B-32-quickgelu")
    res = clip.visual.image_size[0] if hasattr(clip.visual, "image_size") else 224
    cmean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev)[:, None, None]
    cstd = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev)[:, None, None]
    sims = []
    for i in range(0, imgs.shape[0], 256):
        b = torch.nn.functional.interpolate(imgs[i:i + 256].to(dev), size=res,
                                            mode="bicubic", align_corners=False)
        b = (b - cmean) / cstd
        ie = clip.encode_image(b); ie /= ie.norm(dim=-1, keepdim=True)
        te = clip.encode_text(tok(prompts[i:i + 256]).to(dev)); te /= te.norm(dim=-1, keepdim=True)
        sims.append((ie * te).sum(-1).cpu())
    del clip
    clt = float(torch.cat(sims).mean())
    torch.cuda.empty_cache()
    return fid, clt, 0.5 * _ft(fid) + 0.5 * _ct(clt)


def lr_lambda(step, warmup, total):
    if step < warmup:
        return step / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * p)) * (1 - 0.05) + 0.05  # cosine to 5%


@torch.no_grad()
def ema_update(ema, model, decay):
    for e, p in zip(ema.parameters(), model.parameters()):
        e.mul_(decay).add_(p.detach(), alpha=1 - decay)
    for e, p in zip(ema.buffers(), model.buffers()):
        e.copy_(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_dir", default="data/trainset")
    ap.add_argument("--csv", default="data/train.csv")
    ap.add_argument("--out", default="outputs/h1_unet")
    ap.add_argument("--arch", default="unet", choices=["unet", "dit"])
    ap.add_argument("--formulation", default="ddpm", choices=["ddpm", "flow"])
    ap.add_argument("--steps", type=int, default=250000)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--ema_decay", type=float, default=0.9999)
    ap.add_argument("--cond_drop", type=float, default=0.1)
    ap.add_argument("--ckpt_every", type=int, default=10000)
    ap.add_argument("--eval_every", type=int, default=10000)
    ap.add_argument("--eval_guidance", type=float, default=3.0)
    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda"

    ds = BrainrotDataset(args.image_dir, args.csv, augment=True)
    dl = DataLoader(ds, batch_size=args.batch_size, sampler=ds.pair_balanced_sampler(),
                    num_workers=8, pin_memory=True, drop_last=True, persistent_workers=True)
    print(f"dataset: {len(ds)} images, {len(ds)//args.batch_size} batches/epoch")

    model = build_model(args.arch).to(dev)
    print(f"arch={args.arch} formulation={args.formulation} "
          f"params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    diff = build_diffusion(args.formulation, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999),
                            weight_decay=0.0, eps=1e-8)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_lambda(s, args.warmup, args.steps))

    step = 0
    best_grade = -1.0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=dev)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step = ck["step"]; best_grade = ck.get("best_grade", -1.0)
        print(f"resumed at step {step}")

    def save_latest():
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                    "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step, "best_grade": best_grade},
                   os.path.join(args.out, "latest.pth"))
        torch.save(ema.state_dict(), os.path.join(args.out, "model.pth"))

    def run_eval():
        nonlocal best_grade
        # EMA (decay 0.9999) lags ~10k steps; skip it early to avoid scoring noise.
        nets = [("raw", model)] + ([("ema", ema)] if step >= 40000 else [])
        for tag, net in nets:
            fid, clt, grade = in_process_eval(net, diff, dev, guidance=args.eval_guidance)
            print(f"[EVAL step {step}] {tag}: FID {fid:.2f}(t{_ft(fid)}) "
                  f"CLIP-T {clt:.4f}(t{_ct(clt)}) grade {grade:.1f}% "
                  f"@g{args.eval_guidance}", flush=True)
            if grade > best_grade:
                best_grade = grade
                torch.save(net.state_dict(), os.path.join(args.out, "best.pth"))
                print(f"[EVAL step {step}] new best ({tag}) grade {grade:.1f}% -> best.pth",
                      flush=True)

    model.train()
    t0 = time.time(); running = 0.0
    data_iter = iter(dl)
    while step < args.steps:
        try:
            x0, a, o = next(data_iter)
        except StopIteration:
            data_iter = iter(dl); x0, a, o = next(data_iter)
        x0, a, o = x0.to(dev), a.to(dev), o.to(dev)
        drop = torch.rand(x0.shape[0], device=dev) < args.cond_drop
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = diff.training_loss(model, x0, a, o, drop)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        ema_update(ema, model, args.ema_decay if step > args.warmup else 0.99)
        step += 1; running += loss.item()
        if step % args.log_every == 0:
            ips = args.log_every / (time.time() - t0)
            print(f"step {step}/{args.steps} loss {running/args.log_every:.4f} "
                  f"lr {sched.get_last_lr()[0]:.2e} {ips:.1f} it/s", flush=True)
            running = 0.0; t0 = time.time()
        if step % args.ckpt_every == 0:
            save_latest(); print(f"[ckpt] latest @ step {step}", flush=True)
        if step % args.eval_every == 0:
            run_eval(); t0 = time.time()
    save_latest(); run_eval()
    print("done")


if __name__ == "__main__":
    main()
