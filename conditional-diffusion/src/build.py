"""Factories for the bakeoff: capacity-matched (~62.5M) backbones and the two
formulations. Keep configs here so every script stays in sync."""
from unet import UNet
from dit import DiT
from diffusion import VPDiffusion
from flow import FlowMatching


def build_model(arch: str):
    if arch == "unet":
        return UNet(base=96, ch_mult=(1, 2, 4, 4), num_res_blocks=2,
                    attn_resolutions=(16, 8))            # 62.49M
    if arch == "dit":
        return DiT(dim=512, depth=13, heads=8, patch=4)  # 63.21M
    raise ValueError(f"unknown arch {arch}")


def build_diffusion(formulation: str, device="cuda"):
    if formulation == "ddpm":
        return VPDiffusion(T=1000, device=device)
    if formulation == "flow":
        return FlowMatching(T=1000, device=device)
    raise ValueError(f"unknown formulation {formulation}")
