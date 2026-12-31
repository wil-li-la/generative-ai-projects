"""CPU checks with random weights: no dataset, no trained model."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from build import build_diffusion, build_model


@pytest.mark.parametrize("arch,millions", [("unet", 62.49), ("dit", 63.21)])
def test_parameter_count_matches_the_log(arch, millions):
    n = sum(p.numel() for p in build_model(arch).parameters())
    assert round(n / 1e6, 2) == millions


@pytest.mark.parametrize("arch", ["unet", "dit"])
@pytest.mark.parametrize("formulation", ["ddpm", "flow"])
def test_loss_and_sampling_run(arch, formulation):
    torch.manual_seed(0)
    model = build_model(arch).eval()
    diff = build_diffusion(formulation, "cpu")
    a, o = torch.tensor([0, 9]), torch.tensor([3, 5])
    loss = diff.training_loss(model, torch.zeros(2, 3, 64, 64), a, o,
                              torch.tensor([False, True]))
    assert torch.isfinite(loss)
    x = diff.ddim_sample(model, a, o, steps=2, guidance=4.0)
    assert x.shape == (2, 3, 64, 64)
    assert x.min() >= -1 and x.max() <= 1


@pytest.mark.parametrize("formulation", ["ddpm", "flow"])
def test_sampler_recovers_data_from_a_perfect_model(formulation):
    """If the model always knew the clean image, sampling must return it."""
    target = torch.full((1, 3, 64, 64), 0.25)
    diff = build_diffusion(formulation, "cpu")

    def oracle(x, t, a, o, drop):
        if formulation == "ddpm":
            sa, so = diff._ab(t)
            return (sa * x - target) / so          # v that makes x0 == target
        s = (t / 1000)[:, None, None, None]
        return (x - target) / s.clamp(min=1e-6)    # velocity toward target

    x = diff.ddim_sample(oracle, torch.tensor([0]), torch.tensor([0]),
                         steps=20, guidance=1.0)
    assert torch.allclose(x, target, atol=1e-3)
