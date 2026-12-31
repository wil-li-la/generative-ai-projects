"""v-prediction DDPM with a cosine schedule, plus a DDIM sampler with
classifier-free guidance. Hand-implemented (no diffusers)."""
import torch


def cosine_alphas_cumprod(T: int, s: float = 0.008) -> torch.Tensor:
    steps = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos(((steps / T) + s) / (1 + s) * torch.pi * 0.5) ** 2
    acp = f / f[0]
    betas = (1 - acp[1:] / acp[:-1]).clamp(max=0.999)
    alphas = 1.0 - betas
    return torch.cumprod(alphas, dim=0).float()  # length T


class VPDiffusion:
    def __init__(self, T: int = 1000, device="cuda"):
        self.T = T
        self.acp = cosine_alphas_cumprod(T).to(device)  # alpha_bar_t
        self.device = device

    def _ab(self, t):
        ab = self.acp[t]
        return ab.sqrt()[:, None, None, None], (1 - ab).sqrt()[:, None, None, None]

    def training_loss(self, model, x0, a, o, drop):
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), device=x0.device)
        noise = torch.randn_like(x0)
        sa, so = self._ab(t)
        x_t = sa * x0 + so * noise
        v_target = sa * noise - so * x0
        v_pred = model(x_t, t, a, o, drop)
        return ((v_pred - v_target) ** 2).mean()

    @torch.no_grad()
    def ddim_sample(self, model, a, o, steps=50, guidance=2.0, eta=0.0):
        B = a.shape[0]
        x = torch.randn(B, 3, 64, 64, device=a.device)
        ts = torch.linspace(self.T - 1, 0, steps, device=a.device).round().long()
        use_cfg = guidance != 1.0
        zeros = torch.zeros(B, dtype=torch.bool, device=a.device)
        ones = torch.ones(B, dtype=torch.bool, device=a.device)
        for i, t in enumerate(ts):
            tb = t.expand(B)
            if use_cfg:
                xin = torch.cat([x, x], 0)
                vp = model(xin, torch.cat([tb, tb]), torch.cat([a, a]),
                           torch.cat([o, o]), torch.cat([zeros, ones]))
                vc, vu = vp.chunk(2)
                v = vu + guidance * (vc - vu)
            else:
                v = model(x, tb, a, o, zeros)
            sa, so = self._ab(tb)
            x0 = sa * x - so * v                 # predicted clean image
            eps = so * x + sa * v                # predicted noise
            if i == len(ts) - 1:
                x = x0
                break
            t_next = ts[i + 1]
            ab_next = self.acp[t_next]
            sa_n, so_n = ab_next.sqrt(), (1 - ab_next).sqrt()
            if eta > 0:
                sigma = eta * (so_n / so[:, 0, 0, 0]) * (1 - self.acp[t] / ab_next).sqrt()
                sigma = sigma[:, None, None, None]
                x = sa_n * x0 + (so_n ** 2 - sigma ** 2).clamp(min=0).sqrt() * eps \
                    + sigma * torch.randn_like(x)
            else:
                x = sa_n * x0 + so_n * eps
        return x.clamp(-1, 1)
