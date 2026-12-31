"""Flow-matching (rectified-flow / linear interpolant) formulation = the "SiT"
side of the bakeoff. Same API as diffusion.VPDiffusion (training_loss + a
ddim_sample method) so train/generate/sweep code is shared.

Interpolant: x_t = (1-t)*x0 + t*eps,  t in [0,1]  (t=0 data, t=1 noise).
Target velocity: v = dx_t/dt = eps - x0. Model predicts v.
Sampling: ODE from t=1 (noise) -> t=0 (data), Heun (2nd order). CFG supported.
The backbone embeds time in a ~[0,1000] range, so t is scaled by 1000 for it."""
import torch


class FlowMatching:
    def __init__(self, T: int = 1000, device="cuda"):
        self.T = T  # unused; kept for API symmetry
        self.device = device

    def training_loss(self, model, x0, a, o, drop):
        B = x0.shape[0]
        t = torch.rand(B, device=x0.device)
        eps = torch.randn_like(x0)
        tb = t[:, None, None, None]
        x_t = (1 - tb) * x0 + tb * eps
        v_target = eps - x0
        v_pred = model(x_t, t * 1000, a, o, drop)
        return ((v_pred - v_target) ** 2).mean()

    @torch.no_grad()
    def ddim_sample(self, model, a, o, steps=50, guidance=2.0, eta=0.0):
        B = a.shape[0]
        x = torch.randn(B, 3, 64, 64, device=a.device)  # t = 1
        ts = torch.linspace(1.0, 0.0, steps + 1, device=a.device)
        zeros = torch.zeros(B, dtype=torch.bool, device=a.device)
        ones = torch.ones(B, dtype=torch.bool, device=a.device)

        def velocity(xc, t):
            tb = t.expand(B) * 1000
            if guidance != 1.0:
                vp = model(torch.cat([xc, xc]), torch.cat([tb, tb]),
                           torch.cat([a, a]), torch.cat([o, o]),
                           torch.cat([zeros, ones]))
                vc, vu = vp.chunk(2)
                return vu + guidance * (vc - vu)
            return model(xc, tb, a, o, zeros)

        for i in range(steps):
            t0, t1 = ts[i], ts[i + 1]
            dt = t1 - t0  # negative (going 1 -> 0)
            v0 = velocity(x, t0)
            x_euler = x + dt * v0
            if t1 > 0:                       # Heun correction
                v1 = velocity(x_euler, t1)
                x = x + dt * 0.5 * (v0 + v1)
            else:
                x = x_euler
        return x.clamp(-1, 1)
