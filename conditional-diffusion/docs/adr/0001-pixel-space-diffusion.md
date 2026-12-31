# 0001 — Diffuse in pixel space (64×64), no VAE

- Status: accepted
- Date: 2026-06-04

## Context

The images are 64×64, so diffusing directly on pixels is affordable. Two forces
decide the space:

1. **Constraint risk.** The assignment does not allow a pretrained helper model
   (such as a VAE or CLIP) to produce the final image directly. In latent
   diffusion the VAE *decoder* is exactly what turns the model's output latent
   into final pixels. A strict reading forbids that. The lenient reading (VAE
   decode is a fixed map, the diffusion model is the "real" generator) is
   plausible but unconfirmed.
2. **Detail / metric fit.** At 64×64, `sd-vae-ft-mse` (÷8) yields only 8×8×4
   latents and a lossy decode. CLIP-T rewards crisply recognizable animal+object
   detail, which the coarse latent + decode tends to blur.

## Decision

Diffuse directly on **3×64×64 pixels**. Use **no VAE anywhere** in the
generation path. Conditioning may still use a pretrained CLIP embedding (that
use is allowed by the assignment; the final model does not use it).

## Consequences

- **No ambiguity** about the helper-model restriction: nothing decodes a latent
  into the output.
- The backbone's input/output is fixed at 3×64×64; sampler operates on pixels.
- Pixel diffusion at 64×64 is a well-trodden regime (DDPM/iDDPM/ADM on 64×64
  ImageNet), so architecture references are abundant.

## Alternatives considered

- **Latent space with a pretrained VAE.** Risks breaking the rule if the strict
  reading holds. Rejected.
- **VAE encoder latent as a conditioning feature only (never decoded).** Compliant
  and possible, but adds a moving part for unclear gain at this resolution.
  Rejected for now; can revisit if conditioning proves weak.
