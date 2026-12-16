"""Element types diffused in a continuous per-atom latent space (option A).

[added module — not part of the original zqx code; original files are unchanged]

A frozen VAE maps each element, on its own, to a d-dimensional latent (encoder sees only the
element). Elements are diffused as standardized latents with a cosine VP schedule and an
epsilon-predicting head; fractional coordinates and lattices use the original corruptions,
scores, network trunk and predictor-corrector updates unchanged.
"""

from .denoiser import LatentDenoiser
from .diffusion import LatentJointDiffusion, LatentJointLoss
from .schedule import CosineLatentSchedule
from .type_vae import FrozenTypeVAE

__all__ = [
    "CosineLatentSchedule",
    "FrozenTypeVAE",
    "LatentDenoiser",
    "LatentJointDiffusion",
    "LatentJointLoss",
]
