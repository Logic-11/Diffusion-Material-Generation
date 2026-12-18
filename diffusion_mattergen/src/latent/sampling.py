"""Sampling for LatentJointDiffusion: DDPM ancestral steps on the element latents, original
predictor-corrector updates on fractional coordinates and lattices, decode at the end.

LatentSampler.sample_t mirrors Sampler.sample_t (corrector on coordinates and lattice, re-score,
then predictors); the element branch is replaced by LatentTypePredictor (no corrector on latents,
as in the DiffCSP latent model).
"""

import torch

from ..diffusion.sampling.correctors import LangevinCorrector
from ..diffusion.sampling.pc_sampler import Sampler
from ..diffusion.sampling.predictors import LatticePredictor, PositionPredictor
from ..diffusion.sampling.prior import sample_geometry_prior


class LatentTypePredictor:
    """One DDPM step z_t -> z_s with an epsilon prediction (posterior variance, beta clipped)."""

    def __init__(self, schedule, z_bounds=None, clip_t_min=0.0, eps_clip=None):
        """z_bounds: optional (low, high) tensors [d]. When given, each step predicts z0 from eps,
        clamps it to the box and takes the DDPM posterior mean (the usual clip-denoised step).
        Without it, the first steps near t = 1 multiply eps errors by up to 1/sqrt(1 - max_beta)
        (about 30x per step), which can blow the latents (and with them the lattice) up."""
        self.schedule = schedule
        self.z_bounds = z_bounds
        # ablation options (defaults = clip at every step, eps untouched):
        # clip_t_min: clamp z0 only where t > clip_t_min (elsewhere the same posterior step with unclamped z0);
        # eps_clip: clamp the predicted eps to [-eps_clip, eps_clip] before the step.
        self.clip_t_min = float(clip_t_min)
        self.eps_clip = eps_clip

    @torch.no_grad()
    def latent_predict(self, z, eps, t, s, batch, noise=None):
        t = torch.as_tensor(t, dtype=z.dtype, device=z.device)
        s = torch.as_tensor(s, dtype=z.dtype, device=z.device)
        if eps.shape != z.shape or t.shape != s.shape or torch.any(s >= t):
            raise ValueError("eps must match z, and 0 <= s < t per crystal")
        if self.eps_clip is not None:
            eps = eps.clamp(-self.eps_clip, self.eps_clip)
        max_beta = self.schedule.max_beta.to(z)
        abar_t = self.schedule.alpha_bar(t)
        abar_s = torch.where(s == 0, torch.ones_like(t), self.schedule.alpha_bar(s))
        alpha = (abar_t / abar_s).clamp(min=1.0 - max_beta, max=1.0)
        beta = 1.0 - alpha
        one_minus_abar_t = (1.0 - abar_t).clamp_min(1e-12)
        if self.z_bounds is None:
            coef = beta / one_minus_abar_t.sqrt()
            mean = (z - coef[batch, None] * eps) / alpha.sqrt()[batch, None]
        else:
            low, high = (b.to(z) for b in self.z_bounds)
            z0 = (z - one_minus_abar_t.sqrt()[batch, None] * eps) / abar_t.sqrt().clamp_min(1e-12)[batch, None]
            z0_clamped = torch.maximum(torch.minimum(z0, high), low)
            if self.clip_t_min > 0:
                z0 = torch.where((t > self.clip_t_min)[batch, None], z0_clamped, z0)
            else:
                z0 = z0_clamped
            alpha = (abar_t / abar_s).clamp(0.0, 1.0)  # exact step; beta clipping not needed here
            beta = 1.0 - alpha
            c0 = abar_s.sqrt() * beta / one_minus_abar_t
            ct = alpha.sqrt() * (1.0 - abar_s) / one_minus_abar_t
            mean = c0[batch, None] * z0 + ct[batch, None] * z
        var = (beta * (1.0 - abar_s) / one_minus_abar_t).clamp_min(0.0)
        std = torch.where(s == 0, torch.zeros_like(var), var.sqrt())
        if noise is None:
            noise = torch.randn_like(z)
        return mean + std[batch, None] * noise, mean


class LatentSampler(Sampler):
    def __init__(self, latent_pred, pos_pred, lat_pred, corrector, *, num_steps=1000):
        super().__init__(None, pos_pred, lat_pred, corrector, num_steps=num_steps)
        self.latent_pred = latent_pred

    @torch.no_grad()
    def sample_t(self, model, noisy, t, s):
        num_atoms, batch = noisy["num_atoms"], noisy["batch"]
        lattice = noisy["lattice"]
        t = torch.as_tensor(t, device=lattice.device)
        s = torch.as_tensor(s, device=lattice.device)
        if (t.shape != num_atoms.shape or s.shape != num_atoms.shape
                or not torch.all((0 <= s) & (s < t) & (t <= 1))):
            raise ValueError("t and s must have shape [B] and satisfy 0 <= s < t <= 1")
        continuous_t, continuous_s = t.to(lattice), s.to(lattice)

        scores = self._predict_scores(model, noisy, continuous_t)
        corrected_coords = self.corrector.coord_correct(
            noisy["frac_coords"], scores["coord_score"], batch, num_atoms.numel())
        corrected_lattice = self.corrector.lattice_correct(
            lattice, scores["lattice_score"], continuous_t, continuous_s, self.lattice_pred.lat_corr)
        corrected = {**noisy, "frac_coords": corrected_coords, "lattice": corrected_lattice}

        scores = self._predict_scores(model, corrected, continuous_t)
        sample_state, mean_state = corrected.copy(), corrected.copy()
        sample_state["atom_latent"], mean_state["atom_latent"] = self.latent_pred.latent_predict(
            corrected["atom_latent"], scores["eps"], continuous_t, continuous_s, batch)
        sample_state["frac_coords"], mean_state["frac_coords"] = self.position_pred.position_predict(
            corrected_coords, scores["coord_score"], continuous_t, continuous_s, num_atoms, batch)
        sample_state["lattice"], mean_state["lattice"] = self.lattice_pred.lattice_predict(
            corrected_lattice, scores["lattice_score"], continuous_t, continuous_s, num_atoms)
        return sample_state, mean_state


def latent_bounds(model, allowed_atomic_numbers=None, margin=0.1):
    """Per-dimension box around the standardized encodings of the allowed elements (or 1..100)."""
    numbers = allowed_atomic_numbers or list(range(1, model.atom_types + 1))
    device = next(model.parameters()).device
    z = model.type_vae.encode_std(torch.as_tensor(numbers, dtype=torch.long, device=device))
    low, high = z.min(0).values, z.max(0).values
    pad = margin * (high - low)
    return low - pad, high + pad


def build_latent_sampler(model, *, num_steps=1000, z_bounds=None, clip_t_min=0.0, eps_clip=None):
    return LatentSampler(
        LatentTypePredictor(model.latent_schedule, z_bounds, clip_t_min=clip_t_min, eps_clip=eps_clip),
        PositionPredictor(model.position_corruption),
        LatticePredictor(model.lattice_corruption),
        LangevinCorrector(),
        num_steps=num_steps,
    )


def sample_latent_prior(model, num_atoms):
    """Geometry prior as in the original sampler, z ~ N(0, I), placeholder atomic numbers."""
    device = num_atoms.device
    frac_coords, lattice = sample_geometry_prior(
        num_atoms, model.position_corruption.scheduler.sigma_max.item(), model.lattice_corruption, device)
    total = int(num_atoms.sum().item())
    return {
        "atomic_numbers": torch.ones(total, dtype=torch.long, device=device),
        "atom_latent": torch.randn(total, model.latent_dim, device=device, dtype=lattice.dtype),
        "frac_coords": frac_coords.to(lattice),
        "lattice": lattice,
        "num_atoms": num_atoms,
        "batch": torch.repeat_interleave(num_atoms, output_size=total),
    }


@torch.no_grad()
def finalize_state(model, state, allowed_atomic_numbers=None):
    """Decode the final latents into atomic numbers (argmax, optional whitelist)."""
    numbers = model.decode_atomic_numbers(state["atom_latent"], allowed_atomic_numbers)
    return {**state, "atomic_numbers": numbers}
