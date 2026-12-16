"""Joint diffusion with element latents (VP, epsilon prediction) + original coordinates/lattices.

The noisy state keeps the core fields of CrystalDiffusion; `atomic_numbers` there is only a
placeholder (all ones) that never reaches the network, and the latent lives in `atom_latent`.
predict() is copied from CrystalDiffusion.predict; only the denoiser call differs (LATENT).
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..backbone import geometry
from ..diffusion.crystal_diffusion import CrystalDiffusion
from ..diffusion.loss import aggregate_per_crystal, geometry_losses_per_crystal


class LatentJointLoss(nn.Module):
    """0.1 * coord + 1 * lattice + type_weight * latent-epsilon MSE, per crystal, then batch mean.

    The latent term is the per-atom MSE averaged over latent dimensions, then summed over atoms
    (reduce='sum'), i.e. the same aggregation as the coordinate term and the D3PM atom term.
    """

    def __init__(self, coord_weight=0.1, lattice_weight=1.0, type_weight=1.0, reduce="sum"):
        super().__init__()
        if any(not math.isfinite(w) or w < 0 for w in (coord_weight, lattice_weight, type_weight)):
            raise ValueError("Loss weights must be finite and nonnegative")
        if reduce not in ("sum", "mean"):
            raise ValueError("reduce must be 'sum' or 'mean'")
        self.coord_weight = float(coord_weight)
        self.lattice_weight = float(lattice_weight)
        self.type_weight = float(type_weight)
        self.reduce = reduce

    def forward(self, prediction, info, batch, num_atoms):
        coord, lattice = geometry_losses_per_crystal(prediction, info, batch, num_atoms, reduce=self.reduce)
        eps_hat, eps = prediction["eps"], info["latent_eps"]
        if eps_hat.shape != eps.shape or eps.ndim != 2:
            raise ValueError("Latent epsilon prediction and target must both be [N, d]")
        latent = aggregate_per_crystal((eps_hat - eps).square(), batch, num_atoms.numel(), reduce=self.reduce)
        total = self.coord_weight * coord + self.lattice_weight * lattice + self.type_weight * latent
        metrics = {
            "loss_coord": coord.mean(),
            "loss_lattice": lattice.mean(),
            "loss_atom": latent.mean(),  # unweighted, like the D3PM model's loss_atom with atom_weight=1
        }
        return total.mean(), metrics


class LatentJointDiffusion(CrystalDiffusion):
    task = "latent_joint"

    _noise_keys = ("latent", "position", "lattice")

    def __init__(self, denoiser, position_corruption, lattice_corruption, type_vae, latent_schedule,
                 cutoff=7.0, max_neighbor=50, max_offset_integer=3, loss_fn=None,
                 max_cell_images_per_dim=5):
        super().__init__(
            denoiser, position_corruption, lattice_corruption,
            loss_fn=LatentJointLoss() if loss_fn is None else loss_fn,
            cutoff=cutoff, max_neighbor=max_neighbor, max_offset_integer=max_offset_integer,
            max_cell_images_per_dim=max_cell_images_per_dim,
        )
        if denoiser.latent_dim != type_vae.latent_dim:
            raise ValueError("Denoiser latent_dim must equal the VAE latent_dim")
        self.type_vae = type_vae
        self.latent_schedule = latent_schedule

    @property
    def atom_types(self):
        return self.type_vae.num_classes

    @property
    def latent_dim(self):
        return self.type_vae.latent_dim

    # ---- forward process -------------------------------------------------------------------
    @torch.no_grad()
    def q_sample(self, clean, t, noise=None):
        """Optional noise keys: latent [N, d], position [N, 3], lattice [B, 3, 3]."""
        t, noise = self._prepare_q_sample(clean, t, noise)
        z0 = self.type_vae.encode_std(clean["atomic_numbers"]).to(clean["frac_coords"].dtype)
        eps = self._get_noise(noise, "latent", z0)
        alpha_bar = self.latent_schedule.alpha_bar(t)[clean["batch"], None]
        z_t = alpha_bar.sqrt() * z0 + (1.0 - alpha_bar).sqrt() * eps
        placeholder = torch.ones_like(clean["atomic_numbers"])  # never seen by the network
        noisy, info = self._q_sample_geometry(clean, t, noise, placeholder)
        noisy["atom_latent"] = z_t
        info["latent_eps"] = eps
        return noisy, info

    # ---- network -------------------------------------------------------------------------------
    def predict(self, noisy, t, return_graph=False):
        self._check_state(noisy)
        t = self._check_time(t, noisy)
        z = noisy.get("atom_latent")
        if (z is None or z.shape != (noisy["frac_coords"].shape[0], self.latent_dim)
                or z.dtype != noisy["frac_coords"].dtype or not torch.isfinite(z).all()):
            raise ValueError("atom_latent must be finite [N, d] with the coordinate dtype")
        edges = geometry.build_periodic_graph(
            noisy["frac_coords"], noisy["lattice"], cutoff=self.radial_basis.cutoff,
            batch=noisy["batch"], max_neighbor=self.max_neighbor,
            max_cell_images_per_dim=self.max_cell_images_per_dim)
        edge_index, edge_image, vectors, distances, num_edges, edge_ptr, edge_batch = edges
        if getattr(self.denoiser, "use_triplets", False):
            id3_center_b, id3_center_c, cos_phi = geometry.build_triplet_graph(
                edge_index, vectors, distances, num_nodes=noisy["frac_coords"].shape[0])
        else:
            id3_center_b = edge_index.new_empty(0)
            id3_center_c = edge_index.new_empty(0)
            cos_phi = vectors.new_empty(0)
        edge_lattice_cosines = F.cosine_similarity(
            -vectors[:, None, :], noisy["lattice"][edge_batch], dim=-1,
        )
        graph = {
            "edge_index": edge_index, "edge_vectors": vectors,
            "edge_distance": distances, "num_edges": num_edges,
            "edge_ptr": edge_ptr, "edge_batch": edge_batch,
            "radial_features": self.radial_basis(distances),
            "edge_lattice_cosines": edge_lattice_cosines,
            "id3_center_b": id3_center_b,
            "id3_center_c": id3_center_c,
            "cos_phi": cos_phi,
        }
        raw = self.denoiser(atom_latent=z, t_graph=t, batch=noisy["batch"], **graph)  # LATENT
        prediction = {"eps": raw["eps"], **CrystalDiffusion._format_prediction(self, raw, noisy)}
        if return_graph:
            prediction["graph"] = {**graph, "edge_image": edge_image}
        return prediction

    def scores_from_prediction(self, prediction, noisy, t):
        return {"eps": prediction["eps"], **super().scores_from_prediction(prediction, noisy, t)}

    # ---- decoding ----------------------------------------------------------------------------
    @torch.no_grad()
    def decode_atomic_numbers(self, z_std, allowed_atomic_numbers=None):
        return self.type_vae.decode(z_std, allowed_atomic_numbers)
