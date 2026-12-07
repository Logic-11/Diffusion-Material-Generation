"""DiffCSP++ with the atom-type channel diffused in a continuous per-atom latent space (option A).

[added file — not part of original DiffCSP++; diffusion_w_type.py is left untouched]

Differences from diffusion_w_type.CSPDiffusion (DiffCSP++) — ONLY the atom-type channel:
  * z0_i = (mu_enc(a_i) - latent_mean) / latent_std   (frozen VAE encoder, posterior mean, per-dim standardisation
    with statistics of the DiffCSP++-preprocessed MP-20 training atoms).  The encoder only sees the element, so all
    atoms of one Wyckoff orbit have identical z0 automatically.
  * Wyckoff tying exactly as DiffCSP++ does for the one-hot: noise drawn per orbit anchor (rand_t[anchor_index]),
    the noisy input re-indexed by anchor_index, predictions averaged within the orbit during sampling, the state
    re-indexed by anchor_index after every step (project_latent).
  * CSPNet gets z_t (d dims) and predicts eps (d dims); loss_type = MSE(eps_hat, eps).
  * sample() decodes z0 with the VAE decoder and returns integer atomic numbers (argmax + 1), the same convention
    as DiffCSP++'s sample(), so scripts/generation.py / sample.py / compute_metrics.py work unchanged.
    The final latents are returned as res['latents'] and the 100-dim logits as res['type_logits'].
Lattice (crystal family) and coordinate (Wyckoff-projected wrapped normal) code paths are copied verbatim.

Config keys (conf/model/diffusion_latent_type.yaml): vae_state, latent_stats, type_latent_dim (d; `latent_dim`
keeps its original meaning), cost_type, decoder.max_atoms = decoder.type_dim = type_latent_dim.
"""
from copy import deepcopy as dc

import torch
import torch.nn.functional as F
from torch_scatter import scatter
from tqdm import tqdm

from diffcsp.common.data_utils import lattice_params_to_matrix_torch
from diffcsp.pl_modules.diff_utils import d_log_p_wrapped_normal
from diffcsp.pl_modules.diffusion_w_type import CSPDiffusion
from diffcsp.pl_modules.type_vae import FrozenTypeVAE


class CSPLatentDiffusion(CSPDiffusion):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)  # builds CSPNet from hparams.decoder (max_atoms = type_dim = d)
        hp = self.hparams
        vae = FrozenTypeVAE.from_file(hp.vae_state)
        assert vae.latent_dim == hp.type_latent_dim, (vae.latent_dim, hp.type_latent_dim)
        assert hp.decoder.max_atoms == hp.type_latent_dim and hp.decoder.type_dim == hp.type_latent_dim
        self.type_vae = vae
        self.type_latent_dim = hp.type_latent_dim
        stats = torch.load(hp.latent_stats, map_location="cpu")
        self.register_buffer("latent_mean", stats["mean"].float().view(1, -1))
        self.register_buffer("latent_std", stats["std"].float().view(1, -1))

    # ---- latent <-> element ----------------------------------------------------------
    @torch.no_grad()
    def types_to_latent(self, atom_types):
        mu, _ = self.type_vae.encode(atom_types)
        return (mu - self.latent_mean) / self.latent_std

    @torch.no_grad()
    def latent_to_logits(self, z):
        return self.type_vae.decode(z * self.latent_std + self.latent_mean)

    def project_latent(self, z, batch):
        """Wyckoff tie: every atom takes the latent of its orbit anchor (as DiffCSP++ does for the one-hot)."""
        return z[batch.anchor_index]

    def train(self, mode=True):  # keep the frozen VAE in eval mode
        super().train(mode)
        self.type_vae.eval()
        return self

    # ---- training ---------------------------------------------------------------------
    def forward(self, batch, batch_idx=None):

        batch_size = batch.num_graphs
        times = self.beta_scheduler.uniform_sample_t(batch_size, self.device)
        time_emb = self.time_embedding(times)

        alphas_cumprod = self.beta_scheduler.alphas_cumprod[times]

        c0 = torch.sqrt(alphas_cumprod)
        c1 = torch.sqrt(1. - alphas_cumprod)

        sigmas = self.sigma_scheduler.sigmas[times]
        sigmas_norm = self.sigma_scheduler.sigmas_norm[times]

        lattices = lattice_params_to_matrix_torch(batch.lengths, batch.angles)
        lattices = self.crystal_family.de_so3(lattices)
        frac_coords = batch.frac_coords

        rand_x = torch.randn_like(frac_coords)

        sigmas_per_atom = sigmas.repeat_interleave(batch.num_atoms)[:, None]
        sigmas_norm_per_atom = sigmas_norm.repeat_interleave(batch.num_atoms)[:, None]

        rand_x_anchor = rand_x[batch.anchor_index]
        rand_x_anchor = (batch.ops_inv[batch.anchor_index] @ rand_x_anchor.unsqueeze(-1)).squeeze(-1)
        rand_x = (batch.ops[:, :3, :3] @ rand_x_anchor.unsqueeze(-1)).squeeze(-1)
        input_frac_coords = (frac_coords + sigmas_per_atom * rand_x) % 1.

        ori_crys_fam = self.crystal_family.m2v(lattices)
        ori_crys_fam = self.crystal_family.proj_k_to_spacegroup(ori_crys_fam, batch.spacegroup)
        rand_crys_fam = torch.randn_like(ori_crys_fam)
        rand_crys_fam = self.crystal_family.proj_k_to_spacegroup(rand_crys_fam, batch.spacegroup)
        input_crys_fam = c0[:, None] * ori_crys_fam + c1[:, None] * rand_crys_fam
        input_crys_fam = self.crystal_family.proj_k_to_spacegroup(input_crys_fam, batch.spacegroup)

        # ---- type channel: latent instead of one-hot (orbit-tied as in DiffCSP++) ----
        z0 = self.types_to_latent(batch.atom_types)
        rand_t = torch.randn_like(z0)[batch.anchor_index]
        input_z = (c0.repeat_interleave(batch.num_atoms)[:, None] * z0 +
                   c1.repeat_interleave(batch.num_atoms)[:, None] * rand_t)
        input_z = input_z[batch.anchor_index]

        pred_crys_fam, pred_x, pred_t = self.decoder(time_emb, input_z, input_frac_coords, input_crys_fam, batch.num_atoms, batch.batch)
        pred_crys_fam = self.crystal_family.proj_k_to_spacegroup(pred_crys_fam, batch.spacegroup)

        pred_x_proj = torch.einsum('bij, bj-> bi', batch.ops_inv, pred_x)

        tar_x_anchor = d_log_p_wrapped_normal(sigmas_per_atom * rand_x_anchor, sigmas_per_atom) / torch.sqrt(sigmas_norm_per_atom)

        loss_lattice = F.mse_loss(pred_crys_fam, rand_crys_fam)
        loss_coord = F.mse_loss(pred_x_proj, tar_x_anchor)
        loss_type = F.mse_loss(pred_t, rand_t)

        loss = (
            self.hparams.cost_lattice * loss_lattice +
            self.hparams.cost_coord * loss_coord +
            self.hparams.cost_type * loss_type)

        return {
            'loss': loss,
            'loss_lattice': loss_lattice,
            'loss_coord': loss_coord,
            'loss_type': loss_type
        }

    # ---- sampling (same predictor-corrector loop as DiffCSP++) -------------------------
    @torch.no_grad()
    def sample(self, batch, diff_ratio=1.0, step_lr=1e-5):

        batch_size = batch.num_graphs

        x_T = torch.rand([batch.num_nodes, 3]).to(self.device)
        crys_fam_T = torch.randn([batch_size, 6]).to(self.device)
        crys_fam_T = self.crystal_family.proj_k_to_spacegroup(crys_fam_T, batch.spacegroup)
        t_T = torch.randn([batch.num_nodes, self.type_latent_dim]).to(self.device)

        time_start = self.beta_scheduler.timesteps - 1

        l_T = self.crystal_family.v2m(crys_fam_T)

        x_T_all = torch.cat([x_T[batch.anchor_index], torch.ones(batch.ops.size(0), 1).to(x_T.device)], dim=-1).unsqueeze(-1)  # N * 4 * 1

        x_T = (batch.ops @ x_T_all).squeeze(-1)[:, :3] % 1.  # N * 3

        t_T = self.project_latent(t_T, batch)

        traj = {time_start: {
            'num_atoms': batch.num_atoms,
            'atom_types': t_T,
            'frac_coords': x_T % 1.,
            'lattices': l_T,
            'crys_fam': crys_fam_T
        }}

        for t in tqdm(range(time_start, 0, -1)):

            times = torch.full((batch_size, ), t, device=self.device)

            time_emb = self.time_embedding(times)

            alphas = self.beta_scheduler.alphas[t]
            alphas_cumprod = self.beta_scheduler.alphas_cumprod[t]

            sigmas = self.beta_scheduler.sigmas[t]
            sigma_x = self.sigma_scheduler.sigmas[t]
            sigma_norm = self.sigma_scheduler.sigmas_norm[t]

            c0 = 1.0 / torch.sqrt(alphas)
            c1 = (1 - alphas) / torch.sqrt(1 - alphas_cumprod)

            x_t = traj[t]['frac_coords']
            l_t = traj[t]['lattices']
            crys_fam_t = traj[t]['crys_fam']
            t_t = traj[t]['atom_types']

            # Corrector

            rand_x = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)

            step_size = step_lr / (sigma_norm * (self.sigma_scheduler.sigma_begin) ** 2)
            std_x = torch.sqrt(2 * step_size)

            rand_x_anchor = rand_x[batch.anchor_index]
            rand_x_anchor = (batch.ops_inv[batch.anchor_index] @ rand_x_anchor.unsqueeze(-1)).squeeze(-1)
            rand_x = (batch.ops[:, :3, :3] @ rand_x_anchor.unsqueeze(-1)).squeeze(-1)

            pred_crys_fam, pred_x, pred_t = self.decoder(time_emb, t_t, x_t, crys_fam_t, batch.num_atoms, batch.batch)

            pred_x = pred_x * torch.sqrt(sigma_norm)

            pred_x_proj = torch.einsum('bij, bj-> bi', batch.ops_inv, pred_x)
            pred_x_anchor = scatter(pred_x_proj, batch.anchor_index, dim=0, reduce='mean')[batch.anchor_index]

            pred_x = (batch.ops[:, :3, :3] @ pred_x_anchor.unsqueeze(-1)).squeeze(-1)

            x_t_minus_05 = x_t - step_size * pred_x + std_x * rand_x

            crys_fam_t_minus_05 = crys_fam_t

            frac_coords_all = torch.cat([x_t_minus_05[batch.anchor_index], torch.ones(batch.ops.size(0), 1).to(x_t_minus_05.device)], dim=-1).unsqueeze(-1)  # N * 4 * 1

            x_t_minus_05 = (batch.ops @ frac_coords_all).squeeze(-1)[:, :3] % 1.  # N * 3

            t_t_minus_05 = t_t

            # Predictor

            rand_crys_fam = torch.randn_like(crys_fam_T)
            rand_crys_fam = self.crystal_family.proj_k_to_spacegroup(rand_crys_fam, batch.spacegroup)
            ori_crys_fam = crys_fam_t_minus_05
            rand_x = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)
            rand_t = torch.randn_like(t_T) if t > 1 else torch.zeros_like(t_T)

            adjacent_sigma_x = self.sigma_scheduler.sigmas[t-1]
            step_size = (sigma_x ** 2 - adjacent_sigma_x ** 2)
            std_x = torch.sqrt((adjacent_sigma_x ** 2 * (sigma_x ** 2 - adjacent_sigma_x ** 2)) / (sigma_x ** 2))

            rand_x_anchor = rand_x[batch.anchor_index]
            rand_x_anchor = (batch.ops_inv[batch.anchor_index] @ rand_x_anchor.unsqueeze(-1)).squeeze(-1)
            rand_x = (batch.ops[:, :3, :3] @ rand_x_anchor.unsqueeze(-1)).squeeze(-1)

            rand_t = rand_t[batch.anchor_index]

            pred_crys_fam, pred_x, pred_t = self.decoder(time_emb, t_t_minus_05, x_t_minus_05, crys_fam_t_minus_05, batch.num_atoms, batch.batch)

            pred_x = pred_x * torch.sqrt(sigma_norm)

            crys_fam_t_minus_1 = c0 * (ori_crys_fam - c1 * pred_crys_fam) + sigmas * rand_crys_fam
            crys_fam_t_minus_1 = self.crystal_family.proj_k_to_spacegroup(crys_fam_t_minus_1, batch.spacegroup)

            pred_x_proj = torch.einsum('bij, bj-> bi', batch.ops_inv, pred_x)
            pred_x_anchor = scatter(pred_x_proj, batch.anchor_index, dim=0, reduce='mean')[batch.anchor_index]
            pred_x = (batch.ops[:, :3, :3] @ pred_x_anchor.unsqueeze(-1)).squeeze(-1)

            pred_t = scatter(pred_t, batch.anchor_index, dim=0, reduce='mean')[batch.anchor_index]

            x_t_minus_1 = x_t_minus_05 - step_size * pred_x + std_x * rand_x

            l_t_minus_1 = self.crystal_family.v2m(crys_fam_t_minus_1)

            frac_coords_all = torch.cat([x_t_minus_1[batch.anchor_index], torch.ones(batch.ops.size(0), 1).to(x_t_minus_1.device)], dim=-1).unsqueeze(-1)  # N * 4 * 1

            x_t_minus_1 = (batch.ops @ frac_coords_all).squeeze(-1)[:, :3] % 1.  # N * 3

            t_t_minus_1 = self.project_latent(c0 * (t_t_minus_05 - c1 * pred_t) + sigmas * rand_t, batch)

            traj[t - 1] = {
                'num_atoms': batch.num_atoms,
                'atom_types': t_t_minus_1,
                'frac_coords': x_t_minus_1 % 1.,
                'lattices': l_t_minus_1,
                'crys_fam': crys_fam_t_minus_1
            }

        steps = range(time_start, -1, -1)
        traj_stack = {
            'num_atoms': batch.num_atoms,
            # decode step by step (stacking 1000 x N x 100 logits would need GBs of GPU memory)
            'atom_types': torch.stack([self.latent_to_logits(traj[i]['atom_types']).argmax(dim=-1) for i in steps]) + 1,
            'all_frac_coords': torch.stack([traj[i]['frac_coords'] for i in steps]),
            'all_lattices': torch.stack([traj[i]['lattices'] for i in steps])
        }

        res = dc(traj[0])
        res['latents'] = res['atom_types']
        res['type_logits'] = self.latent_to_logits(res['latents'])
        res['atom_types'] = res['type_logits'].argmax(dim=-1) + 1   # integer atomic numbers, as DiffCSP++'s sample()

        return res, traj_stack
