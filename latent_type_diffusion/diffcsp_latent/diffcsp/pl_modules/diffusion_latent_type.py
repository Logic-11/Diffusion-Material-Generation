"""DiffCSP with the atom-type channel diffused in a continuous per-atom latent space (option A).

[added file — not part of original DiffCSP; diffusion_w_type.py is left untouched]

Differences from diffusion_w_type.CSPDiffusion — ONLY the atom-type channel:
  * training: z0_i = (mu_enc(a_i) - latent_mean) / latent_std   (frozen VAE encoder, posterior mean,
    per-dimension standardisation so every latent dim has mean 0 / variance 1 over training atoms);
    z_t = sqrt(abar_t) z0 + sqrt(1 - abar_t) eps;  CSPNet gets z_t (d dims) instead of the noisy 100-dim
    one-hot and predicts eps (d dims);  loss_type = MSE(eps_hat, eps) averaged over atoms and the d dims.
  * sampling: z_T ~ N(0, I) [N, d], same DDPM predictor update as the original type channel (corrector
    leaves it unchanged, as in the original); at the end z0 -> unstandardise -> VAE decoder -> 100 logits.
    sample() therefore still returns traj[0]['atom_types'] as [N, 100] logits, so scripts/generation.py and
    scripts/compute_metrics.py (argmax + 1) work unchanged.
Lattice (DDPM) and fractional coordinates (wrapped-normal score matching) code paths are identical.

Symmetry hook (for a later DiffCSP++ port): every atom owns one latent vector; project_latent(z, batch) is
called on the initial noise and after every reverse step. It is the identity here; a Wyckoff-aware model can
override it to average/tie z over the atoms of one orbit (the same place DiffCSP++ ties coordinates).

Config keys (conf/model/diffusion_latent_type.yaml): vae_state (preferred: plain state_dict file, see
scripts/export_vae_state.py) or vae_ckpt (PL checkpoint of AtomTypeVAE; used only if vae_state is empty), latent_stats, type_latent_dim (d; `latent_dim` keeps its original meaning = conditioning dim 0), cost_type,
decoder.max_atoms = decoder.type_dim = type_latent_dim.
"""
import torch
import torch.nn.functional as F
from tqdm import tqdm

from diffcsp.common.data_utils import lattice_params_to_matrix_torch
from diffcsp.pl_modules.diff_utils import d_log_p_wrapped_normal
from diffcsp.pl_modules.diffusion_w_type import CSPDiffusion
from diffcsp.pl_modules.type_vae import AtomTypeVAE, FrozenTypeVAE


class CSPLatentDiffusion(CSPDiffusion):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)  # builds CSPNet from hparams.decoder (max_atoms = type_dim = d)
        hp = self.hparams
        if hp.get("vae_state"):  # [repo version] state_dict file; same submodule names -> same ckpt keys
            vae = FrozenTypeVAE.from_file(hp.vae_state)
        else:  # original behaviour (PL checkpoint of AtomTypeVAE)
            vae = AtomTypeVAE.load_from_checkpoint(hp.vae_ckpt, map_location="cpu")
        assert vae.latent_dim == hp.type_latent_dim, (vae.latent_dim, hp.type_latent_dim)
        assert hp.decoder.max_atoms == hp.type_latent_dim and hp.decoder.type_dim == hp.type_latent_dim
        vae.eval()
        for p in vae.parameters():
            p.requires_grad_(False)
        self.type_vae = vae
        self.latent_dim = hp.type_latent_dim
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
        """Hook for symmetry constraints (e.g. share z within a Wyckoff orbit). Identity here."""
        return z

    def train(self, mode=True):  # keep the frozen VAE in eval mode
        super().train(mode)
        self.type_vae.eval()
        return self

    # ---- training ---------------------------------------------------------------------
    def forward(self, batch):

        batch_size = batch.num_graphs
        times = self.beta_scheduler.uniform_sample_t(batch_size, self.device)
        time_emb = self.time_embedding(times)

        alphas_cumprod = self.beta_scheduler.alphas_cumprod[times]

        c0 = torch.sqrt(alphas_cumprod)
        c1 = torch.sqrt(1. - alphas_cumprod)

        sigmas = self.sigma_scheduler.sigmas[times]
        sigmas_norm = self.sigma_scheduler.sigmas_norm[times]

        lattices = lattice_params_to_matrix_torch(batch.lengths, batch.angles)
        frac_coords = batch.frac_coords

        rand_l, rand_x = torch.randn_like(lattices), torch.randn_like(frac_coords)

        input_lattice = c0[:, None, None] * lattices + c1[:, None, None] * rand_l
        sigmas_per_atom = sigmas.repeat_interleave(batch.num_atoms)[:, None]
        sigmas_norm_per_atom = sigmas_norm.repeat_interleave(batch.num_atoms)[:, None]
        input_frac_coords = (frac_coords + sigmas_per_atom * rand_x) % 1.

        # ---- type channel: latent instead of one-hot ----
        z0 = self.types_to_latent(batch.atom_types)
        rand_t = torch.randn_like(z0)
        input_z = (c0.repeat_interleave(batch.num_atoms)[:, None] * z0 +
                   c1.repeat_interleave(batch.num_atoms)[:, None] * rand_t)

        if self.keep_coords:
            input_frac_coords = frac_coords

        if self.keep_lattice:
            input_lattice = lattices

        pred_l, pred_x, pred_t = self.decoder(time_emb, input_z, input_frac_coords, input_lattice, batch.num_atoms, batch.batch)

        tar_x = d_log_p_wrapped_normal(sigmas_per_atom * rand_x, sigmas_per_atom) / torch.sqrt(sigmas_norm_per_atom)

        loss_lattice = F.mse_loss(pred_l, rand_l)
        loss_coord = F.mse_loss(pred_x, tar_x)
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

    # ---- sampling (same predictor-corrector loop as the original) ------------------
    @torch.no_grad()
    def sample(self, batch, diff_ratio=1.0, step_lr=1e-5):

        batch_size = batch.num_graphs

        l_T, x_T = torch.randn([batch_size, 3, 3]).to(self.device), torch.rand([batch.num_nodes, 3]).to(self.device)

        t_T = self.project_latent(torch.randn([batch.num_nodes, self.latent_dim]).to(self.device), batch)

        if self.keep_coords:
            x_T = batch.frac_coords

        if self.keep_lattice:
            l_T = lattice_params_to_matrix_torch(batch.lengths, batch.angles)

        traj = {self.beta_scheduler.timesteps: {
            'num_atoms': batch.num_atoms,
            'atom_types': t_T,
            'frac_coords': x_T % 1.,
            'lattices': l_T
        }}

        for t in tqdm(range(self.beta_scheduler.timesteps, 0, -1)):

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
            t_t = traj[t]['atom_types']

            if self.keep_coords:
                x_t = x_T

            if self.keep_lattice:
                l_t = l_T

            # Corrector

            rand_l = torch.randn_like(l_T) if t > 1 else torch.zeros_like(l_T)
            rand_t = torch.randn_like(t_T) if t > 1 else torch.zeros_like(t_T)
            rand_x = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)

            step_size = step_lr * (sigma_x / self.sigma_scheduler.sigma_begin) ** 2
            std_x = torch.sqrt(2 * step_size)

            pred_l, pred_x, pred_t = self.decoder(time_emb, t_t, x_t, l_t, batch.num_atoms, batch.batch)

            pred_x = pred_x * torch.sqrt(sigma_norm)

            x_t_minus_05 = x_t - step_size * pred_x + std_x * rand_x if not self.keep_coords else x_t

            l_t_minus_05 = l_t

            t_t_minus_05 = t_t

            # Predictor

            rand_l = torch.randn_like(l_T) if t > 1 else torch.zeros_like(l_T)
            rand_t = torch.randn_like(t_T) if t > 1 else torch.zeros_like(t_T)
            rand_x = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)

            adjacent_sigma_x = self.sigma_scheduler.sigmas[t-1]
            step_size = (sigma_x ** 2 - adjacent_sigma_x ** 2)
            std_x = torch.sqrt((adjacent_sigma_x ** 2 * (sigma_x ** 2 - adjacent_sigma_x ** 2)) / (sigma_x ** 2))

            pred_l, pred_x, pred_t = self.decoder(time_emb, t_t_minus_05, x_t_minus_05, l_t_minus_05, batch.num_atoms, batch.batch)

            pred_x = pred_x * torch.sqrt(sigma_norm)

            x_t_minus_1 = x_t_minus_05 - step_size * pred_x + std_x * rand_x if not self.keep_coords else x_t

            l_t_minus_1 = c0 * (l_t_minus_05 - c1 * pred_l) + sigmas * rand_l if not self.keep_lattice else l_t

            t_t_minus_1 = self.project_latent(c0 * (t_t_minus_05 - c1 * pred_t) + sigmas * rand_t, batch)

            traj[t - 1] = {
                'num_atoms': batch.num_atoms,
                'atom_types': t_t_minus_1,
                'frac_coords': x_t_minus_1 % 1.,
                'lattices': l_t_minus_1
            }

        steps = range(self.beta_scheduler.timesteps, -1, -1)
        traj_stack = {
            'num_atoms': batch.num_atoms,
            # decode step by step (stacking 1001 x N x 100 logits would need GBs of GPU memory)
            'atom_types': torch.stack([self.latent_to_logits(traj[i]['atom_types']).argmax(dim=-1) for i in steps]) + 1,
            'all_frac_coords': torch.stack([traj[i]['frac_coords'] for i in steps]),
            'all_lattices': torch.stack([traj[i]['lattices'] for i in steps])
        }

        out = dict(traj[0])
        out['latents'] = out['atom_types']
        out['atom_types'] = self.latent_to_logits(out['latents'])  # [N, 100] logits, as in the original
        return out, traj_stack
