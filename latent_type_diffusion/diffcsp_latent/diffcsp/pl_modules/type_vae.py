"""Per-atom element-type VAE (option A: encoder sees only the element, decoder sees only z_i).

[added file — not part of original DiffCSP]

encoder:  one-hot(a_i) [100] -> MLP -> (mu_i, logvar_i) in R^d
decoder:  z_i [d] -> MLP -> 100 logits (index k <-> atomic number k+1, same convention as DiffCSP)
loss:     CE(decoder(z), a) + beta * KL(q(z|a) || N(0, I)),   z = mu + sigma * eps

Interface used by the latent diffusion model (diffusion_latent_type.py):
    encode(atom_types)  -> (mu, logvar)   atom_types: LongTensor of atomic numbers (1..100), shape [N]
    decode(z)           -> logits [N, 100]
Everything is per atom, so a later symmetry-aware model (DiffCSP++) can tie / average the z of atoms
in one Wyckoff orbit without touching this module.

Trained with the standard entry point:  python diffcsp/run.py data=mp_20 model=type_vae ...
(batches are the usual crystal graphs; only batch.atom_types is used).
"""
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from diffcsp.pl_modules.diffusion_w_type import BaseModule, MAX_ATOMIC_NUM


def _mlp(d_in, hidden, d_out, n_hidden):
    layers, d = [], d_in
    for _ in range(n_hidden):
        layers += [nn.Linear(d, hidden), nn.SiLU()]
        d = hidden
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


class TypeEncoder(nn.Module):
    def __init__(self, latent_dim=8, hidden_dim=128, num_hidden_layers=2):
        super().__init__()
        self.net = _mlp(MAX_ATOMIC_NUM, hidden_dim, 2 * latent_dim, num_hidden_layers)

    def forward(self, atom_types):
        onehot = F.one_hot(atom_types - 1, num_classes=MAX_ATOMIC_NUM).float()
        mu, logvar = self.net(onehot).chunk(2, dim=-1)
        return mu, logvar


class TypeDecoder(nn.Module):
    def __init__(self, latent_dim=8, hidden_dim=128, num_hidden_layers=2):
        super().__init__()
        self.net = _mlp(latent_dim, hidden_dim, MAX_ATOMIC_NUM, num_hidden_layers)

    def forward(self, z):
        return self.net(z)


class AtomTypeVAE(BaseModule):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        hp = self.hparams
        self.latent_dim = hp.latent_dim
        self.encoder = TypeEncoder(hp.latent_dim, hp.hidden_dim, hp.num_hidden_layers)
        self.decoder = TypeDecoder(hp.latent_dim, hp.hidden_dim, hp.num_hidden_layers)

    # ---- public interface -------------------------------------------------
    def encode(self, atom_types):
        return self.encoder(atom_types)

    def decode(self, z):
        return self.decoder(z)

    # ---- training -----------------------------------------------------------
    def forward(self, batch):
        a = batch.atom_types
        mu, logvar = self.encode(a)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        logits = self.decode(z)
        loss_rec = F.cross_entropy(logits, a - 1)
        # KL per atom, summed over latent dims, averaged over atoms
        loss_kl = (0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar)).sum(-1).mean()
        loss = loss_rec + self.hparams.beta * loss_kl
        with torch.no_grad():
            acc_sample = (logits.argmax(-1) == a - 1).float().mean()
            acc_mu = (self.decode(mu).argmax(-1) == a - 1).float().mean()
        return dict(loss=loss, loss_rec=loss_rec, loss_kl=loss_kl, acc_sample=acc_sample, acc_mu=acc_mu)

    def _log(self, out, prefix, **kw):
        self.log_dict({f"{prefix}_{k}": v for k, v in out.items()}, **kw)

    def training_step(self, batch: Any, batch_idx: int):
        out = self(batch)
        self.log_dict({"train_loss": out["loss"], "rec_loss": out["loss_rec"], "kl_loss": out["loss_kl"],
                       "acc_sample": out["acc_sample"]}, on_step=True, on_epoch=True, prog_bar=True)
        return out["loss"]

    def validation_step(self, batch: Any, batch_idx: int):
        out = self(batch)
        self._log(out, "val", on_step=False, on_epoch=True, prog_bar=True)
        return out["loss"]

    def test_step(self, batch: Any, batch_idx: int):
        out = self(batch)
        self._log(out, "test")
        return out["loss"]


class FrozenTypeVAE(nn.Module):
    """[repo version] Inference-only VAE built from a version-independent state file
    {'hparams': {latent_dim, hidden_dim, num_hidden_layers, ...}, 'state_dict': {...}}
    (written by scripts/export_vae_state.py). Submodule names match AtomTypeVAE (encoder.net.*, decoder.net.*),
    so diffusion checkpoints trained with either class load into the other."""

    def __init__(self, latent_dim=8, hidden_dim=128, num_hidden_layers=2, **unused):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = TypeEncoder(latent_dim, hidden_dim, num_hidden_layers)
        self.decoder = TypeDecoder(latent_dim, hidden_dim, num_hidden_layers)

    @classmethod
    def from_file(cls, path):
        d = torch.load(path, map_location="cpu")
        vae = cls(**d["hparams"])
        vae.load_state_dict(d["state_dict"], strict=True)
        vae.eval()
        for p in vae.parameters():
            p.requires_grad_(False)
        return vae

    def encode(self, atom_types):
        return self.encoder(atom_types)

    def decode(self, z):
        return self.decoder(z)
