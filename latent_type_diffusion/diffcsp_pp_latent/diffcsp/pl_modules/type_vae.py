"""Frozen per-atom element-type VAE for the latent-type DiffCSP++ model (option A).

[added file — not part of original DiffCSP++]

Same architecture as diffcsp_latent/diffcsp/pl_modules/type_vae.py (where the VAE was trained, DiffCSP env):
    encoder:  one-hot(a_i) [100] -> MLP(SiLU) -> (mu_i, logvar_i) in R^d
    decoder:  z_i [d] -> MLP(SiLU) -> 100 logits (index k <-> atomic number k+1)
Here it is only used frozen, so it is a plain nn.Module loaded from a version-independent state file
(weights/type_vae_d8/vae_state.pt = {'hparams': {...}, 'state_dict': {...}}, exported from the PL vae.ckpt with
diffcsp_latent/scripts/export_vae_state.py;
the PL-1.3.8 .ckpt itself is not loaded here to avoid PL/omegaconf version issues).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_ATOMIC_NUM = 100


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


class FrozenTypeVAE(nn.Module):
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
