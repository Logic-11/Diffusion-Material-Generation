"""Load the frozen element VAE (d=8) and map elements <-> standardised latents, as the diffusion models do.

Standalone: needs only torch (no DiffCSP / Lightning). Run from this folder:  python load_example.py
vae_state.pt = {'hparams': {'latent_dim': 8, 'hidden_dim': 128, 'num_hidden_layers': 2, 'beta': 0.01},
                'state_dict': encoder.net.* / decoder.net.*}
latent_stats_diffcsp.pt     per-dim mean/std of mu over MP-20 training atoms (DiffCSP preprocessing, 282,847 atoms)
latent_stats_diffcsp_pp.pt  the same over DiffCSP++-preprocessed (refined conventional cells) training atoms (513,256)
Inside the repos use FrozenTypeVAE.from_file(path) from diffcsp/pl_modules/type_vae.py instead of this copy.
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_ATOMIC_NUM = 100


def mlp(d_in, hidden, d_out, n_hidden):
    layers, d = [], d_in
    for _ in range(n_hidden):
        layers += [nn.Linear(d, hidden), nn.SiLU()]
        d = hidden
    return nn.Sequential(*layers, nn.Linear(d, d_out))


class Enc(nn.Module):
    def __init__(self, d, h, n):
        super().__init__()
        self.net = mlp(MAX_ATOMIC_NUM, h, 2 * d, n)


class Dec(nn.Module):
    def __init__(self, d, h, n):
        super().__init__()
        self.net = mlp(d, h, MAX_ATOMIC_NUM, n)


class VAE(nn.Module):
    def __init__(self, latent_dim=8, hidden_dim=128, num_hidden_layers=2, **unused):
        super().__init__()
        self.encoder = Enc(latent_dim, hidden_dim, num_hidden_layers)
        self.decoder = Dec(latent_dim, hidden_dim, num_hidden_layers)

    def encode(self, z_atomic):  # atomic numbers 1..100 -> (mu, logvar)
        return self.encoder.net(F.one_hot(z_atomic - 1, MAX_ATOMIC_NUM).float()).chunk(2, dim=-1)

    def decode(self, z):  # latent -> 100 logits (index k = atomic number k+1)
        return self.decoder.net(z)


ck = torch.load(os.path.join(HERE, "vae_state.pt"), map_location="cpu")
vae = VAE(**ck["hparams"]).eval()
vae.load_state_dict(ck["state_dict"], strict=True)
stats = torch.load(os.path.join(HERE, "latent_stats_diffcsp_pp.pt"), map_location="cpu")
mean, std = stats["mean"].view(1, -1), stats["std"].view(1, -1)

with torch.no_grad():
    atoms = torch.tensor([8, 14, 26, 56])                 # O, Si, Fe, Ba
    mu, logvar = vae.encode(atoms)
    z0 = (mu - mean) / std                                # what the diffusion model is trained on
    back = vae.decode(z0 * std + mean).argmax(-1) + 1     # what sampling decodes at the end
    print("hparams", ck["hparams"])
    print("z0 (standardised) shape", tuple(z0.shape))
    print("round trip", atoms.tolist(), "->", back.tolist())
    allz = torch.arange(1, 101)
    ok = (vae.decode(vae.encode(allz)[0]).argmax(-1) + 1 == allz).float().mean().item()
    print(f"reconstruction from mu over Z=1..100: {100 * ok:.1f}%  (100% for the 88 elements present in MP-20 train;"
          " the 12 absent elements were never seen by the VAE)")
