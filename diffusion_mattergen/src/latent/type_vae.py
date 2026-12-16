"""Frozen per-atom element VAE (option A: the encoder sees only the element).

Same weights and layout as the hyq branch (latent_type_diffusion/weights/type_vae_d8):
    vae_state.pt = {'hparams': {latent_dim, hidden_dim, num_hidden_layers, beta},
                    'state_dict': encoder.net.* / decoder.net.*}
    latent_stats_*.pt = {'mean': [d], 'std': [d], ...}  per-dim statistics of the posterior mean.

Element convention matches this repository: atomic numbers 1..100, one-hot index Z-1,
decoder logit column k <-> atomic number k+1.
"""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

NUM_ELEMENTS = 100
_PACKAGE_ROOT = Path(__file__).resolve().parents[2]  # diffusion_mattergen/


def _mlp(d_in, hidden, d_out, n_hidden):
    layers, d = [], d_in
    for _ in range(n_hidden):
        layers += [nn.Linear(d, hidden), nn.SiLU()]
        d = hidden
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


class _Net(nn.Module):
    """Holds `.net` so parameter names match the saved state dict (encoder.net.*)."""

    def __init__(self, net):
        super().__init__()
        self.net = net


def _resolve(path):
    path = Path(path)
    return path if path.is_absolute() else _PACKAGE_ROOT / path


class FrozenTypeVAE(nn.Module):
    """Element <-> standardized latent. Parameters never train and the module stays in eval mode."""

    def __init__(self, vae_state, latent_stats):
        super().__init__()
        checkpoint = torch.load(_resolve(vae_state), map_location="cpu", weights_only=True)
        hparams = checkpoint["hparams"]
        d, hidden, layers = hparams["latent_dim"], hparams["hidden_dim"], hparams["num_hidden_layers"]
        self.encoder = _Net(_mlp(NUM_ELEMENTS, hidden, 2 * d, layers))
        self.decoder = _Net(_mlp(d, hidden, NUM_ELEMENTS, layers))
        self.load_state_dict(checkpoint["state_dict"], strict=True)

        stats = torch.load(_resolve(latent_stats), map_location="cpu", weights_only=True)
        mean = torch.as_tensor(stats["mean"], dtype=torch.float32).reshape(-1)
        std = torch.as_tensor(stats["std"], dtype=torch.float32).reshape(-1)
        if mean.shape != (d,) or std.shape != (d,) or torch.any(std <= 0):
            raise ValueError("latent_stats must hold positive per-dimension mean/std of size latent_dim")
        self.register_buffer("latent_mean", mean)
        self.register_buffer("latent_std", std)
        self.latent_dim = d
        self.num_classes = NUM_ELEMENTS
        self.requires_grad_(False)
        super().train(False)

    def train(self, mode=True):
        # Frozen: ignore model.train() calls from the training loop.
        return super().train(False)

    @torch.no_grad()
    def encode_std(self, atomic_numbers):
        """Atomic numbers [N] (1..100) -> standardized posterior means [N, d]."""
        if atomic_numbers.dtype != torch.long or torch.any(atomic_numbers < 1) \
                or torch.any(atomic_numbers > self.num_classes):
            raise ValueError("atomic_numbers must be int64 in 1..100")
        onehot = F.one_hot(atomic_numbers - 1, self.num_classes).to(self.latent_mean)
        mu, _ = self.encoder.net(onehot).chunk(2, dim=-1)
        return (mu - self.latent_mean) / self.latent_std

    @torch.no_grad()
    def decode_logits(self, z_std):
        """Standardized latents [N, d] -> logits [N, 100], column k = atomic number k+1."""
        return self.decoder.net(z_std.to(self.latent_mean) * self.latent_std + self.latent_mean)

    @torch.no_grad()
    def decode(self, z_std, allowed_atomic_numbers=None):
        """Standardized latents -> atomic numbers [N] (argmax), optionally restricted to a whitelist."""
        logits = self.decode_logits(z_std)
        if allowed_atomic_numbers is not None:
            allowed = torch.zeros(self.num_classes, dtype=torch.bool, device=logits.device)
            allowed[torch.as_tensor(list(allowed_atomic_numbers), device=logits.device) - 1] = True
            logits = logits.masked_fill(~allowed, -torch.inf)
        return logits.argmax(dim=-1) + 1
