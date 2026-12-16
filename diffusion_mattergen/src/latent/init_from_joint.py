"""Initialize a LatentJointDiffusion denoiser from a joint (D3PM) checkpoint such as diffmat_best.pt.

All denoiser weights load except the element-specific ones:
    not loaded : node_embedding.weight [101, H], output_head.{weight, bias} [101, H] / [101]
    new        : latent_in.{weight, bias} (d -> H), eps_head.{weight, bias} (H -> d, zero init)
latent_in is warm-started by weighted least squares so that latent_in(z0(Z)) ~ node_embedding[Z]
over the elements of the training split (weights = atom counts), i.e. clean elements enter the
network close to where the pretrained embedding put them.
"""

import logging
from pathlib import Path

import numpy as np
import torch

from ..diffusion.checkpoint import checkpoint_task, read_model_checkpoint

logger = logging.getLogger(__name__)

EXPECTED_NEW = {"latent_in.weight", "latent_in.bias", "eps_head.weight", "eps_head.bias"}
EXPECTED_DROPPED = {"node_embedding.weight", "output_head.weight", "output_head.bias"}


def init_latent_from_joint(model, checkpoint_path, cache_dir=None, warm_start=True):
    checkpoint = read_model_checkpoint(checkpoint_path)
    if checkpoint_task(checkpoint) != "joint":
        raise ValueError("Initialization requires a joint diffusion checkpoint")
    source = {k.removeprefix("denoiser."): v for k, v in checkpoint["model_state_dict"].items()
              if k.startswith("denoiser.")}
    target = model.denoiser.state_dict()
    new, dropped = set(target) - set(source), set(source) - set(target)
    if new != EXPECTED_NEW or dropped != EXPECTED_DROPPED:
        raise ValueError(f"Unexpected key difference: new={sorted(new)} dropped={sorted(dropped)}")
    shared = {k: source[k] for k in target if k in source}
    bad = [k for k, v in shared.items() if v.shape != target[k].shape]
    if bad:
        raise ValueError(f"Shape mismatch for {bad[:5]}")
    result = model.denoiser.load_state_dict(shared, strict=False)
    if set(result.missing_keys) != EXPECTED_NEW or result.unexpected_keys:
        raise RuntimeError(f"Partial load mismatch: {result}")
    report = {"loaded": len(shared), "new": sorted(EXPECTED_NEW), "dropped": sorted(EXPECTED_DROPPED),
              "loaded_params": int(sum(v.numel() for v in shared.values()))}

    if warm_start:
        if cache_dir is None:
            raise ValueError("warm_start needs cache_dir to weight elements by training counts")
        counts = np.bincount(np.load(Path(cache_dir) / "train" / "atomic_numbers.npy"), minlength=101)
        numbers = torch.tensor(np.nonzero(counts)[0], dtype=torch.long)
        numbers = numbers[(numbers >= 1) & (numbers <= model.atom_types)]
        weights = torch.tensor(counts[numbers.numpy()], dtype=torch.float64)
        device = model.type_vae.latent_mean.device
        z0 = model.type_vae.encode_std(numbers.to(device)).double().cpu()          # [M, d]
        embedding = source["node_embedding.weight"].double()[numbers - 1]           # [M, H] (row Z-1)
        x = torch.cat((z0, torch.ones(len(numbers), 1, dtype=torch.float64)), dim=1)
        root = weights.sqrt()[:, None]
        solution = torch.linalg.lstsq(x * root, embedding * root).solution          # [d+1, H]
        fit = x @ solution
        w = weights / weights.sum()
        mean = (w[:, None] * embedding).sum(0)
        r2 = 1 - (w[:, None] * (embedding - fit).square()).sum() / (w[:, None] * (embedding - mean).square()).sum()
        with torch.no_grad():
            model.denoiser.latent_in.weight.copy_(solution[:-1].T.to(model.denoiser.latent_in.weight))
            model.denoiser.latent_in.bias.copy_(solution[-1].to(model.denoiser.latent_in.bias))
        report.update({"warm_start_elements": len(numbers), "warm_start_weighted_r2": float(r2)})
    logger.info("Initialized latent denoiser from %s: %s", checkpoint_path, report)
    return report
