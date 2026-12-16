"""Share of each weighted loss term in the total, on the first K validation batches with fixed noise.

Same protocol as the DiffCSP calibration: batch 16, first 30 val batches, per-batch fixed seeds for
t and every noise field. Works for D3PM joint checkpoints and latent checkpoints.

    python scripts/loss_share.py CKPT [--cache data_cache/mp_20_mattergen] [--batches 30]
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from data.scripts import CrystalDataset, collate_crystals  # noqa: E402


@torch.no_grad()
def loss_share(model, cache, *, batches=30, batch_size=16, device="cuda", t_min=1e-5):
    was_training = model.training
    model.eval()
    lf = model.loss_fn
    atom_weight = getattr(lf, "type_weight", getattr(lf, "atom_weight", 0.0))
    sums = {"coord": 0.0, "lattice": 0.0, "atom_unweighted": 0.0, "atom": 0.0, "total": 0.0}
    n = 0
    with CrystalDataset(cache, split="val") as dataset:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_crystals)
        for i, batch in enumerate(loader):
            if i == batches:
                break
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            g = torch.Generator(device=device).manual_seed(1000 + i)
            b, num = batch["lattice"].shape[0], batch["frac_coords"].shape[0]
            t = torch.rand(b, device=device, generator=g) * (1 - t_min) + t_min
            noise = {
                "position": torch.randn((num, 3), device=device, generator=g),
                "lattice": torch.randn((b, 3, 3), device=device, generator=g),
            }
            if "latent" in getattr(model, "_noise_keys", ()):
                noise["latent"] = torch.randn((num, model.latent_dim), device=device, generator=g)
            else:
                noise["atom_uniform"] = torch.rand(num, device=device, generator=g)
            loss, m = model.compute_loss(batch, t=t, noise=noise)
            sums["coord"] += lf.coord_weight * m["loss_coord"].item()
            sums["lattice"] += lf.lattice_weight * m["loss_lattice"].item()
            sums["atom_unweighted"] += m["loss_atom"].item()
            sums["atom"] += atom_weight * m["loss_atom"].item()
            sums["total"] += loss.item()
            n += 1
    model.train(was_training)
    out = {k: v / n for k, v in sums.items()}
    out["atom_weight"] = atom_weight
    out["atom_share_pct"] = 100 * out["atom"] / out["total"]
    return out


def weight_for_share(share, target_pct):
    """type_weight that makes the element term target_pct of the total, other terms unchanged."""
    geometry = share["coord"] + share["lattice"]
    p = target_pct / 100.0
    return p / (1 - p) * geometry / share["atom_unweighted"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--cache", default=str(ROOT / "data_cache" / "mp_20_mattergen"))
    parser.add_argument("--batches", type=int, default=30)
    parser.add_argument("--target", type=float, default=29.7, help="Target element share in percent.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    task = torch.load(args.checkpoint, map_location="cpu", weights_only=True).get("task", "joint")
    if task == "latent_joint":
        from generate_latent import load_latent_model
        model = load_latent_model(args.checkpoint, args.device)
    else:
        from generate import load_model
        model = load_model(args.checkpoint, device=args.device)
    out = loss_share(model, args.cache, batches=args.batches, device=args.device)
    if task == "latent_joint":
        out["type_weight_for_target"] = weight_for_share(out, args.target)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
