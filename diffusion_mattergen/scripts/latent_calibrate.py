"""Calibrate the latent element-loss weight by loss share (DiffCSP method).

Builds the latent model initialized from a joint checkpoint, trains it briefly (Adam, lr 1e-4,
value clipping 0.5 as in train.yaml; nothing is saved), and at the requested steps measures the
fixed-noise loss share on the first 30 val batches. Reports the type_weight that would put the
element term at --target percent (baseline D3PM model: 29.7%).

    python scripts/latent_calibrate.py --init PATH/diffmat_best.pt --steps 0 200 1000 \
        --train-weight 0.25 --batch-size 16 --out calib.json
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

from hydra import compose, initialize_config_dir  # noqa: E402
from hydra.utils import instantiate  # noqa: E402

from data.scripts import CrystalDataset, collate_crystals  # noqa: E402
from loss_share import loss_share, weight_for_share  # noqa: E402
from src.latent.init_from_joint import init_latent_from_joint  # noqa: E402
from src.training.config import CONFIG_FILE  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True)
    p.add_argument("--cache", default=str(ROOT / "data_cache" / "mp_20_mattergen"))
    p.add_argument("--steps", type=int, nargs="+", default=[0, 200, 1000])
    p.add_argument("--train-weight", type=float, default=0.25)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--target", type=float, default=29.7)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-gpu-gb", type=float, default=None, help="Cap this process's GPU memory.")
    p.add_argument("--no-warm-start", action="store_true", help="Skip the least-squares warm start of latent_in.")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    device = torch.device(args.device)
    if args.max_gpu_gb and device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        total = torch.cuda.get_device_properties(index).total_memory / 1e9
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.max_gpu_gb / total), index)
    torch.manual_seed(args.seed)

    density = torch.load(args.init, map_location="cpu", weights_only=True)["diffusion_config"]["lattice"]["limit_density"]
    with initialize_config_dir(config_dir=str(CONFIG_FILE.parent), version_base="1.3"):
        cfg = compose(config_name=CONFIG_FILE.stem, overrides=[
            "model=latent_joint_diffusion",
            f"model.loss_fn.type_weight={args.train_weight}",
            f"model.lattice_corruption.scheduler.limit_density={density}",
        ])
    model = instantiate(cfg.model)
    report = {"init": init_latent_from_joint(model, args.init, cache_dir=args.cache, warm_start=not args.no_warm_start),
              "warm_start": not args.no_warm_start, "train_weight": args.train_weight,
              "batch_size": args.batch_size, "target_pct": args.target, "points": []}
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    with CrystalDataset(args.cache, split="train") as dataset:
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_crystals)
        batches = iter(loader)
        step = 0
        for target_step in sorted(args.steps):
            model.train()
            while step < target_step:
                try:
                    batch = next(batches)
                except StopIteration:
                    batches = iter(loader)
                    batch = next(batches)
                batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
                loss, _ = model.compute_loss(batch, t_min=1e-5)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_value_(model.parameters(), 0.5)
                optimizer.step()
                step += 1
            share = loss_share(model, args.cache, device=device)
            share["step"] = step
            share["type_weight_for_target"] = weight_for_share(share, args.target)
            report["points"].append(share)
            print(json.dumps(share), flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
