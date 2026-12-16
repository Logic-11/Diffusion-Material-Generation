"""Write statistic.json (n_dist + limit_density) for a checkpoint that was shipped without it.

n_dist is recomputed from the training split of the cache (same code path as training);
limit_density is taken from the checkpoint so sampling matches the trained prior exactly.

    python scripts/make_statistic.py CKPT CACHE OUT_DIR
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.scripts import CrystalDataset  # noqa: E402
from src.training.data import training_statistics  # noqa: E402


def main(ckpt, cache, out_dir):
    checkpoint = torch.load(ckpt, map_location="cpu", weights_only=True)
    density = checkpoint["diffusion_config"]["lattice"]["limit_density"]
    with CrystalDataset(cache, split="train") as dataset:
        _, n_dist = training_statistics(dataset, out_dir, limit_density=density)
    print(json.dumps({"limit_density": density, "n_values": len(n_dist),
                      "out": str(Path(out_dir) / "statistic.json")}))


if __name__ == "__main__":
    main(*sys.argv[1:4])
