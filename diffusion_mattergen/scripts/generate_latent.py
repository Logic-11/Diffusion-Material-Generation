"""Generate crystals from a LatentJointDiffusion checkpoint (single device).

Output layout matches scripts/generate.py: OUT/structure/crystal_XXXXXX.cif and OUT/generate.log,
so /data/gen_eval_pipeline/run_eval.sh NAME cif_dir OUT/structure works unchanged.
By default elements are restricted to the same MatterGen whitelist as the D3PM baseline
(applied to the VAE decoder logits); --no-whitelist turns this off.

    python scripts/generate_latent.py -c RUN/best.pt -o OUT -n 10000 -b 256 --seed 1
"""

import argparse
import logging
import sys
from pathlib import Path
from time import perf_counter

import torch
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from hydra.utils import instantiate  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from generate import MATTERGEN_ALLOWED_ATOMIC_NUMBERS  # noqa: E402
from src.diffusion.sampling.pc_sampler import Sampler  # noqa: E402
from src.diffusion.sampling.prior import sample_n  # noqa: E402
from src.latent.sampling import build_latent_sampler, finalize_state, sample_latent_prior  # noqa: E402


def load_latent_model(checkpoint_path, device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("task") != "latent_joint":
        raise ValueError(f"Expected a latent_joint checkpoint, got {checkpoint.get('task')!r}")
    cfg = OmegaConf.create(checkpoint["configs"]["model"])
    cfg.lattice_corruption.scheduler.limit_density = checkpoint["diffusion_config"]["lattice"]["limit_density"]
    model = instantiate(cfg)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval().requires_grad_(False)
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-c", "--checkpoint", type=Path, required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("-n", "--num-samples", type=int, default=64)
    parser.add_argument("-b", "--batch-size", type=int, default=64)
    parser.add_argument("--statistic", type=Path, help="Defaults to statistic.json next to the checkpoint.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-steps", type=int, default=1000, help="Reverse steps; keep 1000 except for smoke tests.")
    parser.add_argument("--no-whitelist", action="store_true", help="Decode over all 100 elements.")
    args = parser.parse_args(argv)
    statistic = args.statistic or args.checkpoint.with_name("statistic.json")
    if not statistic.is_file():
        parser.error(f"Missing {statistic}")
    structure_dir = args.output / "structure"
    structure_dir.mkdir(parents=True, exist_ok=True)
    if any(structure_dir.iterdir()):
        parser.error(f"{structure_dir} is not empty; choose a new --output")

    logger = logging.Logger("generate_latent", level=logging.INFO)
    handler = logging.FileHandler(args.output / "generate.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("[%(asctime)s][%(name)s][%(levelname)s] - %(message)s"))
    logger.addHandler(handler)
    started = perf_counter()
    device = torch.device(args.device)
    model = load_latent_model(args.checkpoint, device)
    allowed = None if args.no_whitelist else [z for z in MATTERGEN_ALLOWED_ATOMIC_NUMBERS if z <= model.atom_types]
    sampler = build_latent_sampler(model, num_steps=args.num_steps)
    logger.info("Starting generation | checkpoint=%s | statistic=%s | output=%s | num_samples=%d | "
                "batch_size=%d | device=%s | seed=%d | num_steps=%d | whitelist=%s",
                args.checkpoint.resolve(), statistic.resolve(), args.output.resolve(), args.num_samples,
                args.batch_size, device, args.seed, args.num_steps, allowed is not None)
    torch.manual_seed(args.seed)
    saved = 0
    num_batches = (args.num_samples + args.batch_size - 1) // args.batch_size
    with tqdm(total=args.num_samples, desc="Generating", unit="crystal", dynamic_ncols=True) as pbar:
        for batch_index in range(num_batches):
            size = min(args.batch_size, args.num_samples - saved)
            num_atoms = sample_n(statistic, batch_size=size, device=device)
            state = sample_latent_prior(model, num_atoms)
            _, mean_state = sampler.sample(model, state, show_progress=True,
                                           progress_desc=f"Sampling (batch {batch_index + 1}/{num_batches})",
                                           progress_position=1)
            structures = Sampler.to_structures(finalize_state(model, mean_state, allowed))
            for structure in structures:
                saved += 1
                with (structure_dir / f"crystal_{saved:06d}.cif").open("x", encoding="utf-8") as f:
                    f.write(structure.to(fmt="cif"))
            logger.info("Saved %d/%d crystals to %s", saved, args.num_samples, structure_dir)
            pbar.update(size)
    logger.info("Generation completed in %.2f s", perf_counter() - started)
    handler.close()


if __name__ == "__main__":
    main()
