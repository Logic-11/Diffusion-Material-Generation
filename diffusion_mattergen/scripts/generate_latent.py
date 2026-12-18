"""Generate crystals from a LatentJointDiffusion checkpoint (single device).

Output layout matches scripts/generate.py: OUT/structure/crystal_XXXXXX.cif and OUT/generate.log,
so /data/gen_eval_pipeline/run_eval.sh NAME cif_dir OUT/structure works unchanged.
By default elements are restricted to the same MatterGen whitelist as the D3PM baseline
(applied to the VAE decoder logits); --no-whitelist turns this off.

    python scripts/generate_latent.py -c RUN/best.pt -o OUT -n 10000 -b 256 --seed 1
"""

import argparse
import json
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
from src.latent.sampling import build_latent_sampler, finalize_state, latent_bounds, sample_latent_prior  # noqa: E402


def _single_crystal(state, index):
    sites = state["batch"] == index
    return {
        "atomic_numbers": state["atomic_numbers"][sites],
        "frac_coords": state["frac_coords"][sites],
        "lattice": state["lattice"][index:index + 1],
        "num_atoms": state["num_atoms"][index:index + 1],
        "batch": torch.zeros(int(sites.sum()), dtype=torch.long, device=sites.device),
    }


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
    parser.add_argument("--skip-invalid", action="store_true",
                        help="Skip crystals that cannot be built (non-finite or singular lattice) instead of "
                             "failing. Their indices stay unused and are listed in OUT/invalid.json.")
    parser.add_argument("--save-latents", action="store_true",
                        help="Also save the final element latents (standardized), decoded atomic numbers and "
                             "num_atoms of every crystal to OUT/latents.pt (for diagnostics).")
    parser.add_argument("--no-clip-x0", action="store_true",
                        help="Old latent update (eps form, no z0 clipping). Default: clamp the predicted z0 "
                             "to the box of allowed-element encodings (+10%%) at every step.")
    parser.add_argument("--clip-t-min", type=float, default=0.0,
                        help="Ablation: clamp z0 only at steps with t > this value (default 0: every step).")
    parser.add_argument("--eps-clip", type=float, default=None,
                        help="Ablation: clamp the predicted latent eps to [-v, v] (default: off).")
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
    z_bounds = None if args.no_clip_x0 else latent_bounds(model, allowed)
    sampler = build_latent_sampler(model, num_steps=args.num_steps, z_bounds=z_bounds,
                                   clip_t_min=args.clip_t_min, eps_clip=args.eps_clip)
    logger.info("Starting generation | checkpoint=%s | statistic=%s | output=%s | num_samples=%d | "
                "batch_size=%d | device=%s | seed=%d | num_steps=%d | whitelist=%s | clip_x0=%s | "
                "clip_t_min=%s | eps_clip=%s",
                args.checkpoint.resolve(), statistic.resolve(), args.output.resolve(), args.num_samples,
                args.batch_size, device, args.seed, args.num_steps, allowed is not None, z_bounds is not None,
                args.clip_t_min, args.eps_clip)
    torch.manual_seed(args.seed)
    saved = 0
    failed = []
    kept = {"atom_latent": [], "atomic_numbers": [], "num_atoms": []}
    num_batches = (args.num_samples + args.batch_size - 1) // args.batch_size
    with tqdm(total=args.num_samples, desc="Generating", unit="crystal", dynamic_ncols=True) as pbar:
        for batch_index in range(num_batches):
            size = min(args.batch_size, args.num_samples - saved)
            num_atoms = sample_n(statistic, batch_size=size, device=device)
            state = sample_latent_prior(model, num_atoms)
            _, mean_state = sampler.sample(model, state, show_progress=True,
                                           progress_desc=f"Sampling (batch {batch_index + 1}/{num_batches})",
                                           progress_position=1)
            final = finalize_state(model, mean_state, allowed)
            if args.save_latents:
                kept["atom_latent"].append(final["atom_latent"].float().cpu())
                kept["atomic_numbers"].append(final["atomic_numbers"].cpu())
                kept["num_atoms"].append(final["num_atoms"].cpu())
            if args.skip_invalid:
                structures = []
                for index in range(final["num_atoms"].numel()):
                    try:
                        structures.append(Sampler.to_structures(_single_crystal(final, index))[0])
                    except Exception as exc:  # noqa: BLE001  (record and continue)
                        structures.append(None)
                        logger.warning("Crystal %d could not be built: %s", saved + index + 1, exc)
            else:
                structures = Sampler.to_structures(final)
            for structure in structures:
                saved += 1
                if structure is None:
                    failed.append(saved)
                    continue
                with (structure_dir / f"crystal_{saved:06d}.cif").open("x", encoding="utf-8") as f:
                    f.write(structure.to(fmt="cif"))
            logger.info("Saved %d/%d crystals to %s", saved, args.num_samples, structure_dir)
            pbar.update(size)
    if args.save_latents:
        torch.save({key: torch.cat(value) for key, value in kept.items()}
                   | {"allowed_atomic_numbers": allowed, "checkpoint": str(args.checkpoint.resolve())},
                   args.output / "latents.pt")
        logger.info("Saved final latents to %s", args.output / "latents.pt")
    if args.skip_invalid:
        (args.output / "invalid.json").write_text(json.dumps(
            {"n_attempted": saved, "n_failed": len(failed), "failed_indices": failed}, indent=1))
        logger.info("Skipped %d/%d crystals that could not be built", len(failed), saved)
    logger.info("Generation completed in %.2f s", perf_counter() - started)
    handler.close()


if __name__ == "__main__":
    main()
