"""Training entry for runs that start from a joint checkpoint (single GPU).

    # latent model, initialized from diffmat_best (all weights except element in/out)
    python scripts/train_latent.py model=latent_joint_diffusion init_checkpoint=PATH/diffmat_best.pt ...
    # control: original D3PM model continued from diffmat_best with a fresh optimizer, same settings
    python scripts/train_latent.py model=joint_diffusion init_checkpoint=PATH/diffmat_best.pt ...

It runs scripts/train.py's training loop unchanged and only swaps three hooks at runtime
(train.py and src/ stay unmodified):
  * validate_config: train.py only allows init_checkpoint with model=csp; here it is allowed
    for model=joint_diffusion and model=latent_joint_diffusion too (still not together with resume).
  * load_joint_denoiser_weights: latent models use src.latent.init_from_joint (partial load +
    least-squares warm start of latent_in); joint models use the original strict denoiser load.
  * checkpoint_task: also accepts task 'latent_joint', so latent runs can resume.
Optional: +latent_warm_start=false disables the least-squares warm start.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import hydra  # noqa: E402
from hydra.core.hydra_config import HydraConfig  # noqa: E402
from hydra.utils import to_absolute_path  # noqa: E402
from omegaconf import DictConfig, open_dict  # noqa: E402

import train as base  # noqa: E402  (scripts/train.py)
import src.training.checkpoint as checkpoint_module  # noqa: E402
from src.latent.diffusion import LatentJointDiffusion  # noqa: E402
from src.latent.init_from_joint import init_latent_from_joint  # noqa: E402
from src.training.config import CONFIG_FILE  # noqa: E402

_original_validate = base.validate_config
_original_loader = base.load_joint_denoiser_weights
_original_task = checkpoint_module.checkpoint_task
_settings = {}

_ALLOWED_TARGETS = {
    "src.diffusion.joint_diffusion.JointDiffusion",
    "src.latent.diffusion.LatentJointDiffusion",
}


def _checkpoint_task(checkpoint):
    if checkpoint.get("task") == "latent_joint":
        return "latent_joint"
    return _original_task(checkpoint)


def _validate_config(cfg: DictConfig) -> None:
    init = cfg.get("init_checkpoint")
    probe = cfg.copy()
    with open_dict(probe):
        probe.init_checkpoint = None
    _original_validate(probe)
    if init is not None:
        if cfg.resume.enabled:
            raise ValueError("Choose either init_checkpoint or resume.enabled")
        if cfg.model._target_ not in _ALLOWED_TARGETS:
            raise ValueError("train_latent.py initializes joint or latent models; use train.py for CSP")
    gpu_ids = cfg.trainer.get("gpu_ids")
    if (len(gpu_ids) if gpu_ids is not None else cfg.trainer.get("devices", 1)) != 1:
        raise ValueError("train_latent.py patches hooks in-process: use exactly one GPU")


def _load_init(model, checkpoint_path):
    if isinstance(model, LatentJointDiffusion):
        init_latent_from_joint(model, checkpoint_path, cache_dir=_settings["cache_dir"],
                               warm_start=_settings["warm_start"])
    else:
        _original_loader(model, checkpoint_path)


@hydra.main(version_base="1.3", config_path=str(CONFIG_FILE.parent), config_name=CONFIG_FILE.stem)
def main(cfg: DictConfig) -> None:
    _settings["cache_dir"] = to_absolute_path(cfg.data.input)
    _settings["warm_start"] = bool(cfg.get("latent_warm_start", True))
    base.validate_config = _validate_config
    base.load_joint_denoiser_weights = _load_init
    checkpoint_module.checkpoint_task = _checkpoint_task
    base.run_training(cfg, output_dir=Path(HydraConfig.get().runtime.output_dir))


if __name__ == "__main__":
    main()
