"""[added] check a DiffCSP++ training ckpt loads (raw + load_model strict) and has finite weights / optimizer state.
Usage (diffcsp_pp env, repo root): python scripts/ckpt_check.py CKPT MODEL_DIR"""
import sys, torch, math
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
from pathlib import Path
ck = torch.load(sys.argv[1], map_location="cpu")
print("keys:", sorted(ck.keys()))
print("epoch:", ck["epoch"], "global_step:", ck["global_step"], "pl_version:", ck.get("pytorch-lightning_version"))
sd = ck["state_dict"]; bad = [k for k, v in sd.items() if v.is_floating_point() and not torch.isfinite(v).all()]
print("state_dict tensors:", len(sd), "params:", sum(v.numel() for v in sd.values()), "non-finite:", bad)
opt = ck["optimizer_states"][0]; print("optimizer: lr", [g["lr"] for g in opt["param_groups"]], "state entries", len(opt["state"]))
obad = sum(1 for s in opt["state"].values() for v in s.values() if torch.is_tensor(v) and v.is_floating_point() and not torch.isfinite(v).all())
print("optimizer non-finite tensors:", obad)
for s in ck.get("lr_schedulers", []): print("lr_scheduler:", {k: s[k] for k in ("best", "num_bad_epochs", "last_epoch", "_last_lr", "cooldown_counter") if k in s})
cb = ck.get("callbacks", {}); print("callbacks:", list(cb.keys()))
print("loops fit epoch_progress:", ck.get("loops", {}).get("fit_loop", {}).get("epoch_progress", {}).get("current"))
from eval_utils import load_model
m, _, cfg = load_model(Path(sys.argv[2]).resolve(), load_data=False)
print("load_model strict=True OK:", type(m).__name__, "cost_type", m.hparams.cost_type, "max_epochs", cfg.train.pl_trainer.max_epochs)
print("CKPT_CHECK_OK")
