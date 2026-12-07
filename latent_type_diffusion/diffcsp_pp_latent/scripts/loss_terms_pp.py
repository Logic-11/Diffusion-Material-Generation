"""[added] Per-term validation losses of a trained DiffCSP++-type model (fixed seed for noise and time steps).
Usage (diffcsp_pp env, from the repo root): python scripts/loss_terms_pp.py MODEL_DIR [n_batches=30] [seed=0]"""
import sys, json
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
from pathlib import Path
import torch, numpy as np, hydra
from eval_utils import load_model
from torch_geometric.loader import DataLoader
md = Path(sys.argv[1]).resolve(); nb = int(sys.argv[2]) if len(sys.argv) > 2 else 30; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
model, _, cfg = load_model(md, load_data=False)
dev = "cuda" if torch.cuda.is_available() else "cpu"  # [cpu fallback for the chain test]
model = model.to(dev).eval()
ds = hydra.utils.instantiate(cfg.data.datamodule.datasets.val[0], _recursive_=False)
dl = DataLoader(ds, batch_size=128, shuffle=False)
torch.manual_seed(seed); np.random.seed(seed)  # [repo version] diffusion time steps are drawn with np.random
acc = {k: [] for k in ("loss", "loss_lattice", "loss_coord", "loss_type")}
with torch.no_grad():
    for i, b in enumerate(dl):
        if i >= nb: break
        out = model(b.to(dev))
        for k in acc: acc[k].append(float(out[k]))
r = {k: float(np.mean(v)) for k, v in acc.items()}
ct = float(model.hparams.cost_type)
r.update(cost_type=ct, weighted_type=ct * r["loss_type"], type_share=ct * r["loss_type"] / r["loss"], n_batches=nb, model_dir=str(md))
print("LOSS_TERMS", json.dumps(r))
