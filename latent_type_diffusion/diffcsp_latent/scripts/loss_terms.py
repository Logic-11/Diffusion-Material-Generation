"""Per-term validation losses of a trained DiffCSP-type model (fixed seed for noise and time steps), for comparing the scale of the
type term between the original (100-dim one-hot) and latent (d-dim) models.
Usage (diffcsp env, from the DiffCSP repo root): python scripts/loss_terms.py MODEL_DIR [n_batches=30] [seed=0] [SCALER_DIR]
SCALER_DIR: a run dir that contains lattice_scaler.pt / prop_scaler.pt (any MP-20 DiffCSP run; only needed if MODEL_DIR
lacks them). The scalers only feed the property target, which the diffusion loss does not use."""
import sys, json
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
from pathlib import Path
import torch, numpy as np
from eval_utils import load_model
from torch_geometric.data import DataLoader
import hydra
md = Path(sys.argv[1]); nb = int(sys.argv[2]) if len(sys.argv) > 2 else 30; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
model, _, cfg = load_model(md, load_data=False)
model = model.cuda().eval()
ds = hydra.utils.instantiate(cfg.data.datamodule.datasets.val[0], _recursive_=False)
# scalers are only used for the property target (unused by the diffusion loss); fall back to the MP-20 ones
fb = Path(sys.argv[4]) if len(sys.argv) > 4 else md
ds.lattice_scaler = getattr(model, "lattice_scaler", None) or torch.load(fb / "lattice_scaler.pt")
ds.scaler = getattr(model, "scaler", None) or torch.load(fb / "prop_scaler.pt")
dl = DataLoader(ds, batch_size=128, shuffle=False)
torch.manual_seed(seed); np.random.seed(seed)  # [repo version] diffusion time steps are drawn with np.random
acc = {k: [] for k in ("loss", "loss_lattice", "loss_coord", "loss_type")}
with torch.no_grad():
    for i, b in enumerate(dl):
        if i >= nb: break
        out = model(b.cuda())
        for k in acc: acc[k].append(float(out[k]))
r = {k: float(np.mean(v)) for k, v in acc.items()}
hp = model.hparams
r.update(cost_type=float(hp.cost_type), weighted_type=float(hp.cost_type) * r["loss_type"],
         type_share=float(hp.cost_type) * r["loss_type"] / r["loss"], n_batches=nb, model_dir=str(md))
print("LOSS_TERMS", json.dumps(r))
