"""[added] Per-dim latent statistics of the frozen type VAE over the atoms of a DiffCSP++-preprocessed dataset.
Usage (diffcsp_pp env, from the repo root): python scripts/latent_stats_pp.py VAE_STATE TRAIN_SYM_PT OUT_PT
Writes OUT_PT = {'mean': [d], 'std': [d]} and OUT_PT.json (stats + reconstruction accuracy from mu)."""
import sys, json
sys.path.insert(0, ".")
import numpy as np, torch
from diffcsp.pl_modules.type_vae import FrozenTypeVAE
vae_state, train_pt, out = sys.argv[1], sys.argv[2], sys.argv[3]
vae = FrozenTypeVAE.from_file(vae_state)
data = torch.load(train_pt)
a = torch.from_numpy(np.concatenate([np.asarray(d['graph_arrays'][1]) for d in data])).long()
with torch.no_grad():
    mu, logvar = vae.encode(a)
    acc = (vae.decode(mu).argmax(-1) == a - 1).float().mean().item()
mean, std = mu.mean(0), mu.std(0)
torch.save({'mean': mean, 'std': std}, out)
info = dict(n_structures=len(data), n_atoms=int(a.numel()), n_elements=int(a.unique().numel()), recon_acc_from_mu=acc,
            mean=mean.tolist(), std=std.tolist(), vae_state=vae_state, train_pt=train_pt)
json.dump(info, open(out + '.json', 'w'), indent=1)
print(json.dumps(info))
