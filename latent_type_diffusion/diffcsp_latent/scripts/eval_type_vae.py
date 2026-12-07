"""[added] Evaluate the per-atom element VAE and compute the latent standardisation used by the diffusion model.

Usage (diffcsp env, from the DiffCSP repo root):
  python scripts/eval_type_vae.py VAE_CKPT OUT_DIR [--data_dir data/mp_20]
Writes OUT_DIR/latent_stats.pt  {'mean': [d], 'std': [d], ...}  and OUT_DIR/vae_eval.json.
Statistics are atom-weighted over the TRAINING set (each atom of each training crystal counts once), using the
posterior mean mu (the diffusion model is trained on z0 = mu, standardised per dimension).
"""
import argparse, json, os, sys
from collections import Counter
sys.path.append('.')
import numpy as np
import torch
from diffcsp.pl_modules.type_vae import AtomTypeVAE
from diffcsp.common.data_utils import chemical_symbols


def atoms_of(path):
    d = torch.load(path)
    return np.concatenate([np.asarray(x['graph_arrays'][1]) for x in d]).astype(np.int64)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('vae_ckpt'); ap.add_argument('out_dir'); ap.add_argument('--data_dir', default='data/mp_20')
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    torch.manual_seed(0)
    vae = AtomTypeVAE.load_from_checkpoint(a.vae_ckpt, map_location='cpu').eval()
    res = dict(vae_ckpt=os.path.abspath(a.vae_ckpt), hparams={k: vae.hparams[k] for k in ('latent_dim', 'hidden_dim', 'num_hidden_layers', 'beta')})
    atoms = {s: torch.from_numpy(atoms_of(f'{a.data_dir}/{s}_ori.pt')) for s in ('train', 'val', 'test')}
    # latent stats over training atoms (mu)
    mu_tr, logvar_tr = vae.encode(atoms['train'])
    mean, std = mu_tr.mean(0), mu_tr.std(0)
    torch.save(dict(mean=mean, std=std, n_atoms=len(atoms['train']), source='train atoms, posterior mean'),
               f'{a.out_dir}/latent_stats.pt')
    res['latent_mean'] = mean.tolist(); res['latent_std'] = std.tolist()
    res['posterior_sigma_median_train'] = float(torch.exp(0.5 * logvar_tr).median())
    # reconstruction accuracy
    for s, at in atoms.items():
        mu, logvar = vae.encode(at)
        acc_mu = (vae.decode(mu).argmax(-1) == at - 1).float().mean().item()
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        acc_s = (vae.decode(z).argmax(-1) == at - 1).float().mean().item()
        res[f'acc_{s}'] = dict(n_atoms=len(at), from_mu=acc_mu, from_posterior_sample=acc_s)
    # per-element accuracy (all 100 possible elements) and robustness to noise in standardised latent space
    allz = torch.arange(1, 101)
    mu_all, _ = vae.encode(allz)
    ok = (vae.decode(mu_all).argmax(-1) == allz - 1)
    seen = sorted(set(atoms['train'].tolist()))
    res['n_elements_in_train'] = len(seen)
    res['elements_in_train_reconstructed_from_mu'] = int(ok[torch.tensor(seen) - 1].sum())
    res['elements_in_train_failed'] = [chemical_symbols[z] for z in seen if not ok[z - 1]]
    zs = (mu_tr - mean) / std
    for eps in (0.05, 0.1, 0.2, 0.3, 0.5):
        zn = zs + eps * torch.randn_like(zs)
        acc = (vae.decode(zn * std + mean).argmax(-1) == atoms['train'] - 1).float().mean().item()
        res[f'acc_train_noise_std_{eps}'] = acc
    # nearest-neighbour separation between element codes (standardised units)
    zc = (mu_all[torch.tensor(seen) - 1] - mean) / std
    dmat = torch.cdist(zc, zc); dmat.fill_diagonal_(float('inf'))
    res['min_pairwise_dist_std_units'] = float(dmat.min()); res['median_nn_dist_std_units'] = float(dmat.min(1).values.median())
    cnt = Counter(atoms['train'].tolist())
    res['top_elements_train'] = [(chemical_symbols[z], c) for z, c in cnt.most_common(8)]
    json.dump(res, open(f'{a.out_dir}/vae_eval.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
