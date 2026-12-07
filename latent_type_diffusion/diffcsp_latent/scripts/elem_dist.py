"""Element-frequency comparison of generated samples with the MP-20 training set.
Usage: python scripts/elem_dist.py TRAIN_CSV NAME=EVAL_GEN_PT [NAME=EVAL_GEN_PT ...]
Prints the total-variation distance between generated and training element frequencies (per atom), the fraction
of generated atoms whose element never occurs in the training set, and the number of distinct elements."""
import sys
from collections import Counter
import numpy as np, pandas as pd, torch
from pymatgen.core import Structure

tr = pd.read_csv(sys.argv[1])
ct = Counter()
for cif in tr["cif"]:
    s = Structure.from_str(cif, fmt="cif")
    for sp in s.species:
        ct[sp.Z] += 1
p_tr = np.zeros(101)
for z, c in ct.items():
    p_tr[z] = c
p_tr /= p_tr.sum()
for arg in sys.argv[2:]:
    name, path = arg.split("=", 1)
    d = torch.load(path, map_location="cpu")
    at = d["atom_types"]
    if at.dim() == 3:
        at = at[0]
    z = (at.argmax(-1) + 1) if at.dim() == 2 else at.view(-1)
    p = np.bincount(z.numpy(), minlength=101)[:101].astype(float); p /= p.sum()
    tv = 0.5 * np.abs(p - p_tr).sum()
    unseen = p[p_tr == 0].sum()
    print(f"{name}: TV(gen elem freq, train elem freq)={tv:.4f}  frac atoms of elements absent from train={unseen:.5f}  "
          f"n distinct elements={int((p > 0).sum())}")
print("train distinct elements", int((p_tr > 0).sum()))
