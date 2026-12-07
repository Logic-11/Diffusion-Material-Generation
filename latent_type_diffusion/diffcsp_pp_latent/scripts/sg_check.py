"""[added] Space-group consistency of DiffCSP++ generations with their templates.

scripts/generation.py draws templates (space group + Wyckoff positions + atom count) from the training set with
    np.random.seed(seed); indexes = np.random.choice(len(train_set), total_num)
and generates them in that order (DataLoader without shuffling). This script re-creates the same indexes, reads
the template space group from the cached DiffCSP++ training data (train_sym.pt, i.e. the pyxtal space group of the
refined structure, data.tolerance = 0.1), and compares it with SpacegroupAnalyzer(generated, symprec) for each
symprec.

Usage (diffcsp_pp env, from the repo root):
  python scripts/sg_check.py GEN_PT TRAIN_SYM_PT OUT_PREFIX [--seed 9999] [--symprec 0.01 0.1] [--nproc 8]
Writes OUT_PREFIX.csv (per structure) and OUT_PREFIX.json (summary). GEN_PT = eval_gen*.pt of generation.py.
Reported per symprec:
  match              : generated space group number == template space group number (the headline number)
  other_higher_order : mismatch, and the generated group has a larger order (general-position multiplicity,
                       conventional cell) than the template -> detected symmetry is higher than the template
  other_lower_order  : mismatch with smaller order -> symmetry lost (e.g. the generated structure is distorted)
  other_same_order   : mismatch with equal order
  error              : structure could not be built / SpacegroupAnalyzer failed
  (sub-/super-group relations are not checked; only the group orders are compared)
"""
import argparse, json, sys
import numpy as np
import torch
import multiprocessing as mp

from pymatgen.core import Structure, Lattice
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

_ORDER = {}


def sg_order(n):
    if n not in _ORDER:
        from pyxtal.symmetry import Group
        _ORDER[n] = len(Group(n)[0])  # multiplicity of the general position = order of the group (conventional cell)
    return _ORDER[n]


def analyse(args):
    i, lengths, angles, frac, types, precs = args
    out = {}
    if not (np.all(np.isfinite(lengths)) and np.all(np.isfinite(angles)) and min(lengths) > 0):
        return i, {p: None for p in precs}   # non-finite / degenerate lattice -> counted as error
    try:
        s = Structure(Lattice.from_parameters(*lengths, *angles), types, frac, coords_are_cartesian=False)
    except Exception as e:
        return i, {p: None for p in precs}
    for p in precs:
        try:
            out[p] = int(SpacegroupAnalyzer(s, symprec=p).get_space_group_number())
        except Exception:
            out[p] = None
    return i, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gen_pt"); ap.add_argument("train_pt"); ap.add_argument("out_prefix")
    ap.add_argument("--seed", type=int, default=9999)
    ap.add_argument("--symprec", type=float, nargs="+", default=[0.01, 0.1])
    ap.add_argument("--nproc", type=int, default=8)
    a = ap.parse_args()

    g = torch.load(a.gen_pt, map_location="cpu")
    if "eval_setting" in g and hasattr(g["eval_setting"], "seed"):
        a.seed = int(g["eval_setting"].seed)
    na = g["num_atoms"].view(-1).tolist()
    n = len(na)
    train = torch.load(a.train_pt)
    np.random.seed(a.seed)
    idx = np.random.choice(len(train), n)
    tmpl_sg = [int(train[j]["spacegroup"]) for j in idx]
    tmpl_n = [int(train[j]["graph_arrays"][-1]) for j in idx]
    assert tmpl_n == na, "template atom counts do not match the generated ones (wrong seed / train file?)"

    at = g["atom_types"]
    if at.dim() == 2:  # logits
        at = at.argmax(-1) + 1
    at = at.view(-1).tolist()
    fc = g["frac_coords"].view(-1, 3).numpy()
    L = g["lengths"].view(-1, 3).numpy(); A = g["angles"].view(-1, 3).numpy()
    off = np.concatenate([[0], np.cumsum(na)])
    jobs = [(i, L[i].tolist(), A[i].tolist(), fc[off[i]:off[i + 1]].tolist(), at[off[i]:off[i + 1]], a.symprec) for i in range(n)]
    with mp.get_context("spawn").Pool(a.nproc) as pool:  # spawn: fork after torch import can deadlock
        res = dict(pool.imap_unordered(analyse, jobs, chunksize=50))

    summ = dict(gen_pt=a.gen_pt, n=n, template_seed=a.seed)
    rows = ["idx,template_idx,template_sg," + ",".join(f"sg_{p}" for p in a.symprec)]
    for i in range(n):
        rows.append(f"{i},{idx[i]},{tmpl_sg[i]}," + ",".join("" if res[i][p] is None else str(res[i][p]) for p in a.symprec))
    for p in a.symprec:
        got = [res[i][p] for i in range(n)]
        ok = [x is not None for x in got]
        m = sum(1 for i in range(n) if got[i] == tmpl_sg[i])
        hi = sum(1 for i in range(n) if ok[i] and got[i] != tmpl_sg[i] and sg_order(got[i]) > sg_order(tmpl_sg[i]))
        lo = sum(1 for i in range(n) if ok[i] and got[i] != tmpl_sg[i] and sg_order(got[i]) < sg_order(tmpl_sg[i]))
        same = sum(1 for i in range(n) if ok[i] and got[i] != tmpl_sg[i] and sg_order(got[i]) == sg_order(tmpl_sg[i]))
        p1 = sum(1 for i in range(n) if got[i] == 1)
        summ[f"symprec_{p}"] = dict(match=m / n, n_match=m, other_higher_order=hi / n, other_lower_order=lo / n,
                                    other_same_order=same / n, error=(n - sum(ok)) / n, frac_P1=p1 / n)
    summ["template_frac_P1"] = sum(1 for x in tmpl_sg if x == 1) / n
    open(a.out_prefix + ".csv", "w").write("\n".join(rows) + "\n")
    json.dump(summ, open(a.out_prefix + ".json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
