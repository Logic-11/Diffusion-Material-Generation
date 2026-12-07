"""Stage 1 (conda env: eval_stage1, see README.md): valid / unique / novel for one batch of generated crystals, and selection
of the valid & novel samples that stage 2 relaxes.

Definitions (unchanged from the version that produced RESULTS.md, so numbers stay comparable):
  valid / comp_valid / struct_valid: CDVAE rules, smact_validity and structure_validity from
    cdvae_validity.py (verbatim copy of DiffCSP scripts/eval_utils.py). "constructed" = finite lengths/angles/coords,
    lengths > 0, Z in 1..104, pymatgen builds the lattice, volume >= 0.1 A^3. Not applied: a 50-130 deg
    angle pre-filter and a "CrystalNN fingerprint failure => invalid" rule used by some other codebases.
  unique: number of StructureMatcher groups among valid structures / number valid.
  novel: on a fixed random subset of sample indices (rng seed --subset_seed, size --n_novel), among the
    valid samples of the subset: no StructureMatcher match in the MP-20 training set
    (stol=0.5, angle_tol=10, ltol=0.3; candidates pre-filtered by reduced formula).
  95% CIs: Wilson score intervals.
Selection for stage 2: --n_relax samples drawn uniformly at random (rng seed --select_seed) from the
  valid & novel samples of the novelty subset (all of them if fewer).

Outputs in OUTDIR: metrics.json, per_sample.csv, selected.json.gz (pymatgen Structure dicts).
"""
import argparse, gzip, json, math, os, pickle, sys, time, warnings
from collections import Counter, defaultdict
from multiprocessing import Pool
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cdvae_validity import smact_validity, structure_validity  # noqa: E402
from pymatgen.core.structure import Structure  # noqa: E402
from pymatgen.core.lattice import Lattice  # noqa: E402
from pymatgen.analysis.structure_matcher import StructureMatcher  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MATCH = dict(stol=0.5, angle_tol=10, ltol=0.3)


def wilson(k, n, z=1.959964):
    if n == 0:
        return [float("nan")] * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [p, max(0.0, c - h), min(1.0, c + h)]


# ----------------------------------------------------------------------------- loaders
# Every loader returns a list of dicts with frac_coords [n,3], atom_types [n] (Z), lengths [3], angles [3],
# ordered by sample index.
def _from_structure(s):
    return dict(frac_coords=np.asarray(s.frac_coords), atom_types=np.array([sp.Z for sp in s.species]),
                lengths=np.array(s.lattice.abc), angles=np.array(s.lattice.angles))


def load_diffcsp(path):  # eval_gen.pt from DiffCSP scripts/generation.py (also latent-type variants)
    import torch
    d = torch.load(path, map_location="cpu", weights_only=False)

    def sq(t, nd):  # drop a leading batch dim if present
        t = t.numpy()
        return t[0] if t.ndim == nd + 1 else t
    fc, na = sq(d["frac_coords"], 2), sq(d["num_atoms"], 1)
    at = d["atom_types"].numpy()
    if at.ndim == 3:
        at = at[0]
    if at.ndim == 2:  # continuous type vectors / logits [N_atoms, 100] -> argmax + 1 (DiffCSP Crystal rule)
        at = at.argmax(axis=-1) + 1
    L, A = sq(d["lengths"], 2), sq(d["angles"], 2)
    assert len(at) == len(fc) == int(na.sum()) and len(L) == len(na), (fc.shape, at.shape, na.shape, L.shape)
    out, s = [], 0
    for i, n in enumerate(na):
        out.append(dict(frac_coords=fc[s:s + n], atom_types=at[s:s + n], lengths=L[i], angles=A[i]))
        s += n
    return out


def load_cif_dir(path):  # directory of *.cif, sample index = sorted file-name order
    files = sorted(f for f in os.listdir(path) if f.lower().endswith(".cif"))
    return [_from_structure(Structure.from_file(os.path.join(path, f))) for f in files], files


def load_json(path):  # .json / .json.gz: list of pymatgen Structure dicts
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        return [_from_structure(Structure.from_dict(d)) for d in json.load(fh)]


def load(kind, path):
    names = None
    if kind == "diffcsp":
        xs = load_diffcsp(path)
    elif kind == "cif_dir":
        xs, names = load_cif_dir(path)
    else:
        xs = load_json(path)
    return xs, names


# ----------------------------------------------------------------------------- metrics
def evaluate_one(x):
    r = dict(constructed=False, comp_valid=False, struct_valid=False, valid=False, struct=None, formula=None)
    at = np.asarray(x["atom_types"]).astype(int)
    L, A = np.asarray(x["lengths"], float), np.asarray(x["angles"], float)
    fc = np.asarray(x["frac_coords"], float)
    if len(at) == 0:
        return r
    ok = not (np.isnan(L).any() or np.isnan(A).any() or np.isnan(fc).any() or (L <= 0).any())
    ok = ok and not ((at < 1).any() or (at > 104).any())
    if ok:
        try:
            s = Structure(Lattice.from_parameters(*L.tolist(), *A.tolist()), at.tolist(), fc,
                          coords_are_cartesian=False)
            if s.volume >= 0.1:
                r["constructed"] = True
                r["struct"] = s
        except Exception:
            pass
    if (at >= 1).all() and (at <= 104).all():
        cnt = Counter(at.tolist())
        elems = tuple(sorted(cnt))
        counts = np.array([cnt[e] for e in elems])
        counts = counts / np.gcd.reduce(counts)
        try:
            r["comp_valid"] = bool(smact_validity(elems, tuple(counts.astype(int).tolist())))
        except Exception:
            r["comp_valid"] = False
    if r["constructed"]:
        r["struct_valid"] = bool(structure_validity(r["struct"]))
        r["formula"] = r["struct"].composition.reduced_formula
    r["valid"] = r["comp_valid"] and r["struct_valid"]
    return r


_TRAIN = None


def _init_novel(train_path):
    global _TRAIN
    with open(train_path, "rb") as f:
        _TRAIN = pickle.load(f)


def is_novel(args):
    s, formula = args
    m = StructureMatcher(**MATCH)
    for t in _TRAIN.get(formula, []):
        try:
            if m.fit(s, t):
                return False
        except Exception:
            pass
    return True


def _parse_cif(c):
    s = Structure.from_str(c, fmt="cif")
    return s.composition.reduced_formula, s


def train_index(path, nproc, train_csv):
    if not os.path.exists(path):
        import pandas as pd
        cifs = pd.read_csv(train_csv)["cif"].tolist()
        with Pool(nproc) as pool:
            parsed = pool.map(_parse_cif, cifs, chunksize=64)
        idx = defaultdict(list)
        for f, s in parsed:
            idx[f].append(s)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "wb") as fh:
            pickle.dump(dict(idx), fh)
        os.replace(path + ".tmp", path)
        print(f"built train index: {len(cifs)} structures, {len(idx)} formulas", flush=True)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["diffcsp", "cif_dir", "json"])
    ap.add_argument("input")
    ap.add_argument("outdir")
    ap.add_argument("--n_novel", type=int, default=2000, help="size of the novelty subset (<= N)")
    ap.add_argument("--subset_seed", type=int, default=20261202)
    ap.add_argument("--n_relax", type=int, default=400, help="valid & novel samples selected for stage 2")
    ap.add_argument("--select_seed", type=int, default=0)
    ap.add_argument("--max_samples", type=int, default=0, help="only the first K samples (for testing)")
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--train_index", default=f"{HERE}/cache/mp20_train_by_formula.pkl",
                    help="pickled formula -> training structures index; built from --train_csv if missing")
    ap.add_argument("--train_csv", default=os.environ.get("MP20_TRAIN_CSV", ""),
                    help="MP-20 train.csv (CDVAE/DiffCSP format, column 'cif'); default: $MP20_TRAIN_CSV")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    t0 = time.time()
    xs, names = load(a.kind, a.input)
    if a.max_samples:
        xs = xs[: a.max_samples]
    N = len(xs)
    print(f"samples {N}", flush=True)
    with Pool(a.nproc) as pool:
        res = pool.map(evaluate_one, xs, chunksize=50)
    t1 = time.time()
    print(f"validity done {t1 - t0:.0f}s", flush=True)
    k = {key: sum(r[key] for r in res) for key in ["constructed", "comp_valid", "struct_valid", "valid"]}
    valid_idx = [i for i, r in enumerate(res) if r["valid"]]
    groups = StructureMatcher(**MATCH).group_structures([res[i]["struct"] for i in valid_idx])
    t2 = time.time()
    print(f"uniqueness done {t2 - t1:.0f}s", flush=True)
    n_novel = min(a.n_novel, N)
    sub = sorted(np.random.default_rng(a.subset_seed).choice(N, n_novel, replace=False).tolist())
    sub_valid = [i for i in sub if res[i]["valid"]]
    if not os.path.exists(a.train_index) and not a.train_csv:
        ap.error("--train_csv (or $MP20_TRAIN_CSV) is required to build the training-set index on first use")
    tp = train_index(a.train_index, a.nproc, a.train_csv)
    with Pool(a.nproc, initializer=_init_novel, initargs=(tp,)) as pool:
        nov = pool.map(is_novel, [(res[i]["struct"], res[i]["formula"]) for i in sub_valid], chunksize=8)
    t3 = time.time()
    print(f"novelty done {t3 - t2:.0f}s", flush=True)
    novel_flags = dict(zip(sub_valid, nov))
    n_nov = int(sum(nov))
    vn = [i for i in sub_valid if novel_flags[i]]
    rng = np.random.default_rng(a.select_seed)
    sel = sorted(rng.choice(vn, min(a.n_relax, len(vn)), replace=False).tolist()) if vn else []
    with gzip.open(f"{a.outdir}/selected.json.gz", "wt") as fh:
        json.dump([dict(sample_idx=i, name=names[i] if names else None, formula=res[i]["formula"],
                        structure=res[i]["struct"].as_dict()) for i in sel], fh)
    import pandas as pd
    insub = set(sub)
    pd.DataFrame(dict(sample_idx=range(N), name=names[:N] if names else [None] * N,
                      constructed=[r["constructed"] for r in res], comp_valid=[r["comp_valid"] for r in res],
                      struct_valid=[r["struct_valid"] for r in res], valid=[r["valid"] for r in res],
                      formula=[r["formula"] for r in res], in_novel_subset=[i in insub for i in range(N)],
                      novel=[novel_flags.get(i) for i in range(N)], selected_for_relax=[i in set(sel) for i in range(N)])
                 ).to_csv(f"{a.outdir}/per_sample.csv", index=False)
    import smact, pymatgen.core
    out = dict(input=os.path.abspath(a.input), kind=a.kind, n_samples=N,
               valid=wilson(k["valid"], N), comp_valid=wilson(k["comp_valid"], N),
               struct_valid=wilson(k["struct_valid"], N), constructed=wilson(k["constructed"], N),
               n_valid=k["valid"], unique=wilson(len(groups), len(valid_idx)), n_unique_groups=len(groups),
               novel_subset_size=n_novel, novel_subset_seed=a.subset_seed, novel_subset_n_valid=len(sub_valid),
               novel=wilson(n_nov, len(sub_valid)), valid_and_novel_in_subset=wilson(n_nov, n_novel),
               n_selected_for_relax=len(sel), select_seed=a.select_seed,
               versions=dict(smact=getattr(smact, "__version__", "?"), pymatgen=pymatgen.core.__version__),
               timing_s=dict(validity=t1 - t0, unique=t2 - t1, novelty=t3 - t2))
    with open(f"{a.outdir}/metrics.json", "w") as f:
        json.dump(out, f, indent=1)
    print("RESULT", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
