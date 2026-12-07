"""Collect several run_eval.sh outputs into one markdown table (per run, and per model across seeds).

Usage: python aggregate.py RUN_DIR [RUN_DIR ...] [--out table.md] [--group_regex '_seed\\d+$']
Model name = run directory name with the --group_regex match removed (e.g. mymodel_seed1 -> mymodel).
Per model: mean +- sample std over seeds (std of the per-seed point estimates) and the pooled estimate
with a Wilson CI over all samples of all seeds. Pooled CIs ignore between-seed variation; with >= 3 seeds
look at the std as well.
"""
import argparse, json, math, os, re
from collections import defaultdict
import numpy as np


def wilson(k, n, z=1.959964):
    if n == 0:
        return [float("nan")] * 3
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [p, max(0.0, c - h), min(1.0, c + h)]


def pct(x):
    return f"{100 * x[0]:.1f} [{100 * x[1]:.1f}, {100 * x[2]:.1f}]"


def load_run(d):
    m = json.load(open(f"{d}/metrics.json"))
    s = json.load(open(f"{d}/relax_ehull_summary.json")) if os.path.exists(f"{d}/relax_ehull_summary.json") else {}
    r = dict(run=os.path.basename(os.path.normpath(d)), N=m["n_samples"])
    # (numerator, denominator) pairs so they can be pooled
    r["valid"] = (round(m["valid"][0] * m["n_samples"]), m["n_samples"])
    r["comp_valid"] = (round(m["comp_valid"][0] * m["n_samples"]), m["n_samples"])
    r["struct_valid"] = (round(m["struct_valid"][0] * m["n_samples"]), m["n_samples"])
    r["unique"] = (m["n_unique_groups"], m["n_valid"])
    r["novel"] = (round(m["novel"][0] * m["novel_subset_n_valid"]), m["novel_subset_n_valid"])
    r["valid_novel"] = (round(m["valid_and_novel_in_subset"][0] * m["novel_subset_size"]), m["novel_subset_size"])
    if s.get("e_hull_relaxed"):
        n = s["n_ehull"]
        for t in ("0", "0.1"):
            r[f"ehull_le_{t}"] = (round(s["e_hull_relaxed"][f"frac_le_{t}"][0] * n), n)
            r[f"ehull_unrelaxed_le_{t}"] = (round(s["e_hull_unrelaxed"][f"frac_le_{t}"][0] * n), n)
        r["ehull_median"] = s["e_hull_relaxed"]["median"]
        r["ehull_unrelaxed_median"] = s["e_hull_unrelaxed"]["median"]
        r["disp_mean_median"] = s["disp_mean_median"]
        r["disp_max_median"] = s["disp_max_median"]
        r["n_relaxed"] = s["n_relaxed"]
        r["mp_db"] = ",".join(s.get("mp_database_versions", []))
    return r


FRAC = ["valid", "comp_valid", "struct_valid", "unique", "novel", "valid_novel", "ehull_le_0", "ehull_le_0.1",
        "ehull_unrelaxed_le_0.1"]
REAL = ["ehull_median", "ehull_unrelaxed_median", "disp_mean_median", "disp_max_median"]
HEAD = dict(valid="valid", comp_valid="comp", struct_valid="struct", unique="unique", novel="novel",
            valid_novel="valid&novel", **{"ehull_le_0": "E_hull≤0", "ehull_le_0.1": "E_hull≤0.1",
            "ehull_unrelaxed_le_0.1": "E_hull(unrelaxed)≤0.1"}, ehull_median="E_hull med",
            ehull_unrelaxed_median="E_hull(unrel.) med", disp_mean_median="disp mean (Å) med",
            disp_max_median="disp max (Å) med")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--group_regex", default=r"_seed\d+$")
    a = ap.parse_args()
    runs = [load_run(d) for d in a.runs]
    lines = ["### Per run (%, [95% Wilson CI]; E_hull in eV/atom)\n",
             "| run | N | " + " | ".join(HEAD[k] for k in FRAC + REAL) + " | MP db |",
             "|---" * (len(FRAC) + len(REAL) + 3) + "|"]
    for r in runs:
        cells = [pct(wilson(*r[k])) if k in r else "–" for k in FRAC]
        cells += [f"{r[k]:.3f}" if k in r else "–" for k in REAL]
        lines.append(f"| {r['run']} | {r['N']} | " + " | ".join(cells) + f" | {r.get('mp_db', '–')} |")
    groups = defaultdict(list)
    for r in runs:
        groups[re.sub(a.group_regex, "", r["run"])].append(r)
    lines += ["\n### Per model: mean ± std over seeds; pooled [95% Wilson CI]\n",
              "| model | seeds | " + " | ".join(HEAD[k] for k in FRAC + REAL) + " |",
              "|---" * (len(FRAC) + len(REAL) + 2) + "|"]
    for g, rs in groups.items():
        cells = []
        for k in FRAC:
            have = [r[k] for r in rs if k in r]
            if not have:
                cells.append("–"); continue
            ps = np.array([x[0] / x[1] for x in have if x[1]])
            sd = f" ± {100 * ps.std(ddof=1):.1f}" if len(ps) > 1 else ""
            pooled = wilson(sum(x[0] for x in have), sum(x[1] for x in have))
            cells.append(f"{100 * ps.mean():.1f}{sd}; {pct(pooled)}")
        for k in REAL:
            v = np.array([r[k] for r in rs if k in r])
            cells.append("–" if not len(v) else f"{v.mean():.3f}" + (f" ± {v.std(ddof=1):.3f}" if len(v) > 1 else ""))
        lines.append(f"| {g} | {len(rs)} | " + " | ".join(cells) + " |")
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
