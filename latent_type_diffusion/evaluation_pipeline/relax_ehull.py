"""Stage 2 (conda env: mlip): CHGNet relaxation, E_hull before/after relaxation and atomic displacements
for the samples selected by stage 1 (OUTDIR/selected.json.gz).

Relaxation: CHGNet 0.3.0 + StructOptimizer (FIRE, fmax, max steps, cell relaxed); "converged" = the
  optimizer stopped before --steps (its force criterion includes the cell-filter stress terms), and the
  max atomic force at the end is reported separately (fmax_final). One static CHGNet
  energy on the input structure (=> E_hull before relaxation) and the final energy (=> after).
Energies: CHGNet targets already include MP2020 corrections (CHGNet README; Matbench Discovery
  chgnet-0.3.0.yml), so CHGNet energies are used as-is, with no further correction.
Hull: Materials Project entries with thermo_type GGA_GGA+U (MP2020-corrected server-side), all subsystems
  of the sample's chemical system, cached per chemical system in --mp_cache together with the MP database
  version they came from. E_hull = PhaseDiagram.get_e_above_hull(allow_negative=True).
  Decoding check: when a chemical system is fetched, the rebuilt hull must reproduce MP's own
  energy_above_hull for every MP entry (deviation stored in the cache; > 1e-3 eV/atom raises).
  Samples containing an element without an MP GGA/GGA+U elemental entry (db 2026.09.28: Yb, Po, At, Rn,
  Fr, Ra) get status "no_mp_reference".
API key: never read or printed here. MPRester() takes it from $MP_API_KEY or PMG_MAPI_KEY in ~/.config/.pmgrc.yaml.
Displacements (initial -> relaxed, same atom order): fractional displacement with minimum image, rigid
  translation (mean displacement) removed, converted to Cartesian with the RELAXED lattice; reported
  per structure as mean / rms / max in Angstrom. Cell change: volume ratio and the Frobenius norm of the
  Green-Lagrange strain E = (F F^T - I)/2 with L_relaxed = L_init F (row-vector lattice convention).
  Also: whether the relaxed structure still matches the input (StructureMatcher defaults).

Outputs in OUTDIR: relax_ehull.jsonl (one record per sample, resumable; includes relaxed structures),
  relax_ehull_summary.json.
"""
import argparse, gzip, json, math, os, time, warnings
from itertools import combinations
import numpy as np

warnings.filterwarnings("ignore")
from pymatgen.core import Structure  # noqa: E402
from pymatgen.entries.computed_entries import ComputedEntry  # noqa: E402
from pymatgen.analysis.phase_diagram import PhaseDiagram  # noqa: E402
from pymatgen.analysis.structure_matcher import StructureMatcher  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CRIT = ["GGA_GGA+U"]
# MP server serializes entries with a newer pymatgen layout than pymatgen 2025.10.7 (latest for py3.10).
MODULE_MAP = {'"pymatgen.core.entries"': '"pymatgen.entries.computed_entries"',
              '"pymatgen.analysis.compatibility"': '"pymatgen.entries.compatibility"'}


def wilson(k, n, z=1.959964):
    if n == 0:
        return [float("nan")] * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [p, max(0.0, c - h), min(1.0, c + h)]


# ----------------------------------------------------------------------------- MP hull
def entry_from_raw(e):
    from monty.json import MontyDecoder
    s = json.dumps(e["energy_adjustments"])
    for k, v in MODULE_MAP.items():
        s = s.replace(k, v)
    adj = MontyDecoder().process_decoded(json.loads(s))
    eid = e["entry_id"]
    if isinstance(eid, dict):
        eid = f"{eid['identifier']}{eid.get('separator', '-')}{eid.get('suffix', '')}"
    ent = ComputedEntry(e["composition"], e["energy"], energy_adjustments=adj, entry_id=eid)
    assert abs(ent.correction - e["correction"]) < 1e-6, (eid, ent.correction, e["correction"])
    return ent


class Hull:
    def __init__(self, cache_dir, offline):
        self.dir, self.offline, self.mpr, self.db_version = cache_dir, offline, None, None
        os.makedirs(cache_dir, exist_ok=True)
        self.fetch_s, self.n_fetched, self.ver = 0.0, 0, {}
        self._pd = {}

    def _client(self):
        if self.mpr is None:
            from mp_api.client import MPRester
            self.mpr = MPRester(mute_progress_bars=True, use_document_model=False, monty_decode=False)
            self.db_version = self.mpr.get_database_version()
        return self.mpr

    def entries(self, chemsys):
        p = f"{self.dir}/{chemsys}.json.gz"
        if os.path.exists(p):
            with gzip.open(p, "rt") as fh:
                c = json.load(fh)
            self.ver[chemsys] = c.get("mp_database_version", "unknown")
            return [entry_from_raw(e) for e in c["entries"]]
        if self.offline:
            return None
        mpr = self._client()
        els = chemsys.split("-")
        subs = ["-".join(sorted(c)) for n in range(1, len(els) + 1) for c in combinations(els, n)]
        t = time.time()
        docs = mpr.materials.thermo.search(chemsys=subs, thermo_types=CRIT,
                                           fields=["material_id", "entries", "energy_above_hull", "thermo_type"])
        self.fetch_s += time.time() - t
        self.n_fetched += 1
        raw = [dict(e, _mp_ehull=d["energy_above_hull"]) for d in docs for k, e in d["entries"].items()
               if k in ("GGA", "GGA+U")]
        ents = [entry_from_raw(e) for e in raw]
        dev = 0.0
        try:  # fails (and is then skipped) only if an elemental reference is missing, e.g. Yb
            pd_ = PhaseDiagram(ents)
            dev = max(abs(pd_.get_e_above_hull(en) - e["_mp_ehull"]) for en, e in zip(ents, raw))
        except ValueError:
            pass
        assert dev < 1e-3, f"hull rebuild does not reproduce MP energy_above_hull for {chemsys}: {dev}"
        with gzip.open(p + ".tmp", "wt") as fh:
            json.dump(dict(chemsys=chemsys, mp_database_version=self.db_version, thermo_types=CRIT,
                           fetched_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), n_docs=len(docs),
                           max_ehull_dev_vs_mp=dev,
                           entries=[{k: v for k, v in e.items() if k != "_mp_ehull"} for e in raw]), fh)
        os.replace(p + ".tmp", p)
        self.ver[chemsys] = self.db_version
        return ents

    def phase_diagram(self, chemsys):
        """-> (PhaseDiagram | None, status, missing elements)"""
        if chemsys in self._pd:
            return self._pd[chemsys]
        ents = self.entries(chemsys)
        if ents is None:
            out = (None, "no_mp_cache", [])
        else:
            have = {e.composition.elements[0].symbol for e in ents if e.composition.is_element}
            lacking = sorted(set(chemsys.split("-")) - have)
            out = (None, "no_mp_reference", lacking) if lacking else (PhaseDiagram(ents), "ok", [])
        self._pd[chemsys] = out
        return out


# ----------------------------------------------------------------------------- displacements
def displacement_stats(s0, s1):
    df = s1.frac_coords - s0.frac_coords
    df -= np.round(df)                       # minimum image
    df -= df.mean(axis=0)                    # remove rigid translation
    d = np.linalg.norm(df @ s1.lattice.matrix, axis=1)
    F = np.linalg.solve(s0.lattice.matrix, s1.lattice.matrix)   # L1 = L0 F
    E = 0.5 * (F @ F.T - np.eye(3))
    return dict(disp_mean=float(d.mean()), disp_rms=float(np.sqrt((d ** 2).mean())), disp_max=float(d.max()),
                vol_ratio=float(s1.volume / s0.volume), strain_fro=float(np.linalg.norm(E)))


# ----------------------------------------------------------------------------- main
def summarize(rows, thresholds, hull):
    ok = [r for r in rows if r.get("relax_status") == "ok"]
    hk = [r for r in ok if r.get("ehull_status") == "ok"]
    s = dict(n_selected=len(rows), n_relaxed=len(ok), n_relax_error=sum(r.get("relax_status") == "error" for r in rows),
             converged_optimizer=wilson(sum(r["converged"] for r in ok), len(ok)),
             converged_atomic_fmax=wilson(sum(r["fmax_final"] <= r["fmax_criterion"] for r in ok), len(ok)),
             n_ehull=len(hk), n_no_mp_reference=sum(r.get("ehull_status") == "no_mp_reference" for r in ok),
             n_no_mp_cache=sum(r.get("ehull_status") == "no_mp_cache" for r in ok),
             mp_database_versions=sorted({str(r.get("mp_database_version")) for r in hk}), mp_fetch_s=hull.fetch_s,
             mp_chemsys_fetched=hull.n_fetched)
    if ok:
        q = lambda key: [float(np.median([r[key] for r in ok]))]  # noqa: E731
        s.update(relax_time_s_median=q("time_s")[0], relax_time_s_total=float(sum(r["time_s"] for r in ok)),
                 n_steps_median=q("n_steps")[0], disp_mean_median=q("disp_mean")[0],
                 disp_max_median=q("disp_max")[0], disp_rms_median=q("disp_rms")[0],
                 vol_ratio_median=q("vol_ratio")[0], strain_fro_median=q("strain_fro")[0],
                 frac_disp_max_gt_0p5A=wilson(sum(r["disp_max"] > 0.5 for r in ok), len(ok)),
                 frac_matches_input_after_relax=wilson(sum(r["matches_input"] for r in ok), len(ok)))
    for tag, key in (("relaxed", "e_hull"), ("unrelaxed", "e_hull_unrelaxed")):
        if hk:
            v = np.array([r[key] for r in hk])
            s[f"e_hull_{tag}"] = dict(median=float(np.median(v)), mean=float(v.mean()),
                                      q25=float(np.quantile(v, .25)), q75=float(np.quantile(v, .75)),
                                      **{f"frac_le_{t:g}": wilson(int((v <= t).sum()), len(v)) for t in thresholds})
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir")
    ap.add_argument("--fmax", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--mp_cache", default=f"{HERE}/mp_cache")
    ap.add_argument("--offline", action="store_true", help="use only cached MP chemical systems")
    ap.add_argument("--thresholds", default="0,0.05,0.1,0.2")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    from chgnet.model import CHGNet, StructOptimizer
    model = CHGNet.load()
    opt = StructOptimizer(model=model, optimizer_class="FIRE", use_device=a.device)
    sm = StructureMatcher()
    hull = Hull(a.mp_cache, a.offline)
    with gzip.open(f"{a.outdir}/selected.json.gz", "rt") as fh:
        sel = json.load(fh)
    res_path = f"{a.outdir}/relax_ehull.jsonl"
    done = {}
    if os.path.exists(res_path):
        done = {json.loads(l)["sample_idx"]: json.loads(l) for l in open(res_path)}
    print(f"{len(sel)} selected, {len(done)} already done", flush=True)
    rows = []
    with open(res_path, "a") as fh:
        for item in sel:
            i = item["sample_idx"]
            if i in done:
                rows.append(done[i]); continue
            s = Structure.from_dict(item["structure"])
            rec = dict(sample_idx=i, name=item.get("name"), formula=s.composition.reduced_formula, n_atoms=len(s))
            try:
                t = time.time()
                e0 = float(model.predict_structure(s)["e"])            # eV/atom
                r = opt.relax(s, fmax=a.fmax, steps=a.steps, relax_cell=True, verbose=False)
                dt = time.time() - t
                traj, fs = r["trajectory"], r["final_structure"]
                fmax_last = float(np.linalg.norm(np.asarray(traj.forces[-1]), axis=1).max())
                tm = time.time()
                matches = bool(sm.fit(s, fs))
                rec["t_match_s"] = time.time() - tm
                rec.update(relax_status="ok", time_s=dt, n_steps=len(traj.energies),
                           # converged: optimizer stopped before the step limit (its criterion includes the
                           # cell-filter stress components); fmax_final: max atomic force only
                           converged=bool(len(traj.energies) <= a.steps), fmax_final=fmax_last,
                           fmax_criterion=a.fmax,
                           e_init_per_atom=e0, e_final_per_atom=float(traj.energies[-1]) / len(fs),
                           matches_input=matches, **displacement_stats(s, fs),
                           final_structure=fs.as_dict())
            except Exception as ex:
                rec.update(relax_status="error", error=repr(ex)[:300])
            if rec["relax_status"] == "ok":
                chemsys = "-".join(sorted({el.symbol for el in s.composition.elements}))
                th = time.time()
                try:
                    pd_, st, lacking = hull.phase_diagram(chemsys)
                    rec.update(chemsys=chemsys, ehull_status=st, mp_database_version=hull.ver.get(chemsys))
                    if lacking:
                        rec["missing_elements"] = lacking
                    if pd_ is not None:
                        n = len(s)
                        new = ComputedEntry(s.composition, rec["e_final_per_atom"] * n)
                        decomp, eh = pd_.get_decomp_and_e_above_hull(new, allow_negative=True)
                        rec.update(e_hull=float(eh), e_hull_unrelaxed=float(pd_.get_e_above_hull(
                            ComputedEntry(s.composition, e0 * n), allow_negative=True)),
                            decomposition={d.entry_id or d.composition.reduced_formula: float(w)
                                           for d, w in decomp.items()})
                except Exception as ex:
                    rec.update(ehull_status="error", ehull_error=repr(ex)[:300])
                rec["t_hull_s"] = time.time() - th
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(json.dumps({k: v for k, v in rec.items() if k not in ("final_structure", "decomposition")}),
                  flush=True)
            rows.append(rec)
    import importlib.metadata as md
    summ = dict(settings=dict(fmax=a.fmax, steps=a.steps, optimizer="FIRE", relax_cell=True, device=a.device,
                              threads=a.threads, thermo_types=CRIT, mp_cache=os.path.abspath(a.mp_cache)),
                versions={p: md.version(p) for p in ("chgnet", "pymatgen", "mp-api", "emmet-core", "torch")},
                **summarize(rows, [float(t) for t in a.thresholds.split(",")], hull))
    if len(summ["mp_database_versions"]) > 1:
        summ["warning"] = "E_hull uses MP entries from more than one database version"
    json.dump(summ, open(f"{a.outdir}/relax_ehull_summary.json", "w"), indent=1)
    print("SUMMARY", json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
