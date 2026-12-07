"""Collect the outputs of pipeline/train_and_eval.sh into a markdown summary (SUMMARY.md). Never raises: missing
pieces are reported as MISSING. Times are the machine's local time.

Usage (any python3 >= 3.6, stdlib only):
  python3 summarize.py --chain_log L --loss_terms F --sg_json F --eval_dir D --logs F1 F2 ... --out OUT [--status S]
"""
import argparse, json, os, re, datetime, glob, traceback

ap = argparse.ArgumentParser()
ap.add_argument("--chain_log", required=True)
ap.add_argument("--loss_terms", required=True)
ap.add_argument("--sg_json", required=True)
ap.add_argument("--eval_dir", required=True)
ap.add_argument("--logs", nargs="*", default=[])
ap.add_argument("--out", required=True)
ap.add_argument("--status", default="")
ap.add_argument("--title", default="Latent-type DiffCSP++ (option A) - SUMMARY")
ap.add_argument("--no_train", action="store_true", help="phase without training (interim model)")
a = ap.parse_args()
L = []
P = L.append


def ci(x):
    if isinstance(x, list) and len(x) == 3:
        return f"{100 * x[0]:.1f} [{100 * x[1]:.1f}, {100 * x[2]:.1f}]"
    if isinstance(x, (int, float)):
        return f"{100 * x:.1f}"
    return str(x)


def load(p):
    try:
        return json.load(open(p))
    except Exception as e:
        return None


P("# " + a.title)
P("")
P(f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} (machine local time).")
if a.status:
    P(f"\n**Pipeline status: {a.status}**")
P("\nProduced by pipeline/train_and_eval.sh (train -> loss terms -> generation -> sg check -> eval).")

# ---------- step status / durations from chain.log ----------
P("\n## 1. Step status and duration (from chain.log)")
ev = []
try:
    for line in open(a.chain_log):
        m = re.match(r"\[(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)[^\]]*\] (.*)", line)
        if m:
            ev.append((datetime.datetime.fromisoformat(m.group(1)), m.group(2).strip()))
except Exception as e:
    P(f"cannot read chain log: {e}")


def first(pat, after=None):
    for t, s in ev:
        if (after is None or t >= after) and re.search(pat, s):
            return t, s
    return None, None


def last(pat):
    r = (None, None)
    for t, s in ev:
        if re.search(pat, s):
            r = (t, s)
    return r


t_run, _ = first(r"^train start attempt=1")      # very first training start (before the OOM restart)
t_rst, _ = last(r"^pp_chain start")              # latest (re)start of the chain
t_tr_done, _ = last(r"^train done")
fails = [(t, s) for t, s in ev if re.search(r"train FAILED", s)]
t_gen0, _ = first(r"^gen start", t_rst)
t_gen1, _ = last(r"^gen done")
gen_fail = [s for t, s in ev if t_rst and t >= t_rst and "gen FAILED" in s]
t_sg, s_sg = last(r"^sg_check rc=")
t_ev, s_ev = last(r"^eval rc=")
t_all, s_all = last(r"^ALL DONE")
aborts = [f"{t} {s}" for t, s in ev if t_rst and t >= t_rst and "abort" in s]


def dur(t0, t1):
    if t0 and t1:
        d = t1 - t0
        return f"{d.total_seconds() / 3600:.2f} h"
    return "-"


P("| step | status | start | end | duration |")
P("|---|---|---|---|---|")
t_lt, _ = last(r"^loss_terms start")
t_lt = t_lt or t_tr_done
if a.no_train:
    P("| training | not part of this phase (interim checkpoint evaluated as is) | | | |")
else:
  P(f"| training (1000 epochs) | {'done' if t_tr_done else 'NOT DONE'}; {len(fails)} failed attempt(s) | {t_run} | {t_tr_done} | "
  f"{dur(t_run, t_tr_done)} wall incl. restarts (since last restart {t_rst}: {dur(t_rst, t_tr_done)}) |")
P(f"| loss terms | {'done' if t_gen0 else '-'} | {t_lt} | {t_gen0} | {dur(t_lt, t_gen0)} |")
P(f"| generation (10000) | {'done' if t_gen1 else 'NOT DONE'}{' ; ' + ', '.join(gen_fail) if gen_fail else ''} | {t_gen0} | {t_gen1} | {dur(t_gen0, t_gen1)} |")
P(f"| space-group check | {s_sg or 'NOT RUN'} | {t_gen1} | {t_sg} | {dur(t_gen1, t_sg)} |")
P(f"| eval (stage 1 + 200 relax) | {s_ev or 'NOT RUN'} | {t_sg} | {t_ev} | {dur(t_sg, t_ev)} |")
P(f"| chain end marker | {s_all or 'MISSING (the pipeline did not reach the end)'} | | {t_all} | |")
if fails:
    P("\nFailed training attempts (each resumes from the newest checkpoint): " + "; ".join(f"{t} {s}" for t, s in fails))
if aborts:
    P("\n**ABORTS:** " + "; ".join(aborts))

# ---------- loss share ----------
P("\n## 2. Type (element) loss share at convergence (val set, 30 batches, seed 0 for noise and time steps)")
lt = None
try:
    for line in open(a.loss_terms):
        if "LOSS_TERMS" in line:
            lt = json.loads(line.split("LOSS_TERMS", 1)[1])
except Exception:
    pass
if lt:
    P("| loss | lattice | coord | type (raw) | cost_type | cost_type x type | **type share** |")
    P("|---|---|---|---|---|---|---|")
    P(f"| {lt['loss']:.4f} | {lt['loss_lattice']:.4f} | {lt['loss_coord']:.4f} | {lt['loss_type']:.4f} | {lt['cost_type']:g} | "
      f"{lt['weighted_type']:.4f} | **{100 * lt['type_share']:.1f}%** |")
    P("\nReference (same script, seed 0; see RESULTS.md): DiffCSP original 6.1%, option A cost 7 25.4%, cost 1.5 7.6%; latent DiffCSP++ cost 4: 51.7% (625 ep) / 51.5% (1000 ep). "
      "Known limitation: the share is far above ~6% (quick calibration underestimated the converged ratio).")
else:
    P(f"MISSING ({a.loss_terms})")

# ---------- generation metrics ----------
P("\n## 3. Generation metrics (run_eval.sh, 10000 samples; stage 2 = 200 relaxations)")
m = load(os.path.join(a.eval_dir, "metrics.json"))
if m:
    P(f"n_samples {m.get('n_samples')}; values in % with 95% CI")
    P("| valid | comp_valid | struct_valid | unique | novel (subset) | valid & novel (subset) |")
    P("|---|---|---|---|---|---|")
    P(f"| {ci(m.get('valid'))} | {ci(m.get('comp_valid'))} | {ci(m.get('struct_valid'))} | {ci(m.get('unique'))} | "
      f"{ci(m.get('novel'))} | {ci(m.get('valid_and_novel_in_subset'))} |")
    P("\nReference (DiffCSP, sampling seed 9, see RESULTS.md): original valid 82.2 / comp 82.3 / struct 99.8; option A cost 7 valid 80.1.")
else:
    P(f"metrics.json MISSING in {a.eval_dir}")
s = load(os.path.join(a.eval_dir, "relax_ehull_summary.json"))
if s:
    e = s.get("e_hull_relaxed", {})
    P(f"\nStage 2: selected {s.get('n_selected')}, relaxed {s.get('n_relaxed')}, errors {s.get('n_relax_error')}, "
      f"with E_hull {s.get('n_ehull')}, no MP reference {s.get('n_no_mp_reference')}")
    P("| E_hull median (relaxed, eV/atom) | <=0 | <=0.05 | <=0.1 |")
    P("|---|---|---|---|")
    med = e.get("median")
    P(f"| {med:.3f} | {ci(e.get('frac_le_0'))} | {ci(e.get('frac_le_0.05'))} | {ci(e.get('frac_le_0.1'))} |" if isinstance(med, (int, float))
      else f"| {med} | {ci(e.get('frac_le_0'))} | {ci(e.get('frac_le_0.05'))} | {ci(e.get('frac_le_0.1'))} |")
    extra = {k: v for k, v in s.items() if k.lower().startswith(("sun", "frac_sun", "n_sun"))}
    if extra:
        P("\nS.U.N. keys: `" + json.dumps(extra) + "`")
    P("\n(200 relaxations only: pipeline check, CIs are wide.)")
else:
    P(f"relax_ehull_summary.json MISSING in {a.eval_dir}")

# ---------- space group ----------
P("\n## 4. Space-group consistency with the generation templates (SpacegroupAnalyzer)")
g = load(a.sg_json)
if g:
    P(f"n = {g.get('n')}, template seed {g.get('template_seed')}, templates that are P1: {100 * g.get('template_frac_P1', 0):.1f}%")
    P("| symprec | **match** | other, higher order | other, lower order | other, same order | error | P1 |")
    P("|---|---|---|---|---|---|---|")
    for k, v in g.items():
        if k.startswith("symprec_"):
            P(f"| {k[8:]} | **{100 * v['match']:.1f}%** ({v['n_match']}) | {100 * v['other_higher_order']:.1f}% | "
              f"{100 * v['other_lower_order']:.1f}% | {100 * v['other_same_order']:.1f}% | {100 * v['error']:.1f}% | {100 * v['frac_P1']:.1f}% |")
else:
    P(f"MISSING ({a.sg_json})")

# ---------- errors ----------
P("\n## 5. Errors / warnings found in the logs (last lines of each Traceback or ERROR)")
found = False
for f in a.logs:
    try:
        txt = open(f, errors="replace").read().replace("\r", "\n").splitlines()
    except Exception:
        P(f"- {f}: not found")
        continue
    idx = [i for i, l in enumerate(txt) if l.startswith("Traceback") or re.search(r"\b(Error|ERROR|FAILED|Killed|OutOfMemory)\b", l)]
    if idx:
        found = True
        P(f"\n### {f}  ({len(idx)} matching lines; last block)")
        i = idx[-1]
        P("```")
        P("\n".join(l[:300] for l in txt[max(0, i - 3): i + 25]))
        P("```")
if not found:
    P("none found")

# ---------- files ----------
P("\n## 6. Files")
for p in [a.chain_log, a.loss_terms, a.sg_json, a.eval_dir] + a.logs:
    P(f"- {p}{'' if os.path.exists(p) else '  (missing)'}")

open(a.out, "w").write("\n".join(L) + "\n")
print("summary written:", a.out)
