"""Seed python/numpy/torch, then run an unmodified DiffCSP script as __main__.
Usage: python run_seeded.py SEED path/to/script.py [script args...]"""
import os, sys, random, runpy, time
import numpy as np, torch
seed = int(sys.argv[1]); script = os.path.abspath(sys.argv[2])
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
sys.argv = [script] + sys.argv[3:]
sys.path.insert(0, os.path.dirname(script))
print(f"[run_seeded] seed={seed} script={script} args={sys.argv[1:]}", flush=True)
t0 = time.time()
runpy.run_path(script, run_name="__main__")
print(f"[run_seeded] wall time {time.time()-t0:.1f} s", flush=True)
