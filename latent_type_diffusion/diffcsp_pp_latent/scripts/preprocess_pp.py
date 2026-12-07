"""[added] Run the DiffCSP++ dataset preprocessing (use_space_group=true) for train/val/test without training.
Usage (diffcsp_pp env, repo root): python scripts/preprocess_pp.py [data=mp_20] [data.preprocess_workers=8]
Writes ${data.root_path}/{train,val,test}_sym.pt exactly as diffcsp/run.py would on first use."""
import sys, time
sys.path.insert(0, ".")
import hydra
from hydra import compose, initialize_config_dir
from diffcsp.common.utils import PROJECT_ROOT
overrides = sys.argv[1:] or ["data=mp_20"]
with initialize_config_dir(config_dir=str(PROJECT_ROOT / "conf"), version_base="1.1"):
    cfg = compose(config_name="default", overrides=overrides)
ds = cfg.data.datamodule.datasets
for name, c in [("train", ds.train), ("val", ds.val[0]), ("test", ds.test[0])]:
    t = time.time()
    d = hydra.utils.instantiate(c, _recursive_=False)
    print(f"PREP {name}: {len(d)} structures, {time.time()-t:.0f}s -> {c.save_path}", flush=True)
print("PREP_DONE")
