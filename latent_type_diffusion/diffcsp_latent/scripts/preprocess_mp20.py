"""Build the DiffCSP cached graph files data/mp_20/{train,val,test}_ori.pt exactly as run.py would (same args as conf/data/mp_20.yaml), only with fewer workers."""
import time, sys
from diffcsp.common.utils import PROJECT_ROOT
from diffcsp.pl_data.dataset import CrystDataset
workers = int(sys.argv[1])
for split in ["train", "val", "test"]:
    t = time.time()
    d = CrystDataset(name=split, path=f"{PROJECT_ROOT}/data/mp_20/{split}.csv", prop="formation_energy_per_atom",
        niggli=True, primitive=False, graph_method="crystalnn", preprocess_workers=workers,
        lattice_scale_method="scale_length", save_path=f"{PROJECT_ROOT}/data/mp_20/{split}_ori.pt",
        tolerance=0.1, use_space_group=False, use_pos_index=False)
    print(split, len(d), f"{time.time()-t:.0f}s", flush=True)
