#!/bin/bash
# Calibrate cost_type of the latent-type DiffCSP++ model (how cost_type: 4 was chosen).
# Short matched runs (batch 64, seed 42, cost_type 20, 2 and 10 epochs x 100 steps) of the original
# diffusion_w_type and of diffusion_latent_type; per-dim type MSE on 30 val batches with fixed noise;
# cost_type = 20 / (latent / original ratio after 1000 steps).
# Caveat (observed twice): short runs UNDER-estimate the converged ratio, so the converged type-loss share ends up
# far above the original one (DiffCSP: 26% instead of ~6% with cost 7; DiffCSP++: ~52% with cost 4).
# Usage (DiffCSP++ env, from the DiffCSP-PP repo root):  bash pipeline/calibrate_cost_type.sh [WORK_DIR=./runs/calib]
# Prints the suggested cost_type; does not edit any config.
set -u
PY=${PYTHON:-python}; W=${1:-./runs/calib}; mkdir -p "$W"
CAL="data=mp_20 logging.wandb.mode=offline train.pl_trainer.devices=1 data.datamodule.batch_size.train=64 +train.pl_trainer.limit_train_batches=100 train.model_checkpoints.every_n_epochs=1 train.model_checkpoints.save_top_k=1 model.cost_type=20 logging.val_check_interval=1 +train.pl_trainer.limit_val_batches=2"
: > "$W/calib_terms.log"
for E in 2 10; do for M in diffusion_w_type diffusion_latent_type; do
  D=$W/calib_${M}_e$E; rm -rf "$D"
  echo "[$(date -Is)] calib train $M epochs=$E"
  $PY diffcsp/run_pp.py model=$M expname=calib_${M}_e$E hydra.run.dir="$D" data.train_max_epochs=$E $CAL > "$W/calib_${M}_e$E.log" 2>&1 || echo "calib FAILED $M $E"
  $PY scripts/loss_terms_pp.py "$D" 30 0 2>&1 | grep LOSS_TERMS | tee -a "$W/calib_terms.log"
done; done
$PY - "$W/calib_terms.log" <<'PYEOF'
import json, sys
r = {}
for l in open(sys.argv[1]):
    d = json.loads(l.split("LOSS_TERMS", 1)[1]); r[d["model_dir"].rsplit("calib_", 1)[1]] = d["loss_type"]
r2 = r["diffusion_latent_type_e2"] / r["diffusion_w_type_e2"]; r10 = r["diffusion_latent_type_e10"] / r["diffusion_w_type_e10"]
c = 20 / r10; c = round(c) if c >= 2 else round(c, 1)
print(f"ratio latent/original: 200 steps {r2:.3f}, 1000 steps {r10:.3f} -> 20/{r10:.3f} = {20 / r10:.2f} -> suggested cost_type = {c}")
PYEOF
echo "checkpoints of the calibration runs are in $W (can be deleted)"
