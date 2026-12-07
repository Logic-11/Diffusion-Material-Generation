#!/bin/bash
# DiffCSP + latent element types (option A), MP-20. Generalised from the scripts that produced RESULTS.md.
# Steps (choose with STEPS, comma separated): vae, train, gen, eval   [default: train,gen,eval]
#   vae   : train the per-atom element VAE (d=8, CPU, ~9 min), export vae_state.pt and compute latent_stats_diffcsp.pt
#           (only needed to re-train the VAE; weights/type_vae_d8/ already contains both files)
#   train : train the latent diffusion model (official DiffCSP hyper-parameters, 1000 epochs, ~3.3 h on one RTX 4090)
#   gen   : generate 10000 samples (20 x 500) with a fixed seed (run_seeded.py; the original script sets no seed)
#   eval  : evaluation_pipeline/run_eval.sh (stage 1 + N_RELAX relaxations)
# Configuration (environment variables; defaults in brackets):
#   REPO_DIR [cwd]  DiffCSP checkout with diffcsp_latent/ copied in      PYTHON [python]  (DiffCSP env)
#   EXPNAME [latentA_d8_mp20]   RUN_DIR [./runs/$EXPNAME]   VAE_DIR [./runs/type_vae_d8]
#   SEED [9]  N_RELAX [1000]  NPROC [6]  THREADS [4]  EVAL_PIPELINE (required for eval)
#   EXTRA_TRAIN_ARGS (e.g. model.cost_type=1.5)
# Non-interactive; run inside tmux, e.g.  tmux new -d -s latent "bash pipeline/train_and_eval.sh < /dev/null"
set -u
REPO_DIR=${REPO_DIR:-$(pwd)}; cd "$REPO_DIR" || exit 1
PY=${PYTHON:-python}; EXPNAME=${EXPNAME:-latentA_d8_mp20}; RUN_DIR=${RUN_DIR:-./runs/$EXPNAME}; VAE_DIR=${VAE_DIR:-./runs/type_vae_d8}
STEPS=${STEPS:-train,gen,eval}; SEED=${SEED:-9}
mkdir -p "$RUN_DIR"; C=$RUN_DIR/chain.log; log(){ echo "[$(date -Is)] $*" | tee -a "$C"; }
log "start STEPS=$STEPS RUN_DIR=$RUN_DIR"

if [[ ",$STEPS," == *",vae,"* ]]; then
  # beta 0.01, 60 epochs, CPU (hyper-parameters in conf/model/type_vae.yaml)
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 $PY diffcsp/run.py data=mp_20 model=type_vae expname=type_vae_d8 hydra.run.dir="$VAE_DIR" \
    data.train_max_epochs=60 train.pl_trainer.gpus=0 logging.wandb.mode=offline > "$VAE_DIR.log" 2>&1 || { log "VAE training FAILED"; exit 1; }
  CK=$(ls -t "$VAE_DIR"/*.ckpt | head -1)
  $PY scripts/export_vae_state.py "$CK" "$VAE_DIR/vae_state.pt" | tee -a "$C"
  $PY scripts/eval_type_vae.py "$CK" "$VAE_DIR" | tail -3 | tee -a "$C"        # writes latent_stats.pt + vae_eval.json
  log "VAE done: use model.vae_state=$VAE_DIR/vae_state.pt model.latent_stats=$VAE_DIR/latent_stats.pt"
fi

if [[ ",$STEPS," == *",train,"* ]]; then
  # official DiffCSP hparams (batch 256, 1000 epochs, Adam 1e-3, ReduceLROnPlateau, seed 42); best val_loss ckpt kept
  $PY diffcsp/run.py data=mp_20 model=diffusion_latent_type expname=$EXPNAME hydra.run.dir="$RUN_DIR" \
    logging.wandb.mode=offline ${EXTRA_TRAIN_ARGS:-} >> "$RUN_DIR/train.log" 2>&1 && log "train done" || { log "train FAILED"; exit 1; }
  $PY scripts/loss_terms.py "$RUN_DIR" 30 0 2>&1 | grep LOSS_TERMS | tee "$RUN_DIR/loss_terms.log" | tee -a "$C"
fi

if [[ ",$STEPS," == *",gen,"* ]]; then
  $PY scripts/run_seeded.py $SEED scripts/generation.py --model_path "$RUN_DIR" --dataset mp_20 --batch_size 500 \
    --num_batches_to_samples 20 --label s$SEED >> "$RUN_DIR/gen.log" 2>&1 && log "gen done: $RUN_DIR/eval_gen_s$SEED.pt" || { log "gen FAILED"; exit 1; }
fi

if [[ ",$STEPS," == *",eval,"* ]]; then
  env N_RELAX=${N_RELAX:-1000} NPROC=${NPROC:-6} THREADS=${THREADS:-4} bash "$EVAL_PIPELINE/run_eval.sh" ${EXPNAME}_seed$SEED diffcsp \
    "$RUN_DIR/eval_gen_s$SEED.pt" "$RUN_DIR/eval" > "$RUN_DIR/eval.log" 2>&1; log "eval rc=$?"
fi
log "ALL DONE"
