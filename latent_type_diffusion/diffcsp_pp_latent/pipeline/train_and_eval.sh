#!/bin/bash
# Latent-type DiffCSP++ (MP-20): train (resumable) -> per-term losses -> generate 10000 -> space-group check
# -> evaluation (stage 1 + N_RELAX CHGNet relaxations) -> SUMMARY.md. Generalised from the scripts that produced
# RESULTS.md. Non-interactive; run it inside tmux/screen, e.g.
#   tmux new -d -s latentpp "bash pipeline/train_and_eval.sh < /dev/null"
#
# Configuration (environment variables; defaults in brackets):
#   REPO_DIR      DiffCSP-PP checkout with the files of diffcsp_pp_latent/ copied in    [current directory]
#   PYTHON        python of the DiffCSP++ env                                            [python]
#   EXPNAME       run name                                                               [latentA_d8_pp_mp20]
#   RUN_DIR       hydra run dir (checkpoints)                                            [$HYDRA_JOBS/$EXPNAME or ./runs/$EXPNAME]
#   RESULTS_DIR   post-training outputs                                                  [$RUN_DIR/results]
#   EVAL_PIPELINE latent_type_diffusion/evaluation_pipeline (run_eval.sh)               [required for the eval step]
#   N_RELAX [200]  NPROC [8]  THREADS [4]  GEN_SEED [9999 = official template seed]
#   STEPS         which steps to run: any of train,post                                  [train,post]
#   EXTRA_TRAIN_ARGS extra hydra overrides for training (e.g. model.cost_type=4)         []
# Resuming: re-run the script. run_pp.py passes the newest epoch=*.ckpt in RUN_DIR as trainer.fit(ckpt_path=...)
# (model, optimizer, LR-scheduler and loop state restored). If RUN_DIR has no checkpoint training starts from scratch.
set -u
REPO_DIR=${REPO_DIR:-$(pwd)}; cd "$REPO_DIR" || exit 1
PY=${PYTHON:-python}
EXPNAME=${EXPNAME:-latentA_d8_pp_mp20}
RUN_DIR=${RUN_DIR:-${HYDRA_JOBS:-./runs}/$EXPNAME}
RES=${RESULTS_DIR:-$RUN_DIR/results}
STEPS=${STEPS:-train,post}
mkdir -p "$RES/logs" "$RUN_DIR"
C=$RES/chain.log; log(){ echo "[$(date -Is)] $*" | tee -a "$C"; }
# avoid CUDA memory fragmentation (observed OOM at epoch 25 on a 24 GB card without it); does not change the maths
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
log "pp_chain start (REPO_DIR=$REPO_DIR RUN_DIR=$RUN_DIR RES=$RES STEPS=$STEPS)"

# ---------------------------------------------------------------- training
# Official DiffCSP++ hyper-parameters except: 1 GPU; validation every epoch (the official val_check_interval=1000
# makes ReduceLROnPlateau(val_loss) raise under PL 2.0.3); checkpoint every 25 epochs (official 250).
if [[ ",$STEPS," == *",train,"* ]]; then
  TOK=0
  for a in 1 2 3 4 5 6 7 8 9 10; do
    log "train start attempt=$a (newest ckpt: $(ls -t "$RUN_DIR"/epoch=*.ckpt 2>/dev/null | head -1))"
    $PY diffcsp/run_pp.py data=mp_20 model=diffusion_latent_type expname=$EXPNAME logging.wandb.mode=offline \
       hydra.run.dir="$RUN_DIR" train.pl_trainer.devices=1 logging.val_check_interval=1 \
       train.model_checkpoints.every_n_epochs=25 ${EXTRA_TRAIN_ARGS:-} >> "$RES/logs/train.log" 2>&1 && { TOK=1; log "train done"; break; }
    log "train FAILED attempt=$a (will resume from the newest checkpoint)"
    ls "$RUN_DIR"/epoch=*.ckpt > /dev/null 2>&1 || { log "no checkpoint was written - not retrying"; break; }
  done
  [ "$TOK" = 1 ] || { log "training did not finish - abort"; log "ALL DONE (aborted)"; exit 1; }
fi

# ---------------------------------------------------------------- post-training pipeline on the newest ckpt
if [[ ",$STEPS," == *",post,"* ]]; then
  M=$RES/model; mkdir -p "$M"
  LAST=$(ls -t "$RUN_DIR"/epoch=*.ckpt 2>/dev/null | head -1)
  [ -n "$LAST" ] || { log "no checkpoint in $RUN_DIR - abort"; exit 1; }
  cp -p "$LAST" "$RUN_DIR/hparams.yaml" "$M/"; log "model: $LAST"
  log "loss_terms start"
  $PY scripts/loss_terms_pp.py "$M" 30 0 2>&1 | grep LOSS_TERMS | tee "$RES/loss_terms.log" | sed "s/^/[loss_terms] /" | tee -a "$C"
  for a in 1 2 3; do
    log "gen start attempt=$a"
    $PY scripts/generation.py --model_path "$M" --seed "${GEN_SEED:-9999}" >> "$RES/logs/gen.log" 2>&1 && [ -f "$M/eval_gen.pt" ] && { log "gen done"; break; }
    log "gen FAILED attempt=$a"
  done
  [ -f "$M/eval_gen.pt" ] || { log "generation failed - abort"; log "ALL DONE (aborted)"; exit 1; }
  $PY scripts/sg_check.py "$M/eval_gen.pt" data/mp_20/train_sym.pt "$RES/sg_check" --seed "${GEN_SEED:-9999}" --nproc "${NPROC:-8}" \
      > "$RES/logs/sg_check.log" 2>&1; log "sg_check rc=$?"
  if [ -n "${EVAL_PIPELINE:-}" ]; then
    env N_RELAX=${N_RELAX:-200} NPROC=${NPROC:-8} THREADS=${THREADS:-4} bash "$EVAL_PIPELINE/run_eval.sh" eval diffcsp "$M/eval_gen.pt" "$RES" \
      > "$RES/logs/eval.log" 2>&1; log "eval rc=$?"
  else
    log "EVAL_PIPELINE not set - evaluation skipped"
  fi
  python3 "$(dirname "$0")/summarize.py" --title "Latent-type DiffCSP++ ($EXPNAME, $(basename "$LAST"))" --status "post-training pipeline finished" \
    --chain_log "$C" --loss_terms "$RES/loss_terms.log" --sg_json "$RES/sg_check.json" --eval_dir "$RES/eval" --out "$RES/SUMMARY.md" \
    --logs "$RES/logs/train.log" "$RES/logs/gen.log" "$RES/logs/sg_check.log" "$RES/logs/eval.log" "$RES/eval/logs/stage1.log" "$RES/eval/logs/stage2.log" \
    | tee -a "$C"
fi
log "ALL DONE"
