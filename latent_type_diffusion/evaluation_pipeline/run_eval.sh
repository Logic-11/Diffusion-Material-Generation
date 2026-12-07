#!/bin/bash
# Full evaluation of one batch of generated crystals: stage 1 (valid / unique / novel, env STAGE1_ENV) then
# stage 2 (CHGNet relaxation + E_hull vs the live Materials Project hull, env STAGE2_ENV). See README.md.
# Usage:  bash run_eval.sh NAME KIND INPUT [OUTROOT]
#   KIND: diffcsp | cif_dir | json        OUTROOT default: ./eval_runs     results: OUTROOT/NAME/
# Options via environment variables (defaults in brackets):
#   STAGE1_ENV [eval_stage1]  STAGE2_ENV [eval_stage2]   conda env names (or paths)
#   CONDA_SH [$(conda info --base)/etc/profile.d/conda.sh]
#   MP20_TRAIN_CSV   MP-20 train.csv; only needed the first time (to build cache/mp20_train_by_formula.pkl)
#   N_NOVEL [2000]  SUBSET_SEED [20261202]  N_RELAX [400]  SELECT_SEED [0]  NPROC [8]
#   THREADS [4]  FMAX [0.1]  STEPS [500]  OFFLINE [0]  MAX_SAMPLES [0]  MP_CACHE [<pipeline>/mp_cache]
# Stage 2 needs a Materials Project API key in ~/.config/.pmgrc.yaml (PMG_MAPI_KEY) or $MP_API_KEY; the
# scripts never read or print it. Each stage is skipped if its output already exists (stage 2 resumes per sample).
set -u
NAME=$1; KIND=$2; INPUT=$3; OUTROOT=${4:-./eval_runs}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$OUTROOT/$NAME
mkdir -p "$OUT/logs"
CONDA_SH=${CONDA_SH:-$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh}
source "$CONDA_SH" || { echo "cannot source conda ($CONDA_SH); set CONDA_SH"; exit 1; }
echo "[$(date -Is)] $NAME kind=$KIND input=$INPUT" | tee -a "$OUT/logs/run.log"

if [ ! -f "$OUT/metrics.json" ]; then
  conda activate "${STAGE1_ENV:-eval_stage1}"
  python "$HERE/gen_metrics.py" "$KIND" "$INPUT" "$OUT" --n_novel "${N_NOVEL:-2000}" \
    --subset_seed "${SUBSET_SEED:-20261202}" --n_relax "${N_RELAX:-400}" --select_seed "${SELECT_SEED:-0}" \
    --nproc "${NPROC:-8}" --max_samples "${MAX_SAMPLES:-0}" --train_csv "${MP20_TRAIN_CSV:-}" > "$OUT/logs/stage1.log" 2>&1
  rc=$?; echo "[$(date -Is)] stage1 rc=$rc" | tee -a "$OUT/logs/run.log"
  conda deactivate
  [ $rc -eq 0 ] || exit $rc
else
  echo "[$(date -Is)] stage1 skipped (metrics.json exists)" | tee -a "$OUT/logs/run.log"
fi

conda activate "${STAGE2_ENV:-eval_stage2}"
EXTRA=""; [ "${OFFLINE:-0}" = "1" ] && EXTRA="--offline"
python "$HERE/relax_ehull.py" "$OUT" --threads "${THREADS:-4}" --fmax "${FMAX:-0.1}" --steps "${STEPS:-500}" \
  --mp_cache "${MP_CACHE:-$HERE/mp_cache}" $EXTRA >> "$OUT/logs/stage2.log" 2>&1
rc=$?; echo "[$(date -Is)] stage2 rc=$rc" | tee -a "$OUT/logs/run.log"
exit $rc
