#!/bin/bash
#SBATCH --job-name=env-score
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/score-%j.out
# Score outlines (or documents, for ProseLens) with a released detector and its published thresholds.
#   sbatch -A <account> slurm/score.sbatch OUTLINES.jsonl SCORES.jsonl [IdeaLens|ProseLens]
# Loading 59 GiB of weights takes 5-15 min; scoring itself is minutes per thousand outlines.
set -euo pipefail
IN=${1:?outlines jsonl}; OUT=${2:?scores jsonl}; MODEL=${3:-IdeaLens}
cd "${SLURM_SUBMIT_DIR:-.}"
source slurm/common.sh
activate
export HF_HUB_OFFLINE=1
mkdir -p logs "$(dirname "$OUT")"

echo "== [1/2] idealens score --model $MODEL ($(nvidia-smi --query-gpu=name --format=csv,noheader)); $(wc -l < "$IN") records in"
# --weights and --thresholds both come from the pinned local copy. Without --thresholds, idealens fetches
# thresholds.json from the Hub's main branch, which is neither pinned nor reachable with HF_HUB_OFFLINE=1.
[ -f "$MODELS/$MODEL/thresholds.json" ] || { echo "no $MODELS/$MODEL/thresholds.json: run slurm/download.sh"; exit 1; }
idealens score "$IN" -o "$OUT" --model "$MODEL" --weights "$MODELS/$MODEL" \
  --thresholds "$MODELS/$MODEL/thresholds.json" --fpr 0.01 --scheme global

echo "== [2/2] $(wc -l < "$OUT") records scored -> $OUT"
