#!/bin/bash
#SBATCH --job-name=env-preserve
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/preserve-%j.out
# Embedding measurements with Qwen3-Embedding-0.6B (prereg. D16, D21):
#   e1: tau, items kept, role edit distance, document cosine per (document, arm). Needs the four E1 extraction jobs.
#   e3: measured human-idea share h of every generated essay (uses E1's tau, so e1 must have run first or here).
#   sbatch -A msml610-class slurm/preserve.sbatch [e1] [e3]     (default: e1 e3)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source slurm/common.sh
activate
export HF_HUB_OFFLINE=1
mkdir -p logs
[ "$(cat "$MODELS/qwen3-embedding-0.6b/.revision" 2>/dev/null)" = "$EMBED_REV" ] || {
  echo "embedding model missing: bash slurm/download.sh embed (login node)"; exit 1; }
WHAT=${*:-e1 e3}
echo "== preserve [$WHAT] on $(hostname -s) ($(nvidia-smi --query-gpu=name --format=csv,noheader))"
for w in $WHAT; do
  case "$w" in
    e1) python -u -m envelope.preserve data/e1 runs/e1 --model "$MODELS/qwen3-embedding-0.6b" ;;
    e3) python -u -m envelope.e3 measure data/e3 runs --model "$MODELS/qwen3-embedding-0.6b" ;;
    *) echo "unknown: $w"; exit 1 ;;
  esac
done
