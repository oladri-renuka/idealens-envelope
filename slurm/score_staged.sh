#!/bin/bash
# Score with a detector staged on THIS login node's /tmp (see download.sh): copy it to the GPU node's local /tmp with
# sbcast, score there, delete it. Run ON THE LOGIN NODE that holds $STAGE, under nohup (salloc dies with the terminal otherwise):
#   salloc -A msml610-class -p gpu --gres=gpu:h100:1 --cpus-per-task=8 --mem=96G -t 04:00:00 \
#     bash slurm/score_staged.sh OUTLINES.jsonl SCORES.jsonl [IdeaLens|ProseLens]
# Copy: ~63 GB at ~78 MB/s per stream (measured), 4 streams in parallel.
set -euo pipefail
IN=${1:?outlines jsonl}; OUT=${2:?scores jsonl}; MODEL=${3:-IdeaLens}
cd "$(dirname "$0")/.."
source slurm/common.sh
activate
export HF_HUB_OFFLINE=1
[ -n "${SLURM_JOB_ID:-}" ] || { echo "run under salloc (see header)"; exit 1; }
SRC="$STAGE/$MODEL"; DST="/tmp/$USER/envelope-job$SLURM_JOB_ID/$MODEL"
[ -f "$SRC/.revision" ] || { echo "no $SRC/.revision: run 'bash slurm/download.sh ${MODEL,,}' on this login node"; exit 1; }
[ "$(cat "$SRC/.host")" = "$(hostname -s)" ] || { echo "$MODEL is staged on $(cat "$SRC/.host"), not $(hostname -s): ssh there"; exit 1; }
[ -f "$SRC/thresholds.json" ] || { echo "no $SRC/thresholds.json"; exit 1; }
trap 'srun -N1 -n1 --overlap rm -rf "/tmp/$USER/envelope-job$SLURM_JOB_ID" || true' EXIT

mapfile -t FILES < <(cd "$SRC" && find . -path ./.cache -prune -o -type f -print | sed 's|^\./||' | sort)
TOTAL=$(cd "$SRC" && du -cb "${FILES[@]}" | tail -1 | cut -f1)
echo "== [1/3] sbcast ${#FILES[@]} files, $((TOTAL / 1000000000)) GB: $(hostname -s):$SRC -> $SLURM_JOB_NODELIST:$DST"
mapfile -t DIRS < <(printf '%s\n' "${FILES[@]}" | xargs -n1 dirname | sort -u)
srun -N1 -n1 --overlap bash -c "cd / && mkdir -p $(printf "'$DST/%s' " "${DIRS[@]}")"
t0=$(date +%s); done_n=0
for f in "${FILES[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge 4 ]; do wait -n; done_n=$((done_n + 1))
    el=$(( $(date +%s) - t0 )); echo "   ${done_n}/${#FILES[@]} files ($((100 * done_n / ${#FILES[@]}))%), ${el}s elapsed, ETA $(( el * (${#FILES[@]} - done_n) / done_n ))s"; done
  sbcast -f "$SRC/$f" "$DST/$f" &
done
while [ "$(jobs -rp | wc -l)" -gt 0 ]; do wait -n; done
echo "   all sbcast streams finished in $(( $(date +%s) - t0 ))s"

echo "== [2/3] verify: file count and byte total on the node must match the staged copy"
GOT=$(srun -N1 -n1 --overlap bash -c "cd '$DST' && find . -type f | wc -l; find . -type f -printf '%s\n' | awk '{s+=\$1} END {print s}'" | tr '\n' ' ')
echo "   node: files bytes = $GOT; staged: ${#FILES[@]} $TOTAL"
[ "$GOT" = "${#FILES[@]} $TOTAL " ] || { echo "   MISMATCH: copy incomplete"; exit 1; }

echo "== [3/3] idealens score --model $MODEL on $SLURM_JOB_NODELIST; $(wc -l < "$IN") records in"
mkdir -p "$(dirname "$OUT")"
srun -N1 -n1 --overlap bash -c "source slurm/common.sh && activate && nvidia-smi --query-gpu=name --format=csv,noheader && idealens score '$IN' -o '$OUT' \
  --model '$MODEL' --weights '$DST' --thresholds '$DST/thresholds.json' --fpr 0.01 --scheme global"
echo "   $(wc -l < "$OUT") records scored -> $OUT"
