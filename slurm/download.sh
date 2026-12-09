#!/bin/bash
# Download pinned weights. Login node. Sizes: Qwen3.8-27B-FP8 30.9 GB, IdeaLens merged ~63 GB (adapter/ skipped),
# ProseLens ~63 GB (only needed from E1 on). At ~100 MB/s each takes 5-12 min.
#   bash slurm/download.sh qwen idealens 2>&1 | tee download.log
# Where they go: Qwen into $MODELS (group scratch quota, ~41 GB with the venv). IdeaLens and ProseLens do not fit in the
# group's ~62 GB free, so they go to THIS login node's local /tmp ($STAGE, 5.6 TB free, outside every quota) and are
# copied to the GPU node's local /tmp per job by slurm/score_staged.sh (sbcast, verified 2026-12-01: 2 GB in 26 s,
# md5 identical). /tmp is per login node, so the host is recorded and score_staged.sh must run on the same one.
set -euo pipefail
source "$(dirname "$0")/common.sh"
activate
mkdir -p "$MODELS"

need_gb() {  # need_gb GB DIR
  # On Zaratan scratch the binding limit is the owning group's quota, not the filesystem: df reports hundreds of TB
  # free while the group can be full. Read the group's line from scratch_quota; use df for node-local /tmp.
  local need=$1 dir=$2 free grp line=""
  if [[ "$dir" == /scratch/* ]]; then
    grp=$(stat -c %G "$ENVELOPE_ROOT")
    line=$(scratch_quota 2>/dev/null | awk -v g="$grp" '$1 == g {print $2, $4}')
  fi
  if [ -n "$line" ]; then
    free=$(echo "$line" | awk '{printf "%d", $2 - $1}')
    echo "   group $grp: $(echo "$line" | awk '{print $1}') GB used of $(echo "$line" | awk '{print $2}') GB quota"
  else
    free=$(df -BG --output=avail "$dir" | tail -1 | tr -dc '0-9')
  fi
  echo "   free for $dir: ${free} GB, this model needs ~${need} GB"
  [ "$free" -ge "$need" ] || { echo "   not enough space: free some, or point ENVELOPE_ROOT elsewhere"; exit 1; }
}

get() {  # repo revision root dir size_gb [exclude]
  local repo=$1 rev=$2 root=$3 dir=$4 gb=$5 excl=${6:-}
  mkdir -p "$root"
  echo "== $repo @ $rev -> $root/$dir"
  if [ -f "$root/$dir/.revision" ] && [ "$(cat "$root/$dir/.revision")" = "$rev" ]; then
    echo "   already present"; return
  fi
  need_gb "$gb" "$root"
  if [ -n "$excl" ]; then
    hf download "$repo" --revision "$rev" --local-dir "$root/$dir" --exclude "$excl"
  else
    hf download "$repo" --revision "$rev" --local-dir "$root/$dir"
  fi
  echo "$rev" > "$root/$dir/.revision"
  hostname -s > "$root/$dir/.host"
  du -sh "$root/$dir"
}

for what in "$@"; do
  case "$what" in
    qwen)      get "$QWEN_REPO" "$QWEN_REV" "$MODELS" qwen3.8-27b-fp8 33 ;;
    idealens)  get "$IDEALENS_REPO" "$IDEALENS_REV" "$STAGE" IdeaLens 66 "adapter/*" ;;
    proselens) get "$PROSELENS_REPO" "$PROSELENS_REV" "$STAGE" ProseLens 66 "adapter/*" ;;
    embed)     get "$EMBED_REPO" "$EMBED_REV" "$MODELS" qwen3-embedding-0.6b 2 ;;
    *) echo "unknown: $what (qwen | idealens | proselens | embed)"; exit 1 ;;
  esac
done
echo "download done"
