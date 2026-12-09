#!/bin/bash
# Can weights live outside the group quota? The group has ~57 GB free and Nemotron IdeaLens scoring needs ~73 GB.
# GPU nodes cannot reach the Hugging Face download hosts, but they have a 12 TB local /tmp, and the login node has a
# large /tmp. This checks the two $0 ways to move a file from login-node /tmp to GPU-node /tmp:
#   (a) sbcast: Slurm copies a file from the allocation's shell to every allocated node's local disk (no ssh needed);
#   (b) ssh from the login node into the allocated node.
# Run ON THE LOGIN NODE, takes ~5 min plus queue wait:
#   salloc -A msml610-class -p gpu --gres=gpu:h100:1 -t 00:15:00 bash slurm/probe_staging.sh
set -u
F=/tmp/envprobe.$USER.bin
echo "== [1/5] where this shell runs: $(hostname)  (must be a login node for sbcast-from-login to mean anything)"
echo "   allocated node: ${SLURM_JOB_NODELIST:-NONE: run me under salloc}"
[ -n "${SLURM_JOB_ID:-}" ] || exit 1
echo "== [2/5] login-node /tmp"
df -h /tmp | tail -1
echo "== [3/5] writing a 2 GB test file to $F"
dd if=/dev/urandom of="$F" bs=16M count=128 status=none && ls -l "$F" && md5sum "$F"
echo "== [4/5] (a) sbcast $F -> $F on the GPU node"
t0=$(date +%s)
if sbcast -f "$F" "$F"; then
  t=$(( $(date +%s) - t0 )); echo "   sbcast OK in ${t}s (~$(( 2048 / (t>0?t:1) )) MB/s)"
  srun -N1 -n1 bash -c "hostname; ls -l $F; md5sum $F; df -h /tmp | tail -1; rm -f $F"
else
  echo "   sbcast FAILED"
fi
echo "== [5/5] (b) ssh login -> $SLURM_JOB_NODELIST"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$SLURM_JOB_NODELIST" 'echo "   ssh OK on $(hostname)"' || echo "   ssh FAILED"
rm -f "$F"
echo "probe done"
