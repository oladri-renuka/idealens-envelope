#!/bin/bash
#SBATCH --job-name=env-probe
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/probe-%j.out
# Two minutes, no venv. Can a GPU node hold the weights on its own disk (outside the group quota) and download them
# itself? Answers decide where models live (preregistration §6). Run: sbatch -A msml610-class slurm/probe_node.sbatch
echo "== [1/4] node $(hostname), GPU $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "== [2/4] node-local disk (need ~100 GB on one of these)"
echo "   TMPDIR=${TMPDIR:-unset}"
df -h /tmp "${TMPDIR:-/tmp}" /dev/shm 2>/dev/null | sort -u
echo "== [3/4] outbound internet to the Hugging Face Hub"
curl -s -o /dev/null -w "   huggingface.co: HTTP %{http_code} in %{time_total}s\n" --max-time 20 https://huggingface.co/api/models/Qwen/Qwen3.8-27B-FP8 \
  || echo "   no route to huggingface.co"
echo "== [4/4] download speed: first 2 GB of the largest Qwen shard (outside.safetensors, 6.0 GB) to node-local disk"
D="${TMPDIR:-/tmp}/envprobe.$$"; mkdir -p "$D"
curl -sL --max-time 120 -r 0-2147483647 -o "$D/shard" \
  -w "   %{size_download} bytes in %{time_total}s = %{speed_download} B/s\n" \
  "https://huggingface.co/Qwen/Qwen3.8-27B-FP8/resolve/c3a462cc3d38cf351f3b26cbd763469eeb74ef81/outside.safetensors" \
  || echo "   download failed"
rm -rf "$D"
echo "probe done"
