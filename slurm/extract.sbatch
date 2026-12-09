#!/bin/bash
#SBATCH --job-name=env-extract
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/extract-%j.out
# Serve Qwen3.8-27B-FP8 with vLLM on this node, then classify + extract INPUT with envelope.extract.
#   sbatch -A <account> slurm/extract.sbatch INPUT OUT_DIR REPS [FIRST_REP]     (optional env PREP, see below)
# Startup: weights load + CUDA graphs take 5-30 min on Zaratan; the wait loop prints every minute.
# Throughput: each extraction is a ~35-60k-token prompt (shared per format, so prefix caching helps) and ~6-8k output
# tokens. Expect roughly 300-600 documents per hour per repetition; the progress lines give the real ETA.
set -euo pipefail
INPUT=${1:?input jsonl}; OUT=${2:?output dir}; REPS=${3:-1}; FIRST=${4:-0}
cd "${SLURM_SUBMIT_DIR:-.}"
source slurm/common.sh
activate
export HF_HUB_OFFLINE=1
mkdir -p logs "$OUT"

PORT=$((20000 + RANDOM % 20000))
echo "== [1/3] vLLM serve $QWEN_REPO @ $QWEN_REV on port $PORT ($(nvidia-smi --query-gpu=name --format=csv,noheader))"
vllm serve "$MODELS/qwen3.8-27b-fp8" --served-model-name qwen --host 127.0.0.1 --port "$PORT" \
  --max-model-len 131072 --gpu-memory-utilization 0.92 --reasoning-parser qwen3 \
  --enable-prefix-caching --max-num-seqs 16 --seed 0 --gdn-prefill-backend triton > "logs/vllm-$SLURM_JOB_ID.log" 2>&1 &
# --gdn-prefill-backend triton: Qwen3.8's linear-attention (GatedDeltaNet) prefill otherwise uses a FlashInfer kernel
# that is JIT-compiled with nvcc on the first request (job 24386021: every request 500, "nvcc: No such file"). The
# Triton/FLA kernel is vLLM's own alternative (gdn_linear_attn.py and arg_utils.py @v0.21.0); same computation.
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

for i in $(seq 1 45); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then echo "   server up after ${i} min"; break; fi
  kill -0 $VLLM_PID 2>/dev/null || { echo "   vLLM exited during startup:"; tail -40 "logs/vllm-$SLURM_JOB_ID.log"; exit 1; }
  echo "   waiting for vLLM ($i/45 min): $(tail -1 "logs/vllm-$SLURM_JOB_ID.log" | cut -c1-120)"
  sleep 60
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "   vLLM not up after 45 min"; exit 1; }

# /health only says the server process is up; some kernels build on the first real request. Send one tiny request and
# stop here, with the vLLM error, if it fails, instead of recording every document as a connection error.
echo "   preflight: one chat request"
if ! curl -sf --max-time 600 "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
     -d '{"model":"qwen","messages":[{"role":"user","content":"Reply with the single word OK."}],"max_tokens":16,"chat_template_kwargs":{"enable_thinking":false}}' \
     | tee /dev/stderr | grep -q '"choices"'; then
  echo "   preflight FAILED; vLLM errors:"; grep -E "ERROR|Error" "logs/vllm-$SLURM_JOB_ID.log" | tail -15 | cut -c1-300; exit 1
fi
echo "   preflight OK"

# Optional step on the live server before extraction, e.g. E1's synonym arm (it writes the input of this job):
#   PREP='python -u -m envelope.e1 synonym data/e1 --base-url $BASE_URL --served-name qwen' sbatch ... data/e1/B.jsonl ...
export BASE_URL="http://127.0.0.1:$PORT/v1"
if [ -n "${PREP:-}" ]; then
  echo "== [1b/3] prep: $PREP"
  eval "$PREP"
fi

echo "== [2/3] envelope.extract: $INPUT -> $OUT, reps $FIRST..$((FIRST + REPS - 1))"
python -u -m envelope.extract "$INPUT" --out "$OUT" --extractor open \
  --base-url "http://127.0.0.1:$PORT/v1" --served-name qwen --reps "$REPS" --first-rep "$FIRST" --workers 16

echo "== [3/3] done; vLLM log: logs/vllm-$SLURM_JOB_ID.log"
