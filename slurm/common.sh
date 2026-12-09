# Sourced by every script here. ENVELOPE_ROOT holds this project's venv, models and HF cache, and nothing else.
: "${ENVELOPE_ROOT:?set ENVELOPE_ROOT to a directory with ~110 GB free (scratch), e.g. export ENVELOPE_ROOT=/scratch/zt1/project/<proj>/user/$USER/envelope}"
export ENVELOPE_REPO="${ENVELOPE_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# Zaratan: ~/.bashrc exports a PYTHONPATH into another venv, and login nodes cap threads per user.
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# GPU nodes have no nvcc, so FlashInfer's JIT sampler cannot build.
export VLLM_USE_FLASHINFER_SAMPLER=0
# For FP8 block-scaled GEMMs (Qwen3.8-27B-FP8) vLLM 0.21.0 on H100 picks a FlashInfer/DeepGEMM kernel; DeepGEMM
# JIT-compiles with nvcc and job 24385822 died on "std::filesystem::exists(nvcc_path)". Both switches are read in
# vllm/envs.py @v0.21.0 (is_deep_gemm_supported, is_flashinfer_fp8_blockscale_gemm_supported); with them off vLLM falls back
# to a block-scaled FP8 GEMM that needs no nvcc (CUTLASS or Triton; the vLLM log names it). Same math, another kernel.
export VLLM_USE_DEEP_GEMM=0
export VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0

export HF_HOME="$ENVELOPE_ROOT/hf"
export MODELS="$ENVELOPE_ROOT/models"
# The venv lives on node-local /tmp. Scratch writes small files very slowly (measured 2026-12-01: pip installing into
# a scratch venv grew 6 MB/min), so setup.sh builds the venv in login-node /tmp and saves it as one tar on scratch
# ($VENV_TAR); activate() unpacks that tar to the same absolute path on any node that lacks it, so no path rewriting.
export VENV="/tmp/$USER/envelope/venv"
export VENV_TAR="$ENVELOPE_ROOT/venv.tar"
# Interpreter: standalone CPython with headers (Triton needs Python.h; see setup.sh).
export PYROOT="/tmp/$USER/envelope/python"
PBS_VERSION=3.12.16
PBS_TAG=20261110
PBS_FILE="cpython-${PBS_VERSION}+${PBS_TAG}-x86_64-unknown-linux-gnu-install_only.tar.gz"
PBS_SHA256=c2f87d4b4e8db3abddb0f116c6ccfc503d0cbdbb9ee8faacddad1b679ec12e99
# Large detectors live on the login node's local /tmp, outside the group quota (see download.sh, score_staged.sh).
export STAGE="${STAGE:-/tmp/$USER/envelope-models}"
# Home is ~1.5 GB below its quota, and pip, vLLM, Triton and torch.compile all cache under ~ by default.
# Keep every cache inside ENVELOPE_ROOT so nothing spills into home.
export XDG_CACHE_HOME="$ENVELOPE_ROOT/cache"
export VLLM_CACHE_ROOT="$ENVELOPE_ROOT/cache/vllm"
export TRITON_CACHE_DIR="$ENVELOPE_ROOT/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$ENVELOPE_ROOT/cache/inductor"
# FlashInfer keeps its kernel cache under $FLASHINFER_WORKSPACE_BASE/.cache/flashinfer (flashinfer/jit/env.py @v0.6.8.post1).
export FLASHINFER_WORKSPACE_BASE="$ENVELOPE_ROOT/cache"
# hf download --local-dir writes the files once; a Xet chunk cache would hold a second copy. 0 disables it.
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0

QWEN_REPO=Qwen/Qwen3.8-27B-FP8
QWEN_REV=c3a462cc3d38cf351f3b26cbd763469eeb74ef81
IDEALENS_REPO=rishanthrajendhran/IdeaLens
IDEALENS_REV=bade04d48488f0034515daec541dd3cf649c5362
PROSELENS_REPO=rishanthrajendhran/ProseLens
PROSELENS_REV=b1f0a1cb9b3fd08022f6b78cc40f4d59af591df9
EMBED_REPO=Qwen/Qwen3-Embedding-0.6B          # E1 content preservation (prereg. D16)
EMBED_REV=97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3

activate() {
  if [ -f "$VENV_TAR" ] && { [ ! -f "$VENV/.ready" ] || [ "$VENV_TAR" -nt "$VENV/.ready" ]; }; then
    mkdir -p "$(dirname "$VENV")"
    (
      flock 9   # two jobs on one node must not unpack over each other
      if [ ! -f "$VENV/.ready" ] || [ "$VENV_TAR" -nt "$VENV/.ready" ]; then
        echo "   unpacking venv $VENV_TAR ($(du -h "$VENV_TAR" | cut -f1)) -> $VENV on $(hostname -s)"
        t0=$(date +%s)
        rm -rf "$VENV" "$PYROOT" && tar -C / -xf "$VENV_TAR" && touch "$VENV/.ready"
        echo "   unpacked in $(( $(date +%s) - t0 ))s"
      fi
    ) 9>"$(dirname "$VENV")/.unpack.lock"
  fi
  [ -x "$VENV/bin/python" ] || { echo "no venv at $VENV and no $VENV_TAR: run slurm/setup.sh first"; exit 1; }
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
}
