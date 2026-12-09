#!/bin/bash
# Build this project's own venv (preregistration §7: nothing shared with other projects). Login node, ~15-25 min,
# mostly downloading torch and vLLM wheels. "Stuck" = no new pip line for more than 10 minutes.
#   export ENVELOPE_ROOT=...   then   bash slurm/setup.sh 2>&1 | tee setup.log
set -euo pipefail
source "$(dirname "$0")/common.sh"
mkdir -p "$ENVELOPE_ROOT"

echo "== [1/6] python interpreter: standalone CPython $PBS_VERSION -> $PYROOT"
# Zaratan's /usr/bin/python3.11 has no Python.h (RHEL ships it in python3.11-devel, not installed), and Triton compiles
# a C launcher when vLLM imports Qwen3.8's linear-attention kernels: job 24385765 died on "Python.h: No such file".
# python-build-standalone ships its headers; this exact build already ran vLLM on these GPU nodes.
if [ ! -x "$PYROOT/bin/python3.12" ]; then
  TGZ="/tmp/$USER/$PBS_FILE"
  mkdir -p "/tmp/$USER" "$(dirname "$PYROOT")"
  curl -sfL -o "$TGZ" "https://github.com/astral-sh/python-build-standalone/releases/download/$PBS_TAG/${PBS_FILE//+/%2B}"
  echo "$PBS_SHA256  $TGZ" | sha256sum -c -        # aborts on mismatch
  rm -rf "$PYROOT.part" && mkdir -p "$PYROOT.part"
  tar -xzf "$TGZ" -C "$PYROOT.part" && mv "$PYROOT.part/python" "$PYROOT" && rm -rf "$PYROOT.part" "$TGZ"
fi
"$PYROOT/bin/python3.12" - <<'EOF'
import os, sys, sysconfig
inc = sysconfig.get_paths()["include"]
assert os.path.exists(os.path.join(inc, "Python.h")), f"Python.h missing in {inc}"
print("   python", sys.version.split()[0], "| Python.h in", inc)
EOF

echo "== [2/6] venv at $VENV (login-node /tmp: fast local disk)"
if [ -x "$VENV/bin/python" ] && [ "$(readlink -f "$VENV/bin/python")" != "$(readlink -f "$PYROOT/bin/python3.12")" ]; then
  echo "   existing venv uses another interpreter; rebuilding"; rm -rf "$VENV"
fi
mkdir -p "$(dirname "$VENV")"
[ -d "$VENV" ] || "$PYROOT/bin/python3.12" -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade "pip==25.3" >/dev/null

echo "== [3/6] pinned requirements (the long step)"
# --no-cache-dir: a wheel cache would add ~5 GB of duplicate torch/CUDA wheels to the quota
python -m pip install --no-cache-dir -r "$ENVELOPE_REPO/requirements.txt"

echo "== [4/6] this package"
python -m pip install -e "$ENVELOPE_REPO" --no-deps

echo "== [5/6] check"
python - <<'EOF'
import importlib.metadata as m
for p in ["idealens", "vllm", "torch", "transformers", "xgrammar", "openai", "huggingface_hub"]:
    print(f"   {p:16s} {m.version(p)}")
import envelope, idealens
print("   envelope", envelope.__version__, "| idealens prompts seed", __import__("idealens.prompts").prompts.SEED)
EOF
python -m pytest -q "$ENVELOPE_REPO/tests"

echo "== [6/6] saving the interpreter and venv as one file on scratch: $VENV_TAR (jobs unpack it to their node's /tmp)"
t0=$(date +%s)
tar -C / -cf "$VENV_TAR.part" "${PYROOT#/}" "${VENV#/}" && mv "$VENV_TAR.part" "$VENV_TAR"
touch "$VENV/.ready"
echo "   $(du -h "$VENV_TAR" | cut -f1) written in $(( $(date +%s) - t0 ))s"
echo "setup done"
