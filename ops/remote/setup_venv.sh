#!/bin/bash
# In the GPU job: create or upgrade the venv of ~/fp/serve/CONFIG.env (VENV, ENGINE, ENGINE_SPEC, e.g.
# ENGINE_SPEC="vllm==0.x.y"). Uses uv when present, else pip. Ends with "setup finished".
set -euo pipefail
c=${1:?usage: setup_venv.sh CONFIG}
set -a; . "$HOME/fp/serve/$c.env"; set +a
echo "node $(hostname), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<none>}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
PY=${PYTHON:-python3.12}; command -v "$PY" >/dev/null || PY=python3
if command -v uv >/dev/null; then
  [ -x "$VENV/bin/python" ] || uv venv --python "$PY" "$VENV"
  uv pip install --python "$VENV/bin/python" $ENGINE_SPEC
else
  [ -x "$VENV/bin/python" ] || "$PY" -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install $ENGINE_SPEC
fi
"$VENV/bin/python" -c "import importlib, sys; m=importlib.import_module(sys.argv[1]); print(sys.argv[1], m.__version__)" "$ENGINE"
echo "setup finished"
