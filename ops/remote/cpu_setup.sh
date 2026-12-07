#!/bin/bash
# On a CPU node (sbatch -p general): install uv if missing, create the engine venv of ~/fp/serve/CONFIG.env and
# download its model weights into HF_HOME. Uses no GPU hours. Ends with "cpu setup finished".
#   sbatch -p general -c 8 --mem=16G -t 2:00:00 -o ~/fp/logs/cpu_setup_%j.log ~/fp/ops/cpu_setup.sh CONFIG
set -euo pipefail
c=${1:?usage: cpu_setup.sh CONFIG}
set -a; . "$HOME/fp/serve/$c.env"; set +a
export HF_HOME=${HF_HOME:-/scratch/$USER/hf}
mkdir -p "$HF_HOME" "$(dirname "$VENV")"
if ! command -v uv >/dev/null && [ ! -x "$HOME/.local/bin/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH=$HOME/.local/bin:$PATH
echo "$(date '+%F %T') node $(hostname), uv $(uv --version)"
[ -x "$VENV/bin/python" ] || uv venv --python 3.12 "$VENV"
uv pip install --python "$VENV/bin/python" $ENGINE_SPEC
"$VENV/bin/python" -c "import importlib, sys; m=importlib.import_module(sys.argv[1]); print(sys.argv[1], m.__version__)" "$ENGINE"
echo "$(date '+%F %T') downloading $MODEL into $HF_HOME"
"$VENV/bin/hf" download "$MODEL" ${HF_DOWNLOAD_ARGS:-} --quiet >/dev/null
du -sh "$HF_HOME" | tail -1
echo "$(date '+%F %T') cpu setup finished"
