#!/usr/bin/env bash
# One-time setup on a GPU host with persistent storage mounted at /workspace (override via WS=...).
# Everything persistent (venv, HF cache, models, data, runs) lives under $WS, so new shells only
# need `source scripts/env.sh`.
set -euo pipefail

WS=${WS:-/workspace}
REPO=$(cd "$(dirname "$0")/.." && pwd)

apt-get update -qq && apt-get install -y -qq ffmpeg git-lfs tmux htop > /dev/null || true

python3 -m venv --system-site-packages "$WS/venv"
source "$WS/venv/bin/activate"
python -m pip install -q --upgrade pip wheel

# Blackwell (RTX PRO 6000, B200) needs CUDA 12.8+ wheels; vLLM pins its own torch, so install it first.
python -m pip install -q "vllm>=0.10.1"
python - << 'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
assert torch.cuda.is_available(), "CUDA not available"
x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
print("matmul ok", (x @ x).float().abs().mean().item())
PY
python -m pip install -q -r "$REPO/requirements.txt"
python -m pip install -q -e "$REPO" 2>/dev/null || true

cat > "$REPO/scripts/env.sh" << EOF
export WS=$WS
export HF_HOME=$WS/hf
export HF_XET_HIGH_PERFORMANCE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$REPO:\${PYTHONPATH:-}
source $WS/venv/bin/activate
EOF
# Official VBench (r3video.eval.quality) in its own venv: it pins transformers==4.33 and numpy<2, and its CLIP
# import needs pkg_resources from an old setuptools.
if [ ! -x "$WS/venv_vbench/bin/python" ]; then
  uv venv -p /usr/bin/python3.10 "$WS/venv_vbench"
  VIRTUAL_ENV="$WS/venv_vbench" uv pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
  VIRTUAL_ENV="$WS/venv_vbench" uv pip install vbench==0.1.5 "numpy<2" setuptools==69.5.1
fi
echo "setup done. Run: source $REPO/scripts/env.sh"
