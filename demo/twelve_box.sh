#!/bin/bash
# Twelve demo voice on a rented Lambda H100.
set -uo pipefail
K=$HOME/kit; LOG=$HOME/box.log
say(){ echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
say "box start: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
sudo apt-get update -qq >/dev/null 2>&1; sudo apt-get install -y -qq git ffmpeg libsndfile1 python3-venv >/dev/null 2>&1
# MOSS pins scipy==1.16.2 (Python >= 3.11); the box image has 3.10 -> a Python 3.12 venv via uv (from PyPI).
rm -f "$HOME/BOX_FAIL"
python3 -m pip install -q --user uv >> "$HOME/pip.log" 2>&1; UV=$HOME/.local/bin/uv
[ -x "$HOME/menv/bin/python" ] && "$HOME/menv/bin/python" -c "import sys; assert sys.version_info >= (3, 11)" 2>/dev/null \
  || { rm -rf "$HOME/menv"; "$UV" venv -q --python 3.12 "$HOME/menv" >> "$HOME/pip.log" 2>&1; }
[ -d "$HOME/MOSS-TTS/.git" ] || git clone -q https://github.com/OpenMOSS/MOSS-TTS.git "$HOME/MOSS-TTS"
(cd "$HOME/MOSS-TTS" && git checkout -q 934d6826) || { say CLONE_FAIL; touch "$HOME/BOX_FAIL"; exit 1; }
"$UV" pip install -q --python "$HOME/menv/bin/python" --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu128 -e "$HOME/MOSS-TTS[torch-runtime,finetune]" >> "$HOME/pip.log" 2>&1
"$UV" pip install -q --python "$HOME/menv/bin/python" soundfile numpy huggingface_hub hf_transfer pyarrow >> "$HOME/pip.log" 2>&1
DEPS=$(cd /tmp && "$HOME/menv/bin/python" -c "import torch,torchaudio,transformers,accelerate;print('deps ok',torch.__version__,torch.cuda.is_available())" 2>&1 | tail -1)
say "$DEPS"; [[ "$DEPS" == *"deps ok"*"True" ]] || { tail -15 "$HOME/pip.log" | tee -a "$LOG"; touch "$HOME/BOX_FAIL"; exit 1; }
mkdir -p "$HOME/hifi/hi_fi_tts_v0" && cp "$K"/manifests/* "$HOME/hifi/hi_fi_tts_v0/"
HF_HUB_ENABLE_HF_TRANSFER=1 "$HOME/menv/bin/python" "$K/fetch_6097.py" "$HOME/hifi/hi_fi_tts_v0" >> "$HOME/fetch.log" 2>&1 \
  || { say "FETCH_FAIL"; tail -5 "$HOME/fetch.log" | tee -a "$LOG"; touch "$HOME/BOX_FAIL"; exit 1; }
say "$(grep FETCH_SUMMARY "$HOME/fetch.log")"; rm -rf "$HOME/hfdl"
HF_HUB_ENABLE_HF_TRANSFER=1 "$HOME/menv/bin/python" "$K/twelve_box.py" >> "$LOG" 2>&1; RC=$?
say "BOX_DONE rc=$RC"; touch "$HOME/BOX_DONE"
