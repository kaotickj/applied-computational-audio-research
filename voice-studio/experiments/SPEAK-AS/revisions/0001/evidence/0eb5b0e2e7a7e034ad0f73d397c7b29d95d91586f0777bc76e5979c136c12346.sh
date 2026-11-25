#!/bin/bash
set -euo pipefail
B=/home/kaotickj/Documents/Codex/2026-11-11/seed-voice-trials
export PIP_CACHE_DIR="$B/cache/pip" HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$B/wheels"
W="$B/wheels/torch-2.10.0+rocm7.1-cp311-cp311-manylinux_2_28_x86_64.whl"
if [ ! -f "$W" ]; then cp /tmp/pip-unpack-gzghgvud/torch-2.10.0+rocm7.1-cp311-cp311-manylinux_2_28_x86_64.whl "$W"; fi
curl --fail --location --continue-at - --retry 3 'https://download-r2.pytorch.org/whl/rocm7.1/torch-2.10.0%2Brocm7.1-cp311-cp311-manylinux_2_28_x86_64.whl' -o "$W"
echo "958298b19aceed29a9f3579ef19859c6fa6b7d2a527a67160d8ad5c52e8860e1  $W" | sha256sum -c -
"$B/.venv/bin/python" -m pip install "$W" torchaudio==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/rocm7.1
"$B/.venv/bin/python" -m pip install 'accelerate' 'scipy==1.13.1' 'librosa==0.10.2' 'huggingface-hub==0.36.2' 'munch==4.0.0' 'einops==0.8.0' 'descript-audio-codec==1.0.0' 'pydub==0.25.1' 'soundfile==0.12.1' 'transformers==4.46.3' 'numpy==1.26.4' 'hydra-core==1.3.2' pyyaml python-dotenv matplotlib
"$B/.venv/bin/python" -m pip check
"$B/.venv/bin/python" -m pip freeze > "$B/installed-requirements.txt"
echo INSTALL_COMPLETE
