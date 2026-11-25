#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec /home/kaotickj/git/plagues-voice-studio-linux-bethesda/.venv-linux-build/bin/python -B reader.py
