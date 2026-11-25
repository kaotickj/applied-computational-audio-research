
import sys
import json
import wave
import torch
import numpy as np

from pathlib import Path
from qwen_asr import Qwen3ForcedAligner

torch.set_num_threads(4)

model, wav, text, output = sys.argv[1:]

with wave.open(wav, "rb") as f:
    assert f.getframerate() == 16000
    assert f.getnchannels() == 1
    audio = np.frombuffer(
        f.readframes(f.getnframes()),
        dtype=np.int16
    ).astype(np.float32) / 32768.0

aligner = Qwen3ForcedAligner.from_pretrained(
    model,
    dtype=torch.float32,
    device_map="cpu",
    local_files_only=True
)

result = aligner.align(
    audio=(audio, 16000),
    text=Path(text).read_text(),
    language="English"
)[0]

Path(output).write_text(json.dumps([
    {
        "text": item.text,
        "start": float(item.start_time),
        "end": float(item.end_time)
    }
    for item in result
], indent=2))
