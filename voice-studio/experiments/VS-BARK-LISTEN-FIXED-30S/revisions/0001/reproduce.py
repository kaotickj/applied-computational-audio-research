"""ACAR #42 paired fixed-history listening pilot. Original manuscript and runner prepared with Codex."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time
import sys
import wave

TEXT = """I heard three knocks just as the last ferry pulled away. The waiting room was empty.
Then a small voice behind the ticket window said, “Please tell me you kept the light on.”
My hand stopped on the switch. “I did,” I said, a little louder than I meant to.
Outside, a lantern rose above the fog. For the first time that evening, I could see the way home."""
SOURCE = "36cfff89302ceb15ee0df3334595a645714080d2"
MODEL = "70a8a7d34168586dc5d028fa9666aceade177992"
CHECKSUM = "a04a28ec278c0ebaf6e7fe014b6843b00cc545e41b1dd8bc4c62e8d430e5512c"
SEED = 420301
HISTORY_SHA = "a43db1bb4844ed898bda3614243e6549cddca20081532a02094b4b70e188bf1d"
BASELINE_SHA = "ae77af8e07521d9a9f92493b0d4a20144c854ed9a2d3ba262a02b6d46263d3ca"

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)

def load_plan(checkpoint, source, history_path):
    import numpy as np
    if sha(history_path) != HISTORY_SHA:
        raise ValueError("Fixed synthetic history checksum mismatch")
    with np.load(history_path, allow_pickle=False) as archive:
        history = {name: archive[name].copy() for name in archive.files}
    shapes = dict(semantic_prompt=(294,), coarse_prompt=(2, 441), fine_prompt=(8, 441))
    if set(history) != set(shapes) or any(history[k].shape != shape or history[k].dtype != np.int64
                                          for k, shape in shapes.items()):
        raise ValueError("Unexpected fixed history structure")
    from transformers import BarkProcessor
    sys.path.insert(0, str(source / "src"))
    from chatterbox_studio.bark_planning import plan_bark_narration
    processor = BarkProcessor.from_pretrained(str(checkpoint), local_files_only=True,
                                               speaker_embeddings_dict_path=None)
    steps = plan_bark_narration(TEXT, processor.tokenizer)
    speeches = [s.text for s in steps if s.kind == "speech"]
    if speeches != TEXT.splitlines() or [s.pause_ms for s in steps if s.kind == "pause"] != [180]*3:
        raise RuntimeError("Frozen four-segment plan changed")
    inputs, counts = [], []
    for speech in speeches:
        ids = processor.tokenizer.encode(speech, add_special_tokens=False, truncation=False)
        batch = processor(speech, voice_preset=history, return_tensors="pt")
        supplied = batch.pop("history_prompt")
        if set(supplied) != set(history) or any(not np.array_equal(supplied[k].numpy(), a)
                                               for k, a in history.items()):
            raise ValueError("Processor changed the fixed history arrays")
        # Keep history separate during device transfer, as in MS-BARK-08.

        n = len(ids)
        if not 0 < n <= 256 or batch.input_ids.shape != (1, 256) or int(batch.attention_mask.sum()) != n or batch.input_ids[0][batch.attention_mask[0].bool()].tolist() != ids:
            raise ValueError("Processor input failed untruncated token check")
        inputs.append((batch, supplied))
        counts.append(n)
    if counts != [20, 21, 24, 24]:
        raise ValueError("Token counts differ from the frozen comparator")
    return steps, inputs, counts

def run(checkpoint, source, history_path, out):
    import torch
    import transformers
    from transformers import BarkModel
    from chatterbox_studio.audio_assembly import write_narration_wav
    if torch.__version__ != "2.10.0+rocm7.1" or transformers.__version__ != "4.57.3" or not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("Expected the recorded ROCm Bark runtime")
    steps, inputs, counts = load_plan(checkpoint, source, history_path)
    manifest = json.loads((checkpoint / "source-manifest.json").read_text())
    if sha(checkpoint / "source-manifest.json") != CHECKSUM or manifest["revision"] != MODEL:
        raise ValueError("Model manifest changed")
    for name, meta in manifest["files"].items():
        if sha(checkpoint / name) != meta["sha256"]:
            raise ValueError("Model inventory mismatch: " + name)
    model = BarkModel.from_pretrained(str(checkpoint), local_files_only=True, use_safetensors=False,
                                      weights_only=True, dtype=torch.float32).to("cuda:0").eval()
    sr = int(model.generation_config.sample_rate)
    if sr != 24000 or not all(p.device.type == "cuda" for p in model.parameters()):
        raise RuntimeError("Unexpected sample rate or device placement")
    rows = []
    result = dict(application_commit=SOURCE, model_revision=MODEL, backend="transformers.BarkModel",
                  torch=torch.__version__, transformers=transformers.__version__, hip=torch.version.hip,
                  gpu=torch.cuda.get_device_name(0), history="fixed", history_sha256=HISTORY_SHA, baseline_wav_sha256=BASELINE_SHA, seed=SEED, sample_rate=sr,
                  manuscript_sha256=hashlib.sha256(TEXT.encode()).hexdigest(), segments=rows)
    started = time.monotonic()
    def generate(text):
        i = len(rows)
        if text != TEXT.splitlines()[i]:
            raise RuntimeError("Assembler changed chunk order")
        torch.manual_seed(SEED + i)
        torch.cuda.manual_seed_all(SEED + i)
        batch, speaker = inputs[i]
        encoded = dict(batch.to("cuda:0"))
        encoded["history_prompt"] = {k: t.to(device="cuda:0", dtype=torch.long)
                                     for k, t in speaker.items()}
        if any(not torch.equal(encoded["history_prompt"][k].cpu(), t) for k, t in speaker.items()):
            raise ValueError("History tensor transfer mismatch")
        with torch.inference_mode():
            audio = model.generate(**encoded, semantic_temperature=0.7,
                                   coarse_temperature=0.7, fine_temperature=0.5)
        samples = audio.detach().cpu().numpy()
        if samples.ndim != 2 or samples.shape[0] != 1:
            raise ValueError("Unexpected Bark audio shape")
        start = rows[-1]["end_frame"] + round(sr * 0.180) if rows else 0
        rows.append(dict(chunk=i+1, history_sha256=HISTORY_SHA, tokens=counts[i], seed=SEED+i, start_frame=start,
                         end_frame=start+samples.shape[1], start_s=start/sr,
                         end_s=(start+samples.shape[1])/sr))
        save(out / "private-progress.json", result)
        return samples[0]
    part = out / "narration.partial.wav"
    write_narration_wav(part, steps, sr, generate, print)
    with wave.open(str(part)) as wav:
        if (wav.getnframes(), wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (rows[-1]["end_frame"],1,sr,2):
            raise RuntimeError("WAV frame accounting failed")
    part.rename(out / "narration.wav")
    duration = rows[-1]["end_s"]
    elapsed = time.monotonic() - started
    result.update(duration_s=duration, synthesis_and_assembly_s=elapsed, realtime_factor=elapsed/duration,
                  peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                  worker_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  wav_sha256=sha(out / "narration.wav"), listener_review="pending")
    save(out / "results.json", result)
    (out / "listen.txt").write_text("\n".join(f'{r["start_s"]:6.2f}s  {text}' for r,text in zip(rows,TEXT.splitlines())) +
        "\nAt each join: note any clipped or repeated word, speaker change, unnatural pause, or emotional shift.\n")
    print(f"Rendered {duration:.2f}s; three join times: " + ", ".join(f'{r["start_s"]:.2f}s' for r in rows[1:]), flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check","render"])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("evidence", type=Path, nargs="?")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    sys.path.insert(0, str(args.source / "src"))
    if args.action == "check":
        steps, _, counts = load_plan(args.checkpoint, args.source, args.history)
        print("Frozen chunk token counts:", counts, " | Inter-chunk silence: 180 ms")
    else:
        run(args.checkpoint, args.source, args.history, args.evidence)
