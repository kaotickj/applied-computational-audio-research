import hashlib
import itertools
import json
import sys
import wave
from pathlib import Path

import numpy as np

out = Path(sys.argv[1])
sr = 44100
fixtures = out/"fixtures"
fixtures.mkdir()

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def vowel(duration, formants, stepped=False):
    n = round(duration*sr)
    t = np.arange(n)/sr

    if stepped:
        pitches = np.array([180., 220., 260., 220.])
        index = np.minimum(
            np.arange(n)*4//n, 3
        )
        f0 = pitches[index]
    else:
        f0 = np.full(n, 220.)

    phase = 2*np.pi*np.cumsum(f0)/sr
    signal = np.zeros(n)

    for h in range(1, 41):
        frequency = h*f0

        amplitude = sum(
            np.exp(-.5*((frequency-f)/bw)**2)
            for f, bw in formants
        )/h

        signal += amplitude*np.sin(h*phase)

    fade = min(round(.01*sr), n//2)
    envelope = np.ones(n)
    envelope[:fade] = np.linspace(0, 1, fade)
    envelope[-fade:] = np.linspace(1, 0, fade)

    signal *= envelope
    signal *= .65/max(np.abs(signal))

    return signal

records = []

for index, (duration, pitch, gap) in enumerate(
    itertools.product(
        [.5, 1., 2., 4., 8.],
        ["constant", "stepped"],
        [0., .25]
    ),
    start=1
):
    prefix = np.zeros(sr//2)
    suffix = np.zeros(sr//2)

    first = vowel(
        duration,
        [(730,90),(1090,120),(2440,180)],
        stepped=(pitch=="stepped")
    )

    second = vowel(
        .75,
        [(270,80),(2290,130),(3010,180)]
    )

    silence = np.zeros(round(gap*sr))

    audio = np.concatenate([
        prefix, first, silence, second, suffix
    ])

    pcm = np.round(audio*32767).astype("<i2")

    name = f"sustain-{index:02d}"
    path = fixtures/(name+".wav")

    with wave.open(str(path),"wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())

    a = len(prefix)
    b = a+len(first)
    c = b+len(silence)
    d = c+len(second)

    reference = {
        "fixture": name,
        "sample_rate": sr,
        "duration_samples": len(pcm),
        "synthetic": True,
        "pitch_condition": pitch,
        "sustain_seconds": duration,
        "gap_seconds": gap,
        "audio_sha256": sha(path),
        "segments": [
            {
                "text": "ah",
                "phoneme": "aa",
                "start_sample": a,
                "end_sample": b
            },
            {
                "text": "ee",
                "phoneme": "iy",
                "start_sample": c,
                "end_sample": d
            }
        ]
    }

    ref = fixtures/(name+".json")
    ref.write_text(json.dumps(reference,indent=2)+"\n")

    reference["reference_sha256"] = sha(ref)
    records.append(reference)

    print(
        name, duration, pitch, gap,
        "seconds", flush=True
    )

assert len(records)==20
assert len({r["audio_sha256"] for r in records})==20

report = {
    "experiment":"GNB-SING-02",
    "fixture_count":len(records),
    "segment_count":40,
    "generator_sha256":sha(Path(__file__)),
    "numpy_version":np.__version__,
    "sample_rate":sr,
    "new_inference":False,
    "gpu_used":False,
    "natural_singing":False,
    "reference_type":"construction-defined sample intervals",
    "fixtures":records,
    "limitations":[
        "Artificial harmonic formant signals.",
        "Segment placement is exact by construction.",
        "Not independent natural singing boundary evidence.",
        "Not a lexical recognition benchmark."
    ]
}

(out/"results.json").write_text(
    json.dumps(report,indent=2)+"\n"
)

(out/"status.json").write_text(
    '{"scientific_status":"executed"}\n'
)

print("Generated and fingerprinted 20 fixtures.")
