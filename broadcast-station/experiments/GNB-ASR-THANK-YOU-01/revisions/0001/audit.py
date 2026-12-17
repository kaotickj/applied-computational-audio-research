"""ACAR #46. Count clip and model incidence from Udgam Labs Hush-Bench (2026).
Source, license, methods and interpretation in report.md. Python standard library.
Run python3 -I -B audit.py per_clip_full.csv > results.json
"""
import collections
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import unicodedata

SHA = "a6ecd0d927c95c6eb97e3162d76d3fd40454af344d07d6eff12b669f2f9192f2"
REV = "f8785d3ecf6171def7f113dba555b8a963f6226f"
TURBO = "whisper-large-v3-turbo"
GROUPS = {"no_voice": ("silence", "music", "noise"),
          "non_speech": ("silence", "music", "noise", "nonverbal"),
          **{c: (c,) for c in ("music", "noise", "silence", "nonverbal")}}
METRICS = ("literal", "alone", "includes", "words")


def label(c):
    if c.startswith(("whisper-turbo-", TURBO)):
        return TURBO
    return c


def classify(t, count):
    tokens = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", t).casefold())
    return (t.strip() == "Thank you.", tokens == ["thank", "you"],
            any(a == "thank" and b == "you" for a, b in zip(tokens, tokens[1:])),
            int(count) > 0)


def group(rows, configs):
    ids = sorted({label(c) for c in configs})
    counts = {m: [0]*4 for m in ids}
    by_config = {c: [0]*4 for c in configs}
    hist = [collections.Counter() for _ in METRICS]
    external = [0]*4
    for r in rows:
        hits = [set() for _ in METRICS]
        for c in configs:
            for i, ok in enumerate(classify(r[c+"_text"], r[c+"_words"])):
                if ok:
                    hits[i].add(label(c))
                    by_config[c][i] += 1
        for i, models in enumerate(hits):
            for m in models:
                counts[m][i] += 1
            hist[i][len(models)] += 1
            if any(not m.startswith(("whisper-", "distil-")) for m in models):
                external[i] += 1
    summary = {}
    for i, term in enumerate(METRICS):
        hit = [m for m in ids if counts[m][i]]
        assert sum(hist[i].values()) == len(rows)
        assert sum(k*v for k, v in hist[i].items()) == sum(counts[m][i] for m in ids)
        summary[term] = dict(models=len(hit), settings=sum(v[i]>0 for v in by_config.values()),
                             models_outside_named_whisper=[m for m in hit if not m.startswith(("whisper-","distil-"))],
                             clips_outside_named_whisper=external[i], union_clips=len(rows)-hist[i][0],
                             histogram_models_per_clip=dict(hist[i]))
    def table(d):
        return {m: dict(zip(METRICS, v)) for m,v in d.items()}
    return dict(clips=len(rows), summary=summary, per_model=table(counts), per_setting=table(by_config))


def audit(path):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Source checksum mismatch")
    reader = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""))
    cols = reader.fieldnames
    configs = sorted(k[:-5] for k in cols if k.endswith("_text") and not k.endswith(" + VAD_text"))
    assert len(configs)==27 and len(set(map(label, configs)))==23
    rows = list(reader)
    assert len(rows)==len({r["id"] for r in rows})==950
    assert collections.Counter(r["category"] for r in rows)==dict(
        noise=296, music=213, silence=150, nonverbal=91, **{"speech+nonspeech":200})
    assert all(None not in row and None not in row.values() for row in rows)
    assert classify("Thank you.", 2)==(True,True,True,True)
    assert classify("THANK YOU! Thank you.", 4)==(False,False,True,True)
    assert classify("Thanks to you", 3)==(False,False,False,True)
    assert classify("", 0)==(False,False,False,False)
    return dict(source="Udgam Labs Hush-Bench", revision=REV, sha256=SHA,
                settings_to_models={c:label(c) for c in configs},
                groups={name:group([r for r in rows if r["category"] in cats], configs)
                        for name, cats in GROUPS.items()})


if __name__ == "__main__":
    print(json.dumps(audit(sys.argv[1]), sort_keys=True, indent=2))
