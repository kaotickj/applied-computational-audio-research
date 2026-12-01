import os
import json
import random
import hashlib
import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parent
OLD = Path(os.environ["OLD"])

spec = json.loads(
    (OUT / "spec.json").read_text()
)

conditions = spec["public_context"]["conditions"]

rng = random.SystemRandom()

pairs = []

for seed in (41004, 41005, 41006):
    pair = [
        c for c in conditions
        if c["seed"] == seed
    ]

    assert len(pair) == 2

    rng.shuffle(pair)
    pairs.append(pair)

rng.shuffle(pairs)

mapping = {
    str(i): {
        "A": pair[0]["id"],
        "B": pair[1]["id"]
    }
    for i, pair in enumerate(pairs, 1)
}

results = {
    "experiment": "MS-BARK-05-LISTEN",
    "revision": 2,
    "status": "started",
    "pairs": [],
    "new_generations": 0
}

def save(name, data):
    path = OUT / name
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, indent=2) + "\n"
    )
    temp.replace(path)

save("private-mapping.json", mapping)
save("results.json", results)

tty_path = os.environ["LISTEN_TTY"]

tty_reader = None
tty_writer = None

def say(text):
    tty_writer.write(text + "\n")
    tty_writer.flush()

def ask(prompt, allowed):
    while True:
        tty_writer.write(prompt + " ")
        tty_writer.flush()

        value = tty_reader.readline()

        if not value:
            raise EOFError("Assessment interrupted")

        value = value.strip().lower()

        if value in allowed:
            return value

        say("Valid responses: " + ", ".join(allowed))

def play(condition, label):
    path = (
        OLD / "private-audio"
        / (condition["id"] + ".wav")
    )

    with path.open("rb") as f:
        digest = hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

    assert digest == condition["wav_sha256"]

    gain = min(
        0.05 / condition["rms"],
        0.90 / max(condition["peak"], 1e-12)
    )

    say(f"\nPlaying sample {label}")

    subprocess.run([
        "ffplay",
        "-nodisp",
        "-autoexit",
        "-nostats",
        "-loglevel", "quiet",
        "-af", f"volume={gain:.10f}",
        str(path)
    ], stdin=subprocess.DEVNULL, check=True)

def assess(label):
    say(f"\n=== Rate sample {label} ===")
    say("Quality scale: 1 = poor, 5 = excellent")

    return {
        "quality": int(ask(
            "Overall quality [1-5]:",
            ["1", "2", "3", "4", "5"]
        )),
        "clarity": int(ask(
            "Clarity / absence of coarseness [1-5]:",
            ["1", "2", "3", "4", "5"]
        )),
        "naturalness": int(ask(
            "Naturalness [1-5]:",
            ["1", "2", "3", "4", "5"]
        )),
        "mode": ask(
            "Performance [sung/spoken/mixed/noise/other]:",
            ["sung", "spoken", "mixed", "noise", "other"]
        ),
        "lyrics_complete": ask(
            "Lyrics complete [yes/no/uncertain]:",
            ["yes", "no", "uncertain"]
        ),
        "production_ready": ask(
            "Production ready [yes/no]:",
            ["yes", "no"]
        )
    }

try:
    tty_reader = os.fdopen(
        os.open(
            tty_path,
            os.O_RDONLY | os.O_NOCTTY
        ),
        "r"
    )

    tty_writer = os.fdopen(
        os.open(
            tty_path,
            os.O_WRONLY | os.O_NOCTTY
        ),
        "w",
        buffering=1
    )

    say("=== CONCEALED-LABEL LISTENING ===")
    say("Three pairs; configuration identities hidden.")
    say("Expected lyrics:")
    say("I left my troubles by the river,")
    say("let the midnight carry them away.")

    for number, pair in enumerate(pairs, 1):
        say(f"\n=== PAIR {number} OF 3 ===")

        row = {
            "pair": number,
            "scores": {}
        }

        results["pairs"].append(row)
        save("results.json", results)

        for label, condition in zip(("A", "B"), pair):
            play(condition, label)

            while ask(
                "Replay? [yes/no]:",
                ["yes", "no"]
            ) == "yes":
                play(condition, label)

            row["scores"][label] = assess(label)
            save("results.json", results)

        row["preference"] = ask(
            "\nPreferred sample [a/b/tie/neither]:",
            ["a", "b", "tie", "neither"]
        )

        save("results.json", results)

    # Reveal identities only after all scores are committed.
    results["mapping"] = mapping

    counts = {
        "default": 0,
        "preferred": 0,
        "tie": 0,
        "neither": 0
    }

    for row in results["pairs"]:
        choice = row["preference"]

        if choice in ("tie", "neither"):
            counts[choice] += 1
        else:
            identity = mapping[str(row["pair"])][
                choice.upper()
            ]
            counts[identity.split("-")[0]] += 1

    results["preference_counts"] = counts
    results["status"] = "executed"

    save("results.json", results)
    save("status.json", {
        "scientific_status": "executed"
    })

    say("\n=== CONFIGURATIONS REVEALED ===")
    say(json.dumps(results, indent=2))

except BaseException:
    results["status"] = "incomplete"
    save("results.json", results)
    save("status.json", {
        "scientific_status": "incomplete"
    })
    raise

finally:
    if tty_reader is not None:
        tty_reader.close()

    if tty_writer is not None:
        tty_writer.close()
