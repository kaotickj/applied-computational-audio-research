import os
import sys
import json
import hashlib
import subprocess
import re
import shutil
import traceback
from pathlib import Path
from datetime import datetime, timezone

work = Path(sys.argv[1])
home = Path.home()
historical = home / "Documents/Codex/2026-11-22"

def now():
    return datetime.now(timezone.utc).isoformat()

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def save(name, data):
    (work / name).write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )

assignment = {
    "assignment": "MS-01",
    "title": "Retrospective acoustic diagnostics",
    "started_at": now(),
    "academic_baseline":
        "44d7787b97f5983278a5c5249d162d0d1c2dc915",
    "historical_evidence_commit":
        "afbd08ae01c7b12fb8fe4f1967168e977e8a47a4",
    "application_import_baseline":
        "bc45eac834cd5f1b3d697d6a668c288a27317d81",
    "original_experimental_revision": "unestablished",
    "scope": "CPU-only read-only analysis of five historical WAVs",
    "gpu_requested": False,
    "new_generation": False,
    "publication": "withheld_pending_authorization"
}

save("assignment.json", assignment)

try:
    import numpy as np

    assert shutil.which("ffmpeg"), "FFmpeg unavailable"
    assert shutil.which("ffprobe"), "FFprobe unavailable"

    specs = [
        (
            "memphis-ace",
            "minimax-ace-ab/ace/request00.wav",
            "cbb81cd35784ff5340002e54ed5593ce45d952e518e94a9f593ce33ee857ae81",
            66
        ),
        (
            "memphis-minimax",
            "minimax-ace-ab/minimax/memphis-bus-ticket.wav",
            "32e657176f21723ed6cb852c83172b7bff5cb15fc1f27046242f4dd35d73f5d9",
            66
        ),
        (
            "radio-ace",
            "sax-minimax-ace-ab/ace/request00.wav",
            "52885ff29e7dc2f79ebefb3f9b0b8a763b2d99b4aaa6415f65931aa8d228bc5f",
            19
        ),
        (
            "radio-minimax",
            "sax-minimax-ace-ab/minimax/leave-the-radio-on.wav",
            "387a37040df7f3c94ab31fb118bb7835b4f36726eb8efe1863221696b7a1ff2d",
            19
        ),
        (
            "radio-minimax-retry",
            "sax-minimax-retry/minimax/leave-the-radio-on.wav",
            "44ef3f06753284b0e6f1e42bd83b4bc6519f1ed60817402a470dc975ad494743",
            19
        )
    ]

    # Validate every original before beginning analysis.
    for name, relative, expected, prefix in specs:
        path = historical / relative
        assert path.is_file(), str(path)
        assert sha(path) == expected, f"Hash mismatch: {name}"

    save("environment.json", {
        "python": sys.version,
        "numpy": np.__version__,
        "ffmpeg": subprocess.check_output(
            ["ffmpeg", "-version"], text=True
        ).splitlines()[0],
        "analysis_script_sha256": sha(Path(__file__))
    })

    def db(value):
        return float(20 * np.log10(max(float(value), 1e-12)))

    def rms(x):
        return float(np.sqrt(np.mean(np.square(x))))

    def ratio_db(a, b):
        return float(
            10 * np.log10(max(a, 1e-24) / max(b, 1e-24))
        )

    def spectral(x, sr):
        n = 4096
        hop = 2048
        window = np.hanning(n)
        freq = np.fft.rfftfreq(n, 1/sr)

        accumulated = np.zeros(len(freq))
        frames = 0

        for start in range(0, len(x)-n+1, hop):
            frame = x[start:start+n]
            power = np.abs(
                np.fft.rfft(
                    frame * window[:, None], axis=0
                )
            ) ** 2

            accumulated += power.mean(axis=1)
            frames += 1

        assert frames > 0

        audible = (freq >= 20) & (freq < 20000)
        total = float(accumulated[audible].sum())
        assert total > 0

        bands = [
            (20, 80),
            (80, 250),
            (250, 500),
            (500, 2000),
            (2000, 4000),
            (4000, 8000),
            (8000, 12000),
            (12000, 16000),
            (16000, 20000)
        ]

        return {
            "fft_size": n,
            "hop_samples": hop,
            "frames": frames,
            "centroid_hz": float(
                np.sum(freq[audible]*accumulated[audible])/total
            ),
            "energy_percent": {
                f"{lo}-{hi}Hz": float(
                    100*accumulated[
                        (freq >= lo) & (freq < hi)
                    ].sum()/total
                )
                for lo, hi in bands
            }
        }

    def metrics(x, sr):
        assert np.isfinite(x).all()

        peak = float(np.max(np.abs(x)))
        level = rms(x)

        n = max(1, round(sr*0.05))
        usable = len(x)//n*n

        windows = x[:usable].reshape(-1, n, 2)
        levels = np.sqrt(
            np.mean(windows**2, axis=(1, 2))
        )

        levels_db = 20*np.log10(
            np.maximum(levels, 1e-12)
        )

        left, right = x[:, 0], x[:, 1]
        corr = None

        if left.std() > 0 and right.std() > 0:
            corr = float(np.corrcoef(left, right)[0, 1])

        mid = (left+right)/2
        side = (left-right)/2

        differences = np.abs(np.diff(x, axis=0))

        return {
            "duration_seconds": len(x)/sr,
            "peak_dbfs": db(peak),
            "rms_dbfs": db(level),
            "crest_factor_db": db(peak)-db(level),
            "samples_at_or_above_full_scale":
                int(np.count_nonzero(np.abs(x) >= 1)),
            "samples_at_or_above_0_999":
                int(np.count_nonzero(np.abs(x) >= 0.999)),
            "dc_offset": [
                float(v) for v in x.mean(axis=0)
            ],
            "sample_difference_p99_9": float(
                np.percentile(differences, 99.9)
            ),
            "sample_difference_p99_9_relative_to_rms":
                float(np.percentile(differences, 99.9))
                / max(level, 1e-12),
            "rms_50ms_percentiles_dbfs": {
                str(p): float(np.percentile(levels_db, p))
                for p in (5, 10, 25, 50, 75, 90, 95)
            },
            "percent_windows_below_minus_60_dbfs":
                float(100*np.mean(levels_db < -60)),
            "stereo_correlation": corr,
            "left_right_balance_db":
                db(rms(left))-db(rms(right)),
            "side_to_mid_energy_db": ratio_db(
                float(np.mean(side**2)),
                float(np.mean(mid**2))
            ),
            "first_100ms_rms_dbfs": db(
                rms(x[:round(sr*0.1)])
            ),
            "last_100ms_rms_dbfs": db(
                rms(x[-round(sr*0.1):])
            ),
            "last_500ms_rms_dbfs": db(
                rms(x[-round(sr*0.5):])
            ),
            "last_sample_absolute_max":
                float(np.max(np.abs(x[-1]))),
            "spectrum": spectral(x, sr)
        }

    def loudness(path, name):
        result = subprocess.run([
            "ffmpeg", "-nostdin", "-hide_banner",
            "-i", str(path),
            "-map", "0:a:0",
            "-af", "ebur128=peak=true",
            "-f", "null", "-"
        ], capture_output=True, text=True, timeout=120)

        (work / f"{name}-ebur128.log").write_text(
            result.stderr
        )

        assert result.returncode == 0

        summary = result.stderr.rsplit("Summary:", 1)[-1]

        def number(pattern):
            match = re.search(pattern, summary)
            return float(match.group(1)) if match else None

        measured = {
            "integrated_lufs":
                number(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS"),
            "loudness_range_lu":
                number(r"LRA:\s*(-?\d+(?:\.\d+)?)\s*LU"),
            "true_peak_dbtp":
                number(r"Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS")
        }

        assert all(v is not None for v in measured.values()), \
            f"Unparsed loudness summary: {name}"

        return measured

    results = []

    for name, relative, expected, prefix in specs:
        print("Analyzing:", name, flush=True)

        path = historical / relative

        probe = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error",
            "-select_streams", "a:0",
            "-show_streams", "-of", "json", str(path)
        ]))

        stream = probe["streams"][0]
        sr = int(stream["sample_rate"])

        assert stream["channels"] == 2

        raw = subprocess.check_output([
            "ffmpeg", "-nostdin", "-v", "error",
            "-i", str(path), "-map", "0:a:0",
            "-c:a", "pcm_f32le", "-f", "f32le", "-"
        ], timeout=120)

        x = np.frombuffer(
            raw, dtype="<f4"
        ).reshape(-1, 2).astype(np.float64)

        del raw

        assert len(x) >= prefix*sr

        result = {
            "recording": name,
            "relative_source": relative,
            "source_sha256": expected,
            "source_mtime_ns": path.stat().st_mtime_ns,
            "sample_rate": sr,
            "channels": 2,
            "full_recording": metrics(x, sr),
            "matched_prefix": metrics(x[:prefix*sr], sr),
            "full_recording_loudness": loudness(path, name)
        }

        assert sha(path) == expected

        save(name + ".json", result)
        results.append(result)

        del x

    report = {
        "assignment": "MS-01",
        "completed_at": now(),
        "status": "executed",
        "recordings_analyzed": len(results),
        "original_audio_hashes_verified": True,
        "gpu_requested": False,
        "new_inference": False,
        "records": results,
        "limitations": [
            "Exploratory retrospective sample of five recordings.",
            "Matched prefixes control duration, not musical content.",
            "Native sample rates differ between engines.",
            "Sample differences are not a distortion measurement.",
            "Spectral balance is not a perceptual quality score.",
            "No causal diagnosis or musical winner established.",
            "No new listening assessment performed."
        ],
        "academic_sync": "pending review",
        "publication": "withheld_pending_authorization"
    }

    save("acoustic-report.json", report)

    compact = []

    for row in results:
        m = row["full_recording"]
        s = row["matched_prefix"]["spectrum"]

        compact.append({
            "recording": row["recording"],
            "duration": m["duration_seconds"],
            **row["full_recording_loudness"],
            "crest_factor_db": m["crest_factor_db"],
            "stereo_correlation": m["stereo_correlation"],
            "side_mid_db": m["side_to_mid_energy_db"],
            "near_full_scale_samples":
                m["samples_at_or_above_0_999"],
            "last_100ms_rms_dbfs":
                m["last_100ms_rms_dbfs"],
            "matched_prefix_centroid_hz":
                s["centroid_hz"],
            "matched_prefix_band_energy_percent":
                s["energy_percent"],
            "sample_difference_relative_to_rms":
                m["sample_difference_p99_9_relative_to_rms"]
        })

    summary = {
        "assignment": "MS-01",
        "result": "acoustic_diagnostics_completed",
        "evidence": str(work),
        "report_sha256": sha(work / "acoustic-report.json"),
        "measurements": compact,
        "original_audio_unchanged": True,
        "academic_sync": "pending review"
    }

    save("summary.json", summary)

    print("\n=== MS-01 FINAL SUMMARY ===")
    print(json.dumps(summary, indent=2))

except BaseException:
    (work / "failure.log").write_text(traceback.format_exc())
    save("failure-summary.json", {
        "assignment": "MS-01",
        "status": "failed_or_blocked",
        "recorded_at": now(),
        "evidence": str(work),
        "academic_sync": "pending failure review"
    })
    raise
