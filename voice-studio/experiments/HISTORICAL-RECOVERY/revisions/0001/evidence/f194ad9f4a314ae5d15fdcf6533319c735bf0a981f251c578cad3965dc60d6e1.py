#!/usr/bin/env python3
"""Reproduce the candidate's bounded software checks on this Debian host.

Example (also works after this evidence directory is moved):
  /opt/gnb-reading-voice/bin/python run_software_checks.py --project /path/to/voice-studio

No packages are installed. Existing pytest/Qt packages are imported read-only.
Speech models are fake. The FFmpeg rate test uses a real existing executable;
only its discovery function is supplied by this runner if the package is absent.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import types


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--test", action="append", dest="tests",
                        help="Run only this relative test file; may be repeated for a bounded follow-up")
    options = parser.parse_args()
    project = options.project.resolve()
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not (project / "pyproject.toml").is_file():
        parser.error("--project must point at the candidate source checkout")

    # These must precede every optional ML or Qt import. No model inference is
    # part of this suite; offline flags also guard against accidental downloads.
    for key in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        os.environ[key] = ""
    os.environ.update(QT_QPA_PLATFORM="offscreen", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    sys.dont_write_bytecode = True
    existing_packages = [
        Path("/home/kaotickj/Documents/Codex/builds/goodneighbor-broadcast-player/.venv/lib/python3.13/site-packages"),
        Path("/home/kaotickj/Documents/Codex/builds/plagues-voice-studio/plugins/dj-writer/.venv-linux-build/lib/python3.13/site-packages"),
    ]
    for directory in existing_packages:
        if not directory.is_dir():
            parser.error(f"existing read-only test packages unavailable: {directory}")
        sys.path.append(str(directory))
    sys.path.insert(0, str(project / "src"))
    ffmpeg = Path("/usr/lib/plagues-voice-studio/_internal/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2")
    discovery_shim = importlib.util.find_spec("imageio_ffmpeg") is None
    if discovery_shim:
        if not ffmpeg.is_file() or not os.access(ffmpeg, os.X_OK):
            parser.error(f"existing FFmpeg executable unavailable: {ffmpeg}")
        module = types.ModuleType("imageio_ffmpeg")
        module.get_ffmpeg_exe = lambda: str(ffmpeg)
        sys.modules["imageio_ffmpeg"] = module

    import pytest

    files = options.tests or [
        "tests/test_jobs.py", "tests/test_split.py", "tests/test_engine.py",
        "tests/test_narration_markup.py", "tests/test_export_metadata.py",
        "tests/test_narration_profiles.py", "tests/test_clear_narration_acceptance.py",
        "tests/test_narration_profile_ui.py", "tests/test_speech_check.py",
        "tests/test_script_prep.py", "tests/test_gui_wiring.py", "tests/test_ui_redesign.py",
    ]
    environment = {
        "python": sys.executable, "python_version": sys.version,
        "pytest": pytest.__version__, "project": str(project),
        "software_only": True, "speech_models": "fake only; no weights loaded",
        "gpu_devices": "hidden", "qt": "offscreen; media startup mocked only in UI fixtures",
        "real_playback_tested": False, "real_model_quality_tested": False,
        "imageio_ffmpeg_discovery_shim": discovery_shim,
        "real_ffmpeg_executable": str(ffmpeg),
        "read_only_package_sources": [str(path) for path in existing_packages],
        "tests": files,
    }
    (output / "independent-environment.json").write_text(json.dumps(environment, indent=2))

    class Tee:
        def __init__(self, original, log):
            self.original, self.log = original, log

        def write(self, value):
            self.original.write(value)
            self.log.write(value)
            return len(value)

        def flush(self):
            self.original.flush()
            self.log.flush()

        def isatty(self):
            return False

    os.chdir(project)
    with (output / "independent-software.log").open("w") as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            print("Software-only candidate checks; no speech weights, downloads, or GPU inference.")
            print("FFmpeg discovery-only runner shim:", discovery_shim)
            status = pytest.main(["-q", f"--junitxml={output / 'independent-final.xml'}", *files])
    environment["pytest_exit_code"] = int(status)
    (output / "independent-environment.json").write_text(json.dumps(environment, indent=2))
    return int(status)


if __name__ == "__main__":
    raise SystemExit(main())
