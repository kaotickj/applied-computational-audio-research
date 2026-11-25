"""Save exact converted audio and a matching snapshot without overwriting files."""
import hashlib
import json
import os
from pathlib import Path


def _copy_and_digest(original, output) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: original.read(1 << 20), b''):
        output.write(chunk)
        digest.update(chunk)
    return digest.hexdigest()


def save_recording(source: Path, target: Path, metadata: dict) -> Path:
    source, target = Path(source), Path(target)
    sidecar = target.with_suffix('.json')
    if not source.is_file():
        raise FileNotFoundError('Converted WAV is no longer available')
    if target.exists() or sidecar.exists():
        raise FileExistsError('WAV or matching JSON already exists; choose another filename')
    target.parent.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        # Reserve both paths exclusively. The matching JSON includes the digest
        # of exactly the WAV bytes written, even if the source path later changes.
        fd = os.open(sidecar, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        created.append(sidecar)
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            with source.open('rb') as original, target.open('xb') as output:
                created.append(target)
                digest = _copy_and_digest(original, output)
            json.dump(dict(metadata, output_sha256=digest), stream, indent=2, ensure_ascii=False)
    except Exception:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise
    return target
