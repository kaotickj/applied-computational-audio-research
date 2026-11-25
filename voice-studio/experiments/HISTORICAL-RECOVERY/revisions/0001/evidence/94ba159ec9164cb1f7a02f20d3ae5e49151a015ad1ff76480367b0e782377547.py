"""Prepare a small QA-only Python 3.12 overlay from the existing installation.

Run using the existing broadcast venv, which already provides PyInstaller.
No installation, model acquisition or inference is performed.
"""
from pathlib import Path
import hashlib
import marshal
import sys
import zipfile
import zlib
from PyInstaller.archive.readers import CArchiveReader

HERE = Path(__file__).resolve().parent
EXE = Path('/usr/lib/plagues-voice-studio/PlaguesVoiceStudio030Experimental')
EXPECTED = '4cfa499945024a0f48776e148f6f39fcb88f4d2b09ee6b808df1aa58f3411e25'
with EXE.open('rb') as handle:
    assert hashlib.file_digest(handle, 'sha256').hexdigest() == EXPECTED
reader = CArchiveReader(str(EXE))
archive = reader.extract('PYZ.pyz')
(HERE / 'installed-host.pyz').write_bytes(archive)
for name, entry in reader.toc.items():
    if entry[-1] in ('m', 'M'):
        (HERE / (name + '.marshal')).write_bytes(reader.extract(name))
toc = dict(marshal.loads(archive[int.from_bytes(archive[8:12], 'big'):]))
with zipfile.ZipFile(HERE / 'stdlib312.zip', 'w', zipfile.ZIP_DEFLATED) as output:
    for name, (kind, offset, length) in toc.items():
        if kind not in (0, 1) or name.split('.')[0] not in sys.stdlib_module_names:
            continue
        raw = zlib.decompress(archive[offset:offset + length])
        filename = name.replace('.', '/') + ('/__init__.pyc' if kind == 1 else '.pyc')
        output.writestr(filename, archive[4:8] + b'\x00' * 12 + raw)
    output.writestr('struct.pyc', archive[4:8] + b'\x00' * 12 + reader.extract('struct'))
print('Prepared QA-only Python 3.12 modules from the unchanged installed host.')
