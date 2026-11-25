"""Bounded existing-runtime HIP diagnostic; no models, installs or overrides."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path('/home/kaotickj/Documents/Codex/2026-10-25/task/voice-studio-qualification-evidence/gpu-capability-20261025')
BASE.mkdir(parents=True, exist_ok=True)
receipt = {'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'runtime': '/opt/gnb-reading-voice/bin/python', 'models_loaded': False,
           'downloads': False, 'gpu_override': False}

def processes():
    rows = []
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            raw = (path / 'cmdline').read_bytes().split(b'\0')
            argv = [v.decode(errors='replace') for v in raw[:2] if v]
            if not argv:
                continue
            name = Path(argv[0]).name.lower()
            if name.startswith(('python', 'plaguesvoicestudio', 'ollama')):
                stat = (path / 'stat').read_text().split(') ', 1)[1].split()
                rows.append({'pid': int(path.name), 'args': argv, 'ticks': int(stat[11]) + int(stat[12])})
        except (OSError, ValueError, IndexError):
            continue
    return rows

def kfd_holders():
    found = []
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            for fd in (path / 'fd').iterdir():
                if os.readlink(fd) == '/dev/kfd':
                    found.append(int(path.name))
                    break
        except OSError:
            pass
    return found

before = processes()
time.sleep(1)
after = processes()
old = {r['pid']: r for r in before}
hz = os.sysconf('SC_CLK_TCK')
for r in after:
    r['cpu_percent_one_second'] = 100 * (r['ticks'] - old.get(r['pid'], r)['ticks']) / hz
receipt['process_snapshot'] = after
receipt['kfd_holders_before'] = kfd_holders()
receipt['free_bytes'] = os.statvfs(BASE).f_bavail * os.statvfs(BASE).f_frsize
receipt['mem_available_kib'] = next(int(v.split()[1]) for v in Path('/proc/meminfo').read_text().splitlines() if v.startswith('MemAvailable:'))
lock_path = Path('/run/lock/gnb-ai-gpu.lock')
busy = [r for r in after if r['cpu_percent_one_second'] >= 40 and r['pid'] != os.getpid()]
if receipt['kfd_holders_before'] or busy:
    receipt['result'] = 'skipped_compute_or_render_activity'
elif not lock_path.is_file():
    receipt['result'] = 'skipped_missing_cooperative_lock'
elif receipt['free_bytes'] < 20 * 1024**3 or receipt['mem_available_kib'] < 6 * 1024**2:
    receipt['result'] = 'skipped_resource_reserve'
else:
    # Open the existing inode without create/truncate; never replace the lock.
    with lock_path.open('r+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            receipt['result'] = 'skipped_lock_busy'
        else:
            code = '''import json, time, torch
torch.set_num_threads(2)
r = {"torch": torch.__version__, "hip": torch.version.hip, "cuda": torch.version.cuda,
     "available": torch.cuda.is_available(), "device_count": torch.cuda.device_count()}
print(json.dumps({"stage": "backend", **r}), flush=True)
if not r["available"]: raise SystemExit(2)
p = torch.cuda.get_device_properties(0)
print(json.dumps({"stage": "device", "name": p.name, "gcnArchName": getattr(p, "gcnArchName", None), "total_memory": p.total_memory}), flush=True)
t = time.monotonic()
a = torch.arange(16, device="cuda:0", dtype=torch.float32).reshape(4, 4)
b = a @ a.T
torch.cuda.synchronize()
expected = torch.arange(16, dtype=torch.float32).reshape(4, 4)
assert torch.equal(b.cpu(), expected @ expected.T)
print(json.dumps({"stage": "tiny_tensor_pass", "device": str(b.device), "elapsed_seconds": time.monotonic()-t,
                  "allocated_bytes": torch.cuda.memory_allocated(), "reserved_bytes": torch.cuda.memory_reserved()}), flush=True)
'''
            command = ['/usr/bin/timeout', '--kill-after=3s', '25s', '/usr/bin/nice', '-n', '15',
                       '/usr/sbin/runuser', '-u', 'kaotickj', '--', '/usr/bin/env',
                       '-u', 'HSA_OVERRIDE_GFX_VERSION', '-u', 'HIP_VISIBLE_DEVICES',
                       '-u', 'ROCR_VISIBLE_DEVICES', '-u', 'CUDA_VISIBLE_DEVICES',
                       'PYTHONDONTWRITEBYTECODE=1', 'HF_HUB_OFFLINE=1', 'TRANSFORMERS_OFFLINE=1',
                       'OMP_NUM_THREADS=2', 'MKL_NUM_THREADS=2',
                       '/opt/gnb-reading-voice/bin/python', '-c', code]
            started = time.monotonic()
            try:
                result = subprocess.run(command, capture_output=True, text=True, timeout=32, cwd='/tmp')
                receipt.update(result='completed', returncode=result.returncode, stdout=result.stdout[-12000:], stderr=result.stderr[-12000:])
            except subprocess.TimeoutExpired as exc:
                receipt.update(result='outer_timeout', stdout=str(exc.stdout or '')[-12000:], stderr=str(exc.stderr or '')[-12000:])
            receipt['wall_seconds'] = time.monotonic() - started
            fcntl.flock(lock, fcntl.LOCK_UN)
receipt['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
receipt['kfd_holders_after'] = kfd_holders()
(BASE / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
