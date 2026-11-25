"""One offline RC3 freeze/DEB qualification; preserves installed app and old builds."""
from datetime import datetime, timezone
import hashlib
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import time
import tomllib

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
PROJECT = TASK / 'voice-studio-qualification'
PYTHON = PROJECT / '.venv-linux-build/bin/python'
COMMIT = 'a3cbb1353b67113a161357f45a4df8de134eb426'
VERSION = '1.0.0rc3'
WORK = PROJECT / 'build/linux-rc3-a3cbb13'
DIST = PROJECT / 'dist/linux-rc3-a3cbb13'
APP = DIST / 'PlaguesVoiceStudio030Experimental'
EXE = APP / 'PlaguesVoiceStudio030Experimental'
PACKAGES = HERE / 'packages'
DEBIAN = PACKAGES / 'debian'
ALIAS = PROJECT / 'artifacts/linux-installer-rc3-a3cbb13'
REPORT = HERE / 'pipeline-status.json'
GROUPS = set()
KNOWN = set()
SITE = PROJECT / '.venv-linux-build/lib/python3.12/site-packages'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


guard = load('rc3_reused_freeze_guard', TASK / 'voice-studio-qualification-evidence/release-rc2-ebb921a-freeze/freeze_rc2.py')
package = load('rc3_reused_package_helpers', TASK / 'voice-studio-qualification-evidence/release-rc2-ebb921a-freeze/packages/package_rc2.py')
guard.HERE, guard.PROJECT, guard.EXPECTED = HERE, PROJECT, COMMIT
guard.WORK, guard.DIST, guard.APP, guard.REPORT = WORK, DIST, EXE, HERE / 'freeze-status.json'
package.HERE, package.FREEZE, package.PROJECT = PACKAGES, HERE, PROJECT
package.PYTHON, package.APP, package.DEBIAN = PYTHON, APP, DEBIAN
package.COMMIT, package.VERSION, package.guard_module = COMMIT, VERSION, guard
package.REPORT = REPORT


def owned_pids(seed=None):
    # Traverse only our process/descendants. Never enumerate host processes or
    # inspect the user's independently running transfer process/family.
    pending = {os.getpid(), *KNOWN}
    if seed: pending.add(seed)
    seen, live = set(), []
    while pending:
        pid = pending.pop()
        if pid in seen: continue
        seen.add(pid)
        folder = Path('/proc') / str(pid)
        try:
            fields = (folder / 'stat').read_text().rsplit(')', 1)[1].split()
            if fields[0] != 'Z': live.append(pid)
            for thread in (folder / 'task').iterdir():
                pending.update(int(p) for p in (thread / 'children').read_text().split())
        except (FileNotFoundError, ProcessLookupError):
            continue
    KNOWN.update(live)
    return live


def members(pgid):
    GROUPS.add(pgid)
    result = []
    for pid in owned_pids(pgid):
        if pid == os.getpid(): continue
        try: fields = (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
        except (FileNotFoundError, ProcessLookupError): continue
        if int(fields[2]) == pgid and fields[0] != 'Z': result.append(pid)
    return result


def snapshot():
    seen, allocated, logical, unlinked = set(), 0, 0, 0
    metadata = [PROJECT / 'src/plagues_voice_studio_v030.egg-info']
    metadata += list(SITE.glob('plagues_voice_studio_v030-*.dist-info'))
    metadata += list(SITE.glob('__editable__*plagues_voice_studio_v030*'))
    for root in (WORK, DIST, HERE, *metadata):
        paths = [root] if root.is_file() else (Path(folder) / name for folder, _, names in os.walk(root, followlinks=False) for name in names)
        for path in paths:
            try: item = path.lstat()
            except FileNotFoundError: continue
            key = (item.st_dev, item.st_ino)
            if key not in seen:
                seen.add(key); allocated += item.st_blocks * 512; logical += item.st_size
    for pid in owned_pids():
        try: descriptors = list((Path('/proc') / str(pid) / 'fd').iterdir())
        except (FileNotFoundError, ProcessLookupError): continue
        for descriptor in descriptors:
            try: item = descriptor.stat()
            except (FileNotFoundError, ProcessLookupError): continue
            key = (item.st_dev, item.st_ino)
            if stat.S_ISREG(item.st_mode) and item.st_nlink == 0 and key not in seen:
                seen.add(key); unlinked += item.st_blocks * 512
                allocated += item.st_blocks * 512; logical += item.st_size
    return {'free_bytes': shutil.disk_usage(HERE).free,
            'additional_unique_allocated_bytes': allocated,
            'additional_unique_logical_bytes': logical,
            'observed_owned_unlinked_allocated_bytes': unlinked,
            'editable_metadata_accounting': 'Conservatively includes all current app metadata files.'}


old_freeze_save = guard.save
def freeze_save(state):
    if state.get('active_process_group'): GROUPS.add(state['active_process_group']); KNOWN.add(state['active_process_group'])
    old_freeze_save(state)


def save(state):
    if state.get('active_process_group'): GROUPS.add(state['active_process_group']); KNOWN.add(state['active_process_group'])
    state['updated_at_utc'] = datetime.now(timezone.utc).isoformat()
    temporary = REPORT.with_suffix('.next')
    temporary.write_text(json.dumps(state, indent=2) + '\n'); os.replace(temporary, REPORT)


guard.snapshot, guard.group_members, guard.save = snapshot, members, freeze_save
package.save = save


def header_files():
    # Exact header-writing logic from the pinned scripts/package_linux.py,
    # without creating its optional 548 MB portable archive.
    shutil.copyfile(PROJECT / 'LINUX.md', APP / 'START-HERE.md')
    launcher = APP / 'start-voice-studio.sh'
    launcher.write_text('#!/usr/bin/env sh\nset -eu\ncd "$(dirname "$0")"\nexec ./PlaguesVoiceStudio030Experimental "$@"\n', encoding='utf-8', newline='\n')
    launcher.chmod(0o755)
    info = {'version': VERSION, 'commit': COMMIT, 'platform': platform.platform(),
            'python': platform.python_version(), 'libc': platform.libc_ver(),
            'edition': 'Linux x86-64 experimental; CPU Chatterbox; optional native engines unqualified'}
    (APP / 'BUILD-INFO.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    return info


def audit_deb():
    deb = DEBIAN / 'plagues-voice-studio_1.0.0~rc3-1_amd64.deb'
    baseline = package.source_snapshot()
    with subprocess.Popen(['dpkg-deb', '--ctrl-tarfile', str(deb)], stdout=subprocess.PIPE) as child:
        with tarfile.open(fileobj=child.stdout, mode='r|*') as archive:
            controls = [m.name.rstrip('/') for m in archive]
        if child.wait(): raise RuntimeError('DEB control stream failed')
    if set(controls) != {'.', './control'}: raise RuntimeError('Unexpected maintainer script/conffile in package')
    matched, checked, manifests = set(), 0, {}
    prefix = './usr/lib/plagues-voice-studio/'
    with subprocess.Popen(['dpkg-deb', '--fsys-tarfile', str(deb)], stdout=subprocess.PIPE) as child:
        with tarfile.open(fileobj=child.stdout, mode='r|*') as archive:
            for item in archive:
                if item.name.startswith(('./home', './root', './var', './etc')):
                    raise RuntimeError('Forbidden user/system configuration payload')
                if item.isfile() and Path(item.name).suffix.lower() in {'.safetensors','.pt','.pth','.ckpt','.gguf','.onnx'}:
                    raise RuntimeError('Model weight found in package')
                if item.name.startswith(prefix):
                    name = item.name[len(prefix):].rstrip('/')
                    if not name: continue
                    expected = baseline.get(name)
                    if expected is None: raise RuntimeError('Unexpected app payload: ' + name)
                    if item.uid != 0 or item.gid != 0 or item.mode != expected['mode']:
                        raise RuntimeError('Payload ownership/mode differs: ' + name)
                    if item.issym():
                        if item.linkname != expected.get('link_target'): raise RuntimeError('Payload symlink differs')
                    elif item.islnk():
                        target = item.linkname if item.linkname.startswith('./') else './' + item.linkname
                        linked = baseline.get(target[len(prefix):]) if target.startswith(prefix) else None
                        if linked is None or linked.get('sha256') != expected.get('sha256'):
                            raise RuntimeError('Payload hardlink differs: ' + name)
                    elif item.isfile():
                        source = archive.extractfile(item); digest = hashlib.sha256()
                        small = bytearray() if name in ('BUILD-INFO.json','START-HERE.md','start-voice-studio.sh') else None
                        for block in iter(lambda: source.read(1024**2), b''):
                            digest.update(block)
                            if small is not None: small.extend(block)
                        if digest.hexdigest() != expected.get('sha256'): raise RuntimeError('Payload bytes differ: ' + name)
                        if small is not None: manifests[name] = bytes(small).decode('utf-8')
                    matched.add(name); checked += 1
        if child.wait(): raise RuntimeError('DEB data stream failed')
    expected_paths = set(baseline) - {'.'}
    if matched != expected_paths: raise RuntimeError('Package did not contain the exact immutable app tree')
    info = json.loads(manifests['BUILD-INFO.json'])
    if info['version'] != VERSION or info['commit'] != COMMIT or info['libc'] != ['glibc','2.41']:
        raise RuntimeError('Embedded provenance mismatch')
    (PACKAGES / 'deb-audit.json').write_text(json.dumps({'status':'passed','exact_app_entries':checked,
        'control_members':controls,'no_models':True,'no_maintainer_scripts':True,
        'embedded_build_info':info,'all_regular_app_payload_sha256_matched':True,
        'all_app_modes_and_symlinks_matched':True}, indent=2))


def main():
    guard.limits()
    # Orphaned build helpers remain our descendants, so observation never
    # requires enumerating unrelated host processes (including user's rsync).
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0): raise OSError(ctypes.get_errno(), 'PR_SET_CHILD_SUBREAPER')
    os.nice(19 - os.getpriority(os.PRIO_PROCESS, 0))
    subprocess.run(['/usr/bin/ionice','-c','3','-p',str(os.getpid())], check=True)
    for name, relative in {'TMPDIR':'tmp','TEMP':'tmp','TMP':'tmp','XDG_CONFIG_HOME':'state/config',
        'XDG_DATA_HOME':'state/data','XDG_STATE_HOME':'state/state','XDG_CACHE_HOME':'cache/xdg',
        'PLAGUED_AI_HOME':'state/shared','PLAGUES_VOICE_STUDIO_HOME':'state/shared/apps/voice-studio',
        'HF_HOME':'cache/hf','HF_HUB_CACHE':'cache/hf/hub','TORCH_HOME':'cache/torch',
        'NUMBA_CACHE_DIR':'cache/numba','MPLCONFIGDIR':'cache/mpl'}.items():
        path = HERE / relative; path.mkdir(parents=True, exist_ok=True); os.environ[name] = str(path)
    os.environ.update(PIP_NO_INDEX='1',PIP_NO_DEPS='1',PIP_NO_COMPILE='1',PIP_CONFIG_FILE='/dev/null',
        PIP_DISABLE_PIP_VERSION_CHECK='1',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',UV_OFFLINE='1',
        CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',
        OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',QT_QPA_PLATFORM='offscreen')
    for key in ('PYTHONPATH','PYTHONHOME','PIP_FIND_LINKS'): os.environ.pop(key,None)
    PACKAGES.mkdir(exist_ok=True)
    state = {'status':'preflight','source_commit':COMMIT,'version':VERSION,'phases':[],
        'cap_bytes':guard.CAP,'reserve_bytes':guard.RESERVE,'headroom_bytes':guard.HEADROOM,
        'accounting_roots':[str(WORK),str(DIST),str(HERE)],'priority':'nice19/idleIO/two cores',
        'installed':False,'models_loaded':False,'inference':False,'downloads':False,'portable_archive':False}
    with (HERE / 'one-pipeline-reservation.json').open('x') as output: json.dump({'commit':COMMIT,'pid':os.getpid()},output)
    save(state); started = time.monotonic()
    try:
        guard.clean_source()
        if WORK.exists() or DIST.exists() or os.path.lexists(ALIAS): raise RuntimeError('Fresh candidate paths already exist')
        state['before'] = snapshot(); guard.guard(state['before'])
        if state['before']['free_bytes'] - guard.CAP < guard.RESERVE: raise RuntimeError('Insufficient room for full authorized cap')
        package.run_monitored(state,'editable-metadata',[str(PYTHON),'-m','pip','install','--no-index','--no-deps',
            '--no-build-isolation','--no-compile','--editable',str(PROJECT)],seconds=120)
        state['status'] = 'freezing'; save(state)
        guard.main()
        frozen = json.loads(guard.REPORT.read_text())
        if frozen.get('status') != 'completed' or frozen.get('cleanup_hold'): raise RuntimeError('Single freeze failed; preserve output')
        package.EXE_SHA = frozen['executable_sha256']; state['executable_sha256'] = package.EXE_SHA
        state['build_info'] = header_files(); guard.clean_source()
        package.run_monitored(state,'frozen-self-test',[str(EXE),'--self-test',str(HERE/'frozen-self-test.json')],seconds=180)
        package.run_monitored(state,'frozen-ui-no-audio',[str(EXE),'--ui-self-test-no-audio',str(HERE/'frozen-ui-no-audio.json')],seconds=120)
        package.run_monitored(state,'frozen-source-verify',[str(PYTHON),'scripts/verify_frozen_source.py','--exe',str(EXE),
            '--report',str(HERE/'frozen-source-verify.json')],seconds=180)
        runtime = json.loads((HERE/'frozen-self-test.json').read_text())
        ui = json.loads((HERE/'frozen-ui-no-audio.json').read_text())
        source = json.loads((HERE/'frozen-source-verify.json').read_text())
        if runtime['status'] != 'passed' or runtime['versions']['plagues-voice-studio-v030'] != VERSION: raise RuntimeError('Frozen runtime/version gate failed')
        if ui['status'] != 'passed' or ui['version'] != VERSION or ui['mode'] != 'no_audio': raise RuntimeError('Frozen UI gate failed')
        if source['status'] != 'passed': raise RuntimeError('Frozen source gate failed')
        package.run_monitored(state,'debian',[str(PYTHON),str(Path(__file__).resolve()),'--deb-child'])
        if json.loads((PACKAGES/'deb-payload-preservation.json').read_text())['status'] != 'passed': raise RuntimeError('Payload mutation detected')
        package.run_monitored(state,'debian-audit',[str(PYTHON),str(Path(__file__).resolve()),'--audit-deb'])
        deb = DEBIAN/'plagues-voice-studio_1.0.0~rc3-1_amd64.deb'
        control = subprocess.check_output(['dpkg-deb','-f',str(deb),'Version','Architecture','Depends'],text=True)
        if '1.0.0~rc3-1' not in control or 'amd64' not in control or 'libc6 (>= 2.41)' not in control: raise RuntimeError('Debian control mismatch')
        sha = package.digest(deb)
        if (DEBIAN/'SHA256SUMS.txt').read_text() != f'{sha}  {deb.name}\n': raise RuntimeError('DEB SHA manifest mismatch')
        if package.digest(EXE) != package.EXE_SHA: raise RuntimeError('Candidate executable changed')
        guard.clean_source(); guard.guard(snapshot())
        ALIAS.symlink_to(DEBIAN, target_is_directory=True)
        state.update(status='completed',artifact={'path':str(deb),'alias':str(ALIAS/deb.name),
            'bytes':deb.stat().st_size,'sha256':sha},debian_control=control,
            gates={'runtime':runtime['status'],'ui_no_audio':ui['status'],'source':source['status'],
                   'deb_audit':'passed','payload_preservation':'passed'})
    except BaseException as error:
        state.update(status='failed',error=repr(error))
    finally:
        state.update(after=snapshot(),elapsed_seconds=round(time.monotonic()-started,2))
        samples = [state['before'],state['after']] if 'before' in state else [state['after']]
        for phase in state['phases']: samples.extend(phase.get('samples',[]))
        if (HERE/'freeze-status.json').is_file(): samples.extend(json.loads((HERE/'freeze-status.json').read_text()).get('samples',[]))
        state['minimum_observed_free_bytes'] = min(x['free_bytes'] for x in samples)
        state['maximum_observed_new_unique_allocated_bytes'] = max(x['additional_unique_allocated_bytes'] for x in samples)
        state['maximum_observed_owned_unlinked_allocated_bytes'] = max(x.get('observed_owned_unlinked_allocated_bytes',0) for x in samples)
        save(state)
    print(json.dumps({k:state.get(k) for k in ('status','error','artifact','elapsed_seconds','minimum_observed_free_bytes','maximum_observed_new_unique_allocated_bytes')},indent=2))
    return 0 if state['status'] == 'completed' else 1


if __name__ == '__main__':
    if sys.argv[1:] == ['--deb-child']: package.deb_child()
    elif sys.argv[1:] == ['--audit-deb']: audit_deb()
    elif sys.argv[1:] == ['--run']: raise SystemExit(main())
    else: raise SystemExit('Use --run once; child modes belong to the supervised pipeline.')
