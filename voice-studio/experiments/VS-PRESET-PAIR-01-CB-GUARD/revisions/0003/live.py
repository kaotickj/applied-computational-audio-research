"""Single registered live stage. No release digest is enabled in this revision."""
import os,time,sys,secrets,json,stat
from pathlib import Path
from authority import authorize
from wire import check,sha,pack,commit
from guard import setup,sha as file_sha
from supervisor import custody

def idle(c,auth):
    check(c.DEVICE.is_dir() and (c.DEVICE/'vendor').read_text().strip()=='0x1002','AMD identity')
    render=Path(auth['runtime']['render'])
    check(render.is_char_device() and (Path('/sys/class/drm')/render.name/'device').resolve()==c.DEVICE.resolve(),'DRM mapping')
    # Ordinary display clients may own render descriptors. Require operator confirmation too.
    check(auth['idle_confirmed'] and 0<=time.time()-auth['idle_checked']<=120,'fresh operator clearance')
    for f in Path('/proc').glob('[0-9]*'):
        try:
            name=(f/'comm').read_text().strip().lower()
            check(not any(n in name for n in ('fallout4','creationkit','gamescope','obs','wine64-preloade')),'interactive load')
            if f.stat().st_uid!=os.getuid():continue
            for descriptor in (f/'fd').iterdir():
                try:check(os.readlink(descriptor)!='/dev/kfd','active compute')
                except FileNotFoundError:pass
        except FileNotFoundError:continue
    return int((c.DEVICE/'gpu_busy_percent').read_text())

def run_stage(auth,stage,payload,root,code):
    # Does not touch sensors, the production lease or any model without the release.
    authorize(auth,stage)
    check(os.geteuid()!=0 and __debug__ and sys.flags.no_site,'execution account')
    root=Path(root)
    check(root==root.resolve() and root.is_dir() and root.stat().st_uid==os.getuid()
          and (root.stat().st_mode&0o777)==0o700,'private evidence')
    reg=Path(auth['journal'])/'registration.json'
    check(file_sha(reg)==auth['registration_digest'] and json.loads(reg.read_text())['evidence_root']==str(root),'journal')
    check(sha(payload)==auth['input_digest'],'input hash')
    check(stage!='probe' or payload==b'','probe isolation')
    if stage in ('F','build'):check(len(payload)==384000 and auth['input_kind']=='pcm16','window')
    check(set(auth['code'])=={x.name for x in code.glob('*.py')},'module inventory')
    check(all(x.name in auth['code'] or x.name=='release.pin' for x in code.iterdir()),'unexpected module')
    for k,v in auth['code'].items():
        check(not (code/k).is_symlink() and file_sha(code/k)==v,'worker source')
    check(file_sha(code/'release.pin')==sha(sha(pack(auth)).encode()),'worker release')
    check(auth['runtime']['weights'] not in (auth['runtime']['overlay'],auth['runtime']['app']),'weight scope')
    if stage!='probe':
        for k,v in auth['models'].items():check(file_sha(Path(auth['runtime']['weights'])/k)==v,'weight mismatch')
    c=setup(auth['paths'],auth['pins'])
    check(c.LOCK==Path('/run/lock/gnb-ai-gpu.lock'),'lease mapping')
    folder=root/('stage-'+stage)
    folder.mkdir(mode=0o700)
    meta=dict(mode='hardware',stage=stage,parent=os.getpid(),case='live',run=secrets.token_hex(32),
              sequence={'probe':0,'build':1,'F':2,'S':3}[stage],input=sha(payload),
              fingerprint=auth['expected_condition'],authorization=auth,
              expires=time.monotonic_ns()+auth['bound_s']*1_000_000_000)
    details={}
    try:return custody(c,folder,code,meta,payload,details)
    finally:commit(folder,'failure' if not details.get('accepted') else 'stage-proof',pack(details))
