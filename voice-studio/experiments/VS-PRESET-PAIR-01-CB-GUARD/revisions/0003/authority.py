"""No current hardware authorization. Only a future separately reviewed pin may admit it."""
import os,time,stat,re
from pathlib import Path
from wire import check,sha,pack

def release_pin():
    # Provisioned by the accountable operator only after release, outside the source manifest.
    # Never accept an environment value, request field or an unsigned CLI switch as a pin.
    path=Path(__file__).resolve().with_name('release.pin')
    if not path.exists():return None
    st=path.lstat()
    check(stat.S_ISREG(st.st_mode) and st.st_nlink==1 and st.st_uid==os.getuid()
          and stat.S_IMODE(st.st_mode)==0o400 and st.st_size==64,'release file')
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    try:
        check(os.path.samestat(st,os.fstat(fd)),'changed release file')
        value=os.read(fd,65).decode('ascii')
        check(re.fullmatch('[0-9a-f]{64}',value),'release syntax')
        return value
    finally:os.close(fd)
APPROVED_DIGEST=release_pin()

def authorize(auth,stage):
    check(APPROVED_DIGEST is not None and sha(pack(auth))==APPROVED_DIGEST,'no hardware authorization')
    check(auth['protocol']=='VS-PRESET-PAIR-01-r3' and auth['stage']==stage,'wrong release')
    check(auth['machine']==os.uname().machine and auth['starts']<=time.time()<auth['expires'],'release expired')
    check(auth['expires']-auth['starts']<=1800 and auth['bound_s'] in range(1,601),'unbounded')
    check(auth['route']=='rocm-english' and auth['registration_verified'] is True,'scope')
    if stage!='probe':check(auth['rights_checked'] is True and auth['probe_verified'] is True,'eligibility')
