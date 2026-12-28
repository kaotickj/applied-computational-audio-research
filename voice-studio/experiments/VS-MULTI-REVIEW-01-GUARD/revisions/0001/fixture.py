"""Only this standard-library fixture may replace the worker in a simulated request."""
import fcntl
import json
import os
from pathlib import Path
import sys
import time

def probe(path):
    fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False
    finally:
        os.close(fd)

def write(path, obj):
    scratch = path.with_suffix('.temp')
    scratch.write_text(json.dumps(obj))
    os.replace(scratch, path)

def run(request, response):
    target = response.parent
    assert sys.flags.no_site and sys.flags.isolated and sys.dont_write_bytecode
    assert request['kind'] == 'fixture-only' and request['parent_pid'] == os.getppid()
    assert request['parent_death_guard'] == dict(signal='SIGTERM', parent_pid=os.getppid(),
                                                scope='owned Linux ROCm child only')
    assert not any(x in sys.modules for x in ('torch','chatterbox','perth','numpy','onnxruntime'))
    assert os.getpid() == os.getpgrp() == os.getsid(0)
    assert probe(request['lease'])
    deadline = time.monotonic() + 50
    member = os.fork()
    if not member:
        try:
            assert probe(request['lease'])
            for n in range(6000):
                if time.monotonic() > deadline:
                    os._exit(35)
                if (target/'finish').exists():
                    os._exit(0)
                write(target/'child.json', [os.getpid(), os.getpgrp(), n])
                time.sleep(.02)
            os._exit(36)
        except BaseException:
            os._exit(37)
    write(target/'boot.json',dict(leader=os.getpid(), child=member, monitor=os.getppid(),
                                   pgid=os.getpgrp(), session=os.getsid(0),
                                   lease_busy=True, parent_guard=True, no_models=True))
    for n in range(6000):
        if time.monotonic() > deadline:
            raise SystemExit(38)
        write(target/'counter.json',[os.getpid(),os.getpgrp(),n])
        if (target/'go').exists():
            if request['case']=='partial':
                return
            if request['case']=='nonzero':
                raise SystemExit(17)
            assert probe(request['lease'])
            (target/'finish').touch()
            assert os.waitpid(member,0)==(member,0)
            write(response,{'simulation':True,'finished':True})
            return
        time.sleep(.02)
    raise SystemExit(39)
