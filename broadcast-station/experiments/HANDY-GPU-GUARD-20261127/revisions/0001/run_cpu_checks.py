import subprocess, pathlib, json, os, datetime, hashlib
root=pathlib.Path(__file__).resolve().parent
repo=pathlib.Path('/home/kaotickj/Documents/Codex/builds/plagues-broadcast-station-handy')
python='/home/kaotickj/Documents/Codex/builds/plagues-broadcast-station-handy-test/.venv-handy-test/bin/python'
commands=[('existing-tests',[python,'-B','-m','pytest','-q','-p','no:cacheprovider','tests/test_handy_thermal.py','tests/test_gpu_phase.py']),('owner-contract',[python,'-B',str(root/'check_contract.py')])]
env={**os.environ,'PYTHONPATH':str(repo/'src'),'PYTHONDONTWRITEBYTECODE':'1','QT_QPA_PLATFORM':'offscreen','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTEST_DISABLE_PLUGIN_AUTOLOAD':'1'}
for name,cmd in commands:
    rec={'command':cmd,'cwd':str(repo),'started_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_revision':subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()}
    (root/(name+'-start.json')).write_text(json.dumps(rec,indent=2)+'\n')
    with (root/(name+'.log')).open('w') as out:
        proc=subprocess.run(cmd,cwd=repo,env=env,stdout=out,stderr=subprocess.STDOUT,timeout=60)
    rec.update(exit_code=proc.returncode,ended_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),log_sha256=hashlib.sha256((root/(name+'.log')).read_bytes()).hexdigest())
    (root/(name+'-result.json')).write_text(json.dumps(rec,indent=2)+'\n')
    print(name,proc.returncode,(root/(name+'.log')).read_text())
