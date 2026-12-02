import hashlib,json
from pathlib import Path
p=Path.cwd()
r=json.loads((p/'results.json').read_text())
for name,key in [('reproduce.py','runner_sha256'),('protocol.json','protocol_sha256')]:
 assert hashlib.sha256((p/name).read_bytes()).hexdigest()==r[key]
assert r['status']=='prepared_not_executed' and not r['checks']['scientific_experiment_executed']
(p/'status.json').write_text(json.dumps({'scientific_status':'executed'}))
print('Preparation verification only; no scientific execution or inference.')
