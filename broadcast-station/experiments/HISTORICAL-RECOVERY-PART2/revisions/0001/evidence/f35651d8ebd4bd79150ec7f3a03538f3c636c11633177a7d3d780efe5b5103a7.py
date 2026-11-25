import subprocess,sys
from pathlib import Path
p=Path(__file__).resolve().parent
for script in ('recognize.py','separate.py'):
 with (p/(script+'.log')).open('x') as f:subprocess.run([sys.executable,'-B',str(p/script)],stdout=f,stderr=subprocess.STDOUT,check=True)
 print(script,'done',flush=True)
