from pathlib import Path
import json
Path('results.json').write_text(json.dumps({'synthetic': True, 'case': 'interruption'}))
import os, signal
os.kill(os.getpid(), signal.SIGTERM)
