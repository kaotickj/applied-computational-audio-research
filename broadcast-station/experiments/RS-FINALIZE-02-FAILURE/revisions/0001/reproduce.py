from pathlib import Path
import json
Path('results.json').write_text(json.dumps({'synthetic': True, 'case': 'failure'}))
raise SystemExit(7)
