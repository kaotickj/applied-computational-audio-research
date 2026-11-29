from pathlib import Path
import json
Path('results.json').write_text(json.dumps({'synthetic': True, 'case': 'success'}))
raise SystemExit(0)
