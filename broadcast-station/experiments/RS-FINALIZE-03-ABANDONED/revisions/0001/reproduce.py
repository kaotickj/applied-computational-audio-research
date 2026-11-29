from pathlib import Path
import time
Path('results.json').write_text('{"synthetic":true,"execution_started":true}')
Path('started').touch()
for _ in range(600):
    if Path('release').exists():
        break
    time.sleep(0.1)
