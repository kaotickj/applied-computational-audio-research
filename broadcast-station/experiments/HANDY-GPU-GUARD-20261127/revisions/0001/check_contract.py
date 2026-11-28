"""CPU-only boundary probe; never starts a worker or opens a recording."""
import json, tempfile
from pathlib import Path
from gnb_player.handy_thermal import check_junction, ThermalStop
results=[]
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'temp2_input'
    for raw,expected in [('104999','allow'),('105000','stop'),('109999','stop'),('110000','stop'),('bad','stop')]:
        p.write_text(raw)
        try: check_junction([p]); actual='allow'
        except ThermalStop: actual='stop'
        results.append(dict(raw=raw,expected=expected,actual=actual,passed=actual==expected))
print(json.dumps({'no_inference':True,'boundary_probes':results},indent=2))
raise SystemExit(0 if all(r['passed'] for r in results) else 1)
