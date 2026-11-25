import json,sqlite3
from decimal import Decimal
from submit_one import ROOT
rs=[json.loads(p.read_text()) for p in ROOT.rglob('*receipt.json')]
assert len(rs)==len({r['attempt'] for r in rs})
est=sum((Decimal(r['estimated_usd']) if (r.get('usage',{}).get('type')=='tokens' or 'prompt_tokens' in r.get('usage',{})) else Decimal(str(r['usage']['seconds']))/60*Decimal('.006' if (r.get('model') or r.get('model_requested'))=='whisper-1' else '.0045')) for r in rs)
rows=sqlite3.connect(ROOT/'budget.sqlite').execute('select id,reserve,status from attempts').fetchall();res=sum(Decimal(x[1]) for x in rows)
r={'requests':len(rs),'estimated_total_usd':str(est),'actual_billed_usd':None,'reserved_total_usd':str(res),'cap_usd':'38.58','remaining_reservation_budget_usd':str(Decimal('38.58')-res),'automatic_recovery_accepted':0,'new_controls_deferred':2,'published':0,'reason':'Current recovery not validated to 95 percent normalized word accuracy. Vocal isolation being investigated.'}
(ROOT/'CURRENT-REPORT.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
