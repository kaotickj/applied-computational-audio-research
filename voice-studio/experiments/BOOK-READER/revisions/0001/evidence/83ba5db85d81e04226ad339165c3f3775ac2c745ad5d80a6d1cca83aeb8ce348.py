"""Manual local synthesis check. Synthetic text only; no Gmail access."""
import json, tempfile, time
from pathlib import Path
import core
from gmail_view import MailNarrator

def main():
    voice=next(v for v in core.voices() if v['name']=='Sabrina Reader')
    narrator=MailNarrator(voice,'original');proof=[];process=None
    try:
        with tempfile.TemporaryDirectory(prefix='reader-warm-review-') as tmp:
            for index,text in enumerate(('From Demo One. Subject: Test.', 'First synthetic body.', 'From Demo Two. Subject: Test.', 'Second synthetic body.')):
                start=time.monotonic();path=narrator.render(text,Path(tmp)/f'{index}.wav',lambda:False)
                process=narrator.session.proc
                metadata=json.loads(path.with_suffix('.json').read_text())
                runtime=metadata['runtime']
                row={'part':index,'pid':process.pid,'warm_model_reused':runtime['warm_model_reused'],'seconds':round(time.monotonic()-start,2)}
                proof.append(row);print(json.dumps(row),flush=True)
    finally:narrator.close()
    assert len({row['pid'] for row in proof})==1
    assert [row['warm_model_reused'] for row in proof]==[False,True,True,True]
    assert process.poll() is not None
    result={'voice':voice['name'],'mode':'original','model':'english','backend':'rocm','parts':proof,'worker_exited':True,'exit_code':process.returncode}
    Path('WARM-SYNTHESIS-RESULT.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Worker exited; synthetic audio temporary directory removed.',flush=True)
if __name__=='__main__':main()
