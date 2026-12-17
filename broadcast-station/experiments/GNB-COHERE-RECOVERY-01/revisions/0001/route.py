"""Immutable, chunk-keyed selective recovery. No automatic edits."""
from metrics import block,tokens

def cause(result):
    if result['status'] in ('stop18','stop19'):
        return result['status']
    if result['status']=='text' and block(tokens(result['text'],{}))['span']:
        return 'loop'
    return None

def stage(primary, lookup):
    rows=[]
    for item in primary:
        reason=cause(item)
        raw=item['text']
        state='keep' if item['status']=='text' else 'unknown'
        second=None
        if reason:
            second=lookup(item['id'])
            words=tokens(second['text'],{})
            if second['status']!='text' or not words: state='unresolved'
            elif cause(second) or len(words)>5*item['duration']:state='quarantine'
            else:state='candidate'
        rows.append(dict(id=item['id'],start=item['start'],duration=item['duration'],
                         original=raw,reason=reason,state=state,alternative=second))
    return rows

def spans(rows):
    out=[]
    for item in rows:
        if item['state']=='keep':continue
        left=item['start']
        right=left+item['duration']
        if out and abs(out[-1][1]-left)<0.00001:out[-1][1]=right
        else:out.append([left,right])
    return out

def preview(rows,with_candidates):
    # Scoring only. Never write this into an application draft.
    return '\n'.join(row['original'] if row['state']=='keep' else row['alternative']['text']
                     for row in rows if row['state']=='keep' or
                     (with_candidates and row['state']=='candidate'))

def check():
    def row(i,status,text):return dict(id=str(i),start=10*i,duration=10,status=status,text=text)
    records=[row(0,'text','A line\nA line'),row(1,'stop19',''),row(2,'empty',''),
             row(3,'text','A line\nA line'),row(4,'stop18',''),row(5,'text','go '*12)]
    before=repr(records)
    calls=[]
    def second(key):
        calls.append(key)
        return {'1':row(1,'text','again'),'4':row(4,'stop19',''),'5':row(5,'text','go '*12)}[key]
    result=stage(records,second)
    assert calls==['1','4','5'] and before==repr(records)
    assert [r['state'] for r in result]==['keep','candidate','unknown','keep','unresolved','quarantine']
    assert preview(result,True)=='A line\nA line\nagain\nA line\nA line'
    assert spans(result)==[[10,30],[40,60]]
    assert all(x['original']==y['text'] for x,y in zip(result,records))
    return True

if __name__=='__main__':print(check())
