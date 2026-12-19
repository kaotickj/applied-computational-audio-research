"""ACAR v2 reference audit. No knowledge of the draft or timing."""
import re

def structural(sheet):
    # Only these standalone section names, never a phrase within a line.
    labels=re.compile(r'^(?:verse [12]|chorus|bridge|outro)$',re.I)
    keep=[];removed=[]
    for i,line in enumerate(sheet.splitlines()):
        if labels.fullmatch(line.strip()):removed.append(i)
        else:keep.append(line)
    return '\n'.join(keep),removed

def omit_selected_responses(raw,terms):
    marks=list(re.finditer(r'\[([^\[\]]*)\]',raw))
    for k in sorted(terms,reverse=True):
        a,b=marks[k].span()
        raw=raw[:a]+' '+raw[b:]
    return raw

def test():
    x,removed=structural('Verse 1\nSing the chorus\nChorus\nOutro')
    assert x=='Sing the chorus' and removed==[0,2,3]
    assert omit_selected_responses('[a] b [c]',[1])=='[a] b  '
    return True
if __name__=='__main__':assert test()
