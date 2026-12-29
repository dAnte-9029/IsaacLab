"""T01 native loop in the constant translating frame. No label imports."""
import json
import runpy
import sys
import index
import execute
from design import windows, data, maps, OUT, Path, np
from direction import scenario

original=execute.decode


def decode(job,b,arm):
    tape,seed,phi,f,_,_,raw=original(job,b,arm)
    x=data[job[0]]
    wind=scenario(x,job[4])[0]
    if not job[2]:
        assert not np.ptp(tape[:,1:],axis=0).any()
    return tape,seed,phi,f,execute.body(x,wind,arm),wind,raw


if __name__=='__main__':
    root=Path('logs/fwc_s05_t03')
    mode=sys.argv[1]
    assert mode in ('nm','transfer') and (root/'old').exists()
    if mode=='transfer':
        assert json.loads((root/'decision.json').read_text())['transfer']
    jobs=[]
    for i,d in windows.date.items():
        for w in (['Wbeta','Wmirror'] if mode=='nm' else ['Wbeta']):
            if abs(scenario(data[i],w)[1]['delta'])<1e-12:
                continue
            for r in ([0] if mode=='nm' else [-10,10]):
                jobs.append((i,d,int(maps.at[d,'best']) if r else 0,r,w,'G' if r else 'N'))
    assert len(jobs)==len(set(jobs))==188
    execute.jobs=lambda stage:iter(jobs)
    execute.decode=decode
    index.L=root/mode
    index.L.mkdir()
    sys.argv[1]='fit' if mode=='nm' else 'eval'
    runpy.run_path(str(OUT/'native.py'),run_name='__main__')
