"""Reuse the T01 native loop. Only the task iterator and decoded side targets change."""
import runpy
import sys
import index
import execute
from design import root, OUT, tasks, pd, np, windows

original=execute.decode

def shift(raw,bias,limits):
    raw=raw+np.array([bias,bias,0.])
    l,r,y=np.radians(raw).clip(*[v.numpy()[[1,2,0]] for v in limits.values()]).T
    return raw,np.column_stack(((l+r)/2,(l-r)/2,y))

def decode(job,b,arm):
    tape,seed,phi,f,rv,w,raw=original(job,b,arm)
    bias=int(job[-1])
    limits=b.sim.tail
    before=tape.copy()
    np.testing.assert_array_equal(shift(raw,0,limits)[1],before[:,1:])
    raw,tape[:,1:]=shift(raw,bias,limits)
    assert len(tape)==60
    np.testing.assert_allclose(tape-before,np.tile([0,np.radians(bias),0,0],(60,1)),atol=1e-14)
    return tape,seed,phi,f,rv,w,raw

if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('fit','nm','g') and (root/'old').exists()
    chosen={} if mode=='fit' else pd.read_pickle(root/'choice')
    jobs=list(tasks(mode,chosen))
    print('NEW',mode,len(jobs),flush=True)
    if not jobs: sys.exit(0)
    execute.jobs=lambda stage: iter(jobs)
    execute.decode=decode
    # For NM the fixed three targets make T01's update-all branch exactly motor-only.
    sys.argv[1]='eval' if mode=='g' else 'fit'
    index.L=root/mode
    index.L.mkdir()
    runpy.run_path(str(OUT/'native.py'),run_name='__main__')
