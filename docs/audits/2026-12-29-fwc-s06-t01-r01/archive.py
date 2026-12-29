"""Select only the registered six daily slots. No native rollout."""
import hashlib
import sys
import pandas as pd
from index import F, inputs, read, clock, V, Q, W
from direction import scenario
from mechanics import *

private = Path.home()/'Research/PteraSoftware/research/UVLM_S03_T05/private'
ref = private/'R03'
def hashes(path,root=Path('.')):
    return {root/k:v for v,k in (s.split(maxsplit=1) for s in path.read_text().splitlines())}

known = hashes(private/'R01/data.sha') | hashes(private/'R01/score.sha')
for name in ('R01','R03'):
    known.update(hashes(private/name/'evidence.sha256',private/name))

def check(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==known[path],path
    return path

def match(i,day,beta):
    files = [Path('logs/fwc_s05_t03/nm/fit')] if beta else [base/'pilot',base/'eval']
    found = []
    for folder in files:
        for path in folder.glob('b*meta.npz'):
            with np.load(path if beta else check(path)) as f:
                for j,row in enumerate(f['batch']):
                    if row[0]==str(i) and row[-1]=='N' and row[4]==('Wbeta' if beta else 'Wt'):
                        assert list(row[1:4])==[day,'0','0']
                        found.append((str(path)[:-8],j))
    (prefix,j), = found
    return prefix,j

def collect(n,i,r,beta):
    assert r.date=='2026-09-'+['06','11','12','13','14','28'][n-1]
    assert not r.bridge and r.part=='dev' and r.version=='E5'
    assert r.date[-2:]!="13" or r.flight_index==1
    assert r.hist and r.cmd and r.scoreOK and r.group=='small' and r.stop-r.t==500000
    names = 'p q w e f h state m s tas'
    for name in names.split():
        check(Path('logs/t01_r03')/str(r.key)/(name+'.parquet'))
    data = read(r.key,names)
    x = inputs(r,data)
    wind,info = scenario(x,'Wbeta' if beta else 'Wt')
    prefix,j = match(i,r.date,beta and abs(info['delta'])>=1e-12)
    branch = '4' if '/nm/' in prefix else 'M'
    with np.load(prefix+'meta.npz') as f:
        tape = f['tape'][j]
        close(f['w'][j],wind,atol=1e-7)
        close(f['phi'][j],x['phi'])
        close(tape[:,0],np.clip(F.loc[r.date].values@np.vstack([np.ones(60),x['u'][:,0]]),0,5))
        close(np.ptp(tape[:,1:],0),0)
        close(np.degrees([tape[0,1]+tape[0,2],tape[0,1]-tape[0,2],tape[0,3]]),
              [6.216447,1.883937,.373173],atol=2e-6)
    file = Path(prefix+branch+'.npz')
    with np.load(check(file) if branch=='M' else file) as f:
        z = {k:f[k][:,j].astype(float) for k in f.files}
    assert len(z['omega'])==241 and len(z['total'])==240
    close(z['actual'],z['joint'][:-1,2:],rtol=0,atol=0)
    close(z['decoded'][:,0],tape[30:,0].repeat(8),atol=2e-6)
    close(z['decoded'][:,1:],np.tile(np.radians([.373173,6.216447,1.883937]),(240,1)),atol=2e-6)
    with np.load(prefix+'start.npz') as s:
        close(s['joint'][j][[1,3,4,0,2]],z['joint'][0],atol=1e-6)
        close(s['_phase'][j],z['phase'][0])
    o = dict(np.load(check(ref/f'obs{n-1}.npz')))
    for k,cols,field in [('p',V+['x','y','z'],'v'),('w',W,'w'),('q',Q,'ang')]:
        t = (clock(data[k])-r.t)/1e6
        sl = slice(t.searchsorted(0)-1,t.searchsorted(.5)+1)
        vals = data[k][cols].values[sl]
        if k=='q': vals = np.unwrap(Rotation.from_quat(vals).as_euler('xyz'),axis=0)
        o[k+'time'],o[k+'src'] = t[sl],vals
        target = np.stack([np.interp(o['t'],t[sl],v) for v in vals.T],1)
        close(target[:,:3],o[field],atol=1e-7)
        if k=='p': close(target[:,3:],o['pos'],atol=1e-6)
    close(o['ax'],Rotation.from_euler('z',Rotation.from_quat(x['q']).as_euler('xyz')[2]).as_matrix())
    label = f'D{n}'+('b' if beta else 't')
    y = evaluate(z,wind)
    errs = [abs(y['C']+z['position']-z['system_com']).max(),
            abs(y['P']-m*wind*sign-z['momentum']).max(),
            abs((y['L']*y['Z']).sum(1)+z['omega'][:,1]).max()]
    print(label,branch,info['delta'],errs,'100ms',*[abs(y[k][:49]).max() for k in ['eP','eH']])
    assert max(errs[:2])<3e-5 and errs[2]<1e-8
    np.savez(work/(label+'F'),**z)
    np.savez(work/(label+'D'),**o,wind=wind,tape=tape,prefix=prefix,slot=j,delta=info['delta'])

if __name__=='__main__':
    sel = pd.read_csv(check(private/'R01/selected.csv'),index_col=0)
    locked = pd.read_pickle(check(base/'locked')).loc[sel.index]
    for k in ['uid','date','key','t','start','stop','support','origin']:
        assert (sel[k]==locked[k]).all()
    for n,(i,r) in enumerate(locked.iterrows(),1):
        for beta in [False,True]:
            if ('pilot' in sys.argv)==(n<=2 and not beta):
                collect(n,i,r,beta)
