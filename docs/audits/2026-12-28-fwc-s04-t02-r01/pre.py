from online import *

def test(job):
    v,m = job
    z = r.c.read(r.OUT/f'{v}-{m}')
    rows = []
    for i,case in enumerate(r.c.CASES[m]):
        name = f'{v}-{case}'
        cache = np.load(r.CACHE/(name+'.npz'))
        held = np.load(r.CACHE/(name+'_held.npz'))['JCnative']
        q = cache['q']
        samples = [{k:z[k][j] for k in KEYS} for j in range(len(q)*8)]
        for b in ('P','S','V10','J','JCnative','JC50'):
            law = Loop(v,m,i,b)
            out = [law.step(samples[max(0,n*8-7):n*8+1]) for n in range(len(q))]
            x = {k:np.stack([s[k] for s in out]) for k in out[0]}
            key = 'J' if b.startswith('JC') else b
            win = cache[key+'_win'][:,:3]
            obs = cache[key+'_obs']
            raw,u = cache[key+'_raw'],cache[key+'_u']
            if b=='JC50':
                ids,ts,_ = r.clock(len(q)//60,50)
                speed = np.linalg.norm(z['velocity'][ids,i].astype(float),axis=1)
                ok = win[:,2]>0
                obs[ok,3] = r.integral(ts,speed[:,None],win[ok,0],q[ok])[:,0]
                raw,u = r.solve(obs,ok,v,cache['h'],law.trim)
            calc,recv = map(r.units,(x['calc'],x['received']))
            np.testing.assert_allclose(x['window'],win,atol=1e-12,rtol=0)
            np.testing.assert_allclose(x['obs'],obs,atol=2e-10,rtol=0)
            np.testing.assert_allclose(x['raw'],raw,atol=2e-10,rtol=0)
            np.testing.assert_allclose(calc,u,atol=1e-6,rtol=0)
            if b.startswith('JC'):
                np.testing.assert_array_equal(x['source'],held[:,1])
                if b=='JCnative':
                    np.testing.assert_allclose(recv[:,:3],held[:,2:5],atol=1e-6,rtol=0)
            np.testing.assert_array_equal(abs(x['raw'][:,3])>=6.5,abs(raw[:,3])>=6.5)
            def first(y):
                j = np.flatnonzero(np.any(y!=cache['B_u'],axis=1))
                return q[j[0]] if len(j) else np.nan
            rows.append(dict(slot=name,branch=b,valid=q[win[:,2]>0][0],firstCalc=first(calc),
                             firstReceived=first(recv),win=np.nanmax(abs(x['window']-win)),
                             obs=abs(x['obs']-obs).max(),raw=abs(x['raw']-raw).max(),
                             target=abs(calc-u).max(),changed=np.any(calc!=u,axis=1).sum()))
    return rows

if __name__=='__main__':
    with r.Pool(6) as p:
        r.pd.DataFrame(sum(p.map(test,r.JOBS),[])).to_csv(D/'pre.csv',index=False)
