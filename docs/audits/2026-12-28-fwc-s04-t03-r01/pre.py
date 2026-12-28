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
        for b in ('J','JCnative','JC50','SPCnative'):
            law = Loop(v,m,i,b)
            out = [law.step(samples[max(0,n*8-7):n*8+1]) for n in range(len(q))]
            x = {k:np.stack([s[k] for s in out]) for k in out[0]}
            key = 'J' if b.startswith('JC') else ('SP' if b=='SPCnative' else b)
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
            if b!='J':
                np.testing.assert_array_equal(x['source'],held[:,1])
                if b=='JCnative':
                    np.testing.assert_allclose(recv[:,:3],held[:,2:5],atol=1e-6,rtol=0)
            np.testing.assert_array_equal(abs(x['raw'][:,3])>=6.5,abs(raw[:,3])>=6.5)
            def first(y):
                j = np.flatnonzero(np.any(y!=cache['B_u'],axis=1))
                return q[j[0]] if len(j) else np.nan
            ids,t,pub = r.clock(len(q)//60,50 if b in ("JC50","SPCnative") else 10,.000492 if b=="SPCnative" else 0)
            ok = win[:,2]>0
            age = q[ok]-ids[r.recent(pub,q[ok])]/480
            err = obs[ok,3]-cache["B_obs"][ok,3]
            np.testing.assert_array_equal(x["received"],x["calc"][x["source"]])
            np.testing.assert_allclose(recv,u[x["source"]],atol=1e-6,rtol=0)
            physical = np.nan
            if b=="SPCnative":
                sp = np.load(r.CACHE/(name+"_held.npz"))["SPC"]
                _,idx,effect,_ = r.dispatch(len(q)//60)
                src = idx[r.recent(effect/480,sp[:,0])]
                np.testing.assert_array_equal(src,sp[:,1])
                np.testing.assert_allclose(calc[src,:3],sp[:,2:5],atol=1e-6,rtol=0)
                physical = sp[np.any(sp[:,2:5]!=cache["B_u"][r.recent(q,sp[:,0]),:3],axis=1),0][0]
            same = obs[ok,3]-cache['noV_obs'][ok,3]
            rawdiff = raw[ok,:2]-cache['noV_raw'][ok,:2]
            np.testing.assert_allclose(rawdiff,same[:,None]*[-.4,-.56],atol=1e-11,rtol=0)
            effectDiff = np.nan
            if b=='SPCnative':
                native = x['source'][r.recent(q,sp[:,0])]
                changed = np.any(u[native,:3]!=sp[:,2:5],axis=1)
                effectDiff = sp[changed,0][0]
            rows.append(dict(slot=name,branch=b,valid=q[ok][0],firstCalc=first(calc),
                             physical=physical,physicalVsNative=effectDiff,count=len(pub),
                             used=sum(pub<=q[-1]),ageMean=age.mean(),ageMax=max(age),
                             vRMS=np.mean(err**2)**.5,vPeak=max(abs(err)),
                             sameRMS=np.mean(same**2)**.5,samePeak=max(abs(same)),
                             dfTV=sum(abs(np.diff(raw[:,0]))),dsTV=sum(abs(np.diff(raw[:,1]))),
                             bankFlip=sum((abs(x['raw'][:,3])>=6.5)!=(abs(raw[:,3])>=6.5)),
                             vsBflip=sum((abs(raw[:,3])>=6.5)!=(abs(cache['B_raw'][:,3])>=6.5)),
                             firstReceived=first(recv),win=np.nanmax(abs(x['window']-win)),
                             obs=abs(x['obs']-obs).max(),raw=abs(x['raw']-raw).max(),
                             target=abs(calc-u).max(),changed=np.any(calc!=u,axis=1).sum()))
    return rows

if __name__=='__main__':
    with r.Pool(6) as p:
        r.pd.DataFrame(sum(p.map(test,r.JOBS),[])).to_csv(D/'pre.csv',index=False)
