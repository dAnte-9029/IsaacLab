"""Independent trajectory screens and six-body impulse accounting."""
import os
import sys
import pandas as pd
from c1a_math import *
from c1a_analyze import impulses,state,LIM

root=ROOT/os.environ['T03_ROOT']
out=root/'tables'
out.mkdir(exist_ok=True)
def save(rows,name):
    pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,float_format='%.9g')


def ledger(z,i,name,edges):
    rows=impulses(z,i,dict(case=name,goal=''),edges,root)
    for r in rows[:-1]:
        dt=r['end']-r['start']
        for k in ['Px','Pz','Hy']:
            parts=['left','right','body','tail','gravity','impulse']
            r['gravity_'+k]=r['gravity_z'] if k=='Pz' else 0
            np.testing.assert_allclose(sum(r[p+'_'+k] for p in parts[:-1]),r['impulse_'+k],atol=1e-8)
            for p in parts:
                r['mean_'+p+'_'+k]=r[p+'_'+k]/dt
        for key in list(r):
            if key.endswith(('Py','Hx','Hz')) or key.startswith(('spin_','orbital_')):
                del r[key]
    return rows[:-1]


def screen(stage,tags):
    summary=[]; detail=[]; loads=[]
    for tag in tags:
        z=dict(np.load(root/stage/(tag+'.npz')))
        df=pd.read_csv(root/stage/(tag+'.csv'))
        for i,row in df.iterrows():
            name=row['name']
            y=state(z,i)
            edges=sections(z['phase'][:,i])
            assert len(edges)>=4 and not z['wind'][:,i].any()
            assert not z['clipped'][:,i].any() and np.all(z['request'][:,i]==z['request'][0,i])
            assert np.all((row[KEYS].values>=LO-1e-8)&(row[KEYS].values<=HI+1e-8))
            np.testing.assert_allclose(y[0,29:32],[row.rud,row.s+row.d,row.s-row.d],atol=1e-4)
            hist=abs(z['history'][:,i]-z['history'][0,i]).max()
            res=residuals(z,i,row.V,3)
            ratios=abs(res/LIMIT)
            seg=[]
            for j,(a,b) in enumerate(zip(edges,edges[1:])):
                avg=average(y,a,b)
                d=point(y,b)-point(y,a)
                mech=max(np.abs(np.r_[d[26]/.01,d[27:29]/.1,d[29:32]/.2,d[32:34]/.05]))
                err=0 if pd.isna(row['T']) else avg[16]-row['T']
                r=np.r_[d[3:12],d[1:3],avg[15]-row.V]
                valid=not z['flags'][:int(np.ceil(b)),i].any()
                if j<3: np.testing.assert_allclose(res[j],r,atol=1e-7)
                seg.append(dict(name=name,beat=j+1,theta=avg[16],err=err,beta=avg[18],bank=avg[6],
                                heading=avg[8],mechanism=mech,valid=valid,ratio=max(abs(r/LIMIT)),
                                **dict(zip(RES,r))))
            detail.extend(seg[:3])
            peak=ratios.max()
            k,j=np.unravel_index(ratios.argmax(),ratios.shape)
            mech=max(s['mechanism'] for s in seg[:3])
            terr=max(abs(s['err']) for s in seg[:3])
            ferr=0 if pd.isna(row.F) else max(abs(y[:int(edges[3])+1,26]-row.F))
            end=point(y,edges[-1])-y[0]
            summary.append(dict(**row.to_dict(),history=hist,left=segmean(y,edges,30),right=segmean(y,edges,31),
                                leftMargin=LIM-abs(y[:int(edges[3])+1,30]).max(),
                                rightMargin=LIM-abs(y[:int(edges[3])+1,31]).max(),
                                rudMargin=12-abs(row.rud),
                                margin=LIM-abs(y[:int(edges[3])+1,29:32]).max(),
                                theta1=seg[0]['theta'],theta=np.mean([s['theta'] for s in seg[:3]]),
                                beta=seg[0]['beta'],bank=seg[0]['bank'],heading=seg[0]['heading'],
                                norm1=np.linalg.norm(res[0]/LIMIT),norm3=np.linalg.norm(res/LIMIT),
                                peak=peak,limiter=RES[j],beat=k+1,mech=mech,terr=terr,ferr=ferr,
                                passed=peak<=1 and mech<=1 and hist<=1e-6 and terr<=.03 and ferr<=1e-5
                                and all(s['valid'] for s in seg[:3]),cycles=len(seg),
                                dy=end[1],dh=end[2],dtheta=end[16],dTAS=end[15],last=seg[-1]['ratio']))
            if name in ['base8.7','base9.25','hardobsA','obsA','p8.7_2','release','r8.7_12','e8.7_0.16','hardobsB','hardobs12','threeB','natA','hardobs28'] or stage=='wave':
                loads.extend(ledger(z,i,name,edges[:4]))
    save(summary,stage)
    save(detail,stage+'_beats')
    save(loads,stage+'_loads')


def segmean(y,edges,j):
    return average(y,0,edges[3])[j]


if __name__=='__main__':
    if 'wave' in sys.argv:
        screen('wave',['wave'])
    else:
        screen('check',['main','band'])
