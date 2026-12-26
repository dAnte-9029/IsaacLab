"""Development-only summaries. No flight identifiers in exported tables."""
import os
import pandas as pd
import numpy as np
from t02_data import lock,read,c
from t02_level import segment
from c1a_math import C0,ROOT

out=ROOT/os.environ['T03_ROOT']
T02=C0.parent/'2026-12-26-t02'
_,dev=lock()
idx=pd.read_csv(ROOT/'logs/t01_1224/dev_distance.csv')
assert len(idx)==38 and idx.date.map(c.DAYS).eq('dev').all()
assert idx['mode'].eq('strict').all() and idx.seconds.ge(2).all()
assert idx.level.sum()==4
beats=pd.read_csv(T02/'beats.csv')
levels=pd.read_csv(T02/'level.csv').set_index('block')
comparison=pd.read_csv(T02/'comparison.csv')
data=[]
for r in idx.itertuples():
    keys=[k for k,d in dev.items() if d['flight_date']==r.date and
          {r.start_us,r.end_us}<=set(read(k,'h')['h'].timestamp_us)]
    assert len(keys)==1
    if r.level:
        block={98734722:'A',102329192:'B',118583953:'12',164151230:'28'}[r.start_us]
        g=beats[beats.block==block]
    else:
        g=pd.DataFrame(segment(keys[0],r.start_us,r.end_us,'other'))
    assert len(g)==r.beats
    data.append(dict(k=keys[0],date=r.date,other=not r.level,near=abs(r.tas-8.7)<=.25 and abs(r.frequency-3.602483823)<=.1,
                     pitch=g.pitch.mean(),dt=g.dt.sum(),turn=g.dCourse.sum(),dp=g.dPitch.sum(),
                     dv=g.dGround.sum(),da=g.grid.iloc[-1]-g.grid.iloc[0],dh=g.dh.sum(),vz=g.vzInt.sum(),
                     q=g.q.mean(),grid=g.grid.mean(),f=g.hz.mean()))
d=pd.DataFrame(data)
d['quiet']=((d.turn.abs()<=5)&(d.dp.abs()<=1)&(d.dv.abs()<=.35)&(d.da.abs()<=.5)&
            (d.dh.abs()<=.2*d.dt)&(d.vz.abs()<=.2*d.dt)&(d.q.abs()<=.03))
d.to_csv(out/'dev.csv',index=False)
rows=[]
for label,mask in [('all',d.dt>0),('other',d.other),('near',d.near),('otherNear',d.other&d.near),
                   ('quiet',d.quiet),('quietNear',d.quiet&d.near),('otherQuietNear',d.quiet&d.near&d.other)]:
    a=d[mask]
    rows.append(dict(group=label,n=len(a),flights=a.k.nunique(),days=a.date.nunique(),above=(a.pitch>7.6336).sum(),
                     low=a.pitch.min(),median=a.pitch.median(),high=a.pitch.max(),dayMedian=a.groupby('date').pitch.mean().median()))
pd.DataFrame(rows).to_csv(out/'coverage.csv',index=False)
cols='grid tas linear raw hz pitch q front ground motor common diff rudder'.split()
rows=[]
for block,g in beats.groupby('block'):
    m=levels.loc[block]
    comp=comparison[(comparison.section==block)&(comparison.point==8.7)]
    if len(comp): assert abs(comp.deltaPitch.iloc[0]-(m.pitch-7.6336))<1e-4
    for k in cols:
        rows.append(dict(block=block,key=k,equal=g[k].mean(),time=np.average(g[k],weights=g.dt),
                         first=g[k].iloc[0],last=g[k].iloc[-1],low=g[k].min(),high=g[k].max()))
pd.DataFrame(rows).to_csv(out/'weight.csv',index=False)
print(pd.read_csv(out/'coverage.csv').round(3))
