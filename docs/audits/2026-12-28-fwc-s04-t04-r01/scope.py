"""Derive amplitudes from recorded G targets, joint states and published pulse pairs."""
import json
from pathlib import Path
import pandas as pd
from online import D, GROUPS, ROOT, r, np

HERE = Path(__file__).parent
C3 = D.with_name('2026-12-28-fwc-s03-t03')
AXES = 'fsdr'
rows = []


def add(v,task,end,route,axis,trim,req,act,support,limit,gap,**extra):
    rows.append(dict(model='C3 G 552 I3D',speed=v,task=task,end_s=end,route=route,axis=axis,
                     unit='Hz' if axis=='f' else 'deg',trim=trim,requestMin=np.min(req),
                     requestMax=np.max(req),actualMin=np.min(act),actualMax=np.max(act),
                     coordinate='G 后缘上/方向右正',support=support,limit=limit,minimumEvidence=gap,**extra))


def closed(job):
    speed,m,b = job.split('-')
    v = float(speed)
    z = r.c.read(ROOT/job)
    for i,case in enumerate(r.c.CASES[m]):
        trim = r.initial(v,m)[i,9:]
        u = r.units(z['received'][:,i])
        rud,l,h = np.degrees(z['joint'][:,i,2:].astype(float)).T
        act = np.c_[z['frequency'][:,i],(l+h)/2,(l-h)/2,rud]
        for end in ([10,30] if m=='base' else [20]):
            for j,k in enumerate(AXES):
                add(v,case,end,b,k,trim[j],u[:60*end,j]-trim[j],act[:480*end+1,j]-trim[j],
                    '条件比较' if b=='J' else '模型内复现','方向配平，闭环耦合，限本参考',
                    '独立通道需同前史保持对照',
                    timing='S+P+10Hz，60即时' if b=='J' else 'S取模+P，50发60收',
                    source='S04-T03-R01/'+job,amplitude='相对配平，全窗极值',
                    direction={'base':'直飞','ramp':'上升2m','left':'左30°','right':'右30°'}[case])


def pulses():
    pairs = pd.read_csv(C3/'pairs.csv')
    starts = pd.read_csv(C3/'starts.csv')
    for p in pairs[(pairs.model=='G')&(pairs.h=='200')&pairs.kind.isin(['+','-'])].itertuples():
        v,k = p.V,p.axis
        trim = r.initial(v,'base')[0,9+AXES.index(k)]
        phase = starts[(starts.V==v)&(starts.step==p.step)&(starts.channel==k+p.kind)].phase.item()
        a = dict(s=(p.left+p.right)/2,d=(p.left-p.right)/2,r=p.rud)[k]
        rate = dict(s=p.q,d=p.dp,r=p.r)[k]
        sign = 1 if p.kind=='+' else -1
        assert sign*rate*(-1 if k=='d' else 1)>0
        add(v,'pulse',1,'open',k,trim,sign,a,'模型内短响应','限四相位与脉冲末方向',
            '扩幅需同相位实角正负与保持',timing='无反馈，60Hz边界起，96物理步撤，480步评分',
            source='S03-T03-R01/pairs+starts',amplitude='请求减配平，实际减保持仅0.2s',
            direction=p.kind,step=p.step,phase_rad=phase,FRD_rate_delta_rad_s=rate)
    assert sum(row['task']=='pulse' for row in rows)==48


def speed():
    for n in [1,2,8]:
        d = json.loads((HERE/f'bench{n}.json').read_text())
        seg = d['segments']
        assert len(seg)==3
        wall = sum(x['seconds'][-1] for x in seg)
        print(n,round(d['cold'],3),round(d['reset']*1000,3),
              np.median([x['ms'] for x in seg],axis=0).T.round(3).tolist(),
              round(n*360/wall,2),round(6/wall,4),round(max(x['rssMiB'] for x in seg)),
              [round(x['load'][0],2) for x in seg])


if __name__=='__main__':
    for job in GROUPS:
        closed(job)
    pulses()
    for v in [8.7,9.25]:
        rows.append(dict(model='C3 G 552 I3D',speed=v,task='拍内诊断',route='SPCnative',axis='s',
                         timing='5–20s，480Hz真值与回溯拍窗分列',support='条件比较',
                         limit='瞬时弱化非失效，幅值见对应转弯行',minimumEvidence='相位同步实际舵角与载荷',
                         source='S04-T03-R01/sink.csv'))
    rows.append(dict(task='实机外推',support='无',limit='风、长时、能耗、ES08MD与迁移均未验',
                     minimumEvidence='独立受载舵响应、同步空速风场、功率和相应时域实测'))
    df = pd.DataFrame(rows)
    df.to_csv(HERE/'scope.csv',index=False,float_format='%.9g')
    for key,g in df[df.route.isin(['SPCnative','J'])].groupby(['speed','task','end_s','route']):
        print(key,*['%.6f/%.6f'%(max(abs(x.requestMin),abs(x.requestMax)),
                                  max(abs(x.actualMin),abs(x.actualMax))) for x in g.itertuples()])
    print(df[df.task=='pulse'].groupby(['axis','direction']).actualMax.agg(['min','max']))
    room = pd.read_csv(D/'room.csv')
    for key,g in room[room.window=='tail'].groupby(['slot','branch','horizon']):
        x = g.loc[(g.margin/g.limit).idxmin()]
        print(key,x.key,x.margin,x.limit)
    speed()
