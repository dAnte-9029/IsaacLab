"""Aggregate frozen outputs only. All unit IDs are within-day aliases."""
import numpy as np
import pandas as pd

from t05_data import OUT,LOCAL,REVIEW

LAT = 'p roll r course side height'.split()
LONG = 'front pitch height q tas climb'.split()
LIMIT = dict(terminal=.19462,turn=.08031)


def risk(g,models,y):
    cols = [m+'_'+y for m in models]
    e = g.set_index('unit')[cols].dropna()
    e.columns = models
    f = e.abs().groupby(level=0).mean()
    bias = e.groupby(level=0).mean().mean()
    last = models[-1]
    row = dict(n=len(e),units=len(f),**f.mean().to_dict())
    for m in models:
        row[m+'Bias'] = bias[m]
        row[m+'P90'] = e[m].abs().quantile(.9)
    for m in models[:-1]:
        diff = f[m]-f[last]
        f['vs'+m] = diff
        row['vs'+m] = diff.mean()
        row['wins'+m] = (diff>0).sum()
        if len(f)>1:
            delete = (diff.sum()-diff)/(len(f)-1)
            row['minDrop'+m],row['maxDrop'+m] = delete.min(),delete.max()
    if len(f):
        row['worst'] = f[last].idxmax()
        row['maxMAE'] = f[last].max()
        if y in LIMIT:
            row['warning'] = row[last]>LIMIT[y]
    return row,f.assign(n=e.groupby(level=0).size()).reset_index()


def scores(x,drive):
    daily,flights = [],[]
    models = ['D0','D1H','D1U'] if drive else ['H','Z','U']
    for (date,clock,h),g in x.groupby(['date','clock','family']):
        if not drive and h not in ['500','1000']:
            continue
        label = 'motor' if drive or h=='1000' else 'diff'
        active = g[g.labels.str.contains(label+'[+-]')]
        groups = {label:active,'small':g[g.labels.eq('small')]}
        primary = h==('1000' if label=='motor' else '500')
        if drive:
            groups['all'] = g
        if primary:
            groups.update(plus=active[active[label+'_mean']>0],minus=active[active[label+'_mean']<0])
            if drive:
                for site in ['8.7','9.25']:
                    groups[site] = active[active[site]]
                groups.update(withdraw=active[active.withdraw.eq(True)],persist=active[active.withdraw.eq(False)])
        for name,sub in groups.items():
            ys = (['terminal','turn','rad','circle'] if primary and name==label else ['terminal','turn']) if drive else (LAT if h=='500' else LONG)
            for y in ys:
                row,f = risk(sub,models,y)
                meta = dict(date=date,clock=clock,h=h,group=name,y=y)
                daily.append(dict(**meta,**row))
                if primary and clock=='source' and name==label:
                    flights.append(f.assign(**meta))
    return pd.DataFrame(daily),pd.concat(flights,ignore_index=True)


def contrasts(d,label):
    lat = label=='diff'
    y = ('p intP roll coupling r yaw course side height' if lat else 'pitch front height tas climb q').split()
    features = 'P Q R bank theta u0 v0 down0 air hz preP preQ preFront preClimb trendD trendS trendrud trendmotor motor_mean common_mean diff_mean rudder_mean'.split()
    for name,h in [('all',d),('history',d[d.context]),('hall',d[d.hallOK]),('unknown',d[~d.hallOK])]:
        for sign,g in h.groupby('positive'):
            yield dict(level=name,pos=sign,n=len(g),units=g.unit.nunique(),hall=g.hallOK.sum(),
                       **g[y+features].mean().to_dict())
    for level in ['day','state','joint']:
        h=d[d.context].copy()
        cols=['date']
        if level!='day':
            for col in (['P','R','bank','trendD'] if lat else ['Q','down0','preFront','trendmotor']):
                h['b'+col]=h[col]>0
                cols.append('b'+col)
            h['speed']=h.air>=8.7
            cols+=['speed','hallOK']
        if level=='joint':
            for col in ['common_mean','rudder_mean','motor_mean' if lat else 'diff_mean']:
                h['b'+col]=h[col]>0
                cols.append('b'+col)
            h['sector']=np.floor(h.phase0*4).fillna(-1)
            cols+=['sector']
        h['cell']=h.groupby(cols).ngroup()
        cells=h.groupby('cell').positive.nunique()
        matched=h[h.cell.isin(cells[cells==2].index)]
        row = dict(level=level,total=len(cells),both=(cells==2).sum(),n=len(matched),
                   units=matched.unit.nunique(),positive=matched.positive.sum(),
                   bothUnits=(matched.groupby('unit').positive.nunique()==2).sum())
        if len(matched):
            avg = matched.groupby(['cell','positive','unit'])[y+features].mean().groupby(level=[0,1]).mean()
            row.update((avg.xs(True,level=1)-avg.xs(False,level=1)).mean().to_dict())
        yield row


def save(df,name):
    df.to_csv(OUT/(name+'.csv'),index=False,float_format='%.8g',mode='x')


def summarize():
    def read(name):
        return pd.concat([pd.read_parquet(p) for p in sorted((LOCAL/'batch').glob('*/'+name+'.parquet'))],ignore_index=True)
    drive,motion = read('drive'),read('motion')
    for name,x in [('drive',drive),('motion',motion)]:
        daily,units = scores(x,name=='drive')
        save(daily,name)
        save(units,name+'_units')
    rows = []
    for name in ['diff','motor']:
        for date,g in read(name).groupby('date'):
            rows.extend(dict(label=name,date=date,**r) for r in contrasts(g,name))
    save(pd.DataFrame(rows),'groups')
    rows = []
    for (day,h,axis),g in drive.groupby(['date','family','clock']):
        for label,x in [('all',g),('motor',g[g.labels.str.contains('motor[+-]')])]:
            row = dict(date=day,h=h,clock=axis,group=label,n=len(x),units=x.unit.nunique(),
                       consistency=x.consistency.abs().mean(),bias=x.consistency.mean(),phase=x.phase0.count())
            if h.startswith('b'):
                for m in ['D0','D1H','D1U']:
                    v = x[m+'_cross']
                    row[m+'Cross'] = v.count()
                    row[m+'Censored'] = v.isna().sum()
                    row[m+'MAEs'] = v.abs().mean()
            rows.append(row)
    save(pd.DataFrame(rows),'counts')
    rows = []
    for (day,h,axis),g in motion.groupby(['date','family','clock']):
        label = 'diff' if h=='500' else 'motor'
        x = g[g.labels.str.contains(label+'[+-]')]
        row = dict(date=day,h=h,clock=axis,n=len(g),active=len(x),units=x.unit.nunique(),context=x.context.sum(),
                   phase=x.phase0.count(),both=(x.groupby('unit')[label+'_mean'].apply(lambda z:z.min()<0<z.max())).sum())
        for k in ['attOK','posOK','rateOK']:
            row[k] = x[k].sum()
        for k in ['error','rollError','eulerError','intP']:
            row[k+'N'] = x[k].count()
            row[k+'MAE'] = x[k].abs().mean()
        if axis=='source':
            for k in ['vzInt','derivInt']:
                row[k] = (x[k]-x.height).abs().mean()
        rows.append(row)
    save(pd.DataFrame(rows),'observations')
    x = read('supports')
    g = read('windows')
    rows = []
    for (date,h),v in x.groupby(['date','family']):
        z = g[g.date.eq(date)&g.family.eq(h)]
        row = dict(date=date,h=h,selected=len(v),candidates=v.groupby('unit').candidates.first().sum(),
                   units=v.unit.nunique(),**v.status.value_counts().to_dict())
        for col in ['eligible','available','context','drive','encOK','freqOK','encPub','freqPub']:
            row[col] = z[col].sum()
        for site in ['8.7','9.25']:
            row[site] = z[site].sum()
        rows.append(row)
    save(pd.DataFrame(rows),'coverage')
    level = read('level')
    save(level,'segments')
    rows = []
    for date in REVIEW:
        sub = level[level.date.eq(date)]
        for site in ['all','near87','near925']:
            v = sub if site=='all' else sub[sub[site].eq(True)]
            for quiet in [False,True]:
                z = v[v.quiet.eq(True)] if quiet else v
                rows.append(dict(date=date,site=site,quiet=quiet,n=len(z),units=z.unit.nunique(),
                                 complete=z.complete.sum(),beats=z.beats.sum(),pitch=z.pitch.mean(),
                                 minPitch=z.pitch.min(),maxPitch=z.pitch.max()))
    save(pd.DataFrame(rows),'attitude')


if __name__=='__main__':
    summarize()
