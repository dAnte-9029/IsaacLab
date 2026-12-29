from measure import out,L,windows,measure,fields,np,pd,metrics
from design import maps,root
from stats import interval


def collect(directory):
    result=[]
    for path in sorted(directory.glob('*meta.npz')):
        with np.load(path) as f:
            m=dict(f)
        if len(m['tape'][0])!=60 or m['batch'][0,5]!='G':
            continue
        with np.load(str(path).replace('meta.npz','start.npz')) as f:
            s=dict(f)
        for branch in '0M4':
            with np.load(str(path).replace('meta.npz',branch+'.npz')) as f:
                batch={c:f[c] for c in (fields+' joint_velocity').split()}
            for j,(i,d,k,r,w,t) in enumerate(m['batch']):
                i,r=int(i),int(r)
                if not r or t!='G':
                    continue
                assert i in windows.index and int(k)==maps.at[d,'best']
                a={c:v[:,j] for c,v in batch.items()}
                if w=='Wt':
                    ref[i,r]=(m['tape'][j],s,j)
                if w=='Wbeta':
                    tape,b,h=ref[i,r]
                    np.testing.assert_array_equal(tape,m['tape'][j])
                    assert not m['preflags'][:,j,[0,1,4,5,6]].any() and s.keys()==b.keys()
                    for c in s:
                        if c in ['steps','common','t','root']:
                            continue
                        diff=np.max(abs(s[c][j].astype(float)-b[c][h]))
                        maxima[c]=max(maxima.get(c,0),diff)
                    for c,y in [('joint','joint'),('jv','joint_velocity')]:
                        np.testing.assert_array_equal(s[c][j,[1,3]],b[c][h,[1,3]])
                        np.testing.assert_array_equal(s[c][j,[1,3,4,0,2]],a[y][0])
                    np.testing.assert_array_equal(s['root'][j,[3,4,5,6,10,11,12]],b['root'][h,[3,4,5,6,10,11,12]])
                result.extend(dict(row,rud=r,branch=branch) for row in measure(i,w,a,{'w':m['w'][j]}))
    return pd.DataFrame(result)


def comparisons(df):
    cols=metrics
    assert not df.fail.any()
    idx=['group','ms','rud','day','key','i']
    a=df.set_index(idx+['wind','branch'])[cols].unstack(['wind','branch'])
    assert not a.isna().any().any()
    result=[]
    days=[]
    for wind in ['Wt','Wbeta','W0']:
        for pair in ['0M','M4','04']:
            left,right=[a.xs((wind,v),level=[1,2],axis=1) for v in pair]
            result.append((wind,pair,left,right))
    for v in '0M4':
        left,right=[a.xs((w,v),level=[1,2],axis=1) for w in ('Wt','Wbeta')]
        result.append(('Wt-beta','G'+v,left,right))
    summary=[]
    for w,pair,x,y in result:
        b=pd.concat([x.abs(),y.abs(),x.abs()-y.abs(),y-x,(y>x).astype(float)],axis=1,
                    keys=['A','B','gain','response','positiveFraction'])
        f=b.groupby(level=idx[:-1]).mean()
        daily=f.groupby(level=idx[:-2]).mean()
        for (group,ms,rud),d in daily.groupby(level=idx[:3]):
            ids=dict(group=group,ms=ms,rud=rud,wind=w,pair=pair)
            d=d.droplevel(idx[:3])
            n=f.loc[group,ms,rud].groupby(level='day').size()
            if ms==500 and group=='mixed':
                for day,row in d.iterrows():
                    days.append(dict(**ids,day=day,flights=n[day],**{'_'.join(k):v for k,v in row.items()}))
            if ms!=500 and group!='mixed':
                continue
            for dense in [0,1]:
                z=d.loc[n>dense]
                if z.empty:
                    continue
                g=z.gain.values
                lo,hi=interval(g)
                mean=z.mean()
                for j,c in enumerate(cols):
                    v=g[:,j]
                    loo=(v.sum()-v)/(len(v)-1) if len(v)>1 else [np.nan]
                    screen=(n>=2).sum()>=4 and sum(v>0)>len(v)/2 and min(loo)>0 and lo[j]>0
                    summary.append(dict(**ids,dense=dense,metric=c,days=len(z),**mean.xs(c,level=1),
                                        pct=100*v.mean()/mean['A',c],low=lo[j],high=hi[j],positive=sum(v>0),
                                        looMin=min(loo),looMax=max(loo),screen=screen))
    return pd.DataFrame(summary),pd.DataFrame(days)


if __name__=='__main__':
    ref={}
    maxima={}
    old=collect(L/'eval')
    idx=['i','ms','rud','wind','branch']
    refold=pd.read_pickle(root/'old').query('rud!=0').set_index(idx).sort_index()
    assert len(old)==3384 and old.set_index(idx).sort_index().index.equals(refold.index)
    for c in 'pitch yaw roll q r parallel climb'.split():
        np.testing.assert_allclose(old.set_index(idx).sort_index()[c],refold[c])
    print('old matched',len(old)//3,flush=True)
    new=collect(out/'transfer/eval')
    print(maxima)
    print(new.groupby(['rud','branch','ms'])[['fail','leave']].sum())
    assert len(new)==1692 and not new.duplicated(idx).any()
    df=pd.concat([old,new],ignore_index=True)
    df.to_pickle(out/'g')
    s,d=comparisons(df)
    s.to_pickle(out/'commands')
    d.to_pickle(out/'command_days')
