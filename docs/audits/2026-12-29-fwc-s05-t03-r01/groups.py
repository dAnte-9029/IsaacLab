from measure import pd,np,out,metrics


def groups(df):
    wind=pd.read_pickle(out/'wind').query("wind=='Wt'").set_index('i')
    a=df[(df.ms==500)&~df.fail].copy()
    a['beta']=a.i.map(wind.beta)
    result=[]
    for name,x in [('all',a),('mixed',a[a.group=='mixed'])]:
        for c in ('beta','turn','bank'):
            for (w,sign),b in x.groupby(['wind',np.sign(x[c])]):
                v=b[metrics+['dr','ds']]
                z=pd.concat([v,v.abs().add_prefix('abs_')],axis=1)
                avg=z.groupby([b.day,b.key]).mean().groupby(level=0).mean()
                result.append(dict(pool=name,wind=w,by=c,sign=sign,n=len(b),days=len(avg),**avg.mean()))
    return pd.DataFrame(result)


if __name__=='__main__':
    print(groups(pd.read_pickle(out/'old'))[['pool','by','sign','n','yaw','roll','pitch','Q','dr','ds']].to_string(index=False))
