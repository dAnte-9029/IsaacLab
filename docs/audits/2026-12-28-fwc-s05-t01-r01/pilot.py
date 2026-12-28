from plan import *
a=L/'pilot'
m=np.load(a/'b0_0meta.npz')
for v in '0M':
    y=np.load(a/('b0_0'+v+'.npz'))
    for j,job in enumerate(m['batch']):
        i=int(job[0])
        r=g.loc[i]
        f,gov,_=c1(F.loc[r.date].values,data[i]['u'][None,:,0],np.array([r.seed]),np.array([r.f0]),v=='0')
        turn=gov.sum()/60-.0375*(f[0,-1]-r.f0)
        df=np.max(abs(f[0]-y['frequency'][::8,j]))
        dc=(y['phase'][-1,j]-y['phase'][0,j])/(2*np.pi)-turn
        print(r.date,v,df,dc,y['flags'][:,j].sum(),y['total'][0,j])
        assert df<1e-4 and abs(dc)<1e-4
