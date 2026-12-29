"""Synthetic contract checks and independent checks of in-memory aggregates."""
from types import SimpleNamespace
from gate import ar, np, pd, EQ, EPS, STATES, check_pair, codec, template, inputs, C7, deg
from bounds import integral, weights, stability, sufficient
from score import predictions
from report import classify, days


def synthetic():
    z = pd.DataFrame(dict(key=[1,1,2,3],locked=[True,False,False,False]))
    EQ(ar.allowed(z).key,[2,3])
    t = np.array([0,1,2])
    EQ(ar.prior((t,t+1,t),2)[1],[0,1])
    assert ar.cycle(t[:2],[1,2],t,t) is None
    EQ(template(t,t,np.array([0.,1.,2.])),[0,0,0])
    tape = np.zeros((30,4))
    tape[3:,1] = .1
    dec = codec(tape)[1].repeat(8,axis=0)
    x = {k:np.zeros(241) for k in STATES+['q','p','r','vel','ang']}
    x.update(decoded=dec*0,target=dec[:,1:]*0,actual=dec[:,1:]*0)
    y = dict(x,decoded=dec,target=dec[:,1:],q=(np.arange(241)>24).astype(float))
    y['omega'] = y['q']
    assert inputs(y,tape)[0]['common']['first']==3
    assert check_pair(x,y)['q']==25 and check_pair(x,x)['request']==-1
    y['omega'][24] = 1
    try:
        check_pair(x,y)
    except AssertionError:
        pass
    else:
        raise AssertionError('accepted an early state')
    fallback = predictions(SimpleNamespace(b=dict.fromkeys('0M4'),nm=x),dict(past=None))
    EQ(fallback['S'],fallback['H'])
    v = ar.grid**2
    assert abs(integral(v)-integral(v,0,96)-integral(v,96))<1e-12
    assert abs(integral(v+3)-integral(v)-1.5*deg)<1e-12
    g,m,f = [dict(q=k*v,turn=k*ar.grid) for k in [1,2,3]]
    out = predictions(SimpleNamespace(b=dict(zip('0M4',[g,m,f]))),dict(past=(t,t),q0=.2))
    np.testing.assert_allclose(out['F']-out['A'],2*v,atol=1e-14)
    for r,d,kind in [(1,1,'correct'),(1,1.5,'cross'),(1,2,'over'),(-1,1,'wrong')]:
        assert classify(r,d,EPS,EPS)==kind
        for si in [-1,1]:
            assert abs(abs(r)-abs(r-d))<=abs(d)
            assert abs(abs(r-abs(d)*si)-abs(r-d))<=2*abs(d)*(np.sign(d)!=si)
    z['day'] = [1,1,1,2]
    EQ(weights(z),[.125,.125,.25,.5])
    EQ(sufficient(z),[1])
    assert stability([1.,2.,3.,4.])['loo']==2
    assert not stability([1.,1.,1.,-4.])['stable']
    print('synthetic checks passed')


def verify(m,df,results):
    old = pd.read_csv(C7/'scores.csv')
    hist = df[(df.group=='mixed')&(df.span=='500')]
    p = pd.DataFrame(results['paired'])
    for case,c in m.groupby('case'):
        wind = 'Wt' if case.startswith('Wt') else 'Wbeta'
        assert c.active.all() and c.motor.all() and (c.old==c.peak).all()
        for label,subset in [('common',c[c['hist']]),('fallback',c)]:
            for name,method in [('H','direct'),('Hc','cont')]:
                t = hist[(hist.case==case)&(hist.name==name)].set_index('idx').loc[subset.index]
                ref = old.query("scope==@label and wind==@wind and group=='mixed' and span=='500' and method==@method").iloc[0]
                for k in ['Q','raw','inc','star']:
                    v = ref[k] if k!='star' else ref.adjusted*deg*.5
                    assert abs(days(t,abs(t[k])).mean()-v)<2e-6
        a = c[c['hist']]
        assert len(sufficient(a))==6 and all(len(sufficient(a[a.peak==i]))==6 for i in [-1,1])
        for group,t in [('all',a),('plus',a[a.peak>0]),('minus',a[a.peak<0])]:
            row = p.query("case==@case and span=='500' and metric=='star' and pair=='H-S' and layer==@group").iloc[0]
            assert abs(row.B-weights(t)@t.mag)<1e-12
            assert abs(row.gain)<=row.B and row.bound<1
            classes = [r for r in results['classes'] if r['case']==case and r['layer']==group]
            assert abs(sum(r['net'] for r in classes)-row.gain)<1e-12
        row = p.query("case==@case and layer=='all' and pair=='H-S' and metric=='star' and span=='500'").iloc[0]
        daily = [r['gain'] for r in results['daily'] if r['case']==case and r['layer']=='all']
        assert abs(min(np.mean(np.delete(daily,j)) for j in range(6))-row.loo)<1e-12
    print('C7 and paired checks passed')


if __name__=='__main__':
    synthetic()
