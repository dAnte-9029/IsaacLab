"""Read only anonymous tables, no simulation dependencies."""
from summary import *
from numpy.testing import assert_allclose

def check():
    def same(x,y,tol=3e-7):
        assert_allclose(x,y,rtol=0,atol=tol)
    z=index('segments')
    index_old=index("segments",old)
    assert len(z)==88 and not z.index.has_duplicates
    assert (z.gate*z.covered==1).all()
    scores='Q theta deltaEnd roll yaw dvX dvU'.split()
    same(z[scores],index('segments',old).loc[z.index,scores],0)
    for data in [z,index('controls'),index('rates')]:
        terms='initial minus feedback eps relative config attitude RD algebra'.split()
        same(data[terms].sum(axis=1),data.dq)
        if 'theta' not in data:
            continue
        same(data[['Q','roll','yaw','defect']].sum(axis=1),data.theta)
        same(data[['cut','carry','inside']].sum(axis=1),data.Q)
        for axis in 'XU':
            same(data[[k+axis for k in ['minus','feedback','offset','eps','RD']]].sum(axis=1),data['dv'+axis])
    I=index('impulse').set_index('item',append=True)['front right up roll pitch yaw'.split()]
    def v(name):
        return I.xs(name,level='item')
    same(v('Rneed'),v('Rstate')-v('RI'))
    same(v('Rneed'),v('Ractual')+v('Reps'))
    same(v('feedback'),v('FI')-v('RI'))
    same(v('net')+v('Feps'),v('Fstate')-v('Rstate'))
    parts=index('parts')
    same(parts[['projection','load','arm','couple']].sum(axis=1),parts.Q)
    same(parts[['Kproj','Kload','Karm','Kcouple']].sum(axis=1),parts.K)
    same(parts.prior+parts.new,parts.Q)
    for col in 'XUK':
        same(parts['F'+col]-parts['R'+col],parts[col])
    for col in "XU":
        same(parts[col+"proj"]+parts[col+"load"],parts[col])
    totals=parts.groupby(keys).sum(numeric_only=True)
    diff=index('sumcheck')
    for col,k in zip('XUK','front up pitch'.split()):
        same(totals[col]-v('feedback')[k],diff[col+'error'].loc[totals.index])
    same(totals.Q-z.feedback,diff.Qerror.loc[totals.index])
    strips=index('strips')
    for side in ['left','right']:
        sub=strips[strips.item.str.startswith(side)].groupby(keys)
        assert (sub.size()==10).all()
        for k in ['K','Q','prior','new','X','U']:
            byside=sub[k].sum()
            same(byside,parts[parts.item==side].loc[byside.index,k])
    h=index('beats').set_index('item',append=True)
    for k in ['re','im','mean']:
        same(sum(h.xs(x,level='item')[k] for x in terms),h.xs('dq',level='item')[k])
    gates=read('gates')
    assert gates['first'].count()==11 and gates['first'].min()>.2
    assert set(gates.cause.dropna())=={'J'}
    e=read('inverse')
    assert len(e)==42 and (e.force<e.oppositeForce).all() and (e.moment<e.oppositeMoment).all()
    for key,row in z.iterrows():
        if key[:2] not in [('D1','Wt'),('D2','Wt')]:
            same(row,index_old.loc[key],0)
    print('OK: 88 supported spans, 42 inverse traces, 8 components, 20 strips')
if __name__=='__main__':
    check()
