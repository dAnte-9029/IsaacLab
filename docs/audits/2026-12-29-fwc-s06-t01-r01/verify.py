"""Focused checks on anonymous tables, synthetic mechanics and private C5 sources."""
from account import *
from archive import private,base,hashes
from index import inputs,read,F,c1

def synthetic():
    A = Rotation.from_rotvec([[0,.4,.7],[.2,-.3,.1]]).as_matrix()
    v = np.array([[7.,1,-2],[4,5,6]])
    w = np.array([[1.,-2,3],[.7,.4,.2]])
    j = np.arange(10).reshape(2,5)*.04
    for dj in [0*j,j*10]:
        state = fk(A,v,w,j,dj)
        y = book(*state,A)
        close(dot(y['L'],y['Z']),-w[:,1],atol=1e-12)
        other = book(*fk(A,v+12,w,j,dj),A)
        close(other['P']-y['P'],12*m)
        close(other['H'],y['H'],atol=1e-12)
        locked = book(*fk(A,v,w,j,0*j),A)
        close(locked['h'],0)
        close(y['H']-locked['H'],y['h'],atol=1e-12)
    x,b = path(np.eye(3),np.tile(v[0],(241,1)),np.zeros((241,3)))
    close(x,t[:,None]*v[0],atol=1e-12)
    close(bridge(t,x,v[0])[0],v[0])
    close(bridge(t,x,v[0])[10:],x[10:])
    close(at(x,.02),.02*v[0])
    # Two equal masses, common acceleration, known couple at B.
    force = np.array([4.,0,2])
    B,C = np.array([0.,0,1]),np.array([0.,0,.5])
    internal = np.array([0.,1,0])
    moment = cross(C-B,force)+internal
    close(moment+cross(B-C,force),internal)
    close(cross(B,force)+moment,internal+cross(C,force))
    close(cross(B,force)+cross(B,-force),0)
    close(impulse(np.tile(force,(48,1)))[-1],.1*force)
    a = np.zeros((3,3))
    a[1] = force
    close(impulse(a)[1],0)
    close(impulse(a)[2],force*dt)
    # With locked joints, choosing the ballistic root increment requires
    # exactly the opposite wrench to an imposed non-gravitational load at B.
    state = dict(quat=np.array([[1.,0,0,0]]),link_velocity=v[:1],omega=w[:1]*0,
                 joint=j[:1]*0,joint_velocity=j[:1]*0)
    goal = np.c_[v[:1]+dt*np.array(meta["gravity"]),w[:1]*0]
    raw = np.array([[3.,-2,1,.4,-.3,.2]])
    applied,_ = inverse(state,goal,np.zeros((1,2)),raw,None)
    close(applied,-raw,atol=1e-10)

def verify():
    for folder in [work/"pilot",work/"rest",base/"eval",base/"pilot",Path("logs/fwc_s05_t03/nm/fit")]:
        plant = json.loads((folder/"plant.json").read_text())
        for field in "body ids mass com inertia actuators drive tau gravity geometry".split():
            assert plant[field]==meta[field]
    src = pd.read_csv(check(private/'R01/selected.csv'),index_col=0)
    locked = pd.read_pickle(check(base/'locked')).loc[src.index]
    check(Path('docs/audits/2026-12-26-t02/folds.csv'))
    upstream = pd.read_parquet(check(Path('logs/t02_r01/locked.parquet'))).loc[src.index]
    for k in ['start','t','stop','support','key','date']:
        assert (upstream[k]==locked[k]).all()
    z = pd.read_csv(out/'segments.csv')
    assert len(z)==118 and not z.duplicated(['day','wind','span']).any()
    def sumcheck(a,names,k):
        close(a[names.split()].sum(axis=1),a[k],atol=2e-7,rtol=0)
    for a in [z,pd.read_csv(out/'controls.csv')]:
        sumcheck(a,'initial minus feedback eps relative config attitude RD algebra','Q')
        sumcheck(a,'Q roll yaw defect','theta')
        sumcheck(a,'cut carry inside','Q')
        sumcheck(a,'proj body arm','feedback')
        for k in ['minus','feedback','net','body','proj','arm','tail']:
            sumcheck(a,k+'Prior '+k+'New',k)
        for k in 'XU':
            sumcheck(a,' '.join(s+k for s in ['minus','feedback','eps','offset','RD']),'dv'+k)
    beat = pd.read_csv(out/'beats.csv')
    refbeats = pd.read_csv(check(ref/'beats.csv'))
    for (day,wind),g in beat.groupby(['day','wind']):
        d = g.set_index('item')
        for k in ['mean','re','im']:
            close(d.loc['initial minus feedback eps relative config attitude RD algebra'.split(),k].sum(),
                  d.at['dq',k],atol=2e-8)
            if wind=='Wt':
                for tag,col in [('source','qD'),('NM','qF')]:
                    a = refbeats[(refbeats.day==int(day[1]))&(refbeats.model==tag)]
                    close(d.at[col,k],a[{'mean':'mean','re':'real','im':'imag'}[k]].item(),atol=1e-8)
    old = Path('logs/fwc_s05_t03')
    scores = pd.concat([pd.read_pickle(old/k) for k in ['old','new']])
    scores = scores[scores.i.isin(src.index)&scores.wind.isin(['Wt','Wbeta'])]
    assert len(scores)==36
    errs = []
    for n,(i,r) in enumerate(locked.iterrows(),1):
        data = read(r.key,'p q w e f h state m s tas')
        x = inputs(r,data)
        # Causal cut; retain motor commands only on the future tape.
        past = {k:y if k in ['m','s'] else y[(y.state_publication_us if k=='state' else
                    y.availability_us if k in ['e','f'] else y.timestamp_us)<=r.t] for k,y in data.items()}
        cut = inputs(r,past)
        for k in x:
            np.testing.assert_equal(x[k],cut[k])
        hz,gov,_ = c1(F.loc[r.date].values,x['u'][None,:,0],np.array([x['seed']]),x['f'])
        for w in 'tb':
            label = f'D{n}{w}'
            o,a = [np.load(work/(label+k+'.npz')) for k in 'DF']
            close(a['frequency'][::8],hz[0],atol=.0001)
            close(a['governed'][8::8],gov[0],atol=.0001)
            close(np.ptp(a['phase'])/(2*np.pi),gov.sum()/60-.0375*(hz[0,-1]-x['f'][0]),atol=.0001)
            close(a["alpha"],2*np.pi*(a["governed"][1:]-a["frequency"][:-1])/.0375,atol=2e-5)
            close(a["alpha"],a["accel"][1:],atol=1e-6)
            assert not a["flags"][:,[0,1,4,5,6]].any()
            close(a['constraint'][:,0],.5128340125083923*np.sin(a['phase'][:-1]),atol=2e-6)
            close(a['constraint'][:,1],.5128340125083923*np.cos(a['phase'][:-1])*2*np.pi*a['frequency'][:-1],atol=2e-5)
            close(a['link_velocity'][0]*sign+o['wind'],x['p'],atol=3e-6)
            close(a['omega'][0]*sign,x['w'],atol=2e-6)
            close(a['target'][:,:2],a['constraint'][:,:1]*[1,-1],atol=2e-6)
            if w=='t':
                tape = o['tape']
            else:
                np.testing.assert_array_equal(o['tape'],tape)
            wind = 'Wt' if w=='t' else 'Wbeta'
            orig = scores[(scores.i==i)&(scores.wind==wind)].sort_values('ms')
            actual = z[(z.day==label[:2])&(z.wind==wind)].set_index('span').loc[['early','main','all']]
            for k,l in zip(['pitch','q','Q','rollTerm','yawTerm','parallel','climb'],
                           ['theta','deltaEnd','Q','roll','yaw','dvX','dvU']):
                errs.append(peak(orig[k].values-actual[l].values))
    print('36 scores',max(errs))
    assert max(errs)<.00051
    print('pilot and main, all gates at 200 ms',z.query("span=='main'").gate.sum())
    assert z.query("span=='main'").gate.sum()==12
    # Print aggregate comparison only. No cross-project files are exported.
    uv = pd.read_csv(check(ref/'ledger.csv'))
    uv = uv[uv.tag.str.endswith('A')&uv.span.isin(['early','mid'])]
    print(uv[uv.source.isin(['held','feedback'])&uv['item'].isin(['change','ext','need'])].groupby(
          ['source','item'])[['x','up','pitch']].sum()/6)

if __name__=='__main__':
    synthetic()
    verify()
