"""Focused consistency checks using completed native results."""
from score import *
from stats import load

if __name__=='__main__':
    a=load('flags')
    b=load('end')
    assert len(a)==94*20+22*8+112+78
    assert not a.duplicated(['i','tag','rud','wind','branch']).any()
    checks=[]
    for stage in ['pilot','eval','extra']:
        for job,y,m in rows(stage,'frequency phase joint joint_velocity actual flags governed constraint decoded'):
            i,day,k,rud,wind,tag,v=job
            x=data[i]
            if tag=='long': x=x['long']
            np.testing.assert_array_equal(y['actual'],y['joint'][:-1,2:])
            np.testing.assert_allclose(y['joint'][0,:2],[1,-1]*np.array(y['constraint'][0,0]),atol=2e-6)
            np.testing.assert_allclose(y['joint_velocity'][0,:2],np.array([1,-1])*y['constraint'][0,1],atol=2e-5)
            if tag=='long':continue
            freq,gov,_=c1(F.loc[day].values,x['u'][None,:,0],np.array([x['seed']]),x['f'],v=='0')
            turn=gov.sum()/60-.0375*(freq[0,-1]-x['f'][0])
            checks.append(dict(stage=stage,tag=tag,hz=abs(freq[0]-y['frequency'][::8]).max(),
                turn=abs((y['phase'][-1]-y['phase'][0])/(2*np.pi)-turn),
                gov=abs(gov[0]-y['governed'][8::8]).max()))
    check=pd.DataFrame(checks)
    print(check.groupby('stage')[['hz','turn','gov']].max())
    assert check[['hz','turn','gov']].max().max()<.0001
    save(check.groupby(['stage','tag'])[['hz','turn','gov']].max().reset_index(),'drive')
    assert not b[b.group=='mixed'].query("tag=='G'").duplicated(['i','ms','rud','wind','branch']).any()
    for path in (L/'fit').glob('b*meta.npz'):
        for i,day,*rest in np.load(path)['batch']:
            assert g.loc[int(i),'date']!=day
    print('selected, fit, score, drive, joint and branch checks passed')
