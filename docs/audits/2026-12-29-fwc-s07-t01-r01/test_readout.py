from archive import allowed,prior,cycle,pd
from readout import np,generate,grid,avg,interp,project,waves,score,harmonic

def test():
    z=pd.DataFrame(dict(key=[1,1,2,3],locked=[True,False,False,True]))
    assert allowed(z).key.tolist()==[2]
    t=np.arange(6)*100000
    assert len(prior((t,t+1,t),300000)[0])==3
    assert cycle(t[[0,3]],np.array([1,2]),t[:3],t[:3]/300000) is None
    p=.4+3*grid+1.6*grid**2
    w=waves(p)
    g=w@np.array([.7,-.2])+2
    h=np.linspace(0,1,129)
    past=(h*.3,h,np.sin(h*2*np.pi))
    out,j=generate(g,p,1.,past)
    assert np.ptp(out['Z'])<.001
    assert abs(out['cont'][0]-1)<1e-12
    np.testing.assert_allclose(project(grid,p,g)[0],[.7,-.2])
    np.testing.assert_allclose(harmonic(h,h,past[2]),-1j,atol=1e-12)
    assert abs(avg(j,interp(grid,out['M'],j)))<1e-12
    assert np.array_equal(generate(g,p,1.,None)[0]['P'],g)
    a=dict(ang=np.zeros((241,3)),q=g,r=g,turn=p)
    b=dict(a,q=g*.5,q0=1.,B=(.05+.3*h,h))
    s=pd.DataFrame(score(a,b,out,j)).pivot(index='method',columns='span',values='Q')
    np.testing.assert_allclose(s['100']+s.second+s.late,s['500'])
    assert np.ptp(s.loc[list('GZPF'),'J'])<1e-10
    print('synthetic checks OK')

if __name__=='__main__': test()
