from model import Model,trend,np,grid,ip
from phase import paired,split
from support import overlap


def check():
    w = np.linspace(-.5,0,1025)
    x = 4*w
    q = np.sin(2*np.pi*x)
    for rate in (0.,2.,-3.):
        args = w,q+rate*w,w,x
        b,tb,b1,b2 = trend(*args,1)
        np.testing.assert_allclose([b,b1,b2,tb],[rate,rate,rate,-.25],atol=1e-12)
        u = np.linspace(-.25,0,129)
        y = np.sin(8*np.pi*u)+rate*u
        m = Model(4*grid,u,4*u+1,y,0.,rate,tb,b1,b2,args)
        assert abs(m.y[0]-m.y[-1]+rate*.25)<1e-12
        for psi in (4*grid,3.6*grid+grid**2):
            m = Model(psi,u,4*u+1,y,0.,rate,tb,b1,b2,args)
            actual = m.at(grid)['L']
            err = max(abs(actual-rate*grid-np.sin(2*np.pi*psi)))
            assert err<.00031
            for a in (actual,actual+20):
                d = paired(m,grid,a,(grid,m.v))
                assert abs(d['L']-rate*d['dt'])<1e-12 and abs(d['new'])<.00031
                assert abs(d['obs']-paired(m,grid,actual,(grid,m.v))['obs'])<1e-12
            s = split(m,grid,actual,m.J)
            assert abs(s['L']-s['C']-rate*m.J/2)<1e-12
    t = np.linspace(0,.5,4097)
    u = 4*t
    for k in [0.,.1]:
        wave = np.sin(2*np.pi*(u+k*(u>=1)))
        d = paired(m,t,wave,(t,u))
        assert abs(d['obs']-2*(np.cos(2*np.pi*k)-1)/np.pi)<.001
    a = np.sin(2*np.pi*u)*(u>=1)
    assert abs(paired(m,t,a,(t,u))['obs']-2/np.pi)<1e-6
    assert overlap(w,w,x)['span']==1
    assert abs(trend(w,3*w,w,x,1)[0]-3)<1e-12
    xx = x+.1*w*w
    assert abs(trend(w,3*w,w,xx,.8)[0]-3)<1e-12
    # Nonclosing sawtooth: no artificial ramp at wrap.
    m = Model(4*grid+.17,t[:129],t[:129]*64,t[:129]*64,0.,0,0,0,0,None)
    assert abs(split(m,t,a)['H']-.5)<1e-12
    from statistics9 import pair
    from register import pd
    from evaluate import thin_slope
    from types import SimpleNamespace
    hist = SimpleNamespace(args=(w[1:],3*w[1:],w[::2],xx[::2]))
    for p in [0,1]:
        assert abs(thin_slope(hist,p)-3)<1e-12
    frame = pd.DataFrame(dict(day=list("aaabbbccdd"),key=[0,0,1,2,3,3,4,5,6,7]))
    result,_,drop = pair(frame,"S","D","C","L",[1,1,3,1,1,1,1,1,1,1],np.zeros(10))
    assert result[0]["gain"]==1.25 and result[1]["stable"]==1
    assert sum(d["dropDay"] for d in drop)==8
    assert abs(paired(m,t,a,(grid,m.v))["C"])<1e-12
    print('synthetic checks OK, sine interpolation max',err)


if __name__=='__main__':
    check()
