from online import *


def clocks():
    q = np.arange(1800)
    pub,j,_,recv = r.dispatch(30)
    assert (pub>=j/60).all() and (recv/480>=pub).all()
    np.testing.assert_array_equal(j[np.searchsorted(recv,q*8,side='right')-1],q*50//60*60//50)
    assert np.all(recv[::5]==j[::5]*8)
    for hz in [10,50,100]:
        step,t,_ = r.clock(30,hz)
        assert (step/480<=t).all() and ((step+1)/480>t).all()
    _,tau,pub = r.clock(1,50,.000492)
    assert r.recent(pub,.1)==4 and r.recent(pub,pub[5])==5
    assert r.recent(tau,.1)==5
    # Opposite velocity vectors within the window must not cancel.
    vel = np.array([[3.,4.,0.],[-3.,-4.,0.]])
    avg = r.integral(pub[:2],np.linalg.norm(vel,axis=1)[:,None],pub[:1],pub[2:3])
    np.testing.assert_allclose(avg,5)
    t = np.arange(100)/100
    count = np.arange(100)*1200
    count[44:] -= 50000
    lo,_ = r.encoder(t,t+.01,count,t+.01)
    assert np.isnan(lo[44:71]).all() and np.isfinite(lo[[43,71]]).all()


def isolation():
    z = r.c.read(r.OUT/'8.7-final')
    loops = [Loop(8.7,'final',i,'SPCnative') for i in range(2)]
    recorded = np.load(r.CACHE/'8.7-right.npz')
    for n in range(60):
        samples = [{k:z[k][j].copy() for k in KEYS} for j in range(max(0,8*n-7),8*n+1)]
        for s in samples:
            s['phase'][0] = 0
        left,right = [loop.step(samples) for loop in loops]
        assert not left['window'][-1]
        np.testing.assert_array_equal(left['received'],loops[0].trim)
        np.testing.assert_array_equal(r.units(right['calc'][None])[0],recorded['SP_u'][n])
        assert right['window'][-1]==(n>=18)


if __name__=='__main__':
    clocks()
    isolation()
    print('clock, restart, independent fallback OK')
