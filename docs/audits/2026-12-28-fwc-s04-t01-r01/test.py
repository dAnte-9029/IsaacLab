"""Focused numerical tests. qualify.py separately verifies full B."""
import numpy as np
from replay import TURN, clock, dispatch, encoder, integral, recent, solve


def tests():
    q = np.arange(60)/60
    step,tau,pub = clock(1,100,.01)
    src = step/480
    counts = np.rint(src*TURN*4)
    left,right = encoder(src,pub,counts,q)
    assert np.isnan(left[0]) and np.isfinite(left[17])
    assert (right[1:]<=q[1:]-.01+1e-12).all()
    for mode in ('gap','reset','reverse','order','unwrap'):
        x,y,z = src.copy(),pub.copy(),counts.copy()
        if mode=='gap':
            x,y,z = (np.delete(a,40) for a in (x,y,z))
        elif mode=='reset':
            z[40:] -= z[40]
        elif mode=='reverse':
            z[40] = z[39]-1
        elif mode=='order':
            y[40] = y[39]-.001
        else:
            z[40:] += 4096
        a,_ = encoder(x,y,z,q)
        assert np.isnan(a[27]) and np.isfinite(a[-1])
        np.testing.assert_array_equal(a[:24],left[:24])
    shifted,_ = encoder(src,pub,counts-123456,q)
    np.testing.assert_array_equal(shifted,left)
    t = np.arange(481)/480
    a,b = q[20:]-.26,q[20:]
    for pl in (True,False):
        values = np.full((481,2),3.)
        np.testing.assert_allclose(integral(t,values,a,b,pl),3.)
        values[:,0] = np.sin(t)
        old = integral(t,values,a,b,pl)
        values[t>.5] = 999
        np.testing.assert_array_equal(old[b<=.5],integral(t,values,a,b,pl)[b<=.5])
    np.testing.assert_allclose(integral(np.array([0.,.2]),np.array([[1.],[4.]]),
                                         np.array([.1]),np.array([.3])),2.5)
    np.testing.assert_allclose(np.linalg.norm([[3,4,0]],axis=1),np.linalg.norm([[0,-3,4]],axis=1))
    msg,j,k,r = dispatch(1)
    assert (j[:6]==[0,1,2,3,4,6]).all() and k[5]==r[5]==48
    assert set(np.diff(k))=={9,10} and k[1]==10 and r[1]==16
    assert recent(msg,.1)==5 and recent(msg,.0999)==4
    assert recent(clock(1,50,.000492)[2],.1)==4
    assert recent(clock(1,50)[2],.1)==5
    # Future changes on the 50 Hz grid cannot affect earlier control outputs.
    step,_,pub = clock(1,50,.000492)
    data = np.tile([0.,0.,0.,8.7,20.,0.],(len(step),1))
    def request():
        obs = integral(pub,data,a,b)
        return solve(obs,np.ones(len(b),bool),8.7,20.,np.array([3.6,.02,.01,0.]))[1]
    original = request()
    data[step>240,3:] = 99
    changed = request()
    np.testing.assert_array_equal(original[b<=.5],changed[b<=.5])
    assert (original[b>.5]!=changed[b>.5]).any()
    print('Focused clock, causal integration and encoder tests passed')


if __name__=='__main__':
    tests()
