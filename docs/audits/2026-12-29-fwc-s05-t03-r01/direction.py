import numpy as np
from scipy.spatial.transform import Rotation as R


def wrap(a):
    return (a + 180) % 360 - 180


def rotation(a, axes):
    h = np.linalg.norm(a[:2])
    right = axes[:, 1]
    scale = h * np.linalg.norm(right[:2])
    if scale < 1e-10 or abs(a[2]*right[2]) > scale:
        return None
    offset = np.arccos(-a[2]*right[2]/scale)
    angle = np.arctan2(right[1], right[0])
    current = np.arctan2(a[1], a[0])
    choices = []
    for u in (angle+offset, angle-offset):
        target = np.array([h*np.cos(u), h*np.sin(u), a[2]])
        if target @ axes[:, 0] > 1e-10:
            np.testing.assert_allclose(target @ right, 0, atol=1e-10)
            choices.append(wrap(np.degrees(u-current)))
    return min(choices, key=abs, default=None)


def scenario(x, name):
    v = x['p']
    a = v-x['wind']
    axes = R.from_quat(x['q']).as_matrix()
    goal = rotation(a, axes)
    delta = np.clip(goal or 0, -10, 10)*{'Wt':0,'Wbeta':1,'Wmirror':-1}[name]
    b = R.from_euler('z', delta, degrees=True).apply(a)
    np.testing.assert_allclose([np.linalg.norm(b), b[2]], [np.linalg.norm(a), a[2]], atol=1e-12)
    return v-b, dict(goal=goal, fallback=goal is None, limit=abs(goal or 0)>10,
                     delta=delta, dv=np.linalg.norm(b-a),
                     beta=np.degrees(np.arcsin(b@axes[:,1]/np.linalg.norm(b))))


if __name__ == '__main__':
    assert rotation([0,0,1],np.eye(3)) is None
    assert rotation([1,0,3],R.from_euler('x',60,degrees=True).as_matrix()) is None
    assert wrap(-358)==2
    for angle in (-175,-6,0,6,175):
        x=dict(p=np.array([8.,0,1]),wind=np.zeros(3),q=R.from_euler('z',angle,degrees=True).as_quat())
        a,b=[scenario(x,k)[1] for k in ('Wbeta','Wmirror')]
        assert abs(a['delta']-np.clip(angle,-10,10))<1e-10 and a['delta']==-b['delta']
