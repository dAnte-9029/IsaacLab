import csv
import numpy as np
from audit import AX, COM, D, DELTA, HINGE, NAMES, STEP, markers, production


def test_converted():
    from pxr import Usd, UsdGeom
    path = D/'local/assets/flap_robot_552.usd'
    stage = Usd.Stage.Open(str(path))
    for name,axis,hinge,marker in zip(NAMES,AX,HINGE,markers()):
        link = stage.GetPrimAtPath('/flap_robot_552/'+name)
        joint = stage.GetPrimAtPath('/flap_robot_552/joints/'+name)
        assert joint.GetAttribute('physics:axis').Get()=='XYZ'[axis.argmax()]
        assert joint.GetRelationship('physics:body1').GetTargets()==[link.GetPath()]
        assert str(joint.GetRelationship('physics:body0').GetTargets()[0]).endswith('/base_link')
        np.testing.assert_allclose(joint.GetAttribute('physics:localPos0').Get(),hinge,atol=1e-7)
        for folder in ['visuals','collisions']:
            mesh = stage.GetPrimAtPath(f'{link.GetPath()}/{folder}/{name}/node_STL_BINARY_/mesh')
            transform,_ = UsdGeom.XformCache().ComputeRelativeTransform(mesh,link)
            np.testing.assert_allclose(np.array(transform),np.eye(4),atol=1e-7)
            pts = np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get())
            edge = np.unique(pts[pts[:,0]==pts[:,0].min()],axis=0)
            np.testing.assert_allclose(edge.mean(0),marker,atol=1e-7)


def test_analytic_and_mirror():
    _,fm = production(np.array([8.7,0.,0.]),np.zeros(3),STEP*DELTA)
    odd = (fm[1::2]-fm[2::2])/2
    q = .5*1.225*8.7**2
    h = q*.02039*4.098428342421882*1.2*STEP
    v = q*.0101404*3.3471098298186215*STEP
    np.testing.assert_allclose(odd[:,:3],[[0,0,h],[0,0,h],[0,-v,0],[0,0,2*h],[0,0,0]],atol=1e-12)
    np.testing.assert_allclose(odd[4,3],.30*h,atol=1e-12)
    origin = odd[:,3:]+np.cross(COM,odd[:,:3])
    np.testing.assert_allclose(origin[0],origin[1]*[-1,1,-1],atol=1e-12)
    assert abs(origin[3,0])<1e-12
    assert abs(odd[3,3]+2*COM[1]*h)<1e-12


def test_zero_and_mix():
    with (D/'loads.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['state']=='U' and r['face']=='all' and r['case']=='0']
    a,b = [[float(r[k]) for k in 'Fx Fy Fz Mx My Mz'.split()] for r in rows]
    np.testing.assert_allclose(a,b,atol=1e-7,rtol=0)
    l,r,u = DELTA.T
    s,d = (l+r)/2,(l-r)/2
    np.testing.assert_array_equal(np.c_[s+d,s-d,u],DELTA)
    with (D/'geometry.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['step']=='8']
    actual = np.array([float(r['jointDeg']) for r in rows]).reshape(11,3)
    assert np.all(actual[DELTA!=0]*DELTA[DELTA!=0]>0)
    assert np.max(np.abs(actual[DELTA==0]))<1e-4
