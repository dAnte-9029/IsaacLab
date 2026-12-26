"""Focused checks against the locally retained native trajectories."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from t03_tables import *
from t03_model import stroke,bases,measure,jac

for stage in ['drive','solve','edge','check','wave']:
    assert (root/stage/'DONE').exists()
d=pd.read_csv(out/'check.csv').set_index('name')
b=pd.read_csv(out/'check_beats.csv')
assert len(d)==83 and d.index.is_unique and len(b)==3*len(d)
for stage in ['check','wave']:
    l=pd.read_csv(out/(stage+'_loads.csv'))
    err=l[['error_Px','error_Pz','error_Hy']].abs().max()
    print(stage,err.to_numpy())
    assert (err.to_numpy()<[6e-5,4e-6,8e-5]).all()
    for k in ['Px','Pz','Hy']:
        np.testing.assert_allclose(l['change_'+k]-l['impulse_'+k],l['error_'+k],atol=2e-8)
for name,g in b.groupby('name'):
    row=d.loc[name]
    ratio=abs(g[RES].to_numpy()/LIMIT)
    np.testing.assert_allclose(ratio.max(),row.peak,rtol=1e-6)
    assert bool(row.passed)==bool((ratio<=1).all() and g.valid.all() and g.mechanism.max()<=1
        and g.err.abs().max()<=.03 and row.ferr<=1e-5 and row.history<=1e-6)
    np.testing.assert_allclose([row.left,row.right],[row.s+row.d,row.s-row.d],atol=.001)
    assert row.margin>0 and row.rudMargin>=0
spec=pd.read_csv(root/'solve/sv.csv')
fig,axes=plt.subplots(2,2,figsize=(10,6.6),layout='constrained')
for j,(g,(x,it)) in enumerate(bases.items()):
    z=dict(np.load(ROOT/f'logs/c1a_1222/opt/fit_{g}_{it:02}.npz'))
    J=jac(np.array([measure(z,i,g) for i in range(29)]))
    sv=np.linalg.svd(J[:12],compute_uv=False)
    assert (sv>sv[0]*1e-4).sum()==12
    n=spec.loc[j,KEYS].to_numpy(float)/SCALE
    np.testing.assert_allclose(J[:12]@n,0,atol=1e-10)
    np.testing.assert_allclose(J[12:]@n,spec.loc[j,['theta','beta']].to_numpy(float))
    target=f'base{g}'
    assert d.loc[target,'passed']
    original=json.loads((C0.parent/f'2026-12-22-c1a/{g}.json').read_text())['measured_start']
    with np.load(root/'check/main.npz') as z0:
        ix=d.index.get_loc(target)
        for key in ['phase','frequency','joint','joint_velocity','omega','quat','velocity','history','governed']:
            np.testing.assert_allclose(z0[key][0,ix],original[key],atol=2e-6)
        y=state(z0,ix)
        assert y[0,16]>0 and y[0,32]>0 and y[0,33]<0
        s=sections(z0['phase'][:,ix])
        np.testing.assert_allclose(s[:4]/480,np.arange(4)/x[9],atol=5e-6)
        print(g,'linear-cubic peak',abs((residuals(z0,ix,g,3)-residuals(z0,ix,g,3,True))/LIMIT).max())
    r=d.loc[d.index.str.startswith(f'r{g}_')].sort_values('rud')
    assert len(r)==8 and r.passed.all()
    axes[0,j].plot(r.rud,r.theta,'o-',label='fixed rudder')
    axes[0,j].scatter(x[-1],d.loc[target,'theta'],marker='*',s=120,color='darkorange',label='C1A')
    axes[0,j].set(title=f'{g:.2f} m/s',xlabel='Rudder (deg)',ylabel='Three-cycle nose up (deg)')
    axes[0,j].legend()
    for prefix,mark in [('p','o'),('e','s')]:
        a=d.loc[d.index.str.startswith(f'{prefix}{g}_')]
        axes[1,j].scatter(a['T']-[7.6336,6.7498][j],a.peak,c=np.where(a.passed,'teal','firebrick'),marker=mark)
    axes[1,j].axhline(1,ls='--',color='.4')
    axes[1,j].set(yscale='log',xlabel='Requested offset (deg)',ylabel='Max residual / limit')
for a in axes.flat: a.grid(alpha=.2)
fig.savefig(out/'branch.png',dpi=145)
# Chain rule under nonzero angular acceleration, plus actual I3D input at every step.
t=torch.linspace(-1,1,1001,dtype=torch.float64)
def at(t):
    return stroke(t*20+t*t,20+2*t,2,.512834)
q,v,a=at(t)
eps=1e-6
for j,derivative in enumerate([v,a]):
    np.testing.assert_allclose((at(t+eps)[j]-at(t-eps)[j])/(2*eps),derivative,atol=1e-6)
with np.load(root/'wave/wave.npz') as z:
    phase=torch.tensor(z['phase'][:-1,:8],dtype=torch.float64)
    rate=torch.tensor(z['frequency'][:-1,:8],dtype=torch.float64)*2*np.pi
    amp=torch.tensor([.512834]*4+[np.arctan(.5775)]*4)
    q,v,a=stroke(phase,rate,0,amp)
    np.testing.assert_allclose(z['joint_velocity'][0,:8,0],v[0],atol=5e-6)
    np.testing.assert_allclose(z['joint'][:-1,:8,0],q,atol=.001)
    np.testing.assert_allclose(z['qdd'][:,:8],a,atol=.0002)
assert pd.read_csv(out/'cycles.csv').groupby('run').size().to_dict()=={'D1':21,'hold':20}
assert pd.read_csv(root/'coverage.csv').iloc[0].n==38
print('T03 checks passed')
