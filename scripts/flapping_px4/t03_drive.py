"""Common elapsed-time and own-cycle summaries of two continuous physical runs."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from t03_tables import *

z=dict(np.load(root/'drive/pair.npz'))
assert not z['flags'].any() and not z['clipped'].any()
assert np.all(z['request'][:,:,1:]==z['request'][0,0,1:])
assert np.all(z['episode'][:,0]==np.arange(len(z['phase']))//8)
np.testing.assert_array_equal(z['episode'][:,0],z['episode'][:,1])
for key in ['phase','frequency','governed','history','joint','joint_velocity','omega','quat','velocity']:
    np.testing.assert_allclose(z[key][0,0],z[key][0,1],atol=1e-6)
assert z['phase'][0,1]==0
gov=f=float(z['frequency'][0,1])
turns=0
for i,u in enumerate(z['static']):
    gov+=np.clip(float(u)-gov,-2/60,2/60)
    assert abs(z['governor'][8*i,1]-gov)<2e-6
    delta=(f-gov)*np.expm1(-1/60/.0375)
    f+=delta
    turns+=gov/60-.0375*delta
    assert abs(z['frequency'][8*i+8,1]-f)<3e-6
assert abs(np.unwrap(z['phase'][:,1].astype(float))[-1]/(2*np.pi)-turns)<.0001
T02=C0.parent/'2026-12-26-t02'
real=pd.read_csv(T02/'beats.csv').query("block in ['A','middle','B']")
time=np.r_[0,real.dt.cumsum()]
split=[0,9,13,21]
np.testing.assert_allclose(time[split],[0,2.501262,3.59447,5.783238],atol=1e-7)
fig,ax=plt.subplots(6,1,figsize=(9,10),sharex=True,layout='constrained')
rows=[];segments=[]
for i,label in enumerate(['hold','D1']):
    y=state(z,i)
    edges=sections(z['phase'][:,i])
    data=np.c_[np.unwrap(y[:,-1])/(2*np.pi),y[:,16],-y[:,10],y[:,12],y[:,2]-20,y[:,26],y[:,3]]
    def summarize(a,b):
        m=average(data,a,b)
        d=point(data,b)-point(data,a)
        fields='turns theta q u h Hz vx'.split()
        return dict(run=label,start=a/480,end=b/480,**dict(zip(fields,m)),
                    **dict(zip(['d'+k for k in fields],d)))
    for k,(a,b) in enumerate(zip(edges,edges[1:])):
        rows.append(dict(beat=k+1,**summarize(a,b)))
    for block,a,b in zip(['A','middle','B'],split,split[1:]):
        for basis,lo,hi in [('clock',time[a]*480,time[b]*480),('cycles',edges[a],edges[min(b,len(edges)-1)])]:
            segments.append(dict(block=block,basis=basis,observed=b-a,**summarize(lo,hi)))
    for k,j in enumerate([5,0,1,2,3,4]):
        v=data[:,j]
        t=np.arange(len(v))/480
        if j==0: v=v-np.interp(t,time,np.arange(22))
        ax[k].plot(t,v,label=label,lw=1.15)
ax[0].plot(np.arange(348)/60,z['static'],color='gray',alpha=.48,label='D1 static')
ax[0].legend(ncol=3)
for a,title in zip(ax,['Hz','cycles minus Hall','nose up (deg)','q FRD (rad/s)','body u (m/s)','height change (m)']):
    a.set_ylabel(title)
    a.grid(alpha=.2)
    a.axvspan(time[9],time[13],alpha=.12,color='orange')
    a.set_xlim(0,time[-1])
ax[-1].set_xlabel('Elapsed seconds from A start | Hall interpolated between marks')
fig.savefig(out/'drive.png',dpi=130)
save(rows,'cycles')
save(segments,'segments')
print(pd.DataFrame(segments)[['run','basis','block','dturns','theta','q','u','h','dh']].round(5))
