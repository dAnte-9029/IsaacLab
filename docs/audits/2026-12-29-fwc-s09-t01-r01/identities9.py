"""Independent identities on in-memory summaries, no additional observations."""
from census import np,pd,save
from statistics9 import balanced
from model import ip,grid,trap,nodes


def verify(out,models,sup,cs,z,frames):
    ph,info,me,_,_,_ = frames
    data = []
    for i,m in models.items():
        t,e,x,a,b,B = sup[i]
        s = ph[ph.i==i].set_index('name')
        # Reference historical Hall and record encoder at zero, distinct from D1 initial rounding.
        h = cs[i]['h']
        et = cs[i]['e']
        last = h[2][h[2]<=et[2][et[3]-1]][-1]
        cut = et[2][0]-e[0]*1e6
        fixed = (m.psi[0]+ip((last-cut)*1e-6,e,x)+.5)%1-.5
        v = nodes(0,.5,np.union1d(m.v,m.v-1))
        lag = 2*trap(ip(v+1,m.v,grid)-ip(v,m.v,grid),v)
        assert abs(lag*m.b-s.at['D','L'])<1e-11
        assert abs((s.at['D1','obs']+s.at['D2','obs'])/2-s.at['D','obs'])<1e-11
        q = me[(me.i==i)&(me.case=='shared')].set_index('name')
        for k in ['star','inc','change']:
            for g in [['H','Hc','I'],['C','Cc'],['L','Lc']]:
                assert np.ptp(q.loc[g,k])<1e-10
        assert abs(q.at['L','J']-q.at['C','J']-m.b*m.J/2)<1e-11
        assert abs(q.at['Lc','Q']-q.at['Cc','Q']-m.b*.125*180/np.pi)<1e-10
        def error(k):
            er = abs(s.at[k,'base']-s.at['D','base'])
            ed = abs(s.at[k,'L']-s.at[k,'C']-s.at['D','L'])
            limit = 2*er+ed
            assert abs(s.at[k,'gain']-s.at['D','gain'])<=limit+1e-11
            return limit
        data.append(dict(day=z.at[i,'day'],key=z.at[i,'key'],R=z.at[i,'R'],fixed=fixed,
                         bound480=error('D480'),bound240=error('D240'),
                         startE=s.at['Estart','mass']*s.at['Estart','obs'],
                         firstMass=s.at['Dstart','mass'],gain=s.at['D','gain'],
                         lagCheck=abs(lag*m.b-s.at['D','L']),
                         pairedGap=abs(s.at['D','obs']-s.at['E','obs']),
                         inputAge=-m.args[0][-1],encAge=-m.args[2][-1],
                         Jtime=m.J,pLength=np.ptp(m.u),Pbefore=m.u[0]<-.5,
                         shapeCheck=abs(q.at["C","J"]-q.at["I","J"]-info[info.i==i]["shape"].iloc[0])))
    a = pd.DataFrame(data)
    assert abs(balanced(a).gain.mean()-balanced(info).gain.mean())<1e-12
    rows = []
    for label,d in [('S',a),('R',a[a.R])]:
        for col in d.columns.drop(['key','day','R']):
            x = d[col].astype(float)
            rows.append(dict(layer=label,field=col,n=len(d),minimum=x.min(),median=x.median(),
                             maximum=x.max(),abs90=abs(x).quantile(.9),absMax=abs(x).max(),
                             balanced=balanced(d)[col].mean()))
    save(out,'clock',rows)
