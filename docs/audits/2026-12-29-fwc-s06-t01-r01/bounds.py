"""Resolution diagnostics, not confidence intervals. No dynamics refinement."""
from account import *

def resolution(row,s,pairs,f,r,nat,sam,axes,D,pseudo):
    a,b = s[[0,-1]]
    # Offset endpoint interpolation, independent Simpson integration and
    # trapezoid on the actual node grid. Include physical step variation.
    from scipy.interpolate import CubicSpline
    def change(x):
        return np.diff(at(x,[a,b]),axis=0)[0]
    def cliperr(x):
        return abs(change(x)-np.diff(CubicSpline(t,x)([a,b]),axis=0)[0])
    def vec(x):
        return np.c_[x[:,:3]@axes,x[:,3:]@axes]
    def diff(X):
        return abs(X['minus'])-abs(X['feedback'])
    def quantify(pair,D0):
        W,Q,V,L = pair
        y = at(np.stack(list(Q.values()),1),s)
        trap,sim,_ = integrals(Q,s)
        quad = dict(zip(Q,abs(np.trapz(y,s,axis=0)-simpson(y,x=s,axis=0))*deg))
        full = np.stack(list(Q.values()),1)
        interp = CubicSpline(t,full).integrate(a,b)*deg
        for k,h in zip(Q,interp):
            quad[k] = max(quad[k],abs(trap[k]-h))
        trap['gap'] = diff(trap)
        quad['gap'] = quad['minus']+quad['feedback']
        angle = angles(f,D0,s)
        trap.update(angle)
        for k in ['roll','yaw','theta','defect']:
            quad[k] = abs(angles(f,D0,np.linspace(a,b,2*len(s)+1))[k]-angle[k])
        quad['Q'] = quad['dq']
        for k,v in V.items():
            for j,c in [(0,'X'),(2,'U')]:
                trap[k+c] = change(v@axes)[j]
                quad[k+c] = cliperr(v@axes)[j]
        def terms(w):
            return {k:change(vec(x)) for k,x in w.items()}
        impulse = terms(W)
        frac = {k:cliperr(vec(x)) for k,x in W.items()}
        # Compare to interpolated loads, including force steps straddling cuts.
        for k in ['feedback','tail','proj','body','arm']:
            rate = np.diff(vec(W[k]),axis=0)/dt
            alt = np.trapz(at(np.vstack([rate,rate[-1]]),s),s,axis=0)
            frac[k] = np.maximum(frac[k],abs(alt-impulse[k]))
        return trap,quad,impulse,frac
    z,q,v,c = quantify(pairs[0],D)
    N,_,nv,_ = quantify(pairs[1],f)
    S,_,sv,_ = quantify(pairs[2],pseudo)
    # Use same L and integration on each independent angular error.
    def project(y,x):
        return abs(deg*np.trapz(at(dot(pairs[0][3],x),s),s))
    uH = sum(project(y,y['eps'][:,3:]) for y in [f,r])
    uH = max(uH,sum(project(y,y['midArm']) for y in [f,r]),project(r,r['Hraw']),
             project(r,r['loadErr'][:,3:]),abs(z['minus']-z['supportCheck']))
    base = sum(abs(change(vec(y['eps']))) for y in [f,r])
    base[3:] = np.maximum(base[3:],sum(abs(change(y['midArm']@axes)) for y in [f,r]))
    base = np.maximum(base,abs(change(vec(r['loadErr']))))
    # Compare measured native following error to the zero-error kinematic reference.
    nAngle = angles(nat,f,s)
    nums,smps = {},{}
    follow = abs(deg*np.trapz(at(r["q"]-bridge(t,D["q"][:,None],np.array([f["q"][0]]))[:,0],s),s))
    uH = max(uH,follow)
    for k,val in q.items():
        cost = uH
        if k.endswith(('X','U')):
            j = 0 if k[-1]=='X' else 2
            cost = max(base[j]/m,abs(change((nat['v']-f['v'])@axes)[j]))
        if k in nAngle:
            cost = max(cost,abs(nAngle[k]))
        if k in ('gap','net'):
            cost = max(cost,2*uH,abs(N['minus'])+abs(N['feedback']))
        nums[k] = max(val,abs(N[k]),cost)
        smps[k] = abs(S[k])
    # Force sampling sensitivity on each single branch at the actual time grid.
    for y in [f,r]:
        rate = vec(y["net"])
        alt = np.trapz(at(np.vstack([rate,rate[-1]]),s),s,axis=0)
        delta = abs(alt-change(vec(y["I"]-y["gravity"])))
        for k in ["minus","net"]:
            c[k] = np.maximum(c[k],delta)
    for k in ['minus','feedback','net','proj','body','arm','tail','tailproj','tailbody','tailarm']:
        for j,suffix in enumerate(['Jx','Jy','Ju','Kx','Ky','Ku']):
            cost = max(base[j],c[k][j],abs(nv[k][j]))
            if k=='net':
                cost = max(cost,c['feedback'][j]+c['minus'][j],abs(nv['minus'][j])+abs(nv['feedback'][j]))
            nums[k+suffix] = cost
            smps[k+suffix] = abs(sv[k][j])
    # Propagate the alternative wrench quadrature through the same 3-D map.
    W,Q,V,L = pairs[0]
    def trap_error(x):
        rate = np.diff(x,axis=0)/dt
        return cumulative_trapezoid(np.vstack([rate,rate[-1]]),t,axis=0,initial=0)-x
    alt = {k:trap_error(W[k]) for k in "feedback proj body arm tail tailproj tailbody tailarm".split()}
    alt["minus"] = trap_error(r["I"])
    alt["net"] = alt["minus"]+alt["feedback"]
    shifted = {}
    for k,x in alt.items():
        yy = at(dot(L,x[:,3:]),s)
        shifted[k] = deg*np.trapz(yy,s)
        nums[k] = max(nums[k],abs(shifted[k]))
        for j,tag in [(0,"X"),(2,"U")]:
            nums[k+tag] = max(nums[k+tag],abs(change(x[:,:3]@axes)[j])/m)
    nums["gap"] = max(nums["gap"],abs(shifted["minus"])+abs(shifted["feedback"]))
    for k in ["minus","feedback","net","proj","body","arm","tail"]:
        def memory(pair):
            w,q0,_,l = pair
            v0 = at(l,s)@at(w[k][:,3:],a)
            return np.c_[v0,at(q0[k],s)-v0]
        values = [memory(p) for p in pairs]
        integ = [deg*np.trapz(y,s,axis=0) for y in values]
        sim = deg*simpson(values[0],x=s,axis=0)
        for j,suffix in enumerate(["Prior","New"]):
            prev = deg*np.trapz(at(L,s)@at(alt[k][:,3:],a),s)
            local = (prev,shifted[k]-prev)[j]
            nums[k+suffix] = max(nums[k],abs(local),abs(integ[0][j]-sim[j]),abs(integ[1][j]))
            smps[k+suffix] = abs(integ[2][j])
    for k in "minus feedback net relative config attitude RD dq".split():
        nums[k+"Rate"] = max(peak(at(pairs[1][1][k],s)),sum(peak(at(y["qext"],s)) for y in [f,r]))
        if k in alt:
            nums[k+"Rate"] = max(nums[k+"Rate"],peak(at(dot(L,alt[k][:,3:]),s)))
        smps[k+"Rate"] = peak(at(pairs[2][1][k],s))
    for kind,vals in [('num',nums),('sample',smps)]:
        if kind=='sample' and not row['covered']: continue
        tables['bounds'].append(dict(**row,kind=kind,**vals))
    tables['quadrature'].append(dict(**row,**{k:q[k] for k in 'minus feedback net gap relative config attitude RD Q theta yaw roll'.split()}))
