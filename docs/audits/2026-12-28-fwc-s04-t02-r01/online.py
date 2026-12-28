"""Causal per-slot observation and native hold. Inputs SI, output G Hz/rad."""
from pathlib import Path
import numpy as np
import replay as r

ROOT = Path('logs/fwc_s04_t02')
D = Path(__file__).resolve().parent
GROUPS = [f'{v}-final-{b}' for v,b0 in [(9.25,'V10'),(8.7,'J')]
          for b in ('JCnative','JC50',b0)] + [
              f'{v}-{m}-JCnative' for v in (9.25,8.7) for m in ('base','ramp')]
KEYS = 'phase velocity position euler omega'.split()


class Loop:
    def __init__(self,v,m,i,branch):
        self.v,self.m,self.i,self.branch = v,m,i,branch
        self.trim = r.c.command(r.initial(v,m)).astype('f')[i]
        self.clock = {}
        for name,hz,delay in [('E',100,.01),('X',50,.000492),('A',50,.000511),
                              ('W',100,.000081),('V',50 if branch=='JC50' else 10,0)]:
            j,_,pub = r.clock(30,hz,delay)
            self.clock[name] = j,pub
        self.x = {k:np.empty((14401,3) if k!='phase' else 14401) for k in KEYS}
        self.actions = []
        self.cursor = 0

    def step(self,samples):
        i = self.i
        for s in samples:
            for k in KEYS:
                self.x[k][self.cursor] = s[k][i]
            self.cursor += 1
        n = len(self.actions)
        assert self.cursor==8*n+1
        t = n/60
        a = max(0,8*n-288)
        j = np.arange(a,8*n+1)
        time = j/480
        ph = np.unwrap(self.x['phase'][j])/(2*np.pi)
        def stream(key):
            ids,pub = self.clock[key]
            sl = slice(ids.searchsorted(a),r.recent(pub,t)+1)
            return ids[sl],pub[sl]
        if self.branch in ('S','V10','B'):
            left = np.interp(ph[-1]-1,ph,time,left=np.nan)
        else:
            ids,pub = stream('E')
            left = np.nan
            if len(ids)>1:
                count = np.rint(ph[ids-a]*r.TURN)
                lo,hi = r.encoder(ids/480,pub,count,np.array([t]))
                left = t-(hi[0]-lo[0])
        restricted = self.branch in ('S','J','JCnative','JC50')
        valid = np.isfinite(left) and left>=max(t-199/480,.000511 if restricted else 0.)
        angle,_,h,_ = r.c.reference(self.v,self.m,n)
        o = np.zeros(6)
        if valid:
            def mean(ts,x,linear=False):
                return r.integral(ts,x,np.array([left]),np.array([t]),linear)[0]
            if restricted:
                ix,tx = stream('X')
                ia,ta = stream('A')
                iw,tw = stream('W')
                tr = np.union1d(ta,tw)
                tr = tr[tr>=max(ta[0],tw[0])]
                ia,iw = ia[r.recent(ta,tr)],iw[r.recent(tw,tr)]
            else:
                ix=ia=iw=j
                tr=tx=time
            roll,pitch = self.x['euler'][ia,:2].T
            p,q,y = self.x['omega'][iw].T
            rate = p+(q*np.sin(roll)+y*np.cos(roll))*np.tan(pitch)
            o[:2] = mean(tr,np.c_[roll,rate],not restricted)
            vel,pos = self.x['velocity'][ix],self.x['position'][ix]
            chi = np.arctan2(vel[:,1],vel[:,0])
            psi = angle[i]
            line = .65*(r.c.wrap(chi-psi) if psi else chi)+.16*r.c.cross(*pos[:,:2].T,psi,self.v)/self.v
            o[2:] = mean(tx,np.c_[line,np.linalg.norm(vel,axis=1),pos[:,2],vel[:,2]],not restricted)
            if self.branch in ('V10','J','JCnative','JC50'):
                iv,tv = stream('V')
                o[3] = mean(tv,np.linalg.norm(self.x['velocity'][iv],axis=1)[:,None])[0]
        raw,u = r.solve(o[None],np.array([valid]),self.v,h,self.trim)
        u = u[0]
        u[1:] = np.radians(u[1:])
        self.actions.append(u.astype('f'))
        msg = n*50//60 if self.branch.startswith('JC') else n
        src = msg*60//50 if self.branch.startswith('JC') else n
        return dict(obs=o,window=[left,t,valid],raw=raw[0],calc=self.actions[n],
                    source=src,received=self.actions[src])
