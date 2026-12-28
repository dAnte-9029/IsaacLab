"""T03 Loop observation prefix, separated from policy, queue and native execution."""
from dataclasses import dataclass
from time import perf_counter
from online import KEYS, np, r


@dataclass(frozen=True)
class View:
    n: int
    speed: float
    height: float
    heading: float
    values: tuple
    valid: bool
    left: float
    ages: tuple


class Sensor:
    def __init__(self,v,m,i,branch='SPCnative'):
        self.v,self.m,self.i,self.branch = v,m,i,branch
        self.trim = r.c.command(r.initial(v,m)).astype('f')[i].copy()
        self.clock = {}
        for name,hz,delay in [('E',100,.01),('X',50,.000492),('A',50,.000511),
                              ('W',100,.000081),('V',10,0)]:
            j,_,pub = r.clock(31,hz,delay)
            self.clock[name] = j,pub
        self.x = {k:np.empty((14401,3) if k!='phase' else 14401) for k in KEYS}
        self.cursor = 0

    def publish(self,samples,slot):
        for s in samples:
            for k in KEYS:
                self.x[k][self.cursor] = s[k][slot]
            self.cursor += 1
        n = (self.cursor-1)//8
        assert self.cursor==8*n+1
        t = n/60
        a = max(0,8*n-288)
        j = np.arange(a,8*n+1)
        ph = np.unwrap(self.x['phase'][j])/(2*np.pi)

        def stream(key):
            ids,pub = self.clock[key]
            sl = slice(ids.searchsorted(a),r.recent(pub,t)+1)
            return ids[sl],pub[sl]

        ids,pub = stream('E')
        left = np.nan
        if len(ids)>1:
            count = np.rint(ph[ids-a]*r.TURN)
            lo,hi = r.encoder(ids/480,pub,count,np.array([t]))
            left = t-(hi[0]-lo[0])
        valid = np.isfinite(left) and left>=max(t-199/480,.000511)
        angle,_,h,_ = r.c.reference(self.v,self.m,n)
        o = np.zeros(6)
        if valid:
            def mean(ts,x):
                return r.integral(ts,x,np.array([left]),np.array([t]))[0]
            ix,tx = stream('X')
            ia,ta = stream('A')
            iw,tw = stream('W')
            tr = np.union1d(ta,tw)
            tr = tr[tr>=max(ta[0],tw[0])]
            ia,iw = ia[r.recent(ta,tr)],iw[r.recent(tw,tr)]
            roll,pitch = self.x['euler'][ia,:2].T
            p,q,y = self.x['omega'][iw].T
            rate = p+(q*np.sin(roll)+y*np.cos(roll))*np.tan(pitch)
            o[:2] = mean(tr,np.c_[roll,rate])
            vel,pos = self.x['velocity'][ix],self.x['position'][ix]
            chi = np.arctan2(vel[:,1],vel[:,0])
            psi = angle[self.i]
            line = .65*(r.c.wrap(chi-psi) if psi else chi)+.16*r.c.cross(*pos[:,:2].T,psi,self.v)/self.v
            o[2:] = mean(tx,np.c_[line,np.linalg.norm(vel,axis=1),pos[:,2],vel[:,2]])
            if self.branch=='J':
                iv,tv = stream('V')
                o[3] = mean(tv,np.linalg.norm(self.x['velocity'][iv],axis=1)[:,None])[0]
        ages = tuple(t-idx[-1]/480 if len(idx) else np.nan
                     for idx,_ in map(stream,'EXAWV' if self.branch=='J' else 'EXAW'))
        return View(n,self.v,h,angle[self.i],tuple(o),bool(valid),left,ages)


def original(view,trim):
    raw,u = r.solve(np.array([view.values]),np.array([view.valid]),view.speed,view.height,trim)
    u[0,1:] = np.radians(u[0,1:])
    return raw[0],u[0].astype('f')


def enqueue(queue,view,action,trim,immediate=False):
    n = view.n
    assert len(queue)==n
    queue.append((action if view.valid else trim).copy())
    src = n if immediate else n*50//60*60//50
    return src,queue[src]


class Batch:
    def __init__(self,out,v,m,size=None):
        import torch
        from c1a_native import Plant
        from check import candidate
        torch.set_num_threads(1)
        if v not in (8.7,9.25) or m not in ("base","ramp","final"):
            raise ValueError("unknown operating point or reference")
        if size is not None and (not isinstance(size,int) or size<1):
            raise ValueError("expected positive batch size")
        x = r.initial(v,m)
        self.v,self.m,self.size = v,m,size or len(x)
        self.x = np.resize(x,(self.size,13))
        self.roles = np.arange(self.size)%len(x)
        self.sim = Plant(out,self.size)
        e = self.sim.e
        assert e.cfg.tail_aero_deflection_source=='actual_joint_position'
        e._tail_model = candidate(e._tail_model,'actual_joint_position')
        assert e._tail_model.version=='G'
        e.cfg.episode_length_s = 31.
        self.closed = False
        self.views = [None]*self.size
        self.sensors = self.views.copy()
        self.queues = self.views.copy()
        self.last_valid = self.views.copy()
        self.reasons = ['reset required']*self.size
        self.trim = r.c.command(self.x).astype('f')

    def reset(self,slot=None):
        if self.closed:
            raise RuntimeError('closed')
        if slot is None:
            self.sim.init(self.x)
            ids = range(self.size)
        else:
            if self.views[0] is None or not isinstance(slot,int) or slot not in range(self.size):
                raise ValueError('initialize batch first and use a valid slot')
            self._local(slot)
            ids = [slot]
        state = self.sim.state()
        for i in ids:
            self.sensors[i] = Sensor(self.v,self.m,self.roles[i])
            self.queues[i] = []
            self.last_valid[i] = self.reasons[i] = None
            self.views[i] = self.sensors[i].publish([state],i)
        self.trace = None
        return self.observe()

    def observe(self):
        if self.closed or self.views[0] is None:
            raise RuntimeError('closed or uninitialized')
        return tuple(self.views)

    def step(self,actions):
        if self.closed or any(self.reasons):
            raise RuntimeError("closed" if self.closed else tuple(self.reasons))
        a = np.asarray(actions,dtype=float)
        if a.shape!=(self.size,4) or not np.isfinite(a).all():
            raise ValueError('expected finite [N,4]')
        f,s,d,rudder = a.T
        bounds = self.sim.freq
        tail = self.sim.tail
        mixed = np.stack([rudder,s+d,s-d],1)
        if ((f<bounds['minimum_frequency_hz']).any() or (f>bounds['maximum_frequency_hz']).any()
            or (mixed<tail['lower_limit_rad'].numpy()).any() or (mixed>tail['upper_limit_rad'].numpy()).any()):
            raise ValueError('outside frequency or mixed joint limits')
        src,u = zip(*(enqueue(q,v,x,b) for q,v,x,b in
                      zip(self.queues,self.views,a.astype('f'),self.trim)))
        start = perf_counter()
        loads,states = zip(*self.sim._interval(np.stack(u)))
        mid = perf_counter()
        from c0_native import REASONS
        self.trace = src,u,loads,states
        for i,view in enumerate(self.views):
            flags = np.stack([l['flags'][i] for l in loads]).any(0)
            if self.m!='base' and view.n>=300:
                flags[2:4] = False
            causes = [name for name,on in zip(REASONS,flags) if on]
            if view.n+1 >= (1800 if self.m=='base' else 1200):
                causes.append('horizon')
            self.reasons[i] = ','.join(causes) or None
            if not flags.any():
                obs = self.sensors[i].publish(states,i)
                self.views[i] = obs
                if obs.valid:
                    self.last_valid[i] = obs
        self.physics = mid-start
        self.observation = perf_counter()-mid
        return self.observe(),tuple(self.reasons)

    def close(self):
        if not self.closed:
            self.sim.e.close()
            self.closed = True

    def _local(self,i):
        """Same homogeneous reset configuration as Plant.init, indexed writes only."""
        import torch
        from scipy.spatial.transform import Rotation
        e = self.sim.e
        ids = torch.tensor([i])
        x = self.x[i]
        assert np.array_equal(x,self.x[-1])
        e._reset_idx(ids)
        rot = Rotation.from_euler('xyz',x[3:6],degrees=True)
        root = e._spawn_root_state[ids].clone()
        root[0,3:] = torch.tensor(np.r_[np.roll(rot.as_quat(),1),x[:3],rot.apply(x[6:9])],dtype=root.dtype)
        e._robot.write_root_state_to_sim(root,env_ids=ids)
        e._joint_targets[ids] = e._robot.data.joint_pos[ids][:,e._joint_ids]
        e._robot.set_joint_position_target(e._joint_targets[ids,2:],joint_ids=e._joint_ids[2:],env_ids=ids)
        # As in c0_native.Native.reset, defer the batch wrench write to _interval.
        e.scene.update(dt=self.sim.dt)
        self.sim.age[i] = 0
