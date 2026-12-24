"""C1B.3. Inputs in Hz and radians, xyz FLU, world +X."""
import json
import numpy as np
from c1a_math import ROOT

ROLL = {8.7: .0016486773644809624, 9.25: .0016676699839544844}
FIXED = "v+ v- h+ h- nose+ nose- mix+ mix-".split()
STEPS = "V+ V- H+ H-".split()
PULSES = "f+ f- s+ s-".split()
LONG = np.array([.10, .10, .05])


def initial(speed, mode):
    x = np.array(json.loads((ROOT / f"docs/audits/2026-12-22-c1a/{speed}.json").read_text())["x"])
    cases = dict(ff=FIXED, probe=PULSES, joint=["base"] + FIXED + STEPS)[mode]
    rows = np.tile(x, (len(cases), 1))
    shift = np.zeros((len(rows), 2))
    for i, name in enumerate(cases):
        d = 1 if name.endswith("+") else -1
        if name[:-1] in ("v", "mix"):
            rows[i, :3] *= 1 + d*.5/np.linalg.norm(x[:3])
        if name.startswith("mix"):
            shift[i, 0] = d*.5
        if name.startswith("h"):
            shift[i, 1] = d*.5
        if name.startswith("nose"):
            rows[i, 4] -= d*2
    return cases, rows, shift


def targets(speed, cases, n):
    ref = np.tile([speed, 20.], (len(cases), 1))
    if 300 <= n < 1020:
        for i, name in enumerate(cases):
            if name in STEPS:
                ref[i, int(name[0]=="H")] += (.25 if name[0]=="V" else .5)*(1 if name[1]=="+" else -1)
    return ref


def beat(phase, data):
    """Uniform time samples. Return trailing time mean with fractional left edge."""
    p = np.unwrap(phase.astype(float), axis=0)
    distance = p[-1] - p
    if np.any(distance[0] < 2*np.pi):
        return None
    j = (distance >= 2*np.pi).sum(axis=0) - 1
    i = np.arange(len(j))
    a = (distance[j, i]-2*np.pi)/(p[j+1, i]-p[j, i])
    left = data[j, i]*(1-a[:, None]) + data[j+1, i]*a[:, None]
    area = np.cumsum((data[:-1]+data[1:])[::-1]*.5, axis=0)[::-1][j, i]
    area -= (data[j, i]+left)*(.5*a[:, None])
    return area/(len(data)-1-j-a)[:, None]


# First complete C1A baseline beat, 480 Hz trapezoids.
PHASE_ROLL = {8.7: .00164620, 9.25: .00166697}
LIMIT = .7105


def allocate(trim, df, ds, dd):
    u = trim.astype(float)
    u[:, 0] += np.clip(df, -.4, .4)
    d = np.clip(u[:, 2]+dd, -LIMIT, LIMIT)
    room = LIMIT - abs(d)
    u[:, 1] = np.clip(u[:, 1]+np.radians(np.clip(ds, -2, 2)), -room, room)
    u[:, 2] = d
    return u


class Joint:
    """Causal 480 Hz observations, commands held for eight physics intervals."""
    def __init__(self, speed, trim):
        from collections import deque
        self.speed, self.trim = speed, trim
        self.buffer = deque(maxlen=200)

    def step(self, samples, ref):
        self.buffer.extend(samples)
        phase, euler, omega, v, pos = [
            np.stack([r[k] for r in self.buffer]).astype(float)
            for k in ("phase", "euler", "omega", "velocity", "position")
        ]
        roll, pitch = euler[:, :, :2].transpose(2, 0, 1)
        p, q, r = omega.transpose(2, 0, 1)
        rate = p + (q*np.sin(roll)+r*np.cos(roll))*np.tan(pitch)
        line = .65*np.arctan2(v[:,:,1], v[:,:,0]) + .16*pos[:,:,1]/self.speed
        data = np.stack((roll, rate, line, np.linalg.norm(v, axis=2), pos[:,:,2], v[:,:,2]), axis=2)
        mean = beat(phase, data)
        if mean is None:  # all slots start together at trim frequency
            return self.trim.copy()
        phi, rate, line, tas, h, w = mean.T
        bank = np.clip(line, -np.radians(3), np.radians(3))
        dd = -1.6*(phi-PHASE_ROLL[self.speed]-bank)-.2*rate
        ev, eh, dv = tas-ref[:,0], h-ref[:,1], ref[:,0]-self.speed
        df = -.4*ev + .28*dv + .35*w - .04*eh
        ds = .56*ev + .84*dv + 1.08*w + .55*eh
        return allocate(self.trim, df, ds, dd)
