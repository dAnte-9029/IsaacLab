"""C1C guidance on the C1B.3 inner loops. SI, FLU, angles in radians."""
import numpy as np
from c1b3 import Joint, PHASE_ROLL, allocate, beat, initial

RATE = .35
BANK = 6.5
CASES = dict(base=["base"], open=["open"], step=["step"], ramp=["ramp"],
             turn=["left8", "right8"], small=["left3", "right3"], final=["left", "right"])


def setup(speed, mode):
    return np.repeat(initial(speed, "joint")[1][:1], len(CASES[mode]), axis=0)


def wrap(x):
    return (x + np.pi) % (2*np.pi) - np.pi


def reference(speed, mode, tick):
    size = len(CASES[mode])
    active = tick >= 300
    angle = np.radians([30., -30.]) if active and size == 2 else np.zeros(size)
    goal = 22. if active and mode in ("step", "ramp") else 20.
    height = min(goal, 20 + RATE*max(0, tick-300)/60) if mode == "ramp" else goal
    return angle, goal, height, {"small": 3., "turn": 8.}.get(mode, BANK)


def cross(x, y, angle, speed):
    # Outbound line intersects +X at the nominal switch plus 2.6 s of travel.
    return y*np.cos(angle) - (x-7.6*speed)*np.sin(angle)


class Guidance(Joint):
    def control(self, samples, mode, tick):
        angle, goal, height, cap = reference(self.speed, mode, tick)
        self.buffer.extend(samples)
        phase, euler, omega, v, pos = [
            np.stack([r[k] for r in self.buffer]).astype(float)
            for k in ("phase", "euler", "omega", "velocity", "position")
        ]
        roll, pitch = euler[:, :, :2].transpose(2, 0, 1)
        p, q, r = omega.transpose(2, 0, 1)
        rate = p + (q*np.sin(roll)+r*np.cos(roll))*np.tan(pitch)
        course = np.arctan2(v[:,:,1], v[:,:,0])
        error = np.where(angle == 0, course, wrap(course-angle))
        line = .65*error + .16*cross(pos[:,:,0], pos[:,:,1], angle, self.speed)/self.speed
        mean = beat(phase, np.stack((roll, rate, line, np.linalg.norm(v, axis=2),
                                     pos[:,:,2], v[:,:,2]), axis=2))
        raw = np.zeros((len(angle), 5))
        if mean is None or mode == "open":
            return self.trim.copy(), raw
        phi, rate, line, tas, h, w = mean.T
        bank = np.clip(line, -np.radians(cap), np.radians(cap))
        dd = -1.6*(phi-PHASE_ROLL[self.speed]-bank)-.2*rate
        ev, eh = tas-self.speed, h-height
        df = -.4*ev + .35*w - .04*eh
        ds = .56*ev + 1.08*w + .55*eh
        return allocate(self.trim, df, ds, dd), np.c_[df, ds, np.degrees(dd), np.degrees(line), np.degrees(bank)]
