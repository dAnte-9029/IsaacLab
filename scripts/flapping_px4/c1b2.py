"""C1B.2. World +X, FLU, SI and radians except C1A initial vector."""
from collections import deque
import json
import numpy as np
from scipy.spatial.transform import Rotation
from c1a_math import ROOT, perturb
from c1b_control import Feedback

CASES = ["base", "roll+", "roll-", "side+", "side-", "yaw+", "yaw-", "y+", "y-"]
MODES = ["inner", "heading", "line"]
BANDS = np.array([.10, .5, .2])  # beat mean y (m), heading and course (deg)
DWELL = 5.


def initial(speed):
    x = np.array(json.loads((ROOT / f"docs/audits/2026-12-22-c1a/{speed}.json").read_text())["x"])
    batch = np.tile(x, (len(CASES), 1))
    offset = np.zeros(len(batch))
    for i, sign in enumerate([1, -1]):
        batch[1+i] = perturb(x, roll=.5*sign)
        batch[3+i] = perturb(x, side=.1*sign)
        batch[5+i, 5] += 2*sign
        batch[5+i, :3] = Rotation.from_euler("z", 2*sign, degrees=True).apply(x[:3])
        offset[7+i] = .5*sign
    return batch, offset


def reference(archive, speed, f):
    weights = Feedback("diff", f, 0).weights
    with np.load(archive / f"baseline{round(100*speed)}/run_{speed}.npz") as z:
        assert z["phase"][0, 0] == 0
        np.testing.assert_allclose(z["frequency"][0, 0], f, atol=1e-6)
        roll = z["euler"][:8*len(weights):8, 0, 0]
    return np.average(roll, weights=weights)


class Cascade:
    def __init__(self, mode, speed, f, ref):
        assert mode in MODES
        self.mode, self.speed = mode, speed
        self.pd = Feedback("diff", f, 0)
        self.pd.reference = ref
        self.history = deque(maxlen=len(self.pd.weights))

    def step(self, z):
        u = self.pd(z["euler"], z["omega"])[:, 0].copy()
        vx, vy = z["velocity"][:, :2].T
        angle = z["euler"][:, 2] if self.mode == "heading" else np.arctan2(vy, vx)
        error = .65 * angle
        if self.mode == "line":
            error = error + .16 * z["position"][:, 1] / self.speed
        self.history.append(error)
        bank = np.zeros_like(u)
        if self.mode != "inner" and len(self.history) == self.history.maxlen:
            bank = np.clip(np.average(self.history, axis=0, weights=self.pd.weights),
                           -np.radians(3), np.radians(3))
        return u + 1.6 * bank, bank
