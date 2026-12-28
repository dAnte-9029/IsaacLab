"""Instrument the frozen Guidance function without modifying its module."""
from types import FunctionType
import numpy as np
import c1c
from mirror import mirror


def quantize(x):
    return np.copysign(np.floor(np.abs(x)*20+.5)/20, x)


def gain(g, trim, eps):
    # Equivalent physical L/R scaling, in G common/differential coordinates.
    out = g.astype(float)
    out[:, 1:3] += eps*(out[:, 2:0:-1]-trim[:, 2:0:-1])
    return out


class Law(c1c.Guidance):
    def __init__(self, speed, trim_g, branch):
        super().__init__(speed, mirror(trim_g))
        self.branch, self.center = branch, trim_g
        fn = c1c.Guidance.control
        self.step_fn = FunctionType(fn.__code__, dict(fn.__globals__, allocate=self.mix, beat=self.mean))

    def mean(self, *args):
        m = c1c.beat(*args)
        self.obs = m if m is not None else np.zeros((len(self.trim), 6))
        return m

    def mix(self, trim, df, ds, dd):
        self.used = (np.zeros_like(ds) if self.active == 'S0' else
                     quantize(ds) if self.active == 'Q' else ds)
        return c1c.allocate(trim, df, self.used, dd)

    def command(self, samples, mode, n):
        self.active = self.branch if n >= 300 else 'B'
        self.used = np.zeros(len(self.trim))
        u, raw = self.step_fn(self, samples, mode, n)
        g = mirror(u)
        eps = {'E+': .01, 'E-': -.01}.get(self.active, 0.)
        return gain(g, self.center, eps), raw, self.obs, self.used, g
