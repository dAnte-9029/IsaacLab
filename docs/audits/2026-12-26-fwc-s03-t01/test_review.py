"""Synthetic unit checks, no plant imports."""
import unittest

import numpy as np
from numpy.testing import assert_allclose as eq

from review import B, FRD_FLU, G_FRD, HZ, about, integral, mixed, pwm, skew


class Checks(unittest.TestCase):
    def test_pwm(self):
        u = np.array([[1., -1., 0., 1.], [-1., 1., 1., -1.], [-.36, .132, .632, -.116]])
        p = pwm(u)
        eq(p[:2], [[1000, 1000, 1100, 800], [2200, 2200, 1900, 1800]])
        eq(pwm(p, True), u)
        l, r = u[:, :2].T
        eq(p[:, :2].mean(1)-1600, 300*(r-l))
        eq((p[:, 1]-p[:, 0])/2, 300*(l+r))

    def test_mix(self):
        x = np.array([[1., 0.], [0., 1.], [1., 1.], [1., -1.]])
        eq(x @ B/2, [[.5, .5], [.5, -.5], [1, 0], [0, 1]])
        eq(x[:, ::-1] @ B/2, (x @ B/2)*[1, -1])
        eq(mixed(np.diag([1.01, .99])) @ [0, 10.4], [.104, 10.4])
        eq(mixed(np.array([[1., .1], [0., 1.]])), [[1.05, -.05], [.05, .95]])
        eq((np.clip([11., -9.], -10, 10)-[11., -9.]) @ B/2, [-.5, -.5])
        eq(skew([182.3, -182.3], [.0005, -.0005]), [.09115, 0])
        eq(skew([182.3, -182.3], .001), [0, .1823])

    def test_frames(self):
        a = FRD_FLU @ G_FRD
        eq(a @ [1, 2, 3], [-1, -2, 3])
        eq(a.T @ a, np.eye(3))
        for axis, out in [([0, 1, 0], [0, 0, 1]), ([0, 0, 1], [0, -1, 0])]:
            eq(np.cross(axis, [-1, 0, 0]), out)
        r = np.array([0, 6.25, 0])*1e-3
        f = np.array([0, 0, 8])
        m = about(np.zeros(3), f, r)
        eq(m, [.05, 0, 0])
        eq(about(a@m, a@f, -a@r), np.zeros(3))

    def test_time(self):
        self.assertEqual(HZ//60, 8)
        self.assertEqual(.2*HZ, 96)
        self.assertAlmostEqual(360/(4096*7.909090996), .011112, places=5)
        self.assertAlmostEqual(np.degrees(2*np.pi*3.6*.001), 1.296)
        q = np.array([[0., 0.], [1., 1.], [2., 2.]])
        cmd = np.array([[0., 0.], [2., 2.]])
        eq(integral(q, cmd, np.array([0., .5, 1., 1.5, 2.]))*HZ,
           np.repeat([[0.], [.125], [.5], [.125], [0.]], 2, axis=1))


if __name__ == "__main__":
    unittest.main()
