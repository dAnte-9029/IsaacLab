"""C1B.1 FLU feedback. Angles in radians, rates in rad/s, time in seconds."""
from collections import deque
import numpy as np


class Feedback:
    def __init__(self, mode, frequency, trim_roll):
        if mode not in ("diff", "coord"):
            raise ValueError(mode)
        self.yaw_gain = 0.35 if mode == "coord" else 0.0
        self.reference = trim_roll + np.deg2rad(0.057)
        # One commanded period at 60 Hz. Oldest sample gets fractional weight.
        period = 60 / frequency
        self.weights = np.ones(int(np.ceil(period)))
        self.weights[0] = period - len(self.weights) + 1
        self.weights /= period
        self.history = deque(maxlen=len(self.weights))

    def __call__(self, euler, omega):
        roll, pitch, _ = euler.T
        p, q, r = omega.T
        yaw_rate = (q * np.sin(roll) + r * np.cos(roll)) / np.cos(pitch)
        roll_rate = p + yaw_rate * np.sin(pitch)
        self.history.append(np.column_stack((roll - self.reference, roll_rate, yaw_rate)))
        if len(self.history) < len(self.weights):
            return np.zeros((len(roll), 2))
        error, rate, yaw = np.average(self.history, axis=0, weights=self.weights).T
        return np.column_stack((-1.6 * error - 0.20 * rate, -self.yaw_gain * yaw))
