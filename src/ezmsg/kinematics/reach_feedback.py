"""Delayed position feedback for an intended reach, in metres and seconds."""

import math
from collections import deque

import numpy as np

from .trajectory import DT, _xy


class ReachFeedback:
    """Track a nominal path with the continuous policy from the perturbation study.

    Create one per reach. Supply observations in chronological order, with the
    actual and nominal cursor positions aligned to the same display frame.
    """

    def __init__(self, *, delay=0.14, gain=4.0, deadband=0.003, limit=0.25):
        if not all(math.isfinite(x) and x >= 0 for x in (delay, gain, deadband, limit)):
            raise ValueError("Feedback settings must be finite and nonnegative")
        self.delay = delay
        self.gain = gain
        self.deadband = deadband
        self.limit = limit
        self._pending = deque()
        self._previous = None
        self._error = np.zeros(2)
        self._velocity = np.zeros(2)

    def step(self, at, nominal, cursor):
        """Return a corrective velocity in m/s without differentiating the cursor."""
        if not math.isfinite(at) or (self._previous is not None and at < self._previous):
            raise ValueError("Expected a finite monotonic frame time")
        error = _xy(nominal) - _xy(cursor)
        if self._previous == at:
            return self._velocity.copy()
        dt = DT if self._previous is None else at - self._previous
        self._previous = at
        self._pending.append((at + self.delay, error))
        while self._pending and self._pending[0][0] <= at + 1e-9:
            _, self._error = self._pending.popleft()
        distance = np.linalg.norm(self._error)
        speed = min(self.limit, self.gain * max(0.0, distance - self.deadband))
        wanted = self._error * (speed / max(distance, 1e-9))
        # Match the study's 0.35 update weight at 50 Hz across display rates.
        self._velocity += (1 - 0.65 ** (dt / DT)) * (wanted - self._velocity)
        if speed == 0 and np.linalg.norm(self._velocity) < 1e-7:
            self._velocity.fill(0)
        return self._velocity.copy()
