"""Finite, prospective XY reaches in SI units. Times refer to 20 ms bins from go."""

from dataclasses import dataclass

import numpy as np

DT = 0.02


def _xy(value):
    a = np.asarray(value, dtype=float)
    if a.shape != (2,) or not np.isfinite(a).all():
        raise ValueError("Expected a finite XY pair in metres")
    return a


@dataclass(frozen=True, slots=True, eq=False)
class Plan:
    """A complete reach with piecewise constant, already smoothed velocities."""

    velocity: np.ndarray
    displacement: np.ndarray

    def __init__(self, velocity):
        v = np.array(velocity, dtype=float, copy=True)
        if v.ndim != 2 or v.shape[1] != 2 or not len(v) or not np.isfinite(v).all():
            raise ValueError("Expected finite velocity [time, 2] in m/s")
        # Immutable backing buffers also prevent a consumer re-enabling write access.
        displacement = np.vstack(([0.0, 0.0], DT * v.cumsum(0)))
        for name, a in (("velocity", v), ("displacement", displacement)):
            object.__setattr__(self, name, np.frombuffer(a.tobytes(), dtype=float).reshape(a.shape))

    @classmethod
    def from_raw(cls, velocity):
        """Apply the centered three-bin boxcar once, assuming rest on either side."""
        v = np.pad(cls(velocity).velocity, ((1, 1), (0, 0)))
        return cls((v[:-2] + v[1:-1] + v[2:]) / 3)

    def position(self, seconds):
        """Displacement from go, constant before and after the plan."""
        u = np.clip(np.asarray(seconds) / DT, 0, len(self.velocity))
        k = np.minimum(u.astype(int), len(self.velocity) - 1)
        return self.displacement[k] + (u - k)[..., None] * DT * self.velocity[k]

    def preview(self, bins):
        """Read selected integer bin indices, with zero velocity outside the plan."""
        k = np.asarray(bins)
        n = len(self.velocity)
        return np.where(((k >= 0) & (k < n))[..., None], self.velocity[k.clip(0, n - 1)], 0.0)

    def avoids(self, origin, rectangles):
        """Test every point-cursor segment against open boxes (x, y, half-width, half-height)."""
        boxes = np.asarray(rectangles, dtype=float)
        if boxes.ndim != 2 or boxes.shape[1] != 4 or (boxes[:, 2:] <= 0).any() or not np.isfinite(boxes).all():
            raise ValueError("Invalid rectangles")
        p = _xy(origin) + self.displacement[:-1, None] - boxes[:, :2]
        v = DT * self.velocity[:, None]
        parallel = v == 0
        denom = np.where(parallel, 1.0, v)
        a, b = (-boxes[:, 2:] - p) / denom, (boxes[:, 2:] - p) / denom
        enter = np.where(parallel, 0.0, np.minimum(a, b)).max(-1).clip(min=0)
        leave = np.where(parallel, np.abs(p) < boxes[:, 2:], np.maximum(a, b)).min(-1).clip(max=1)
        return not (enter < leave).any()


def _spread_peak(velocity, limit):
    """Broaden an excessive donor peak without changing integrated displacement."""
    if np.linalg.norm(velocity, axis=1).max() <= limit:
        return velocity
    # Symmetric extension preserves the sum, including at either endpoint.
    for half in (1, 2, 4, 8, 16, 32):
        padded = np.pad(velocity, ((half, half), (0, 0)), mode="symmetric")
        candidate = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1, axis=0).mean(-1)
        if np.linalg.norm(candidate, axis=1).max() <= limit:
            return candidate
    raise ValueError("Requested displacement exceeds the donor speed envelope")


class ReachLibrary:
    """Sample whole training reaches, keeping each path paired with its timing."""

    def __init__(self, path, seed=None):
        with np.load(path, allow_pickle=False) as f:
            if f["version"].item() != 1 or f["dt"].item() != DT:
                raise ValueError("Unsupported reach library")
            self.pin = str(f["pin"].item())
            self.qc = str(f["qc"].item())
            self.task = str(f["task"].item())
            self.velocity = f["velocity"]
            n = len(self.velocity)
            if self.velocity.shape != (n, 69, 2) or not n or not np.isfinite(self.velocity).all():
                raise ValueError("Invalid donor velocities")
            self.cue, self.delay, self.delta = f["cue"], f["delay"], f["delta"]
            if self.task == "centerout":
                self.home = f["home"]
                if self.home.shape != (n,) or self.home.dtype.kind != "b":
                    raise ValueError("Invalid reach roles")
            elif self.task == "maze":
                self.origin, self.goal, self.rect, self.offsets = f["origin"], f["goal"], f["rect"], f["offsets"]
                if (
                    self.origin.shape != (n, 2)
                    or self.goal.shape != (n, 2)
                    or not np.isfinite(self.origin).all()
                    or not np.isfinite(self.goal).all()
                    or self.offsets.dtype.kind != "i"
                    or self.offsets.shape != (n + 1,)
                    or self.offsets[0] != 0
                    or self.offsets[-1] != len(self.rect)
                    or (np.diff(self.offsets) < 0).any()
                ):
                    raise ValueError("Invalid layout")
            else:
                raise ValueError("Unknown reach task")
        if (
            self.cue.shape != (n,)
            or self.delay.shape != (n,)
            or self.delta.shape != (n, 2)
            or not np.isfinite(self.delay).all()
            or not np.isfinite(self.delta).all()
        ):
            raise ValueError("Invalid donor metadata")
        if self.task == "centerout":
            self._peak = np.linalg.norm(self.velocity, axis=2).max()
            self._extent = max(np.linalg.norm(self.delta, axis=1).max(), 1e-6)
        self.rng = np.random.default_rng(seed)

    def sample(self, delay, *, delta=None, home=False, cue=None, origin=None):
        """Center-out needs a displacement. Maze requires a known layout ID."""
        if not np.isfinite(delay) or delay < 0:
            raise ValueError("Delay must be finite and nonnegative")
        if self.task == "centerout":
            if origin is not None or cue is not None:
                raise ValueError("Layout IDs and origins are maze-only")
            goal = _xy(delta)
            if not goal.any():
                return Plan([[0, 0]])
            role = self.home == home
            eligible = role & ((self.delay < 0.10) == (delay < 0.10))
            if not eligible.any():
                eligible = role if role.any() else np.ones_like(role)
            distance = np.linalg.norm(self.delta - goal, axis=1)
            cue = self.cue[np.argmin(np.where(eligible, distance, np.inf))]
        elif cue is None or delta is not None:
            raise ValueError("Maze requires a known cue and uses its recorded goal")
        ids = np.flatnonzero(self.cue == cue)
        if not len(ids):
            raise ValueError("Unknown cue")
        if self.task == "maze":
            start = _xy(self.origin[ids].mean(0) if origin is None else origin)
            goal = _xy(self.goal[ids[0]]) - start
            lo, hi = self.offsets[ids[0] : ids[0] + 2]
            boxes = self.rect[lo:hi]
        weights = np.exp(-0.5 * ((self.delay[ids] - delay) / 0.12) ** 2) + 3 / len(ids)
        for i in self.rng.choice(ids, len(ids), replace=False, p=weights / weights.sum()):
            v = self.velocity[i].astype(float)
            x, y = DT * v.sum(0)
            norm = x * x + y * y
            if norm < 1e-8:
                continue
            # Align the net displacement with the requested target.
            a, b = np.array([[x, y], [-y, x]]) @ goal / norm
            transformed = v @ np.array([[a, b], [-b, a]])
            scale = np.hypot(a, b)
            if self.task == "centerout" and not 2 / 3 <= scale <= 1.5:
                # A near-closed path can have substantial speed despite tiny
                # net displacement. Uniform scaling would amplify every turn.
                transformed /= scale
                speed = np.linalg.norm(transformed, axis=1, keepdims=True)
                transformed += speed / speed.sum() * (goal / DT - transformed.sum(0))
            if self.task == "centerout":
                limit = self._peak * max(1.0, np.linalg.norm(goal) / self._extent)
                transformed = _spread_peak(transformed, limit)
            plan = Plan(transformed)
            if self.task == "centerout" or plan.avoids(start, boxes):
                return plan
        raise ValueError("No feasible donor for this reach")
