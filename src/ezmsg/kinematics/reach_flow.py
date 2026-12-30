"""Generate center-out velocity plans from a fitted conditional flow using NumPy."""

from pathlib import Path

import numpy as np

from .trajectory import DT, Plan, ReachLibrary, _xy

# Spherical-radial cubature. Paired orthogonal directions reproduce the
# standard Gaussian mean and covariance. Average *after* nonlinear decoding.
_axes = np.linalg.qr(np.random.default_rng(17007).standard_normal((40, 40)))[0]
_MEAN_POINTS = np.vstack((_axes, -_axes)) * np.sqrt(40)


def open_planner(path, seed=None):
    """Load a fitted .flow.npz profile or a recorded reach library."""
    if Path(path).name.endswith(".flow.npz"):
        return ReachFlow(path, seed=seed)
    return ReachLibrary(path, seed=seed)


class ReachFlow:
    """A 40-dimensional flow over velocity in the target frame. No trial lookup."""

    task = "centerout"

    def __init__(self, path, seed=None):
        self.rng = np.random.default_rng(seed)
        with np.load(path, allow_pickle=False) as f:
            if (
                f["version"].item() != 1
                or f["kind"].item() != "sqrt_velocity_flow"
                or f["task"].item() != self.task
                or f["dt"].item() != DT
            ):
                raise ValueError("Unsupported movement profile")
            self.pin, self.qc = str(f["pin"].item()), str(f["qc"].item())
            if not self.pin or not self.qc:
                raise ValueError("Missing movement profile identity")

            def get(key, shape):
                x = np.asarray(f[key], dtype=np.float32, order="C")
                if x.shape != shape or not np.isfinite(x).all():
                    raise ValueError(f"Invalid {key}, expected {shape}")
                return x

            self.basis = get("basis", (40, 138))
            sizes = (51, 128, 128, 128, 40)
            self.layers = [(get(f"w{i}", (b, a)), get(f"b{i}", (b,))) for i, (a, b) in enumerate(zip(sizes, sizes[1:]))]

        # The training integrator uses 12 uniform Euler steps.
        u = np.arange(12, dtype=np.float32) / 12
        self.clock = np.column_stack([u, np.sin(3.14159 * u), np.cos(3.14159 * u)])
        t = np.clip((np.arange(70) - 45) / 24, 0, 1)
        self.tail = np.diff(t**3 * (10 - 15 * t + 6 * t * t))[:, None]

    def _velocities(self, goal, delay, home, noise):
        """Decode a batch of latent points for one cue, including endpoint closure."""
        radius = np.hypot(*goal)
        x, y = goal / radius
        # Bound network inputs outside the fitted range. Extrapolate spatially.
        distance = min(0.19, max(0.015, radius))
        z = np.empty((len(noise), 51), dtype=np.float32)
        z[:, :40] = noise
        z[:, 40:48] = (x, y, x * x - y * y, 2 * x * y, (distance - 0.08) / 0.04, 2 * min(delay, 1.0), delay < 0.1, home)
        for clock in self.clock:
            z[:, -3:] = clock
            h = z
            for weight, bias in self.layers[:-1]:
                a = h @ weight.T + bias
                h = a / (1 + np.exp(np.minimum(-a, 88.0)))
            weight, bias = self.layers[-1]
            z[:, :40] += (h @ weight.T + bias) / 12

        raw = (z[:, :40] @ self.basis).reshape(-1, 69, 2).astype(float)
        velocity = raw * np.linalg.norm(raw, axis=-1, keepdims=True)
        speed = np.linalg.norm(velocity, axis=-1, keepdims=True)
        total = speed.sum(1, keepdims=True)
        if (total <= 1e-8).any():
            raise ValueError("Degenerate flow generated a stationary reach")
        # Preserve up to 10 mm of landing error until 900 ms. Smoothly close
        # the remaining gap over the last 480 ms, without a terminal jump.
        delta = np.array([distance / DT, 0.0]) - velocity.sum(1, keepdims=True)
        late = 0.01 / np.maximum(0.01, DT * np.linalg.norm(delta, axis=-1, keepdims=True))
        velocity += ((1 - late) * speed / total + late * self.tail) * delta
        return (velocity @ np.array([[x, y], [-y, x]])) * (radius / distance)

    def _generate(self, goal, delay, home, noise):
        """Render one specified latent point for profile export parity checks."""
        return Plan(self._velocities(goal, delay, home, np.asarray(noise)[None])[0])

    def _plan(self, delay, delta, home, cue, origin, *, mean):
        if not np.isfinite(delay) or delay < 0:
            raise ValueError("Expected a nonnegative, finite preparation delay")
        if cue is not None or origin is not None:
            raise ValueError("Layout IDs and origins are maze-only")
        goal = _xy(delta)
        if not goal.any():
            return Plan([[0, 0]])
        # Every recorded homeward movement had zero cue-to-go delay. A task
        # may wait before go, but we have no fit for its effect on return speed.
        noise = _MEAN_POINTS if mean else self.rng.standard_normal((1, 40))
        return Plan(self._velocities(goal, 0.0 if home else delay, home, noise).mean(axis=0))

    def sample(self, delay, *, delta=None, home=False, cue=None, origin=None):
        """Generate one complete plan. Use a displacement in metres and delay in seconds."""
        return self._plan(delay, delta, home, cue, origin, mean=False)

    def mean(self, delay, *, delta=None, home=False, cue=None, origin=None):
        """Approximate conditional mean velocity without advancing the sample generator."""
        return self._plan(delay, delta, home, cue, origin, mean=True)
