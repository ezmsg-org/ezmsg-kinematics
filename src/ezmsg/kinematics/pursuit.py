"""Proportional-pursuit reach generator: head at the target, faster the further away it is.

Stdlib-only, scalar in / scalar out, dataclass-backed state, and the same
:func:`step` signature as :mod:`ezmsg.kinematics.min_jerk`, so a caller can swap
the reach model without touching its loop.

:mod:`~ezmsg.kinematics.min_jerk` is a reach with a **deadline**: it plans a
trajectory of duration ``T``, eases in and out over it, and re-plans against the
time remaining. This module is a **servo**. There is no deadline, no duration and
no plan; the command at every step is

    ``v_set = k · (target − position)``, with ``|v_set|`` clamped at ``max_speed``,

and the issued velocity approaches ``v_set`` through a first-order lag of time
constant ``tau_onset``.

What that gives:

* **Always pointed at the target.** The setpoint depends only on where the
  effector is, so a disturbance is answered immediately and by an amount set by
  distance, not by how much time a plan has left. Push it late in a reach and it
  does not correct any harder than it would early on.
* **Constant speed far out, exponential close in.** Beyond ``max_speed / k`` from
  the target the setpoint is clamped, so the effector cruises at ``max_speed``;
  inside that radius the distance decays as ``exp(−k·t)``. It never formally
  arrives: when it has is the caller's decision (a tolerance radius, a hold).
* **A lagging effector is never asked to hurry.** The command is bounded by
  ``max_speed`` whatever the effector does, because the setpoint is clamped and
  the lag only ever mixes the previous command with the setpoint.
* **It eases in.** Pure proportional control steps to full speed at the first
  sample; the onset lag turns that into a ramp.

``max_speed`` is required. Without it the command is proportional to distance,
and an effector that wanders far from the target -- a decoder driving it, say --
is asked for speeds that scale with how far it wandered. Pass 0 to disable the
clamp knowingly.

The onset lag also sets the damping. The effector driven by its own command obeys
``tau_onset · x'' + x' + k·x = k·target``, which is critically damped at
``tau_onset = 1 / (4k)``: the critically damped second-order approach is this
model with that lag, not a separate one, and it is the default -- the softest
onset that never overshoots. Shorter lags are overdamped and approach pure
proportional pursuit. Longer lags are underdamped: a softer onset and a later
peak, at the cost of overshooting the target before settling (with ``k = 2``,
``max_speed = 500`` and a 500-unit reach, a 0.3 s lag overshoots by about 26).
When the command is a label that something else follows rather than what moves
the effector, that overshoot may never happen; when it drives the effector, it
will.

Typical use::

    reach = PursuitReach()
    begin_reach(reach, cue_time, *target_xy, k=2.0, max_speed=500.0)
    while reaching:
        vx, vy = step(reach, now, *effector_xy, movement_allowed=True)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "PursuitReach",
    "begin_reach",
    "reset",
    "step",
]


@dataclass
class PursuitReach:
    """State for one proportional-pursuit reach.

    Lifecycle matches :class:`ezmsg.kinematics.min_jerk.MinJerkReach`:
    :func:`begin_reach` starts (or restarts) a reach, :func:`step` returns a
    velocity, and :func:`reset` marks it inactive.

    Reach state

    * ``t0`` — timestamp the reach started, in the caller's timebase.
    * ``target_x`` and ``target_y`` — target captured at ``begin_reach``.
    * ``k`` — gain, 1/s. Inside the clamp radius the distance decays with time
      constant ``1/k``.
    * ``max_speed`` — clamp on the setpoint speed. 0 disables.
    * ``tau_onset`` — time constant of the first-order lag between setpoint and
      command, s. 0 issues the setpoint directly.
    * ``cmd_vx`` and ``cmd_vy`` — velocity last commanded.
    * ``t_prev`` — timestamp of the previous step.
    * ``active`` — False before ``begin_reach``, after ``reset``, or for a
      non-positive gain.
    """

    t0: float = 0.0
    target_x: float = 0.0
    target_y: float = 0.0
    k: float = 0.0
    max_speed: float = 0.0
    tau_onset: float = 0.0
    cmd_vx: float = 0.0
    cmd_vy: float = 0.0
    t_prev: float = 0.0
    active: bool = False


def begin_reach(
    state: PursuitReach,
    t0: float,
    target_x: float,
    target_y: float,
    k: float,
    *,
    max_speed: float,
    tau_onset: float | None = None,
) -> None:
    """(Re)initialize ``state`` for a reach toward a target.

    ``t0`` is when the reach begins, in whatever timebase the caller passes to
    :func:`step`. Unlike :func:`ezmsg.kinematics.min_jerk.begin_reach` there is no
    start position: a servo has no plan, so where the effector began does not
    enter.

    ``k`` is the gain in 1/s. ``max_speed`` clamps the setpoint speed and is
    required; pass 0 to disable it on purpose. Together they put the edge of
    the constant-speed zone at ``max_speed / k`` from the target.

    ``tau_onset`` is the lag between setpoint and command. ``None`` (the
    default) uses the critically damped ``1 / (4k)``; shorter is overdamped,
    longer is underdamped and overshoots (see the module docstring).

    A non-positive ``k`` leaves the state inactive rather than raising. The
    reach starts from rest.
    """
    state.t0 = float(t0)
    state.t_prev = float(t0)
    state.target_x = float(target_x)
    state.target_y = float(target_y)
    state.k = float(k)
    state.max_speed = max(0.0, float(max_speed))
    if tau_onset is None:
        tau_onset = 1.0 / (4.0 * state.k) if state.k > 0.0 else 0.0
    state.tau_onset = max(0.0, float(tau_onset))
    state.cmd_vx = 0.0
    state.cmd_vy = 0.0
    state.active = state.k > 0.0


def reset(state: PursuitReach) -> None:
    """Mark the reach inactive; subsequent :func:`step` calls return zero."""
    state.active = False


def step(
    state: PursuitReach,
    t: float,
    pos_x: float,
    pos_y: float,
    movement_allowed: bool,
) -> tuple[float, float]:
    """Velocity ``(vx, vy)`` for an effector at ``(pos_x, pos_y)`` at time ``t``.

    ``t`` is in the same timebase as the ``t0`` given to :func:`begin_reach`.

    Returns ``(0.0, 0.0)`` when movement is not allowed or no reach is active.
    While movement is disallowed the command is held at rest, so resuming eases
    in again rather than continuing at the speed it had.
    """
    if not movement_allowed or not state.active:
        if state.active:
            state.cmd_vx = state.cmd_vy = 0.0
            state.t_prev = float(t)
        return 0.0, 0.0

    if float(t) < state.t0:
        return 0.0, 0.0

    dt = float(t) - state.t_prev
    if dt <= 0.0:
        # Repeated or out-of-order timestamp: the previous command still stands.
        return state.cmd_vx, state.cmd_vy

    sx = state.k * (state.target_x - float(pos_x))
    sy = state.k * (state.target_y - float(pos_y))
    if state.max_speed > 0.0:
        speed = math.hypot(sx, sy)
        if speed > state.max_speed:
            scale = state.max_speed / speed
            sx *= scale
            sy *= scale

    # Exact discretisation of the first-order lag for a setpoint held over dt,
    # so the result does not depend on the caller's sample rate.
    a = 1.0 if state.tau_onset <= 0.0 else 1.0 - math.exp(-dt / state.tau_onset)
    state.cmd_vx += a * (sx - state.cmd_vx)
    state.cmd_vy += a * (sy - state.cmd_vy)
    state.t_prev = float(t)
    return state.cmd_vx, state.cmd_vy
