"""Contract for the proportional-pursuit reach generator.

The weight-bearing tests: the command is bounded by ``max_speed`` whatever the
effector does; inside the clamp radius an effector driven by its own command
follows the closed-form second-order approach (critically damped at the
default lag); and the command depends on where the effector is, not on how long
the reach has been running.
"""

from __future__ import annotations

import inspect
import math

import pytest

from ezmsg.kinematics import min_jerk, pursuit

DISTANCE = 500.0
K = 2.0
MAX_SPEED = 500.0
DT = 1.0 / 1000.0


def _begin(*, k=K, max_speed=MAX_SPEED, target=(DISTANCE, 0.0), t0=0.0, **kwargs) -> pursuit.PursuitReach:
    state = pursuit.PursuitReach()
    pursuit.begin_reach(state, t0, target[0], target[1], k, max_speed=max_speed, **kwargs)
    return state


def _drive(state, *, duration=4.0, dt=DT, start=(0.0, 0.0), follow=1.0, perturb=None):
    """Move the effector by ``follow`` times the command each step (forward Euler).

    ``perturb(t, x, y) -> (x, y)`` stands in for anything else pushing it.
    """
    x, y = start
    trace = []
    for i in range(int(round(duration / dt))):
        t = state.t0 + (i + 1) * dt
        vx, vy = pursuit.step(state, t, x, y, movement_allowed=True)
        trace.append((t, x, y, vx, vy))
        x += follow * vx * dt
        y += follow * vy * dt
        if perturb is not None:
            x, y = perturb(t, x, y)
    return trace


def _speeds(trace):
    return [math.hypot(vx, vy) for *_, vx, vy in trace]


class TestPlanning:
    def test_a_reach_starts_from_rest(self):
        state = _begin()
        assert (state.cmd_vx, state.cmd_vy) == (0.0, 0.0)
        assert pursuit.step(state, state.t0, 0.0, 0.0, True) == (0.0, 0.0)

    def test_the_default_lag_is_critically_damped(self):
        assert _begin(k=2.0).tau_onset == pytest.approx(0.125)
        assert _begin(k=0.5).tau_onset == pytest.approx(0.5)

    def test_an_explicit_lag_is_kept(self):
        assert _begin(tau_onset=0.3).tau_onset == pytest.approx(0.3)
        assert _begin(tau_onset=0.0).tau_onset == 0.0

    def test_max_speed_must_be_stated(self):
        with pytest.raises(TypeError):
            pursuit.begin_reach(pursuit.PursuitReach(), 0.0, DISTANCE, 0.0, K)

    def test_a_non_positive_gain_is_inactive_rather_than_an_error(self):
        assert not _begin(k=0.0).active
        assert not _begin(k=-1.0).active

    def test_step_has_the_same_signature_as_min_jerk(self):
        # The point of the module: swap the model without touching the loop.
        assert inspect.signature(pursuit.step).parameters.keys() == inspect.signature(min_jerk.step).parameters.keys()


class TestCommand:
    def test_it_points_at_the_target_from_anywhere(self):
        state = _begin(tau_onset=0.0)
        for i, (x, y) in enumerate([(0.0, 0.0), (900.0, 300.0), (500.0, -40.0), (-200.0, 700.0)]):
            vx, vy = pursuit.step(state, 0.01 * (i + 1), x, y, True)
            dx, dy = DISTANCE - x, -y
            assert vx * dy - vy * dx == pytest.approx(0.0, abs=1e-6)  # parallel
            assert vx * dx + vy * dy > 0.0  # and toward, not away

    def test_far_out_it_cruises_at_max_speed(self):
        state = _begin(tau_onset=0.0)
        assert math.hypot(*pursuit.step(state, 0.01, -2000.0, 0.0, True)) == pytest.approx(MAX_SPEED)

    def test_inside_the_clamp_radius_speed_is_proportional_to_distance(self):
        state = _begin(tau_onset=0.0)
        radius = MAX_SPEED / K
        for i, d in enumerate((0.9 * radius, 0.5 * radius, 0.1 * radius)):
            vx, vy = pursuit.step(state, 0.01 * (i + 1), DISTANCE - d, 0.0, True)
            assert math.hypot(vx, vy) == pytest.approx(K * d)

    def test_the_clamp_is_off_when_max_speed_is_zero(self):
        state = _begin(max_speed=0.0, tau_onset=0.0)
        assert math.hypot(*pursuit.step(state, 0.01, -2000.0, 0.0, True)) == pytest.approx(K * 2500.0)

    def test_the_onset_lag_is_a_first_order_ramp(self):
        # A held effector: the setpoint is constant, so the command follows
        # 1 - exp(-t / tau) toward it, whatever the sample rate.
        for dt in (1.0 / 1000.0, 1.0 / 60.0):
            state = _begin(tau_onset=0.3)
            trace = _drive(state, duration=0.3, dt=dt, follow=0.0)
            assert _speeds(trace)[-1] == pytest.approx(MAX_SPEED * (1.0 - math.exp(-1.0)), rel=1e-9)


class TestBounds:
    @pytest.mark.parametrize("follow", [0.0, 0.3, 1.0])
    def test_the_command_never_exceeds_max_speed(self, follow):
        # Held, lagging, or following: the lag only mixes bounded vectors.
        for tau in (0.0, 0.125, 0.3, 1.0):
            trace = _drive(_begin(tau_onset=tau), follow=follow, start=(-3000.0, 800.0))
            assert max(_speeds(trace)) <= MAX_SPEED + 1e-9

    def test_a_held_effector_keeps_being_asked_to_move(self):
        trace = _drive(_begin(), follow=0.0)
        assert min(_speeds(trace)[-100:]) == pytest.approx(MAX_SPEED)


class TestApproach:
    def _approach_error(self, tau):
        """Max gap between the driven effector and the closed-form linear approach
        from rest, with the clamp off so the dynamics are linear throughout."""
        state = _begin(max_speed=0.0, tau_onset=tau)
        trace = _drive(state, duration=4.0, dt=1e-4)
        # tau x'' + x' + k x = k D, x(0) = x'(0) = 0.
        disc = 1.0 - 4.0 * tau * K
        worst = 0.0
        for t, x, *_ in trace[::100]:
            t -= 1e-4  # x is the position the step saw, reached one step earlier
            if abs(disc) < 1e-12:
                w = 2.0 * K
                e = (1.0 + w * t) * math.exp(-w * t)
            else:
                r = math.sqrt(disc)
                s1, s2 = (-1.0 + r) / (2.0 * tau), (-1.0 - r) / (2.0 * tau)
                e = (s2 * math.exp(s1 * t) - s1 * math.exp(s2 * t)) / (s2 - s1)
            worst = max(worst, abs(x - DISTANCE * (1.0 - e)))
        return worst

    def test_at_the_default_lag_it_is_the_critically_damped_approach(self):
        assert self._approach_error(1.0 / (4.0 * K)) < 0.5

    def test_with_a_shorter_lag_it_is_the_overdamped_approach(self):
        assert self._approach_error(0.05) < 0.5

    def test_with_no_lag_distance_decays_exponentially(self):
        state = _begin(max_speed=0.0, tau_onset=0.0)
        trace = _drive(state, duration=2.0, dt=1e-4)
        for t, x, *_ in trace[::1000]:
            assert DISTANCE - x == pytest.approx(DISTANCE * math.exp(-K * (t - 1e-4)), rel=2e-3)

    def test_at_or_below_the_critical_lag_it_does_not_overshoot(self):
        for tau in (0.0, 0.05, 1.0 / (4.0 * K)):
            for max_speed in (0.0, MAX_SPEED):
                trace = _drive(_begin(max_speed=max_speed, tau_onset=tau), duration=6.0)
                assert max(x for _t, x, *_ in trace) <= DISTANCE + 1e-6

    def test_above_the_critical_lag_it_overshoots(self):
        trace = _drive(_begin(tau_onset=0.3), duration=6.0)
        assert max(x for _t, x, *_ in trace) > DISTANCE + 5.0

    def test_it_settles_on_the_target(self):
        for tau in (None, 0.3):
            kwargs = {} if tau is None else {"tau_onset": tau}
            trace = _drive(_begin(**kwargs), duration=8.0)
            _t, x, y, vx, vy = trace[-1]
            assert math.hypot(x - DISTANCE, y) < 0.5
            assert math.hypot(vx, vy) < 1.0


class TestNoDeadline:
    def test_the_command_depends_on_position_not_time(self):
        # Same position, same command, however long the reach has been running.
        early = _begin(tau_onset=0.0)
        late = _begin(tau_onset=0.0)
        a = pursuit.step(early, 0.2, 300.0, 50.0, True)
        b = pursuit.step(late, 7.0, 300.0, 50.0, True)
        assert a == pytest.approx(b)

    def test_a_disturbance_is_answered_by_distance(self):
        # Knock the effector off-axis mid-reach: it heads straight back at the
        # target and still settles there.
        def knock(t, x, y):
            return (x, y + 150.0) if abs(t - 0.5) < DT / 2 else (x, y)

        trace = _drive(_begin(), duration=8.0, perturb=knock)
        _t, x, y, *_ = trace[-1]
        assert math.hypot(x - DISTANCE, y) < 0.5
        assert max(abs(y) for _t, _x, y, *_ in trace) <= 150.0 + 1e-6


class TestGating:
    def test_no_velocity_before_a_reach_is_begun(self):
        assert pursuit.step(pursuit.PursuitReach(), 1.0, 0.0, 0.0, True) == (0.0, 0.0)

    def test_no_velocity_when_movement_disallowed(self):
        assert pursuit.step(_begin(), 0.5, 0.0, 0.0, False) == (0.0, 0.0)

    def test_resuming_after_a_pause_eases_in_again(self):
        state = _begin(tau_onset=0.3)
        _drive(state, duration=1.0, follow=0.0)
        assert math.hypot(state.cmd_vx, state.cmd_vy) > 0.9 * MAX_SPEED
        pursuit.step(state, 1.5, 0.0, 0.0, False)
        vx, vy = pursuit.step(state, 1.5 + DT, 0.0, 0.0, True)
        assert math.hypot(vx, vy) < 0.01 * MAX_SPEED

    def test_reset_stops_the_reach(self):
        state = _begin()
        pursuit.reset(state)
        assert pursuit.step(state, 1.0, 0.0, 0.0, True) == (0.0, 0.0)

    def test_a_timestamp_before_the_reach_yields_nothing(self):
        assert pursuit.step(_begin(t0=10.0), 9.0, 0.0, 0.0, True) == (0.0, 0.0)


class TestDeterminism:
    def test_a_repeated_timestamp_returns_the_previous_command(self):
        state = _begin()
        first = pursuit.step(state, 0.1, 0.0, 0.0, True)
        assert pursuit.step(state, 0.1, 123.0, 45.0, True) == first

    def test_the_timebase_offset_does_not_matter(self):
        a = _drive(_begin(t0=0.0), duration=1.0)
        b = _drive(_begin(t0=12345.0), duration=1.0)
        for (_, xa, ya, vxa, vya), (_, xb, yb, vxb, vyb) in zip(a, b):
            assert (vxa, vya) == pytest.approx((vxb, vyb), rel=1e-6, abs=1e-6)
