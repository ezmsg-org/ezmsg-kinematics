import numpy as np
import pytest

from ezmsg.kinematics.reach_feedback import ReachFeedback
from ezmsg.kinematics.schedule import ReachSchedule
from ezmsg.kinematics.trajectory import Plan


def test_delay_filter_and_limits():
    feedback = ReachFeedback()
    for i in range(7):
        np.testing.assert_array_equal(feedback.step(0.02 * i, [0.04, 0], [0.012, 0]), 0)
    np.testing.assert_allclose(feedback.step(0.14, [0.04, 0], [0.04, 0]), [0.035, 0])
    # An unexpected change in cursor position cannot immediately reverse the reference.
    assert feedback.step(0.16, [0.04, 0], [0.40, 0])[0] > 0.035
    for i in range(9, 100):
        v = feedback.step(0.02 * i, [0, 0], [1, 1])
        assert np.linalg.norm(v) <= 0.25 + 1e-10
    assert v[0] < 0 and v[1] < 0
    with pytest.raises(ValueError, match="monotonic"):
        feedback.step(0.1, [0, 0], [0, 0])
    with pytest.raises(ValueError, match="nonnegative"):
        ReachFeedback(delay=-1)


def test_smoothing_is_time_based():
    for fps in (50, 100, 120, 144):
        controller = ReachFeedback(delay=0)
        controller.step(0, [0, 0], [0.002, 0.001])
        for k in range(1, fps + 1):
            velocity = controller.step(k / fps, [0.028, 0], [0, 0])
        np.testing.assert_allclose(velocity, [0.1 * (1 - 0.65**50), 0])


def test_schedule_integrates_corrections_without_restarting_nominal():
    s = ReachSchedule()
    cue = s.cue(0, [0, 0], [0.06, 0])
    p = Plan([[1, 0]] * 3)
    event = s.start(cue.plan_id, 0, p, go_at=0.2)
    with pytest.raises(ValueError):
        s.correct(cue.plan_id, 0.1, [0.1, 0])
    assert s.correct(cue.plan_id, 0.20, [0, 0]) is event
    a = s.correct(cue.plan_id, 0.23, [0, 0.2])
    b = s.correct(cue.plan_id, 0.25, [0, -0.1])
    assert a.go_at == b.go_at == b.starts_at == 0.2
    assert a.plan is b.plan is p
    np.testing.assert_allclose(b.position(0.255), [0.055, 0])
    np.testing.assert_allclose(s.preview(0.20, [0, 1, 2, 3]), [[1, 0], [1, 0.1], [1, 0.05], [0, -0.1]], atol=1e-12)
    s.cancel(cue.plan_id, 0.27)
    np.testing.assert_allclose(s.preview(0.26, [0, 1]), [[0, -0.05], [0, 0]], atol=1e-12)
    with pytest.raises(ValueError):
        s.correct(cue.plan_id, 0.3, [0, 0.1])
