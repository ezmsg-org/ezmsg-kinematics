from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from ezmsg.kinematics.schedule import ReachSchedule
from ezmsg.kinematics.trajectory import Plan


def test_shared_clock_and_splices():
    s = ReachSchedule()
    cue = s.cue(9.9, [0.5, 0.2], [0.9, 0.2])
    a = s.start(cue.plan_id, 9.9, Plan([[1, 0]] * 20), go_at=10)
    assert s.at(9.89) is None and s.at(9.91) is a
    assert a.frame == "xy-right-up-m" and a.dt == 0.02
    np.testing.assert_allclose(s.preview(9.99, [0, 1]), [[0.5, 0], [1, 0]])
    b = s.revise(a.plan_id, 10.03, Plan([[0, 2]] * 10))
    assert b.go_at == 10 and b.revision == a.revision + 1
    assert s.at(10.029) is a and s.at(10.03) is b
    np.testing.assert_allclose(a.position(10.03), b.position(10.03))
    c = s.cancel(a.plan_id, 10.055)
    np.testing.assert_allclose(c.position(11), [0.53, 0.25])
    np.testing.assert_allclose(s.preview(10, [0, 1, 2, 3]), [[1, 0], [0.5, 1], [0, 1.5], [0, 0]], atol=1e-11)
    with pytest.raises(ValueError):
        s.revise(a.plan_id, 11, Plan([[1, 1]]))
    d = s.cue(11, [0.53, 0.25], [0.5, 0.2], home=True)
    assert d.home and d.plan_id != a.plan_id
    with pytest.raises(ValueError):
        s.cancel(a.plan_id, 11)
    with pytest.raises(ValueError):
        s.cancel(d.plan_id, 10)
    with pytest.raises(FrozenInstanceError):
        a.revision = 42
    with pytest.raises(FrozenInstanceError):
        a.plan.velocity = None
    with pytest.raises(ValueError):
        a.plan.velocity.flags.writeable = True


def test_early_cancellation_and_discontinuous_origins():
    s = ReachSchedule()
    c = s.cue(0, [0, 0], [1, 0])
    s.start(c.plan_id, 0, Plan([[1, 0]]), go_at=0.2)
    s.cancel(c.plan_id, 0.1)
    b = s.cue(0.12, [1, 1], [2, 2])
    s.start(b.plan_id, 0.12, Plan([[2, 2]]))
    np.testing.assert_allclose(s.preview(0, [0, 5, 6, 10]), 0)
    np.testing.assert_allclose(s.preview(0.12, [0]), [[2, 2]])
