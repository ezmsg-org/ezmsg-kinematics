import numpy as np
import pytest

from ezmsg.kinematics.trajectory import Plan, ReachLibrary


def test_clock_smoothing_and_intersections():
    p = Plan([[1, 0], [0, 2]])
    np.testing.assert_allclose(p.position(0.03), [0.02, 0.02])
    np.testing.assert_allclose(p.position(9), [0.02, 0.04])
    np.testing.assert_array_equal(p.preview([-1, 1, 2]), [[0, 0], [0, 2], [0, 0]])
    assert not p.avoids([0, 0], [[0.01, 0, 0.001, 0.001]])
    assert p.avoids([0, 0], [[0.01, 0.001, 0.001, 0.001]])
    np.testing.assert_allclose(Plan.from_raw([[0, 0], [3, 0], [0, 0]]).velocity, [[1, 0]] * 3)
    with pytest.raises(ValueError):
        Plan([[np.inf, 0]])


def test_retarget_and_maze_rejection(tmp_path):
    bank = tmp_path / "bank.npz"
    v = np.zeros((1, 69, 2))
    v[0, :2, 0] = [1, 2]
    kw = dict(version=1, dt=0.02, pin="test", qc="verified", velocity=v, delay=[0.2], delta=[[0.06, 0]], cue=[11])
    np.savez(bank, task="centerout", home=[False], **kw)
    p = ReachLibrary(bank).sample(0.2, delta=[0, -0.12])
    np.testing.assert_allclose(p.position(0.02), [0, -0.04])
    np.testing.assert_allclose(p.position(2), [0, -0.12])
    np.savez(bank, task="maze", origin=[[0, 0]], goal=[[0.06, 0]], rect=[[0.01, 0, 0.001, 0.001]], offsets=[0, 1], **kw)
    lib = ReachLibrary(bank)
    with pytest.raises(ValueError, match="No feasible"):
        lib.sample(0.1, cue=11)
    with pytest.raises(ValueError, match="Unknown"):
        lib.sample(0.1, cue=12)
