import numpy as np
import pytest

from ezmsg.kinematics.reach_flow import ReachFlow, open_planner
from ezmsg.kinematics.trajectory import ReachLibrary


def profile(path, **extra):
    rng = np.random.default_rng(55)
    data = dict(
        kind="sqrt_velocity_flow",
        version=1,
        dt=0.02,
        task="centerout",
        pin="p",
        qc="q",
        basis=rng.normal(scale=0.022, size=(40, 138)),
    )
    for i, (a, b) in enumerate([(51, 128), (128, 128), (128, 128), (128, 40)]):
        data[f"w{i}"] = rng.normal(scale=0.08, size=(b, a))
        data[f"b{i}"] = np.zeros(b)
    data.update(extra)
    np.savez(path, **data)
    return path


def test_flow_no_library_and_exact_endpoint(tmp_path):
    path = profile(tmp_path / "test.flow.npz")
    a, b = [open_planner(path, seed=2) for _ in range(2)]
    assert isinstance(a, ReachFlow) and (a.pin, a.qc) == ("p", "q")
    for goal in ([0.08, -0.04], [0.001, 0], [0, -0.25], [0, 0]):
        p = a.sample(0.25, delta=goal)
        np.testing.assert_array_equal(p.velocity, b.sample(0.25, delta=goal).velocity)
        np.testing.assert_allclose(p.position(2), goal, atol=1e-12)
    x = a.sample(0.1, delta=[0.08, 0])
    y = a.sample(0.1, delta=[0.08, 0])
    assert not np.array_equal(x.velocity, y.velocity)


def test_home_and_delay(tmp_path):
    path = profile(tmp_path / "test.flow.npz")

    def velocity(delay, home):
        return ReachFlow(path, seed=4).sample(delay, home=home, delta=[0, 0.04]).velocity

    np.testing.assert_array_equal(velocity(0.8, True), velocity(0, True))
    assert not np.array_equal(velocity(0.8, False), velocity(0, False))
    assert not np.array_equal(velocity(0, True), velocity(0, False))
    with pytest.raises(ValueError, match="delay"):
        velocity(-0.1, True)
    with pytest.raises(ValueError, match="maze"):
        ReachFlow(path).sample(0.2, cue=2)
    with pytest.raises(ValueError, match="basis"):
        ReachFlow(profile(path, basis=np.zeros(40)))


def test_loop_does_not_amplify_speed(tmp_path):
    v = np.zeros((1, 69, 2))
    v[0, :8, 0] = 0.25
    v[0, 8:16, 0] = -0.24
    path = tmp_path / "turn.plans.npz"
    np.savez(
        path,
        task="centerout",
        dt=0.02,
        version=1,
        pin="p",
        qc="q",
        velocity=v,
        delta=[[0.05, 0]],
        home=[False],
        delay=[0.1],
        cue=[1],
    )
    planner = open_planner(path)
    assert isinstance(planner, ReachLibrary)
    plan = planner.sample(0.1, delta=[0, 0.05])
    assert np.linalg.norm(plan.velocity, axis=1).max() <= 0.25
    np.testing.assert_allclose(plan.position(2), [0, 0.05], atol=1e-12)
    assert not plan.velocity[48:].any()


def test_mean_is_repeatable_and_keeps_sampling_sequence(tmp_path):
    path = profile(tmp_path / "test.flow.npz")
    a = ReachFlow(path, seed=1)
    b = ReachFlow(path, seed=1)
    c = ReachFlow(path, seed=2)
    for goal in ([0.08, -0.04], [0.001, 0], [0, -0.25], [0, 0]):
        plan = a.mean(0.3, delta=goal)
        np.testing.assert_allclose(plan.position(2), goal, atol=1e-12)
        np.testing.assert_array_equal(plan.velocity, c.mean(0.3, delta=goal).velocity)
        np.testing.assert_array_equal(a.sample(0.3, delta=goal).velocity, b.sample(0.3, delta=goal).velocity)
    goal = [0.08, 0]
    np.testing.assert_array_equal(
        a.mean(0.4, delta=goal, home=True).velocity, a.mean(0, delta=goal, home=True).velocity
    )
    with pytest.raises(ValueError, match="delay"):
        a.mean(-1, delta=goal)


def test_cubature_averages_complete_reaches(tmp_path):
    from ezmsg.kinematics.reach_flow import _MEAN_POINTS

    flow = ReachFlow(profile(tmp_path / "test.flow.npz"))
    goal = np.array([0.052, 0.03])
    np.testing.assert_allclose(_MEAN_POINTS.mean(0), 0, atol=1e-14)
    np.testing.assert_allclose(_MEAN_POINTS.T @ _MEAN_POINTS / len(_MEAN_POINTS), np.eye(40), atol=1e-14)
    velocities = [flow._generate(goal, 0.3, False, z).velocity for z in _MEAN_POINTS]
    v = flow.mean(0.3, delta=goal).velocity
    np.testing.assert_allclose(v, np.mean(velocities, axis=0), atol=1e-6)
    assert not np.allclose(v, flow._generate(goal, 0.3, False, np.zeros(40)).velocity)
