# ezmsg-kinematics

Kinematics utilities for minimum jerk, pursuit, generated reaches and replay. The `trajectory` module uses NumPy and does no messaging or scheduling.

## Generated center-out reaches

Use a private fitted profile for the nominal reach. Only NumPy and the fitted parameters are needed at runtime.

```python
from ezmsg.kinematics.reach_flow import open_planner

planner = open_planner("centerout.flow.npz", seed=7)
plan = planner.sample(0.3, delta=[0.06, 0.02], home=False)
reference = planner.mean(0.3, delta=[0.06, 0.02], home=False)
```

`open_planner` selects `ReachFlow` for `.flow.npz` and `ReachLibrary` for replay. Both implement `sample` and return a `Plan`. Draw once per reach. For a repeatable sequence use a fixed seed and identical calls.

Only fitted flows implement `mean`. It estimates the conditional mean **velocity vector at each bin** using 40 orthogonal directions at radius √40 and their negatives in one batch. These points match the latent Gaussian mean and covariance. The runtime averages complete decoded velocities after endpoint correction. A single zero latent can give a different path because decoding is nonlinear. The nominal mean depends on the profile, displacement, delay and reach role. It leaves the sampling sequence untouched. Use it when a repeatable reference is needed for assistance or labels. Apply feedback separately to either plan.

The flow transforms 40 Gaussian coordinates through 12 Euler steps and reconstructs target-relative velocity. It leaves up to 10 mm of endpoint correction for a smooth adjustment over 900–1,380 ms. Neither target dwell nor obstacle avoidance is enforced. The network uses distances from 15 to 190 mm and outward delays up to 1 s. Beyond these bounds it clips the inputs and scales displacement, with unvalidated speed and timing. Returns use zero delay in the movement model because every fitted return had zero delay. Keep the actual delay on the task clock.

The version 1 `sqrt_velocity_flow` archive carries `dt`, `task`, `pin`, `qc`, a 40 × 138 basis and four affine layers with SiLU between layers. Recording identity is folded into the first bias. Keep profiles private. There are no individual reaches in this format.

## Prospective reach plans

```python
from ezmsg.kinematics.trajectory import Plan, ReachLibrary

library = ReachLibrary("centerout.plans.npz", seed=7)
plan = library.sample(0.3, delta=[0.06, 0.02], home=False)
xy = plan.position(0.45)
velocity = plan.preview([0, 3, 6, 9, 12, 15, 18])
```

`Plan` holds smoothed XY velocity in metres per second in 20 ms bins. `Plan.from_raw` first applies a centered three-bin boxcar with zero extension. `position(seconds)` integrates the piecewise constant velocity from go and returns a displacement in metres. `preview` takes integer bin indices and returns zero outside the plan. A display can sample position at its frame rate while a generator reads future bins from the same object.

A private version 1 library carries 69-bin earlier reaches. Center-out selects a nearby cue with preference for the requested outbound or home role and delay category, then weights reaches by delay. A rotation and scale put the endpoint at the requested displacement. Outside a scale ratio of ⅔–1.5 the planner rotates and distributes the remaining error in proportion to speed. If the peak exceeds the library maximum, a symmetric moving average spreads it while preserving the endpoint. The limit scales up for goals beyond the largest recorded displacement. Unachievable speed limits raise an error.

For maze use `library.sample(0.3, cue=layout_id, origin=[x, y])`. Identifiers in `library.cue` are local to this library. Omitting the origin uses the mean start for the layout. The sampler rejects any plan that enters the interior of a stored obstacle rectangle, including crossings between samples. It assumes a point cursor following the unmodified plan. It raises if no donor works.

The numeric NPZ format uses `version=1`, `dt=0.02`, `pin`, `qc`, `task`, `velocity[N,69,2]`, `delay[N]`, `delta[N,2]` and `cue[N]`. Center-out adds a boolean `home[N]`. Maze adds `origin[N,2]`, `goal[N,2]`, `rect[M,4]` with center and half-sizes in metres, and `offsets[N+1]` indexing those rectangles per row. No recording data ship with the package.


## Shared reach clock

Use a `ReachSchedule` when a display and a signal generator share one Python process. Give it one writer and keep the same object for a session. All timestamps use monotonic seconds. Origins and targets use metres, with positive X right and positive Y up. Each frozen `ScheduledPlan` records its coordinate frame, 20 ms interval, reach ID, revision, effective time and original display and go times.

```python
from ezmsg.kinematics.schedule import ReachSchedule

schedule = ReachSchedule(library=library)
cue = schedule.cue(100.0, origin=[0.10, 0.10], target=[0.16, 0.12])
plan = library.sample(0.3, delta=cue.cue_delta)
schedule.start(cue.plan_id, 100.0, plan, go_at=100.3)
xy = schedule.at(100.61).position(100.61)  # absolute position in metres
v = schedule.preview(100.2, [0, 3, 6, 9, 12, 15, 18])
```

The example makes the full plan available at display. If go is unpredictable, call `start(id, now, plan)` when the movement gate opens. Use `ReachSchedule()` for supplied plans without a library. Passing a library records its model and QC identity. No donor arrays are copied into the schedule.

- `at(t)` returns the applicable snapshot, or `None` before the first cue. `latest` also includes queued changes. A pending cue holds the origin.
- `revise(id, t, tail)` splices a replacement `Plan` at the previous trajectory's position at `t`. The tail is relative to that point. Preparation and go clocks persist.
- `correct(id, t, velocity)` adds a velocity in m/s to the preview until the next correction, revision or cancellation. It preserves the nominal position and motion clock. Create one `ezmsg.kinematics.reach_feedback.ReachFeedback` per reach and call `step(t, nominal, cursor)` with frame-aligned observations in metres. It returns a delayed, bounded correction. Future bins hold the latest known correction.
- `cancel(id, t)` holds the nominal position. A fresh cue gets a new ID. Stale IDs and out-of-order changes raise. Append in effective-time order.
- `preview(t, offsets)` returns mean velocities for the displayed reach over intervals starting at `t + offset * 0.02`. It splits bins at known revisions and cancellations. Readers keep their own history of emitted samples. Schedule changes cannot correct samples already sent.
- The schedule keeps the session's revision history. It carries no stream, synchronization service or clock conversion between machines.

## Development

We use [`uv`](https://docs.astral.sh/uv/getting-started/installation/) for development.

1. Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) if not already installed.
2. Fork this repository and clone your fork locally.
3. Open a terminal and `cd` to the cloned folder.
4. Run `uv sync` to create a `.venv` and install dependencies.
5. (Optional) Install pre-commit hooks: `uv run pre-commit install`
6. After making changes, run the test suite: `uv run pytest tests`

## License

MIT License - see [LICENSE](https://github.com/ezmsg-org/ezmsg-kinematics/blob/main/LICENSE) for details.
