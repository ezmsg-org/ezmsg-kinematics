"""Shared, in-process reach timing. All times use one monotonic clock in seconds."""

from bisect import bisect_right
from dataclasses import dataclass, replace
from operator import attrgetter
from typing import ClassVar

import numpy as np

from .trajectory import DT, Plan, _xy


@dataclass(frozen=True, slots=True)
class ScheduledPlan:
    """One immutable version. A cue can precede knowledge of the go time."""

    plan_id: int
    revision: int
    effective_at: float
    shown_at: float
    origin: tuple[float, float]
    target: tuple[float, float]
    cue_delta: tuple[float, float]
    home: bool = False
    go_at: float | None = None
    plan: Plan | None = None
    cancelled: bool = False
    correction: tuple[float, float] = (0.0, 0.0)
    motion_at: float | None = None
    frame: ClassVar[str] = "xy-right-up-m"
    dt: ClassVar[float] = DT

    @property
    def starts_at(self):
        """Motion begins at go, or at the splice time of a later revision."""
        return self.motion_at

    def position(self, at):
        """Nominal XY, independent of feedback and actual cursor movement."""
        if self.plan is None:
            return np.asarray(self.origin)
        return self.origin + self.plan.position(at - self.starts_at)


class ReachSchedule:
    """One writer, multiple readers. Append changes in effective-time order.

    Keep this object local to a session. Readers can evaluate the same immutable
    revisions at independent rates. Only known motion for the displayed cue is
    previewed. A new cue never adds a jump between coordinate origins.
    """

    def __init__(self, *, library=None):
        # Store identity only. Reading a schedule never needs access to donor traces.
        self.source = None if library is None else (library.task, library.pin, library.qc)
        self._events: list[ScheduledPlan] = []

    @property
    def latest(self):
        return self._events[-1] if self._events else None

    def _append(self, event):
        if not np.isfinite(event.effective_at) or (self.latest and event.effective_at < self.latest.effective_at):
            raise ValueError("Expected finite, nondecreasing effective times")
        self._events.append(event)
        return event

    def _active(self, plan_id):
        e = self.latest
        if e is None or e.cancelled or e.plan_id != plan_id:
            raise ValueError("Stale or cancelled plan ID")
        return e

    def cue(self, at, origin, target, *, home=False):
        """Display a new target. A new ID supersedes the previous reach."""
        plan_id = 1 if self.latest is None else self.latest.plan_id + 1
        origin, target = _xy(origin), _xy(target)
        return self._append(
            ScheduledPlan(plan_id, 0, at, at, tuple(origin), tuple(target), tuple(target - origin), home)
        )

    def start(self, plan_id, at, plan, *, go_at=None):
        """Install an exact plan now. If go is known ahead of time, supply go_at."""
        e = self._active(plan_id)
        go_at = at if go_at is None else go_at
        if e.plan is not None or not isinstance(plan, Plan) or not np.isfinite(go_at) or go_at < at:
            raise ValueError("Expected an unstarted cue, a plan and a current or future go")
        return self._append(
            replace(e, revision=e.revision + 1, effective_at=at, go_at=go_at, motion_at=go_at, plan=plan)
        )

    def revise(self, plan_id, at, plan):
        """Splice a replacement from the planned position, retaining the original go."""
        e = self._active(plan_id)
        if not np.isfinite(at) or e.plan is None or not isinstance(plan, Plan):
            raise ValueError("Expected an existing plan and its replacement")
        return self._append(
            replace(
                e,
                revision=e.revision + 1,
                effective_at=at,
                motion_at=max(at, e.go_at),
                origin=tuple(e.position(at)),
                plan=plan,
                correction=(0.0, 0.0),
            )
        )

    def correct(self, plan_id, at, velocity):
        """Hold this correction for future bins until the next observation.

        Nominal positions retain the original clock. An already emitted bin
        cannot receive a correction from a later cursor observation.
        """
        e = self._active(plan_id)
        if e.plan is None or not np.isfinite(at) or at < e.effective_at or at < e.starts_at:
            raise ValueError("Expected an active movement and ordered correction time")
        velocity = tuple(_xy(velocity))
        if velocity == e.correction:
            return e
        return self._append(replace(e, revision=e.revision + 1, effective_at=at, correction=velocity))

    def cancel(self, plan_id, at):
        """Stop at the position reached at this instant, including during preparation."""
        e = self._active(plan_id)
        if not np.isfinite(at):
            raise ValueError("Expected finite cancellation time")
        return self._append(
            replace(
                e,
                revision=e.revision + 1,
                effective_at=at,
                origin=tuple(e.position(at)),
                plan=None,
                cancelled=True,
                correction=(0.0, 0.0),
                motion_at=None,
            )
        )

    def _index(self, at):
        if not np.isfinite(at):
            raise ValueError("Expected finite monotonic seconds")
        return bisect_right(self._events, at, key=attrgetter("effective_at")) - 1

    def at(self, at):
        """Return the revision in effect at this instant, or None before the first cue."""
        i = self._index(at)
        return self._events[i] if i >= 0 else None

    def preview(self, at, bins):
        """Mean XY velocities in 20 ms intervals relative to at, including partial bins."""
        bins = np.asarray(bins)
        if bins.ndim != 1 or bins.dtype.kind not in "iu" or (bins < 0).any():
            raise ValueError("Expected nonnegative integer preview offsets")
        out = np.zeros((len(bins), 2))
        i = self._index(at)
        if i < 0 or not len(bins):
            return out
        events = self._events
        plan_id = events[i].plan_id
        # Integrate each segment separately. Revisions may cut a neural bin in two.
        edges = DT * (bins[:, None] + np.array([0, 1]))
        end = edges.max()
        while i < len(events):
            e = events[i]
            if e.plan_id != plan_id or e.cancelled or e.effective_at - at >= end:
                break
            i += 1
            if e.plan is None:
                continue
            stop = events[i].effective_at - at if i < len(events) else end
            # Corrections share the nominal plan. Integrate each revision
            # only over the part of a bin for which it was in effect.
            clipped = np.clip(edges, e.effective_at - at, stop)
            positions = e.plan.position(clipped + (at - e.starts_at))
            if e.correction != (0.0, 0.0):
                out += ((clipped[:, 1] - clipped[:, 0]) / DT)[:, None] * e.correction
            out += (positions[:, 1] - positions[:, 0]) / DT
        return out
