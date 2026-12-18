import heapq
import itertools
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterator, Literal, Sequence, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import DenseOutput
from scipy.integrate import solve_ivp as _solve_ivp
from scipy.integrate._ivp.ivp import (
    BDF,
    LSODA,
    MESSAGES,
    METHODS,
    OdeSolution,
    find_active_events,
    solve_event_equation,
)
from scipy.integrate._ivp.ivp import OdeSolver as _OdeSolver

from .change import ChangeAt, ChangeWhen
from .typing import Change, Condition, OdeResult, OdeSolver


@dataclass
class _LSODAWrapper:
    solver: LSODA

    def __getattr__(self, name):
        return getattr(self.solver, name)

    @property
    def f(self) -> NDArray:
        return self.solver.fun(self.solver.t, self.solver.y)

    @property
    def atol(self):
        return self.solver._lsoda_solver._integrator.atol

    @property
    def rtol(self):
        return self.solver._lsoda_solver._integrator.rtol


@dataclass
class _BDFWrapper:
    solver: BDF

    def __getattr__(self, name):
        return getattr(self.solver, name)

    @property
    def f(self) -> NDArray:
        return self.solver.fun(self.solver.t, self.solver.y)


class _LinearDenseOutput(DenseOutput):
    def __init__(self, t_old: float, t: float, y_old: NDArray, f: NDArray):
        super().__init__(t_old, t)
        self.y_old = y_old
        self.f = f

    def _call_impl(self, t):
        if np.ndim(t) == 0:
            return self.y_old + self.f * (t - self.t_old)
        return self.y_old[:, None] + self.f[:, None] * (t - self.t_old)


class _ShortSpanSolver(_OdeSolver):
    """One Euler step, for spans of a few floating point steps (see _is_short_span)."""

    def __init__(
        self,
        fun,
        t0,
        y0,
        t_bound,
        vectorized=False,
        rtol: ArrayLike = 1e-3,
        atol: ArrayLike = 1e-6,
        **options,
    ):
        super().__init__(fun, t0, y0, t_bound, vectorized, support_complex=True)
        self.rtol = rtol
        self.atol = atol
        self.f = self.fun(self.t, self.y)

    def _step_impl(self):
        self._sol = _LinearDenseOutput(self.t, self.t_bound, self.y, self.f)
        self.t = self.t_bound
        self.y = self._sol(self.t)
        self.f = self.fun(self.t, self.y)
        return True, None

    def _dense_output_impl(self):
        return self._sol


_wrappers = {
    LSODA: _LSODAWrapper,
    BDF: _BDFWrapper,
}


class _OdeWrapper(type):
    """Allows access to the solver instance created inside scipy.integrate.solve_ivp.

    solve_ivp's method parameter requires a type[OdeSolver], which is instanced inside solve_ivp.
    Instances of this class save a reference to the instanced solver before returning it.
    """

    solver_cls: type[OdeSolver]
    solver: OdeSolver

    def __new__(cls, solver_cls: type[OdeSolver], /):
        return super().__new__(cls, "OdeWrapperInstance", (_OdeSolver,), {})

    def __init__(self, solver_cls: type[OdeSolver], /):
        self.solver_cls = solver_cls

    def __call__(self, *args, **kwargs):
        """Saves reference to the solver instance"""
        solver = self.solver_cls(*args, **kwargs)
        try:
            self.solver = _wrappers[self.solver_cls](solver)  # type: ignore
        except KeyError:
            self.solver = solver
        return solver


@dataclass(kw_only=True, frozen=True)
class Event:
    condition: Condition
    terminal: bool | int = False
    "Whether to terminate integration if this event occurs, or after the specified number of times."
    direction: float = 0.0
    """Direction of a zero crossing.
    If direction is positive, event will only trigger when going from negative to positive,
    and vice versa if direction is negative. If 0, then either direction will trigger event."""

    def __call__(self, t: float, y: NDArray, /, *args) -> float:
        return self.condition(t, y, *args)


class WithSolver:
    """Mixin to get access to the solver instance."""

    _ode_wrapper: _OdeWrapper

    @property
    def solver(self) -> OdeSolver:
        return self._ode_wrapper.solver  # type: ignore


class EventLoopError(RuntimeError):
    """Change events kept firing at the same time.

    Raised when more than ``max_repeated_changes`` changes happen within a
    few hundred floating point steps of each other, which means the solution
    cannot move past them: a change that recreates its own crossing, a sliding
    mode, or a Zeno point. Also raised (with ``sliding=True``) when an event
    fires more than ``max_repeated_changes`` times in a row as soon as its
    condition leaves the solver's error band around zero: after each change the
    solution turns back across the threshold, so it slides along it.
    """

    def __init__(
        self, t: float, events: Sequence[int], count: int, *, sliding: bool = False
    ):
        self.t = t
        self.events = tuple(events)
        self.count = count
        self.sliding = sliding
        if sliding:
            message = (
                f"events {list(self.events)} fired {count} times in a row, each as "
                "soon as their condition left the solver's error band around zero, "
                f"up to t={t!r}: after each change the solution turns back across "
                "the threshold (a sliding mode)."
            )
        else:
            message = (
                f"{count} changes happened at t={t!r} without the solution moving "
                f"past it (last events: {list(self.events)}). The events keep "
                "re-triggering each other or themselves."
            )
        super().__init__(message)


class SimultaneousChangeError(ValueError):
    """Change events that fire at the same time set one value to different results."""

    def __init__(self, t: float, events: Sequence[int], where: str):
        self.t = t
        self.events = tuple(events)
        super().__init__(
            f"events {list(self.events)} fire at the same time t={t!r} "
            f"and change {where} to different values."
        )


@dataclass(frozen=True)
class ChangeRecord:
    """A change applied during the integration.

    ``t`` and ``y`` are the time and state where the event happened, before
    the change. ``t_after`` is the time where the integration restarted, and
    ``y_after`` and ``args_after`` the state and arguments it restarted with.
    ``events`` holds the positions, in the ``events`` argument, of the events
    that were applied together.
    """

    t: float
    y: NDArray
    t_after: float
    y_after: NDArray
    args: tuple
    args_after: tuple
    events: tuple[int, ...]


@dataclass(frozen=True)
class Segment:
    """A part of the solution integrated with the same ``args``.

    ``result.t[start:stop]`` holds its time points.
    """

    start: int
    stop: int
    args: tuple


@dataclass
class _Rearm:
    """Hysteresis for an event that fired while its condition stays near zero.

    Until the condition is more than ``tol`` away from zero at the end of a solver
    step, values near zero are reported on ``side``, the side it crossed to, so
    rounding noise around the threshold does not fire it again. ``tol`` is how
    much the condition can change within the solver tolerances.
    """

    side: float
    tol: float
    t_start: float
    ode_wrapper: Any
    armed_at: float = np.inf

    def __call__(self, t: float, g: float) -> float:
        if t >= self.armed_at:
            return g
        if abs(g) > self.tol and t > self.t_start and t == self.ode_wrapper.solver.t:
            # Only at the end of a step, so that the root search within a step
            # sees the same function as the step that found the sign change.
            self.armed_at = t
            return g
        if self.side * g > -self.tol:
            return self.side * max(self.side * g, np.finfo(float).tiny)
        return g


@dataclass(frozen=True)
class _StartAwareEvent:
    """Disarm an event whose condition is exactly zero where a segment starts.

    After a change, the integration restarts at ``t_start``. If the condition
    is exactly zero there, any later movement would look like a crossing.
    For events with a direction, the value at ``t_start`` is reported as a tiny
    number on the side the event crosses to, so only a later genuine crossing
    triggers it.

    The values at both ends of the last step are kept. They are found with the
    state of the solver, while the root search uses its interpolant, which can
    differ by rounding. If the condition is within rounding of zero there, the
    root search would not see the sign change that started it.
    """

    event: Event
    t_start: float
    rearm: _Rearm | None = None
    ode_wrapper: _OdeWrapper | None = None
    zero_side: float = 0.0
    step_ends: deque[tuple[float, float]] = field(
        default_factory=lambda: deque(maxlen=2)
    )

    @property
    def terminal(self):
        return self.event.terminal

    @property
    def direction(self):
        return self.event.direction

    def __call__(self, t, y, /, *args):
        for t_end, g in self.step_ends:
            if t == t_end:
                return g
        g = self._evaluate(t, y, *args)
        if self.ode_wrapper is not None and t == self.ode_wrapper.solver.t:
            self.step_ends.append((t, g))
        return g

    def _evaluate(self, t, y, /, *args):
        g = self.event(t, y, *args)
        if g == 0 and self.zero_side != 0:
            g = np.copysign(np.finfo(float).tiny, self.zero_side)
        if self.rearm is not None:
            return self.rearm(t, g)
        if t == self.t_start and g == 0 and self.direction != 0:
            return np.copysign(np.finfo(float).tiny, self.direction)
        return g


class _SharedCondition:
    """Evaluate a condition once at each time, for all the events that use it.

    Valid for a single segment, where the state is a function of time.
    """

    def __init__(self, condition: Condition):
        self.condition = condition
        self.values: dict[float, float] = {}

    def __call__(self, t, y, /, *args):
        try:
            return self.values[t]
        except KeyError:
            g = self.values[t] = self.condition(t, y, *args)
            return g


def _crosses(g_old: float, g_new: float, direction: float) -> bool:
    """As scipy's find_active_events, for one event."""
    up = g_old <= 0 <= g_new
    down = g_old >= 0 >= g_new
    return (up and direction >= 0) or (down and direction <= 0)


class _MergedEvent:
    """The only event scipy sees for several change events with the same condition.

    The values of the members differ only when the condition is at zero or within
    rounding of it, and they can have different directions. So each member decides
    whether it crossed in the last step. If any did, this event changes sign at the
    end of the step, and then takes the values of that member, for the root search.
    """

    terminal = True
    direction = 0.0

    def __init__(self, members: dict[int, _StartAwareEvent], shared: _SharedCondition):
        self.members = members
        self.shared = shared
        self.previous: dict[int, float] | None = None
        self.lead: int | None = None
        self.crossed: list[int] = []
        "Members that cross at the root of the lead."

    def __call__(self, t, y, /, *args):
        if self.lead is not None:
            return self.members[self.lead](t, y, *args)

        # The start of the segment or the end of a step.
        values = {k: e(t, y, *args) for k, e in self.members.items()}
        previous, self.previous = self.previous, values
        if previous is not None:
            active = [
                k
                for k, e in self.members.items()
                if _crosses(previous[k], values[k], e.direction)
            ]
            if active:
                # A member waiting to re-arm crosses away from zero, so later.
                waiting = {
                    k: 0.0 if (r := self.members[k].rearm) is None else r.tol
                    for k in active
                }
                self.lead = min(active, key=waiting.__getitem__)
                self.crossed = [
                    k
                    for k in active
                    if k == self.lead
                    or self.members[k].rearm is self.members[self.lead].rearm
                ]
                return -1.0
        # Only the last step is needed.
        self.shared.values = {t: self.shared.values[t]}
        return 1.0


def _split_merged_events(
    r: OdeResult, scipy_events: Sequence[Any], n_events: int, n_y: int
):
    """Replace the results of each merged event by those of its members."""
    assert r.t_events is not None and r.y_events is not None
    t_events = [np.empty(0)] * n_events
    y_events = [np.empty((0, n_y))] * n_events
    for (k, event), t, y in zip(scipy_events, r.t_events, r.y_events):
        for i in [k] if k is not None else event.crossed if t.size > 0 else []:
            t_events[i] = t.copy()
            y_events[i] = y.copy()
    r.t_events = t_events
    r.y_events = y_events


def _first_time_on_side(
    f: Callable[[float], float], lo: float, hi: float, side: float
) -> float:
    """Smallest time in [lo, hi] where f has the sign ``side``, by bisection.

    Assumes f(hi) has that sign. Returns ``hi`` if it does not.
    """
    if np.sign(f(lo)) == side:
        return lo
    if np.sign(f(hi)) != side:
        return hi
    while True:
        mid = lo + (hi - lo) / 2
        if not lo < mid < hi:
            return hi
        if np.sign(f(mid)) == side:
            hi = mid
        else:
            lo = mid


def _copy_args(args: tuple) -> tuple:
    return tuple(a.copy() if isinstance(a, np.ndarray) else a for a in args)


def _merge_arrays(
    t: float, pre: NDArray, outs: Sequence[NDArray], events: Sequence[int], where: str
) -> NDArray:
    pre = np.asarray(pre)
    out = pre.copy()
    owner = np.full(pre.shape, -1)
    for j, o in enumerate(outs):
        o = np.asarray(o)
        if o.shape != pre.shape:
            raise ValueError(
                f"event {events[j]} changed the shape of {where} "
                f"from {pre.shape} to {o.shape}"
            )
        same = (o == pre) | (np.isnan(o) & np.isnan(pre))
        changed = ~same
        conflict = changed & (owner >= 0) & (out != o)
        if np.any(conflict):
            other = events[owner[conflict].flat[0]]
            raise SimultaneousChangeError(t, (other, events[j]), where)
        out[changed] = o[changed]
        owner[changed] = j
    return out


def _apply_simultaneous(
    changes: Sequence[ChangeWhen],
    events: Sequence[int],
    t: float,
    y: NDArray,
    args: tuple,
) -> tuple[NDArray, tuple]:
    """Apply changes that happen at the same time.

    Every change receives the same values from before the changes.
    Their results are merged, and two changes that set the same entry
    of ``y`` or of an array in ``args`` to different values raise
    SimultaneousChangeError.
    """
    if len(changes) == 1:
        return changes[0].change(t, y.copy(), _copy_args(args))

    outs = [c.change(t, y.copy(), _copy_args(args)) for c in changes]
    y_new = _merge_arrays(t, y, [o[0] for o in outs], events, "y")
    args_new = []
    for i, a in enumerate(args):
        new = [o[1][i] for o in outs]
        if isinstance(a, np.ndarray):
            args_new.append(_merge_arrays(t, a, new, events, f"args[{i}]"))
        else:
            different = [(j, n) for j, n in enumerate(new) if n is not a]
            if len({id(n) for _, n in different}) > 1:
                raise SimultaneousChangeError(
                    t, [events[j] for j, _ in different], f"args[{i}]"
                )
            args_new.append(different[0][1] if different else a)
    return y_new, tuple(args_new)


def _condition_tolerance(
    event: Event, t: float, y: NDArray, args: tuple, solver: Any
) -> float:
    """How much the condition can change within the solver tolerances at (t, y)."""
    y = np.asarray(y, dtype=float)
    error = np.broadcast_to(
        np.asarray(solver.atol, dtype=float) + solver.rtol * np.abs(y), y.shape
    )
    g = event(t, y, *args)
    total = 0.0
    for i in range(y.size):
        shifted = y.copy()
        shifted[i] += error[i]
        total += abs(event(t, shifted, *args) - g)
    return total


def _same_time_tolerance(t: float) -> float:
    return 1024 * np.spacing(max(abs(t), 1.0))


def _is_short_span(t0: float, t1: float) -> bool:
    """Whether the span has so few floating point steps that solvers can fail.

    LSODA rejects spans shorter than 2 eps relative to the time.
    """
    # Not np.spacing, which overflows for the largest float, a valid t_end.
    return abs(t1 - t0) <= 16 * np.finfo(float).eps * max(abs(t0), abs(t1))


Events = Condition | Event | ChangeWhen | ChangeAt


def solve_ivp(
    fun: Callable[[float, NDArray], NDArray],
    /,
    t_span: tuple[float, float],
    y0: ArrayLike,
    *,
    method: type[OdeSolver]
    | Literal["RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"] = "RK45",
    t_eval: ArrayLike | None = None,
    dense_output: bool = False,
    events: Sequence[Events] = (),
    vectorized: bool = False,
    args: tuple = (),
    after_changes: Change | None = None,
    max_repeated_changes: int = 100,
    **options,
) -> OdeResult:
    """Solve an initial value problem for a system of ODEs.

    All parameters are passed unmodified to scipy.integrate.solve_ivp.
    Read its documentation.

    This function is needed to use the following event types:
    - WithSolver
    - ChangeAt
    - ChangeWhen
    Otherwise, scipy.integrate.solve_ivp can be used.

    Additional parameters:

    after_changes
        Called as ``after_changes(t, y, args) -> (y, args)`` after the
        changes of one time have been applied, for example to recompute
        quantities that depend on the new state.
    max_repeated_changes
        Maximum number of changes within a few floating point steps of each
        other before raising EventLoopError.

    ChangeWhen events with the same condition object are passed to scipy as one
    event, which stops the integration only when one of them fires.

    ChangeWhen events that fire at the same time are all applied. Each one
    receives the values from before the changes, and their results are merged.
    After the changes, the integration restarts at the first time where the
    conditions of the fired events are strictly past their crossing, so an
    event does not fire again for the same crossing. Points of ``t_eval`` between
    the crossing and the restart have the values from before the changes.

    The result has two additional attributes: ``changes``, a list of
    ChangeRecord, and ``segments``, a list of Segment with the ``args`` used
    for each part of ``t``.
    """
    if t_eval is not None:
        t_eval = np.asarray(t_eval)
    n_y = np.size(y0)

    if isinstance(method, str):
        method = METHODS[method]
    ode_wrapper = _OdeWrapper(method)  # type: ignore

    # Split and normalize events:
    # - ChangeAt:
    #       handled separately, stepping until the next time.
    # - ChangeWhen:
    #       replaced by a terminal event, where the Change will be applied and the solve is restarted.
    # - Condition:
    #       wrapped in the Event class, but scipy.integrate.solve_ivp would handle them correctly as they are.
    # - WithSolver:
    #       pass the solver instance, that needs to be removed before exiting.
    remaining_events: list[Event] = []
    remaining_position: list[int] = []
    change_events: list[tuple[int, ChangeWhen]] = []
    change_at_events = ChangeAtHandler()
    for i, e in enumerate(events):
        if isinstance(e, ChangeAt):
            change_at_events.add(i, e)
            continue

        if isinstance(e, ChangeWhen):
            change_events.append((i, e))
            e = Event(
                condition=e.condition,
                terminal=True,
                direction=e.direction,
            )

        if not isinstance(e, Event):
            e = Event(
                condition=e,
                terminal=getattr(e, "terminal", False),
                direction=getattr(e, "direction", 0.0),
            )

        if isinstance(e.condition, WithSolver):
            object.__setattr__(e.condition, "_ode_wrapper", ode_wrapper)

        remaining_events.append(e)
        remaining_position.append(i)

    change_by_k: dict[int, ChangeWhen] = {}
    for i, e in change_events:
        change_by_k[remaining_position.index(i)] = e

    # Change events with the same condition are passed to scipy as one event.
    by_condition: dict[int, list[int]] = {}
    for k, e in change_by_k.items():
        by_condition.setdefault(id(e.condition), []).append(k)
    merged = [ks for ks in by_condition.values() if len(ks) > 1]
    in_merged = {k for ks in merged for k in ks}

    # t_span is split into multiple subspans:
    # [(t0, t_next_0), (t_next_0, t_next_1), ... (t_next_N, t_end)]
    # where t_next are given by the ChangeAt events
    t0, t_end = t_span
    t_next = change_at_events.next_time if len(change_at_events.events) > 0 else t_end
    current_t_eval = t_eval

    results = []
    segment_args: list[tuple] = []
    changes: list[ChangeRecord] = []
    repeat_t = -np.inf
    repeat_count = 0

    def check_repeated(t: float, fired: Sequence[int]):
        nonlocal repeat_t, repeat_count
        if t - repeat_t <= _same_time_tolerance(repeat_t):
            repeat_count += 1
        else:
            repeat_t, repeat_count = t, 1
        if repeat_count > max_repeated_changes:
            raise EventLoopError(t, fired, repeat_count)

    rearms: dict[int, _Rearm] = {}

    def follow_sides(t: float, y: NDArray, args: tuple):
        """Set the side of waiting conditions that have one at 0 after a change.

        These track the state, so ``after_changes`` can have used the side that the
        change moved them to. Events without a zero_side keep the side they crossed
        to, so a change that resets them to their threshold does not fire them again.
        """
        for k, rearm in rearms.items():
            e = change_by_k[k]
            if e.zero_side != 0:
                side = np.sign(e.condition(t, y, *args)) or e.zero_side
                rearm.side = float(np.sign(side))

    bounces: dict[int, int] = {}  # firings in a row as soon as an event re-armed

    # Time, state and args after the last change, if nothing was integrated after it.
    last_point: tuple[float, NDArray, tuple] | None = None

    while t0 < t_end:
        if t_eval is not None:
            # we have to restrict current_t_eval to the current t_span
            t_eval = t_eval[np.searchsorted(t_eval, t0) :]
            current_t_eval = t_eval[: np.searchsorted(t_eval, t_next, "right")]
        # An event can stop the solver before the end of its step. The conditions that
        # re-armed only at the end of that step are still waiting.
        rearms = {
            k: replace(r, armed_at=np.inf) for k, r in rearms.items() if r.armed_at > t0
        }
        segment_events = [
            _StartAwareEvent(
                e,
                t0,
                rearms.get(k),
                ode_wrapper,
                change_by_k[k].zero_side if k in change_by_k else 0.0,
            )
            for k, e in enumerate(remaining_events)
        ]
        # Pairs of position and event, with position None for merged events.
        scipy_events: list[tuple[int | None, Any]] = [
            (k, e) for k, e in enumerate(segment_events) if k not in in_merged
        ]
        for ks in merged:
            shared = _SharedCondition(remaining_events[ks[0]].condition)
            for k in ks:
                segment_events[k] = replace(
                    segment_events[k],
                    event=replace(remaining_events[k], condition=shared),
                )
            members = {k: segment_events[k] for k in ks}
            scipy_events.append((None, _MergedEvent(members, shared)))
        # After a change within rounding of the end, there is almost nothing left.
        short = len(changes) > 0 and _is_short_span(t0, t_next)
        ode_wrapper.solver_cls = _ShortSpanSolver if short else method  # type: ignore
        r: OdeResult = _solve_ivp(
            fun,
            t_span=(t0, t_next),
            y0=y0,
            method=ode_wrapper,  # type: ignore
            t_eval=current_t_eval,
            dense_output=dense_output,
            events=[e for _, e in scipy_events],
            vectorized=vectorized,
            args=args,
            **options,
        )
        _split_merged_events(r, scipy_events, len(remaining_events), n_y)
        results.append(r)
        segment_args.append(args)

        match r.status:
            # Terminal event
            # If it is a change event, apply the change and continue.
            # Otherwise, break out of the solve loop.
            case 1:
                assert r.t_events is not None
                assert r.y_events is not None
                found = _handle_change_events(
                    r,
                    ode_wrapper.solver,
                    segment_events,
                    change_by_k,
                    args,
                )
                if found is None:
                    break  # not a change event
                t_stop, y_stop, t_after, y_after, fired, sides = found
                fired_positions = [remaining_position[k] for k in fired]
                y_new, new_args = _apply_simultaneous(
                    [change_by_k[k] for k in fired],
                    fired_positions,
                    t_after,
                    y_after,
                    args,
                )
                if after_changes is not None:
                    y_new, new_args = after_changes(t_after, y_new, new_args)
                y_new = np.asarray(y_new)
                if t_eval is not None:
                    # The next segment starts at t_after.
                    start, stop = (
                        np.searchsorted(t_eval, t_stop, "right"),
                        np.searchsorted(t_eval, t_after, "left"),
                    )
                    if start < stop:
                        skipped = t_eval[start:stop]
                        y_skipped = ode_wrapper.solver.dense_output()(skipped)
                        r.t = np.append(r.t, skipped)
                        r.y = np.hstack([np.reshape(r.y, (n_y, -1)), y_skipped])
                changes.append(
                    ChangeRecord(
                        t=t_stop,
                        y=y_stop,
                        t_after=t_after,
                        y_after=y_new.copy(),
                        args=args,
                        args_after=new_args,
                        events=tuple(fired_positions),
                    )
                )
                check_repeated(t_after, fired_positions)
                for k in fired:
                    previous = segment_events[k].rearm
                    if previous is not None and previous.armed_at >= t_stop:
                        bounces[k] = bounces.get(k, 0) + 1
                        if bounces[k] > max_repeated_changes:
                            raise EventLoopError(
                                t_stop,
                                [remaining_position[k]],
                                bounces[k],
                                sliding=True,
                            )
                    else:
                        bounces.pop(k, None)
                    # An event whose condition is still near zero after the change
                    # waits until it is more than the solver error (tol) away from
                    # it. A crossing found while waiting is at |g| = tol, hence 2 tol.
                    e = remaining_events[k]
                    tol = _condition_tolerance(
                        e, t_after, y_new, new_args, ode_wrapper.solver
                    )
                    if abs(e(t_after, y_new, *new_args)) <= 2 * tol:
                        rearms[k] = _Rearm(sides[k], tol, t_after, ode_wrapper)
                    else:
                        rearms.pop(k, None)
                follow_sides(t_after, y_new, new_args)
                if any(change_by_k[k].terminal for k in fired):
                    last_point = t_after, y_new, new_args
                    break
                t0, y0, args = t_after, y_new, new_args
                if t0 == t_end:
                    last_point = t0, y0, args

            # Reached end of t_span but not t_end, ie, a ChangeAt event
            # Apply change and continue
            case 0 if t_next < t_end:
                t0 = ode_wrapper.solver.t
                y_stop = ode_wrapper.solver.y.copy()
                old_args = args
                y0, args, applied = change_at_events.apply_changes(t0, y_stop, args)
                if after_changes is not None:
                    y0, args = after_changes(t0, y0, args)
                t_after = np.nextafter(t0, np.inf)
                follow_sides(t_after, y0, args)
                changes.append(
                    ChangeRecord(
                        t=t0,
                        y=y_stop,
                        t_after=t_after,
                        y_after=np.asarray(y0).copy(),
                        args=old_args,
                        args_after=args,
                        events=tuple(applied),
                    )
                )
                t0 = t_after
                t_next = min(change_at_events.next_time, t_end)

            # Reached end of t_span or error
            case 0 | -1:
                break

            case _:
                raise ValueError("unknown status: {r.status}")
    else:
        if len(results) > 0:
            # The last change was at the end: the events did not stop the integration.
            r = results[-1]
            r.status, r.message, r.success = 0, MESSAGES[0], True

    # Remove the solver instance from WithSolver events
    for e in remaining_events:
        if isinstance(e, WithSolver):
            object.__delattr__(e.condition, "_ode_wrapper")

    # Join results
    lengths = [len(r.t) for r in results]
    result = _join_results(results, n_y=n_y)
    result.changes = changes
    result.segments = []
    start = 0
    for n, a in zip(lengths, segment_args):
        result.segments.append(Segment(start=start, stop=start + n, args=a))
        start += n
    if last_point is not None:
        t, y, args = last_point
        if t_eval is None or t in t_eval:
            result.t = np.append(result.t, t)
            result.y = np.hstack([result.y, y[:, None]])
            result.segments.append(Segment(start=start, stop=start + 1, args=args))
    if result.t_events is not None and result.y_events is not None:
        t_events, y_events = [], []
        for _, t, y in heapq.merge(
            zip(remaining_position, result.t_events, result.y_events),
            (
                (e.order, np.asarray(e.t_events), np.asarray(e.y_events))
                for e in change_at_events.events
            ),
        ):
            t_events.append(t)
            y_events.append(y)
        result.t_events = t_events
        result.y_events = y_events
    elif len(change_at_events.events) > 0:
        result.t_events = [np.asarray(e.t_events) for e in change_at_events.events]
        result.y_events = [np.asarray(e.y_events) for e in change_at_events.events]
    return result


def _join_results(results: list[OdeResult], /, n_y: int) -> OdeResult:
    # Modify last to retain its message and success attributes.
    last = results[-1]
    last.t = np.concatenate([r.t for r in results])
    last.y = np.concatenate(
        [np.asarray(r.y).reshape(n_y, -1) for r in results], axis=-1
    )
    last.nfev = sum(r.nfev for r in results)
    last.njev = sum(r.njev for r in results)
    last.nlu = sum(r.nlu for r in results)

    if last.sol is not None:
        sols = cast(list[OdeSolution], [r.sol for r in results])
        ts = [sols[0].ts]
        ts.extend((s.ts[1:] for s in sols[1:]))
        last.sol = OdeSolution(
            ts=np.concatenate(ts),
            interpolants=list(
                itertools.chain.from_iterable(s.interpolants for s in sols)
            ),
        )

    if last.t_events is not None and last.y_events is not None:
        for i in range(len(last.t_events)):
            last.t_events[i] = np.concatenate(
                [
                    r.t_events[i]  # type: ignore
                    for r in results
                ]
            )
            # Each has shape (n_events, n_y), with n_events possibly 0.
            last.y_events[i] = np.concatenate(
                [
                    np.asarray(r.y_events[i]).reshape(-1, n_y)  # type: ignore
                    for r in results
                ],
                axis=0,
            )

    return last


@dataclass(order=True)
class ChangeAtWrapper:
    next_time: float
    order: int
    event: ChangeAt = field(compare=False)
    times: Iterator[float] = field(compare=False)
    t_events: list[float] = field(compare=False, default_factory=list)
    y_events: list[NDArray] = field(compare=False, default_factory=list)


@dataclass
class ChangeAtHandler:
    events: list[ChangeAtWrapper] = field(default_factory=list, init=False)

    def add(self, order: int, event: ChangeAt, /):
        times = iter(event.times)
        wrapper = ChangeAtWrapper(
            next_time=next(times),
            order=order,
            event=event,
            times=times,
        )
        heapq.heappush(self.events, wrapper)

    @property
    def next_time(self) -> float:
        return self.events[0].next_time

    def apply_changes(
        self,
        t0: float,
        y0: NDArray,
        args: tuple,
    ) -> tuple[NDArray, tuple[Any], list[int]]:
        applied = []
        item = heapq.heappop(self.events)
        while True:
            item.t_events.append(t0)
            item.y_events.append(y0)
            applied.append(item.order)
            y0, args = item.event.change(t0, y0, args)
            item.next_time = next(item.times, np.inf)
            if len(self.events) == 0 or self.next_time != t0:
                heapq.heappush(self.events, item)
                break
            item = heapq.heappushpop(self.events, item)
        return y0, args, applied


def _handle_change_events(
    r: OdeResult,
    solver: OdeSolver,
    events: Sequence[_StartAwareEvent],
    change_by_k: dict[int, ChangeWhen],
    args: tuple,
):
    """Find the change events that fire at the stop and where to restart.

    Returns None if no change event fired. Otherwise returns
    ``(t_stop, y_stop, t_after, y_after, fired, sides)``, where ``t_after`` is
    the first time after the stop at which every fired condition is strictly
    past its crossing (looking at most a relative sqrt(eps) ahead), ``y_after``
    the state there, ``sides`` the side each fired condition crossed to, and ``fired`` the sorted
    positions of the fired change events, including those whose root ties
    with the stop but that scipy did not report.
    """
    assert r.t_events is not None
    recorded = {k for k in change_by_k if r.t_events[k].size > 0}
    if len(recorded) == 0:
        return None

    t_stop = max(te[-1] for te in r.t_events if te.size > 0)
    sol = solver.dense_output()
    t_old, t_step = sol.t_old, sol.t

    def g(k: int, t: float) -> float:
        return events[k](t, sol(t), *args)

    candidates = find_active_events(
        [g(k, t_old) for k in change_by_k],
        [g(k, t_step) for k in change_by_k],
        np.array([events[k].direction for k in change_by_k]),
    )
    candidates = {list(change_by_k)[c] for c in candidates} | recorded

    roots = {}
    for k in candidates:
        if r.t_events[k].size > 0:
            roots[k] = r.t_events[k][-1]
        else:
            roots[k] = solve_event_equation(
                lambda t, y, e=events[k]: e(t, y, *args), sol, t_old, t_step
            )

    # A condition that stays within rounding of zero after its root (a threshold
    # at an equilibrium) would push the restart to the end of the step, skipping
    # everything in between. Look only a little past the root: an event that is
    # still near zero there waits until it clearly leaves it (see _Rearm).
    max_gap = np.sqrt(np.finfo(float).eps) * max(abs(t_stop), t_step - t_old)
    t_limit = min(t_step, t_stop + max_gap)

    def side_of(k: int) -> float:
        side = np.sign(g(k, t_step))
        if side == 0:
            side = -np.sign(g(k, t_old)) or np.sign(events[k].direction)
        return float(side)

    def post_time(k: int) -> float:
        return _first_time_on_side(lambda t: g(k, t), roots[k], t_limit, side_of(k))

    fired = set(recorded)
    while True:
        t_after = max(post_time(k) for k in fired)
        t_after = max(t_after, np.nextafter(t_stop, np.inf))
        new = {k for k in candidates if roots[k] <= t_after} - fired
        if not new:
            break
        fired |= new

    y_stop = sol(t_stop)
    for k in fired - recorded:
        # Ties with the stop that scipy did not report.
        r.t_events[k] = np.append(r.t_events[k], roots[k])
        r.y_events[k] = np.vstack(
            [np.asarray(r.y_events[k]).reshape(-1, len(y_stop)), sol(roots[k])]
        )
    sides = {k: side_of(k) for k in fired}
    return t_stop, y_stop, t_after, sol(t_after), sorted(fired), sides
