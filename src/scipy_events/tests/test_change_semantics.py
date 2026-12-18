import numpy as np
import pytest

from .. import (
    ChangeAt,
    ChangeWhen,
    EventLoopError,
    SimultaneousChangeError,
    solve_ivp,
)


def constant_rate(t, y, *args):
    return np.ones_like(y)


def identity(t, y, args):
    return y, args


@pytest.mark.parametrize("method", ["RK45", "LSODA", "BDF"])
def test_change_without_effect_fires_once(method):
    # The condition keeps rising after a change that does not affect it.
    # Restarting on the side it had before the crossing would fire it again.
    result = solve_ivp(
        constant_rate,
        t_span=(0, 3),
        y0=[0.0],
        method=method,
        events=[ChangeWhen(condition=lambda t, y: y[0] - 1, change=identity)],
    )
    assert result.status == 0
    assert len(result.t_events[0]) == 1
    assert result.t_events[0][0] == pytest.approx(1)
    assert len(result.changes) == 1
    record = result.changes[0]
    assert record.t_after > record.t
    assert record.y_after[0] > 1


def test_change_to_exact_zero_fires_once():
    # The change puts the condition exactly at zero where the integration restarts.
    def to_threshold(t, y, args):
        return np.array([1.0]), args

    result = solve_ivp(
        constant_rate,
        t_span=(0, 3),
        y0=[0.0],
        events=[
            ChangeWhen(
                condition=lambda t, y: y[0] - 1, change=to_threshold, direction=1
            )
        ],
    )
    assert result.status == 0
    assert len(result.t_events[0]) == 1
    assert result.y[0, -1] == pytest.approx(3)


def test_simultaneous_changes_are_all_applied_with_values_before():
    def set_first(t, y, args):
        y[0] = 10 + y[1]
        return y, args

    def set_second(t, y, args):
        y[1] = 20 + y[0]
        return y, args

    result = solve_ivp(
        lambda t, y: np.zeros_like(y),
        t_span=(0, 2),
        y0=[1.0, 2.0],
        events=[
            ChangeWhen(condition=lambda t, y: t - 1, change=set_first),
            ChangeWhen(condition=lambda t, y: t - 1, change=set_second),
        ],
    )
    # Both read the values from before the changes.
    np.testing.assert_allclose(result.y[:, -1], [12.0, 21.0])
    assert len(result.changes) == 1
    assert result.changes[0].events == (0, 1)
    assert len(result.t_events[0]) == 1
    assert len(result.t_events[1]) == 1


def test_simultaneous_conflicting_changes_raise():
    def set_to(value):
        def change(t, y, args):
            y[0] = value
            return y, args

        return change

    with pytest.raises(SimultaneousChangeError):
        solve_ivp(
            lambda t, y: np.zeros_like(y),
            t_span=(0, 2),
            y0=[1.0],
            events=[
                ChangeWhen(condition=lambda t, y: t - 1, change=set_to(5.0)),
                ChangeWhen(condition=lambda t, y: t - 1, change=set_to(6.0)),
            ],
        )


def test_simultaneous_changes_to_args():
    def rhs(t, y, p):
        return p[:1] * 0

    def set_p(i, value):
        def change(t, y, args):
            (p,) = args
            p[i] = value
            return y, (p,)

        return change

    p = np.array([1.0, 2.0])
    result = solve_ivp(
        rhs,
        t_span=(0, 2),
        y0=[0.0],
        args=(p,),
        events=[
            ChangeWhen(condition=lambda t, y, p: t - 1, change=set_p(0, 5.0)),
            ChangeWhen(condition=lambda t, y, p: t - 1, change=set_p(1, 6.0)),
        ],
    )
    np.testing.assert_array_equal(result.segments[-1].args[0], [5.0, 6.0])
    # The original array is not modified.
    np.testing.assert_array_equal(p, [1.0, 2.0])


def test_sliding_mode_raises_event_loop_error():
    # The flow points towards y = 1 from both sides.
    def rhs(t, y, p):
        return np.array([-1.0 if p[0] > 0.5 else 1.0])

    def flip(t, y, args):
        (p,) = args
        p[0] = 1 - p[0]
        return y, (p,)

    with pytest.raises(EventLoopError):
        solve_ivp(
            rhs,
            t_span=(0, 3),
            y0=[0.0],
            args=(np.array([0.0]),),
            events=[ChangeWhen(condition=lambda t, y, p: y[0] - 1, change=flip)],
            max_repeated_changes=20,
        )


def test_terminal_change():
    def reset(t, y, args):
        return np.array([0.0]), args

    result = solve_ivp(
        constant_rate,
        t_span=(0, 3),
        y0=[0.0],
        events=[
            ChangeWhen(condition=lambda t, y: y[0] - 1, change=reset, terminal=True)
        ],
    )
    assert result.status == 1
    assert result.t[-1] == pytest.approx(1)
    assert result.y[0, -1] == 0
    assert result.y[0, -2] == pytest.approx(1)


def test_after_changes_and_segments():
    calls = []

    def after(t, y, args):
        calls.append(t)
        (p,) = args
        return y, (p * 2,)

    result = solve_ivp(
        lambda t, y, p: np.zeros_like(y),
        t_span=(0, 3),
        y0=[0.0],
        args=(np.array([1.0]),),
        events=[
            ChangeWhen(condition=lambda t, y, p: t - 1, change=identity),
            ChangeAt(times=[2.0], change=identity),
        ],
        after_changes=after,
    )
    assert calls == [pytest.approx(1), pytest.approx(2)]
    assert [s.args[0][0] for s in result.segments] == [1.0, 2.0, 4.0]
    assert [r.events for r in result.changes] == [(0,), (1,)]
    # Segments cover the whole output, in order.
    assert result.segments[0].start == 0
    assert result.segments[-1].stop == len(result.t)
    for a, b in zip(result.segments, result.segments[1:]):
        assert a.stop == b.start
        assert result.t[a.stop - 1] < result.t[b.start]


@pytest.mark.parametrize("method", ["RK45", "DOP853", "LSODA"])
def test_bouncing_ball(method):
    g, e, h0 = 9.8, 0.9, 1.0

    def rhs(t, y):
        return np.array([y[1], -g])

    def bounce(t, y, args):
        return np.array([y[0], -e * y[1]]), args

    result = solve_ivp(
        rhs,
        t_span=(0, 4),
        y0=[h0, 0.0],
        method=method,
        rtol=1e-10,
        atol=1e-12,
        events=[ChangeWhen(condition=lambda t, y: y[0], change=bounce, direction=-1)],
    )
    v1 = np.sqrt(2 * g * h0)
    expected = [np.sqrt(2 * h0 / g)]
    for n in range(1, 6):
        expected.append(expected[-1] + 2 * e**n * v1 / g)
    np.testing.assert_allclose(result.t_events[0][:6], expected, rtol=1e-6)
    # Two output rows per bounce: before at t, after at a later time.
    t = np.asarray(result.t)
    assert np.all(np.diff(t) > 0)


def test_y_events_shape_without_output_points():
    # A terminal event before the only t_eval point leaves y empty.
    from .. import Event

    result = solve_ivp(
        lambda t, y: -y,
        t_span=(0, 10),
        y0=[1.0, 2.0, 3.0],
        t_eval=[10.0],
        events=[Event(condition=lambda t, y: y[0] - 0.5, terminal=True)],
    )
    assert result.y_events[0].shape == (1, 3)
    np.testing.assert_allclose(result.y_events[0][0], [0.5, 1.0, 1.5], rtol=1e-3)


def test_y_events_shape_across_segments():
    from .. import Event

    result = solve_ivp(
        lambda t, y: np.zeros_like(y),
        t_span=(0, 3),
        y0=[1.0, 2.0],
        events=[
            Event(condition=lambda t, y: t - 0.5),
            ChangeWhen(condition=lambda t, y: t - 1, change=identity),
            Event(condition=lambda t, y: t - 2),
        ],
    )
    assert result.y_events[0].shape == (1, 2)
    assert result.y_events[2].shape == (1, 2)


def test_segments_without_output_points():
    # The change happens between two t_eval points.
    result = solve_ivp(
        lambda t, y: np.zeros_like(y),
        t_span=(0, 3),
        y0=[1.0, 2.0],
        t_eval=[0.0, 3.0],
        events=[
            ChangeWhen(condition=lambda t, y: t - 1, change=identity),
            ChangeWhen(condition=lambda t, y: t - 2, change=identity),
        ],
    )
    assert result.y.shape == (2, 2)
    np.testing.assert_array_equal(result.t, [0.0, 3.0])


@pytest.mark.parametrize("method", ["RK45", "LSODA"])
def test_condition_resting_at_threshold(method):
    # After the change, the equilibrium 1 / k = 0.5 is the threshold: the condition
    # stays within rounding of zero. The event fires once, and no time is skipped.
    def rhs(t, y, p):
        return np.array([p[0] - 2 * y[0]])

    def switch_on(t, y, args):
        (p,) = args
        p[0] = 1.0
        return y, (p,)

    t_eval = np.linspace(0, 10, 101)
    result = solve_ivp(
        rhs,
        t_span=(0, 10),
        y0=[1.0],
        method=method,
        t_eval=t_eval,
        args=(np.array([0.0]),),
        events=[ChangeWhen(condition=lambda t, y, p: y[0] - 0.5, change=switch_on)],
    )
    assert result.status == 0
    assert len(result.changes) == 1
    assert np.isin(t_eval, result.t).all()
    np.testing.assert_allclose(result.y[0, -1], 0.5, rtol=1e-6)


def test_fires_again_after_leaving_the_threshold():
    # Each refill moves the state clearly away from the threshold, so the event
    # fires at every crossing: x(t) = 2 exp(-(t - t_k)) after each refill.
    def rhs(t, y):
        return -y

    def refill(t, y, args):
        return np.array([2.0]), args

    result = solve_ivp(
        rhs,
        t_span=(0, 5),
        y0=[2.0],
        rtol=1e-10,
        atol=1e-12,
        events=[ChangeWhen(condition=lambda t, y: y[0] - 1, change=refill)],
    )
    times = [change.t for change in result.changes]
    np.testing.assert_allclose(times, np.log(2) * np.arange(1, 8), rtol=1e-8)


def test_sliding_mode_error_says_sliding():
    def rhs(t, y, p):
        return np.array([-1.0 if p[0] > 0.5 else 1.0])

    def flip(t, y, args):
        (p,) = args
        p[0] = 1 - p[0]
        return y, (p,)

    with pytest.raises(EventLoopError, match="sliding mode") as info:
        solve_ivp(
            rhs,
            t_span=(0, 3),
            y0=[0.0],
            args=(np.array([0.0]),),
            events=[ChangeWhen(condition=lambda t, y, p: y[0] - 1, change=flip)],
            max_repeated_changes=20,
        )
    assert info.value.sliding


METHODS = ["RK23", "RK45", "DOP853", "Radau", "BDF", "LSODA"]


def wrap(t, y, args):
    return y - 1, args


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("ulps", [-20, -5, -4, -3, -2, -1, 0, 1, 2])
@pytest.mark.parametrize("t_end", [1.0, 60.0, 1e-13])
def test_change_within_rounding_of_the_end(method, ulps, t_end):
    t_change = t_end + ulps * np.spacing(t_end)
    for t_eval in (None, [0.0, t_end]):
        result = solve_ivp(
            lambda t, y: np.ones_like(y) / t_end,
            t_span=(0, t_end),
            y0=[0.0],
            method=method,
            t_eval=t_eval,
            events=[
                ChangeWhen(condition=lambda t, y: (t - t_change) / t_end, change=wrap)
            ],
        )
        assert result.status == 0
        assert len(result.changes) == (0 if ulps > 0 else 1)
        assert t_end in result.t
        if t_eval is not None:
            assert result.t.tolist() == t_eval
        assert result.segments[-1].stop == len(result.t)
        y_end = result.y[0, list(result.t).index(t_end)]
        assert min(abs(y_end), abs(y_end - 1)) < 1e-6


@pytest.mark.parametrize("method", METHODS)
def test_state_crosses_at_the_end(method):
    # The state and the interpolant can be on different sides of the threshold.
    for t_end in (1, 3, 60):
        for n in range(1, 61):
            result = solve_ivp(
                lambda t, y: np.array([n / t_end, -y[1]]),
                t_span=(0, t_end),
                y0=[0.0, 1.0],
                method=method,
                t_eval=[0, t_end],
                rtol=1e-8,
                atol=1e-9,
                events=[
                    ChangeWhen(
                        condition=lambda t, y: y[0] - 1,
                        change=lambda t, y, args: (y - [1, 0], args),
                        direction=1,
                    )
                ],
            )
            assert result.status == 0
            assert result.t.tolist() == [0, t_end]


@pytest.mark.parametrize("terminal", [False, True])
def test_t_eval_between_the_crossing_and_the_restart(terminal):
    # The condition stays at zero for a while after t = 1, so the restart is later.
    def condition(t, y):
        return min(t - 1, 0) + max(t - 1 - 1e-9, 0)

    def solve(t_eval):
        return solve_ivp(
            lambda t, y: np.zeros_like(y),
            t_span=(0, 2),
            y0=[5.0],
            t_eval=t_eval,
            events=[ChangeWhen(condition=condition, change=wrap, terminal=terminal)],
        )

    (change,) = solve(None).changes
    a, b = change.t + (change.t_after - change.t) * np.array([0.25, 0.5])
    assert change.t < a < b < change.t_after

    result = solve([0.5, a, b, change.t_after, 2.0])
    if terminal:
        assert result.t.tolist() == [0.5, a, b, change.t_after]
        assert result.y[0].tolist() == [5, 5, 5, 4]
    else:
        assert result.t.tolist() == [0.5, a, b, change.t_after, 2]
        assert result.y[0].tolist() == [5, 5, 5, 4, 4]


def test_change_with_the_largest_t_end():
    # Its np.spacing overflows.
    result = solve_ivp(
        lambda t, y: -y,
        t_span=(0, np.finfo(float).max),
        y0=[2.0],
        method="LSODA",
        events=[
            ChangeWhen(condition=lambda t, y: y[0] - 1, change=identity),
            lambda t, y: y[0] - 0.5,
        ],
    )
    assert result.status == 0
    np.testing.assert_allclose(result.t_events[1], [np.log(4)], rtol=1e-2)


def solve_with_shared_condition(shared, rhs, members, *, y0, g, **kwargs):
    """Events on the same g, as one condition object or as one object for each."""
    calls = [0]

    def make_condition():
        def condition(t, y, p):
            calls[0] += 1
            return g(t, y)

        return condition

    condition = make_condition()
    result = solve_ivp(
        rhs,
        y0=y0,
        args=(np.zeros(len(members)),),
        events=[
            ChangeWhen(condition=condition if shared else make_condition(), **m)
            for m in members
        ],
        **kwargs,
    )
    return result, calls[0]


def count(i, dy=0.0):
    """Count the firings of event i in the parameters, and move the state."""

    def change(t, y, args):
        (p,) = args
        p[i] += 1
        return y + dy, (p,)

    return change


MEMBERS = {
    "same direction": [(1, 0), (1, 0)],
    "opposite directions": [(1, 0), (-1, 0)],
    "mode and events": [(0, -1), (1, 0), (-1, 0)],
    "modes with different zero sides": [(0, -1), (0, 1), (1, 0)],
    "only rising": [(1, -1), (1, 0)],
}


@pytest.mark.parametrize("members", MEMBERS.values(), ids=MEMBERS)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "y0, rhs",
    [
        pytest.param(0.0, lambda t, y, p: [np.cos(t)], id="oscillates"),
        # Exactly at the threshold, and leaves it to one side.
        pytest.param(0.5, lambda t, y, p: [1.0], id="leaves up"),
        pytest.param(0.5, lambda t, y, p: [-1.0], id="leaves down"),
        # At the threshold until t = 1. The first change restarts the solver there.
        pytest.param(0.5, lambda t, y, p: [max(t - 1, 0)], id="rests, then up"),
        pytest.param(0.5, lambda t, y, p: [-max(t - 1, 0)], id="rests, then down"),
    ],
)
def test_shared_condition_gives_the_same_result(members, method, y0, rhs):
    (shared, n_shared), (separate, n_separate) = (
        solve_with_shared_condition(
            s,
            rhs,
            [
                dict(change=count(i), direction=d, zero_side=z)
                for i, (d, z) in enumerate(members)
            ],
            y0=[y0],
            g=lambda t, y: y[0] - 0.5,
            t_span=(0, 10),
            method=method,
            rtol=1e-8,
            atol=1e-10,
        )
        for s in (True, False)
    )
    np.testing.assert_array_equal(shared.t, separate.t)
    np.testing.assert_array_equal(shared.y, separate.y)
    for a, b in zip(shared.t_events, separate.t_events, strict=True):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(shared.y_events, separate.y_events, strict=True):
        np.testing.assert_array_equal(a, b)
    assert [c.events for c in shared.changes] == [c.events for c in separate.changes]
    np.testing.assert_array_equal(
        shared.segments[-1].args[0], separate.segments[-1].args[0]
    )
    assert n_shared < n_separate


def test_shared_condition_with_changes_that_return_to_the_threshold():
    # Each event moves the state back by 1, exactly to the threshold of the other.
    for shared in (True, False):
        result, _ = solve_with_shared_condition(
            shared,
            lambda t, y, p: np.ones_like(y),
            [
                dict(change=count(0, dy=-1.0), direction=1),
                dict(change=count(1), direction=-1),
            ],
            y0=[0.0],
            g=lambda t, y: y[0] - 1,
            t_span=(0, 3.5),
        )
        np.testing.assert_allclose(result.t_events[0], [1, 2, 3])
        assert result.t_events[1].size == 0


def test_shared_condition_does_not_stop_for_other_directions():
    result, _ = solve_with_shared_condition(
        True,
        lambda t, y, p: [np.cos(t)],
        [dict(change=count(0), direction=1), dict(change=count(1), direction=1)],
        y0=[0.0],
        g=lambda t, y: y[0] - 0.5,
        t_span=(0, 6),
        rtol=1e-8,
    )
    # It falls through 0.5 at t = 5 pi / 6, without a restart.
    np.testing.assert_allclose([c.t for c in result.changes], [np.pi / 6], rtol=1e-5)
    assert result.changes[0].events == (0, 1)


def test_shared_condition_with_an_event_at_the_same_time():
    # The event on time fires in the same step as the two that share a condition.
    result = solve_ivp(
        lambda t, y, p: np.ones_like(y),
        t_span=(0, 3),
        y0=[0.0],
        args=(np.zeros(3),),
        events=[
            ChangeWhen(condition=(g := lambda t, y, p: y[0] - 1), change=count(0)),
            ChangeWhen(condition=lambda t, y, p: t - 1, change=count(1)),
            ChangeWhen(condition=g, change=count(2), direction=1),
        ],
    )
    np.testing.assert_array_equal(result.segments[-1].args[0], [1, 1, 1])
    assert [t.size for t in result.t_events] == [1, 1, 1]
