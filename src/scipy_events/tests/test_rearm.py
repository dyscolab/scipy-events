"""Conditions that stay near zero after they fire, and wait to fire again."""

import numpy as np
import pytest

from .. import ChangeAt, ChangeWhen, EventLoopError, solve_ivp

METHODS = ["RK23", "RK45", "DOP853", "Radau", "BDF", "LSODA"]


def above(t, y, p):
    return y[0] - 1


def identity(t, y, args):
    return y, args


def set_mode(t, y, args):
    """p[0] is whether y > 1, as computed after every change."""
    return y, (np.array([float(y[0] > 1)]),)


def reset_to(value):
    return lambda t, y, args: (np.array([value, *y[1:]]), args)


# The mode is the side that its condition is on: it is false at exactly 0.
MODE = ChangeWhen(condition=above, change=identity, zero_side=-1.0)


def solve(rhs, events, t_end, *, method="RK45", y0=(0.0, 0.0)):
    return solve_ivp(
        rhs,
        t_span=(0, t_end),
        y0=y0,
        method=method,
        args=(np.array([0.0]),),
        events=events,
        after_changes=set_mode,
        rtol=1e-8,
        atol=1e-8,
    )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("value", [1.0, 1 - 1e-10, 1 + 1e-10])
def test_mode_follows_a_reset_to_its_threshold(method, value):
    # y[1] is the time that y[0] spends above 1.
    result = solve(
        lambda t, y, p: np.array([1.0, p[0]]),
        [ChangeWhen(condition=above, change=reset_to(value), direction=1), MODE],
        3,
        method=method,
    )
    np.testing.assert_allclose(result.y[:, -1], [3, 2], atol=1e-6)
    assert len(result.t_events[0]) == 1
    # Again when y[0] leaves the threshold, only if the reset made the mode false.
    assert len(result.t_events[1]) == (1 if value > 1 else 2)


def test_mode_fires_at_every_crossing():
    # y[0] = 0.5 + sin(t) crosses 1 up and down in each cycle, and returns to 1 when
    # it goes up. It then moves as before, from a slightly different value.
    n = 120
    result = solve(
        lambda t, y, p: np.array([np.cos(t), p[0]]),
        [ChangeWhen(condition=above, change=reset_to(1.0), direction=1), MODE],
        2 * np.pi * n,
        y0=(0.5, 0.0),
    )
    assert result.status == 0
    assert len(result.t_events[0]) == n
    assert len(result.t_events[1]) == 3 * n
    np.testing.assert_allclose(result.y[1, -1], n * 2 * np.pi / 3, rtol=1e-4)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("reset", [False, True])
def test_sliding_mode_with_a_reset_raises(method, reset):
    # Down above 1 and up below it. The reset stops the solver within the steps
    # that take the mode away from the threshold.
    events = [MODE]
    if reset:
        events.append(ChangeWhen(condition=above, change=reset_to(1.0), direction=1))
    with pytest.raises(EventLoopError, match="sliding mode"):
        solve(
            lambda t, y, p: np.array([1 - 2 * p[0], 0.0]), events, 1.01, method=method
        )


def test_mode_follows_a_change_at_a_time():
    # While the mode waits, just after it fires at t = 1, y[0] moves below 1.
    result = solve(
        lambda t, y, p: np.array([1.0, p[0]]),
        [MODE, ChangeAt(times=[1 + 1e-9], change=reset_to(1 - 1e-9))],
        3,
    )
    np.testing.assert_allclose(result.y[:, -1], [3, 2], atol=1e-6)
