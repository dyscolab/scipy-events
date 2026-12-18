from dataclasses import dataclass
from typing import Iterable

from .typing import Change, Condition


@dataclass(kw_only=True, frozen=True)
class ChangeWhen:
    """Apply change when a given condition happens.

    Events with the same ``condition`` object are solved together: the condition is
    evaluated, and its root searched, once for all of them.
    """

    condition: Condition
    change: Change
    direction: float = 0.0
    terminal: bool = False
    "Whether to stop the integration after applying the change."
    zero_side: float = 0.0
    """Sign of the side that a condition of exactly 0 belongs to, if not 0.
    A condition that stays at 0 is then not a crossing, and one that leaves 0
    to the other side is."""


@dataclass(kw_only=True, frozen=True)
class ChangeAt:
    """Apply change at the specified times."""

    times: Iterable[float]
    change: Change
    direction: float = 0.0
