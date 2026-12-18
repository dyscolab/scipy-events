# Changelog

## Unreleased

### Added

- `ChangeWhen(terminal=True)` stops the integration after applying the change.
- `solve_ivp(after_changes=...)` is called after the changes of one time are applied.
- The result has `changes`, a list of `ChangeRecord` with the state before and after
  each change, and `segments`, a list of `Segment` with the `args` used for each part
  of `t`.
- `EventLoopError` is raised when more than `max_repeated_changes` (default 100)
  changes happen at practically the same time, instead of hanging.
- `ChangeWhen` events with the same `condition` object are solved together. The condition is
  evaluated, and its root searched, once for all of them. Each one still fires only in its
  own `direction`.
- `ChangeWhen(zero_side=...)` sets the side that a condition of exactly 0 belongs to, so a
  condition that stays at 0 is not a crossing.

### Fixed

- A `ChangeWhen` event no longer fires again for the same crossing. The integration
  restarts at the first time where the condition is strictly past its crossing,
  instead of at `nextafter(t)`, and a condition that is exactly zero where the
  integration restarts is disarmed until it crosses.
- `ChangeWhen` events that fire at the same time are all applied, not only the first.
  Each receives the values from before the changes, and two changes that set the same
  value to different results raise `SimultaneousChangeError`.
- A `ChangeWhen` event whose condition stays near zero after it fires (a threshold
  at the equilibrium the change leads to) no longer skips the rest of the solver
  step. The restart time is looked for at most a relative sqrt(eps) after the
  crossing, and the event waits to fire again until its condition is more than
  the solver error away from zero at the end of a step. That margin is how much
  the condition changes when the state moves by `atol + rtol * |y|`.
- An event that keeps firing as soon as its condition leaves that margin (a sliding
  mode) raises `EventLoopError` with `sliding=True` after `max_repeated_changes`
  firings in a row, instead of chattering along the threshold.
- `y_events` of events in several segments are joined along the first axis.
- `y_events` of `ChangeAt` events are reported when other events are present.
- A `ChangeWhen` event within rounding of the end of `t_span` no longer fails with LSODA,
  which rejects spans of a few floating point steps. They are integrated with one Euler step.
  If the integration restarts exactly at the end, the result has that point, and
  its `status` is 0.
- An event whose condition is within rounding of zero at the end of a solver step no longer
  raises `ValueError: f(a) and f(b) must have different signs`.
- Points of `t_eval` between the crossing of a `ChangeWhen` event and the time where the
  integration restarts are no longer dropped. They have the values from before the change.
- The point added after a terminal change is in its own segment, with the `args` from after
  the change.
- A `ChangeWhen` event with a `zero_side` no longer misses a crossing after a change moves
  its condition back to zero, or slightly past it. While it waits to fire again, it is on
  the side where the change left it, not on the side it crossed to.
- An event that waits to fire again keeps waiting if another event stops the solver before
  the end of the step where it would have been re-armed. A sliding mode with another event
  on the same threshold now raises `EventLoopError`, instead of chattering without end.

## 0.4.4 - 2025-01-31

### Fixed

- Fixed issue with `ChangeAt` events and `t_eval` not covered in previous fix.

## 0.4.2 - 2025-01-30

### Fixed

- Fixed issue with `ChangeAt` events and `t_eval` (issue #1).

## 0.4.1 - 2025-01-16

### Fixed

- `Progress` now works for functions requiring `*args`.

## 0.4.0 - 2024-12-17

### Changed

- `ChangeAt` and `ChangeWhen` events now allow to change parameters.
  This changed the signature of `Change` functions
  from returning only the new initial conditions `y`
  to returning a tuple of the initial conditions and parameters `(y, args)`.

## 0.3.1 - 2024-12-09

### Changed

- Remove `*args` from `Condition` and `Change` protocols.
  Both of these are now correct for `pyright`:
  ```python
  def cond(t, y): ...
  def cond(t, y, *args): ...
  ```

## 0.3.0 - 2024-12-09

### Added

- `Events` type union of all event types accepted by `solve_ivp`.
- Allow passing `args` to Conditions and Change functions.

### Changed

- Change events to `kw_only` and `frozen` dataclasses.

## 0.2.0 - 2024-12-09

### Changed

- Rename `core` module to `_core`, to reflect its private nature.
- Add a `factor` to `SmallDerivatives` to alter the default tolerances taken from the solver.

### Added

- `Event` class to create events with terminal conditions and directions.
- `ChangeWhen` and `ChangeAt` events that continue the solution after modifying the state `y`.

## 0.1.2 - 2024-12-06

### Fixed

- Events `SmallDerivatives` with solver default tolerances was not working with LSODA method,
  which did not expose its tolerances.

## 0.1.1 - 2024-12-06

### Fixed

- Events `SmallDerivatives` was not working with LSODA and BDF methods,
  which did not expose the last function evaluation `f`.

## 0.1.0 - 2024-12-05

### Added

- `SmallDerivatives` event to solve upto a steady state.
- `Progress` event to monitor the current time with a progress bar.
