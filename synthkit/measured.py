"""Is this a number somebody actually took?

WHY THIS EXISTS. A comparison is NEVER true for NaN, so an
unmeasurable value silently takes whichever branch is the `else`.
Which branch that is decides whether the fault flatters or alarms,
and this project has now been bitten in both directions and in a
third place where the value simply vanished:

  close_gap      `abs(nan) > 0.2` is False, and the passing count
                 was derived by SUBTRACTION - so three pairs nobody
                 could measure were handed to the flattering side,
                 and the one number anybody acts on was wrong by a
                 factor of two.
  receipts       `min(abs(src), abs(nan))` returns the finite side,
                 so `(src > 0) != (nan > 0)` reported INVERTED - the
                 one verdict this project calls an absolute stop -
                 on a pair nobody could measure. Measured across the
                 archive: 134 non-finite pairs, of which 33 read
                 INVERTED and 101 read `overshot`, and NOT ONE
                 reached the `not measured` branch the function
                 already had.
  contradictions `_num` was a TYPE check wearing the name of a
                 numeric guard - `isinstance(v, (int, float))` is
                 True for NaN - so nine rules went quiet on
                 unmeasurable input while one, whose comparison sat
                 inside `not (...)`, MANUFACTURED a contradiction
                 that was not there.
  set_shape      `abs(nan) > 0.05` is False, so a column whose
                 delta could not be measured was dropped from the
                 narration entirely, which reads as "that column is
                 fine".

So the decision lives in ONE place. Two halves each deciding what
counts as a measurement is how they come to disagree, which this
file's own record says about token screening, the scaffolding
predicate and both categorical draw paths.

WHY `numbers.Real` RATHER THAN `(int, float)`. `np.float64` is a
subclass of `float` and `np.float32` is NOT, so the old type test
silently refused half the numpy scalars this codebase produces -
treating a perfectly good measurement as absent. `numbers.Real`
covers both. `bool` is excluded deliberately: True is an Integral
and is never a measurement.

ABSENT IS NOT UNMEASURABLE, AND NEITHER IS ZERO. Callers that need
to tell "nobody recorded it" from "it was recorded and cannot be
read" must still test for None themselves - the distinction has
mattered every time it has come up here, and collapsing it into one
predicate would be the empty-versus-missing fault in a new place.
"""
from __future__ import annotations

import math
import numbers


def measured(v) -> bool:
    """True when `v` is a finite number, so a comparison on it means
    something. False for None, NaN, infinities, bools and strings."""
    if isinstance(v, bool):
        return False
    if not isinstance(v, numbers.Real):
        return False
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError, OverflowError):
        return False


def all_measured(*vs) -> bool:
    """True when every argument is a measurement. Empty is True -
    vacuous, and the caller is asking about nothing."""
    return all(measured(v) for v in vs)
