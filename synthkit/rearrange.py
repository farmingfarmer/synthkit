"""One joint rearrangement, shared by every caller that needs one.

WHY THIS IS A MODULE RATHER THAN A HELPER. Three places in this
project rearrange a column to hit a set of rank correlations at
once - the inversion repair, the per-pattern dials, and now the
cross-table value coupling - and a rearrangement that targets one
coupling randomises every other relationship the column has. The
record measures that on a hub column: landing a size coupling
alone cost `span` 0.537 -> 0.361. So the JOINT solve is not an
optimisation, it is the thing that makes a single-pattern change
safe, and a second implementation of it is how two callers come to
disagree about what "land this pattern" means.

THE SOLVE. With partner score columns P (standardised ranks) and
desired rank correlations q, a score

    z = P b + sqrt(1 - b'Rb) * noise,     b = R^-1 q

correlates with each partner at about q, where R is the partners'
OWN correlation matrix. Setting b = q instead is correct only when
the partners are uncorrelated - the whitening the record measures
as six times tighter for cross-table couplings (squared error per
link 0.0119 -> 0.0019).

IT IS A PERMUTATION, WHICH IS THE WHOLE REASON IT IS SAFE HERE.
The column keeps the exact multiset it arrived with, so its
published marginal cannot move and the change is invertible from
the recorded arrangement. That is the instrument the repairs, the
dials, the cyclic refinement sweep and the release cipher all
already rest on.

THE RIDGE IS 1e-3 AND IT IS NOT A TUNING KNOB. The record
measures it as IMMATERIAL on an ordinary chain (identical to four
decimals at every colinearity including exact) and load-bearing
only where two partners are near-twins, where `R^-1 q` otherwise
points along the near-null direction - which is the DIFFERENCE of
two twins rather than anything either of them means.
"""
from typing import List, Optional, Sequence, Tuple

import numpy as np


def rank_z(values, live=None) -> np.ndarray:
    """Standardised ranks of `values`, zero where absent.

    THE MEAN IS TAKEN OVER THE PRESENT VALUES ONLY, so an absent
    partner contributes its own mean - zero - rather than vetoing
    the row. That is the sparse-sibling rule the repair already
    records: a sparse column's strongest partners are its sparse
    SIBLINGS, co-measured on the same visits, and demanding every
    partner be present on every row empties the intersection and
    silently skips the rearrangement.
    """
    import pandas as pd

    v = values if isinstance(values, pd.Series) else pd.Series(
        np.asarray(values))
    v = pd.to_numeric(v, errors="coerce")
    if live is not None:
        v = v[np.asarray(live, dtype=bool)]
    out = np.zeros(len(v))
    pm = v.notna()
    if int(pm.sum()) >= 2:
        rk = v[pm].rank(method="average").to_numpy()
        sd = rk.std() or 1.0
        out[pm.to_numpy()] = (rk - rk.mean()) / sd
    return out


def _rho(a, b) -> float:
    """Spearman with proper mid-ranks, which is what the gate
    computes - so a band and a verdict cannot disagree about what
    a rank correlation IS."""
    import pandas as pd

    ra = pd.Series(np.asarray(a, dtype=float)).rank().to_numpy()
    rb = pd.Series(np.asarray(b, dtype=float)).rank().to_numpy()
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    d = float(np.sqrt(float((ra * ra).sum()) * float((rb * rb).sum())))
    return float((ra * rb).sum() / d) if d > 0 else 0.0


def partner_band(held, p) -> Tuple[float, float]:
    """The band ANY arrangement of `held` can reach against `p`.

    WHY THIS IS NOT THE JOINT BUDGET. `solve_weights` guards
    `b'Rb <= 1`: the asks needing more variance than one
    arrangement has. That is a statement about the SCORE, which is
    continuous. The CHILD is then sorted onto that score, and its
    achieved correlation against a partner is bounded by the two
    columns' own TIE STRUCTURES however good the score is - so a
    coarse partner caps an ask that the joint budget waves
    through.

    MEASURED ON THE EXTRACT'S COORDINATES. `span_days` is 98.38%
    zero, so on a flat 19% mask only about 1.7% of the copied
    column's present rows have a span that varies at all. Asked
    for the published +0.459 against it, the solve reported
    `reachable=True, scaled_by=1.0`, no `why`, and delivered
    +0.2052 to +0.2241 on three seeds - within 0.001 of this
    ceiling every time. So the solve was not failing; it was
    returning the maximum any arrangement can and calling it a
    landing. The module's own docstring already names the joint
    case as "the one place that scaled back in silence"; this is
    a second instance of the same fault with a different cause.

    BOTH ENDS, because a tie structure does not bound the two
    directions equally - the record measures an asymmetric band
    (+0.445 up against -0.395 down) for a coarse column elsewhere
    and only the floor had been checked.
    """
    h = np.sort(np.asarray(held, dtype=float))
    pv = np.asarray(p, dtype=float)
    order = np.argsort(pv, kind="stable")
    hi = np.empty(len(h))
    hi[order] = h
    lo = np.empty(len(h))
    lo[order] = h[::-1]
    return _rho(lo, pv), _rho(hi, pv)


def solve_weights(P: np.ndarray, rhos: Sequence[float],
                  ridge: float = 1e-3
                  ) -> Optional[Tuple[np.ndarray, float, float]]:
    """`b`, the variance it explains, and the variance ASKED, or
    None.

    The third value is the one a caller has to read: above 1.0 the
    target was not reachable at all and every achieved
    correlation comes back scaled by 1/sqrt of it.

    Returns None rather than raising where the solve fails: a
    caller that cannot land a coupling must be able to say so
    and leave the column alone, because a rearrangement built
    from a failed solve is a column scrambled for nothing.
    """
    R = np.atleast_2d(np.corrcoef(P, rowvar=False))
    try:
        b = np.linalg.solve(R + ridge * np.eye(len(rhos)),
                            np.asarray(rhos, dtype=float))
    except Exception:                                 # noqa: BLE001
        return None
    asked_v = float(b @ R @ b)
    v = asked_v
    if v > 1.0:
        # ASKING FOR MORE THAN ONE UNIT OF VARIANCE IS ASKING FOR
        # A CORRELATION NO ARRANGEMENT HAS. Scaling b back takes
        # the closest reachable direction rather than returning a
        # score whose noise term is imaginary.
        #
        # AND THE CALLER HAS TO BE TOLD. `asked_v` above 1 means
        # the ask was IMPOSSIBLE given the partners' own
        # correlation, not merely missed - and every achieved
        # correlation then comes back scaled by the same
        # 1/sqrt(asked_v), which reads as a uniform shortfall.
        # Measured on two partners correlated at 0.6: asking
        # +0.70 and -0.40 gives asked_v 1.533, so the solve lands
        # +0.565 and -0.323 and reported them as landed. This
        # project already NAMES an ask outside the reachable band
        # for the pattern dials and for a set token; the shared
        # solve was the one place that scaled back in silence.
        b = b / np.sqrt(v)
        v = 1.0
    return b, v, asked_v


def arrange(child, partners: List, rhos: Sequence[float],
            rng, live=None, ridge: float = 1e-3,
            prev=None, report: Optional[dict] = None
            ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Rearrange `child` to hit `rhos` against `partners`.

    Returns `(new_values, taken_from)`, or None where the solve
    could not be made. `taken_from[p]` is the row whose value row
    p now carries, composed onto `prev` so a column rearranged
    twice has one record of the round trip rather than only of
    the last step - without which the change is invertible IN
    PRINCIPLE and undoable by nobody.
    """
    import pandas as pd

    cv = child if isinstance(child, pd.Series) else pd.Series(
        np.asarray(child))
    cv = pd.to_numeric(cv, errors="coerce").reset_index(drop=True)
    n = len(cv)
    if live is None:
        live = cv.notna().to_numpy()
    live = np.asarray(live, dtype=bool)
    m = int(live.sum())
    if m < 20 or not len(partners):
        return None
    P = np.column_stack([rank_z(p, live) for p in partners])
    got = solve_weights(P, rhos, ridge)
    if got is None:
        return None
    b, v, asked_v = got
    if report is not None:
        # REACHABILITY IS A FACT ABOUT THE ASK, so it is reported
        # whether or not it binds - a field that appears only on
        # failure cannot be distinguished from one nobody wrote.
        report["variance_asked"] = round(asked_v, 4)
        report["reachable"] = bool(asked_v <= 1.0)
        report["scaled_by"] = (1.0 if asked_v <= 1.0
                               else round(float(
                                   1.0 / np.sqrt(asked_v)), 4))
        if asked_v > 1.0:
            report["why"] = (
                "the asked correlations need %.2f units of "
                "variance and one arrangement has one, so they "
                "are not jointly reachable against partners "
                "correlated as these are - every one comes back "
                "scaled by %.3f" % (asked_v, 1.0 / np.sqrt(asked_v)))
    z = P @ b + np.sqrt(max(1.0 - v, 0.0)) * rng.normal(0, 1, m)
    live_pos = np.flatnonzero(live)
    held = cv.to_numpy(dtype=float)[live]
    if report is not None:
        # THE PER-PARTNER BAND IS A SECOND AND DIFFERENT
        # IMPOSSIBILITY from the joint budget above, so it gets
        # its own fields rather than overloading `reachable` -
        # two causes that take two different fixes. Reported
        # EITHER WAY, because a field written only on failure
        # cannot be told from one nobody wrote.
        bands, outside = [], []
        for j in range(P.shape[1]):
            lo, hi = partner_band(held, P[:, j])
            bands.append([round(lo, 4), round(hi, 4)])
            ask = float(rhos[j])
            if ask > hi or ask < lo:
                outside.append({"partner": j,
                                "asked": round(ask, 4),
                                "band": [round(lo, 4), round(hi, 4)]})
        report["partner_bands"] = bands
        report["asks_outside_partner_band"] = outside
        if outside:
            report["band_why"] = (
                "%d ask(s) are outside what the two columns' own "
                "tie structures allow, so no arrangement reaches "
                "them however the score is weighted - this is a "
                "DIFFERENT impossibility from the joint variance "
                "budget and the achieved value will sit at the "
                "band edge rather than at the ask" % len(outside))
    order = np.argsort(held, kind="stable")
    vals = np.sort(held)
    zi = z.argsort()
    newv = np.empty(m)
    newv[zi] = vals
    out = cv.to_numpy(dtype=float).copy()
    out[live_pos] = newv
    taken = np.arange(n)
    taken[live_pos[zi]] = live_pos[order]
    if prev is not None:
        taken = np.asarray(prev)[taken]
    return out, taken
