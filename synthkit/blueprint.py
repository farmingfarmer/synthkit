"""The contract between what was FITTED from data and what gets
generated - distinct from `spec.py`, which is the hand-authored
DataSpec for the text pipeline and takes no ingestion path at all.

A blueprint is the opposite posture: every number in it was measured
from a real extract, and the user edits it to depart from what was
measured. Keeping the two apart matters because `spec.py` carries a
structural PHI guarantee - nothing real ever enters it - and a fitted
document cannot make that promise.

WHAT A BLUEPRINT IS.

A blueprint is a plain JSON document describing the data to be made: what
each column looks like on its own, which relationships hold, and how
many patients with how many visits. It is the thing the user EDITS -
every tunable quantity is a `dials` block sitting next to the measured
value it overrides, so a reader can always see what the data said
before deciding to say something else.

WHY IT EXISTS SEPARATELY. Discovery answers "what is true here" and
generation answers "make me something like it". Fusing them is what
made the old engine expensive and brittle: the search had to produce a
directed acyclic discretised model because that is what the sampler
needed, so it paid for the sampler's constraints while searching. With
a spec in between, discovery may report a symmetric relationship
without picking a direction, and generation may pick one without
re-deriving the finding.

IT IS ALSO THE AUDIT TRAIL. Every relationship carries the evidence
that put it there - out-of-sample skill, importance with its spread,
and how many held-out patients it was tested on. A user who cannot
judge a pattern on sight can at least see what it was measured at, and
a user who overrides one leaves the original in place beside it.

DIAL SEMANTICS, once, so they mean the same thing everywhere:

  null            use the measured value. This is the default for
                  every dial and an untouched spec regenerates the
                  source distribution
  strength 0.0    the relationship is removed - the child keeps its
                  own marginal and stops depending on the parent
  strength 1.0    as measured
  strength >1.0   amplified. Honest about what it is: an extrapolation
                  beyond anything observed, and flagged as such
  coverage        the share of rows where the column is present, so
                  missingness is tunable rather than baked in
  shift / scale   applied to a numeric column AFTER its marginal is
                  drawn: value -> (value + shift) * scale
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from . import identities as _identities

from . import sets as _sets

BLUEPRINT_VERSION = 1
# EXTRA INTERIOR KNOTS, EVENLY SPACED.
#
# The inverse CDF is interpolated LINEARLY between published knots,
# which assumes uniform density in between - and this file already
# records that assumption carrying the whole error across a top
# segment. It does the same wherever mass is concentrated near a
# knot: on an spo2-shaped column, measured against the source, the
# band from the median to the next knot came out 0.10 light while
# every published quantile landed exactly.
#
# Measured on that shape, gap against the SOURCE:
#     11 knots (shipping)   0.0378
#     21 knots              0.0184
#     41 knots              0.0150
# It also fixes a ceiling point mass for free - 0.2888 against a
# source 0.3510 at 11 knots, 0.3570 at 21 - because enough knots
# represent a spike as repeated values. A separate `ceil_share`
# field was built for that and DELETED: it made the mass exact and
# moved the whole-column gap by nothing, and a flag that buys
# nothing is a thing to delete rather than ship.
#
# WHAT IT COSTS, said rather than buried: every added knot
# publishes one more quantile VALUE of the real column. The
# interior knots are raw quantiles today and remain so; only the
# outer bounds are the mean of the k most extreme patients. On a
# dense column an interior quantile is a value many patients
# share, which is why this is a dial rather than a default.
EXTRA_KNOTS = 0

QUANTILES = [0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95,
             0.99, 1.0]
MAX_LEVELS_KEPT = 60

# HOW MANY SET TOKENS THE MARGINAL PUBLISHES, and it is NOT the level
# cap it used to share. A category beyond 60 levels becomes the
# `__other__` sentinel and 60 is a reasonable place to stop; a set is
# different in every way that matters here.
#
# Every token above the k floor is already k-anonymous - ten patients
# hold it - and the SEARCH cost is controlled separately by
# sets.EXPAND_CAP, which caps how many become model columns. What the
# shared cap actually bought was distortion: on the real extract
# `conditions` has 1,050 tokens above k and published 60, so those 60
# had to absorb the whole 4.27-tokens-per-row budget and every one of
# them came out about 3x too common. Measured across its four set
# columns, the inflation was exactly the ratio of the size budget to
# the published shares - 3.04x, 2.13x, 1.96x - and `drug_routes`,
# whose 53 tokens all fit under the cap, read 1.01x with no token
# missing at all. The control was in the same run as the fault.
#
# 0 means publish everything the k rule allows. The count and the
# gap are reported either way.
MAX_SET_TOKENS = 0


def _safe_bounds(v: pd.Series, groups, k: int):
    """Extremes that belong to at least k patients, not to one.

    Storing the 0th and 100th percentile publishes the exact smallest
    and largest values in the extract, and those are single people's
    records. Measured on a lognormal column: the blueprint held 299.6
    and exactly one row carried it. For a rare lab result or the
    oldest patient in a small cohort that is identifying, and it sat
    in a file this project has been calling aggregates-only.

    The bound stored instead is the MEAN of the k most extreme
    patients' own extremes - a number no individual holds. Counted in
    PATIENTS, never rows, because one person with two hundred visits
    can supply the ten most extreme values by themselves."""
    if groups is None:
        sv = np.sort(v.to_numpy(dtype=float))
        if len(sv) < 2 * k:
            return None
        return float(sv[:k].mean()), float(sv[-k:].mean())
    g = pd.DataFrame({"g": np.asarray(groups)[v.index],
                      "v": v.to_numpy(dtype=float)})
    lo_each = np.sort(g.groupby("g")["v"].min().to_numpy())
    hi_each = np.sort(g.groupby("g")["v"].max().to_numpy())
    if len(lo_each) < 2 * k:
        return None
    lo = float(lo_each[:k].mean())
    hi = float(hi_each[-k:].mean())
    return (lo, hi) if hi > lo else None


# AN INTERIOR KNOT IS AN ORDER STATISTIC, SO IT IS SOMEBODY'S
# VALUE TOO.
#
# `_safe_bounds` above states the rule and the reason: storing the
# 0th and 100th percentile publishes the exact smallest and
# largest values in the extract, and those are single people's
# records. Every word of that applies to the 25th and the 50th,
# and nothing applied it there - so a file this project calls
# aggregates-only carried a grid of raw order statistics.
#
# Measured on a lognormal column at 800 patients x 69 visits:
# only FIVE rows from FIVE patients hold the published median
# exactly, which is under the floor this project applies to its
# own bounds and to its token vocabulary. On a thin column (40
# patients x 3 visits) ZERO rows hold it - it is the interpolation
# of two adjacent order statistics, which is two people averaged.
#
# The knot published instead is the MEAN of a window around that
# quantile, widened until it is backed by at least k DISTINCT
# PATIENTS. Counted in patients, never rows, for the reason this
# file gives everywhere else: one person with two hundred visits
# can supply the whole window by themselves.
#
# THE PRICE, measured:
#     800 patients x 69 visits    worst knot moves 0.0006 sd
#      40 patients x 3 visits     worst knot moves 1.6576 sd
# Free where the cohort is wide, and real where it is thin - which
# is exactly where the disclosure was, so paying there is the
# point rather than a cost to avoid. A shortfall privacy explains
# is not a fault.
K_SCREEN_KNOTS = True


def _k_knot(arr, groups, q: float, k: int) -> float:
    """One interior knot, backed by at least k patients.

    Falls back to k ROWS where there is no grouping column, which
    is the same fallback `_safe_bounds` takes - without a patient
    column the row IS the unit and nothing better can be said.

    A RAW QUANTILE ALREADY BACKED BY k PATIENTS IS PUBLISHED
    UNCHANGED, and that turned out to matter a great deal. The
    screen exists because a quantile of a CONTINUOUS measurement
    is one person's recorded value; a value many patients share -
    a coma score of 15, a count of 1 - is already an aggregate and
    the window buys nothing there. Measured on the real extract
    before this: `glasgow_coma_score` paid **1.9739 sd**, because
    its spread is tiny (nearly every row sits at the ceiling) so
    the window plus the integral rounding moved a knot by a whole
    point, which is two standard deviations of that column. Paying
    two sd of shape for a value held by hundreds of patients is
    the wrong trade, and this file's own note already said the
    screen buys little on a shared value - it just did not act on
    it.
    """
    v = np.asarray(arr, dtype=float)
    n = len(v)
    if n == 0:
        return float("nan")
    g = (np.arange(n) if groups is None
         else np.asarray(groups)[:n])
    o = np.argsort(v, kind="stable")
    v, g = v[o], g[o]
    pos = int(round(float(q) * (n - 1)))
    pos = max(0, min(n - 1, pos))
    # ALREADY AN AGGREGATE? Count the DISTINCT PATIENTS holding
    # exactly this value - patients, never rows, for the reason
    # this file gives everywhere else.
    _same = (v == v[pos])
    if len(set(g[_same].tolist())) >= k:
        return float(v[pos])
    lo = hi = pos
    seen = {g[pos]}
    # Widen OUTWARD from the quantile, a step each way at a time,
    # so the window stays centred on the position it describes.
    while len(seen) < k and (lo > 0 or hi < n - 1):
        if lo > 0:
            lo -= 1
            seen.add(g[lo])
        if len(seen) >= k:
            break
        if hi < n - 1:
            hi += 1
            seen.add(g[hi])
    return float(v[lo:hi + 1].mean())


def _tail_mean(v: pd.Series, groups, cut: float, upper: bool,
               k: int) -> Optional[float]:
    """What the values in the extreme segment actually average.

    WHY IT HAS TO BE PUBLISHED. Generation inverts the quantile grid by
    interpolating between knots, which assumes the density is UNIFORM
    between them. Across the top 1% that assumption is not slightly
    wrong, it is the whole error: measured on a heavy-tailed column
    whose published knots ran 316.1 at q=0.99 and 2175.0 at the safe
    maximum, the true mean of that segment is 529.0 and a straight line
    draws 1241.7. That one segment supplied 7.13 of a 9.97 excess in
    the column's mean - the rest of the grid, all nine other segments
    together, supplied 2.84. The bound alone cannot fix it, because the
    bound is where the tail ENDS and this is how it is shaped.

    It cannot be solved from the column mean already published, either.
    For that same column the top segment would have to average 246 to
    absorb the whole error, which is below its own lower knot and so
    unreachable by any monotone draw. The tail's own mean is genuinely
    missing information.

    AVERAGED OVER PATIENTS, for the reason the bounds are: one person
    seen two hundred times holds the top 1% of ROWS by themselves, and
    a row-counted mean would then publish that person's average. Each
    patient in the segment contributes their own mean once, and at
    least k patients must be present or nothing is published and
    generation keeps the straight line."""
    arr = v.to_numpy(dtype=float)
    sel = arr >= cut if upper else arr <= cut
    if not sel.any():
        return None
    if groups is None:
        # No patient column: fall back to rows, at the same 2k floor
        # the bounds use when they have nothing better either.
        vals = arr[sel]
        return float(vals.mean()) if len(vals) >= 2 * k else None
    g = np.asarray(groups)[v.index][sel]
    per = pd.DataFrame({"g": g, "v": arr[sel]}).groupby("g")["v"].mean()
    if len(per) < k:
        return None
    return float(per.mean())


def _tail_sd(v: pd.Series, groups, cut: float, upper: bool,
             k: int, bound: Optional[float] = None) -> Optional[float]:
    """The SPREAD of the extreme segment, averaged over patients.

    WHY IT HAS TO BE PUBLISHED TOO. The segment already publishes
    its mean, and generation fits a power curve whose single
    parameter is solved from that mean - so the spread falls out as
    a side effect rather than being chosen. Two placements matching
    the same published mean differ by a factor of two in spread: a
    smooth curve across the segment, or most of the mass near the
    knot with a few rows AT the cap, which is what a heavy tail
    actually looks like. The engine took the first and a count
    column delivered 0.49 of the spread the k rule still allowed,
    with the entire loss above the last knot - median, 90th and
    99th all exact.

    AVERAGED OVER PATIENTS, for the reason the mean and the bounds
    are. If one person held the whole segment, a row-counted spread
    would be that person's own variation and would describe them
    rather than a population.

    SO IT IS A BETWEEN-PATIENT SPREAD, and that is a FLOOR on the
    segment's true spread rather than the thing itself - within-
    patient variation is deliberately excluded. Generation that
    matches it will under-spread slightly, which is the
    conservative direction and the one this posture should err in.

    AND IT IS MEASURED ON THE SEGMENT CLIPPED AT THE PUBLISHED
    BOUND, which is the half that took a measurement to get right.
    The first version measured the segment AS IT IS, and on a
    heavy-tailed count that reads 172.88 where the same segment
    clipped at its own published cap reads 98.28 - the difference
    being the handful of rows above the bound, which the k rule
    exists to not publish and which generation CANNOT EMIT. Asking
    the draw for a spread no arrangement under the cap can reach
    makes it saturate: it drove the placement to its own limit, the
    99.9th percentile FELL, and the gain came from pinning mass at
    the cap rather than from matching a shape. A target has to be
    reachable by the thing being asked for it.
    """
    arr = v.to_numpy(dtype=float)
    sel = arr >= cut if upper else arr <= cut
    if not sel.any() or groups is None:
        return None
    g = np.asarray(groups)[v.index][sel]
    seg = arr[sel]
    if bound is not None:
        seg = np.clip(seg, None, bound) if upper \
            else np.clip(seg, bound, None)
    per = pd.DataFrame({"g": g, "v": seg}).groupby("g")["v"].mean()
    if len(per) < k:
        return None
    sd = float(per.std())
    return sd if np.isfinite(sd) and sd > 0 else None


# HOW MANY k-SCREENED KNOTS THE TOP SEGMENT EARNS. Zero is off,
# and off is the default: this is an engine change whose only
# evidence is a fixture, and four real-extract arms this week have
# each overturned or traded away a fixture-measured gain. The
# paired real arm decides it.
TAIL_BAND_KNOTS = 0


def _tail_bands(v: pd.Series, groups, cut: float, cut_q: float,
                k: int, max_bands: int = 4):
    """Extra knots INSIDE the top segment, each a k-screened band.

    WHY. The grid's last inner knot is the 99th percentile and the
    next is the published cap, so the whole top 1% is ONE segment
    and generation draws a straight line across it.
    `tail_mean_high` bends that line to the right average, which
    this project measured as the dominant error in a skewed
    column's MEAN - but a bend cannot carry the segment's own
    SHAPE. Measured on a count column whose top 1% runs from 10 to
    379, the generated tail reached 107 and the column delivered
    0.49 of the spread the k rule still allowed. The body was
    exact: median, 90th and 99th all matched, and the whole
    shortfall sat above the last knot.

    NOTHING NEW IS DISCLOSED. Every knot is the mean of a band of
    at least k PATIENTS - the same rule the bounds follow, and for
    the same reason: one person seen two hundred times must not set
    a published number alone. The outermost band is the top k
    patients, whose mean IS the published cap that was already
    there. Only the resolution BELOW the cap improves.

    Returns [(q, value), ...] strictly inside (cut_q, 1.0), or [].
    """
    if groups is None:
        return []
    arr = v.to_numpy(dtype=float)
    sel = arr >= cut
    n_all = len(arr)
    if not sel.any() or n_all <= 0:
        return []
    g = np.asarray(groups)[v.index][sel]
    tail = pd.DataFrame({"g": g, "v": arr[sel]})
    per = tail.groupby("g")["v"].agg(["mean", "size"])
    # A BAND NEEDS k PATIENTS, so the segment must hold at least
    # two of them to be worth splitting at all - one band is the
    # cap we already publish.
    if len(per) < 2 * k:
        return []
    per = per.sort_values("mean")
    n_bands = int(min(max_bands, len(per) // k))
    if n_bands < 2:
        return []
    # THE OUTERMOST BAND IS THE TOP k PATIENTS, so its mean is the
    # published cap; the bands below it are what is new. Walk from
    # the top so that stays true however the remainder divides.
    edges = []
    idx = len(per)
    for _ in range(n_bands):
        lo_i = max(0, idx - k)
        if idx - lo_i < k:
            break
        edges.append((lo_i, idx))
        idx = lo_i
    edges.reverse()
    if len(edges) < 2:
        return []
    # the lowest band absorbs whatever patients are left below it,
    # so no patient in the segment is dropped from the shape
    edges[0] = (0, edges[0][1])
    out = []
    rows_below = float(per["size"].iloc[:edges[0][0]].sum())
    span = 1.0 - cut_q
    tail_rows = float(per["size"].sum()) or 1.0
    cum = rows_below
    for lo_i, hi_i in edges:
        band = per.iloc[lo_i:hi_i]
        cum += float(band["size"].sum())
        q = cut_q + span * (cum / tail_rows)
        out.append((float(min(q, 1.0)), float(band["mean"].mean())))
    # the last knot coincides with the cap, which the caller
    # already appends - drop it rather than publish it twice
    return [(q, val) for q, val in out[:-1] if cut_q < q < 1.0]


def _numeric_marginal(s: pd.Series, groups=None,
                      k: int = 10) -> Dict[str, Any]:
    v = s.dropna()
    arr = v.to_numpy(dtype=float)
    bounds = _safe_bounds(v, groups, k)
    if bounds is None:
        return {
            "type": "suppressed",
            "why": "fewer than {} patients carry this column, so its "
                   "extremes cannot be published without describing "
                   "individuals".format(2 * k),
            "mean": round(float(arr.mean()), 6),
            "integral": bool(np.all(np.mod(arr, 1.0) == 0.0)),
        }
    lo, hi = bounds
    inner = [q for q in QUANTILES if 0.0 < q < 1.0]
    if EXTRA_KNOTS and int(EXTRA_KNOTS) > 0:
        _n = int(EXTRA_KNOTS)
        _add = [(i + 1) / float(_n + 1) for i in range(_n)]
        inner = sorted(set(
            round(float(q), 6) for q in inner + _add
            if 0.0 < q < 1.0))
    if K_SCREEN_KNOTS:
        _gi = (None if groups is None
               else np.asarray(groups)[v.index])
        vals = [_k_knot(arr, _gi, q, k) for q in inner]
        # A WHOLE-NUMBER COLUMN KEEPS WHOLE-NUMBER KNOTS.
        #
        # A windowed mean of integers is not an integer, and
        # publishing 11.1 as a quantile of a count is odd on its
        # face. It is also not harmless: the tail aggregates cut
        # their segment at `> v[-2]`, so moving that knot from
        # 11.0 to 11.1 EXCLUDED every row equal to 11 and took
        # the published `tail_mean_high` from 102.24 to 144.95 on
        # this project's own heavy-count fixture - a step change
        # out of a cosmetic move, which the tail suite caught.
        #
        # AND THE SCREEN BUYS LITTLE HERE. The disclosure it
        # exists for is a CONTINUOUS measurement, where a
        # quantile is one person's exact recorded value; a count
        # of 11 is held by many patients at once, and the raw
        # quantile of an integer column was already an integer.
        # So rounding costs the protection nothing it was getting
        # and removes the interaction.
        if bool(np.all(np.mod(arr, 1.0) == 0.0)):
            vals = [float(np.round(x)) for x in vals]
        # A RUNNING MAXIMUM WAS WRITTEN HERE AND REMOVED, BECAUSE
        # NOTHING COULD REACH IT. `np.interp` needs a
        # non-decreasing grid, and a windowed mean is not
        # obviously monotone - the window at a higher quantile can
        # be forced to reach FURTHER LEFT when the patients near
        # it are less diverse. So the guard looked necessary.
        #
        # Searched rather than argued: 10,000 cohorts across two
        # constructions - a few patients owning blocks of 20 to
        # 200 rows among singletons, and eleven to twenty-five
        # patients with heavy ties at six value levels - produced
        # ZERO non-monotone grids, worst backward step 0.0000. The
        # mutation that removed the running maximum broke no
        # check, which this project calls dead code implying a
        # protection that lives somewhere else.
        #
        # What replaced it is the PROPERTY, asserted over a
        # randomised sweep in `smoke_knotscreen`, so a future
        # change to the widening rule that does break it goes red
        # here rather than handing the draw a grid that runs
        # backwards.
        _raw_ref = [min(max(float(np.quantile(arr, q)), lo), hi)
                    for q in inner]
    else:
        vals = [float(np.quantile(arr, q)) for q in inner]
        _raw_ref = None
    # interior quantiles are clamped inside the safe bounds, so the
    # published curve never reaches past what k patients support
    vals = [min(max(x, lo), hi) for x in vals]
    # THE PRICE IS MEASURED AFTER THE CLAMP, against a raw grid
    # clamped the same way. Measured before it, a thin column
    # reported 1.5937 sd where the published grid actually differs
    # by 0.2766 - the bound clamp pulls both back and most of the
    # apparent price was never in the artifact. Two numbers
    # disagreeing about one thing is this project's alarm, and
    # here the alarming one was mine.
    _raw_worst = (0.0 if _raw_ref is None else
                  max((abs(a - b) for a, b in zip(vals, _raw_ref)),
                      default=0.0))
    out = {
        "type": "quantiles",
        "q": [0.0] + [round(float(x), 6) for x in inner] + [1.0],
        "v": ([round(lo, 6)] + [round(x, 6) for x in vals]
              + [round(hi, 6)]),
        "mean": round(float(arr.mean()), 6),
        "sd": round(float(arr.std()), 6),
        "integral": bool(np.all(np.mod(arr, 1.0) == 0.0)),
        "bounds_are_k_anonymous": k,
        # THE INTERIOR KNOTS TOO, said in the artifact rather than
        # left to be inferred from a build id. Absent on a
        # blueprint written before the screen existed, which is a
        # different fact from false.
        "knots_are_k_anonymous": (k if K_SCREEN_KNOTS else False),
        # WHAT THE SCREEN COST THIS COLUMN, in units of its own
        # spread, so the price is on the artifact and not only in
        # a commit message.
        "knot_screen_worst_sd": (
            round(float(_raw_worst / max(float(arr.std()), 1e-12)),
                  6) if K_SCREEN_KNOTS else None),
    }
    # HOW THE TWO EXTREME SEGMENTS ARE SHAPED. Without these the draw
    # runs a straight line from the last knot to the safe bound, which
    # is the single largest source of center error on skewed columns.
    # Absent when fewer than k patients reach the segment, and
    # generation then keeps the straight line rather than guessing.
    # THE TOP SEGMENT'S AGGREGATES ARE COMPUTED BELOW, AFTER any
    # extra knots have been inserted - they describe the segment
    # `_shape_tail` will actually bend, which is the one between
    # `v[-2]` and the cap. Measuring them here instead reads the
    # top 1% while generation applies them to whatever the band
    # insertion left, and those are different segments.
    lo_mean = _tail_mean(v, groups, float(np.quantile(arr, inner[0])),
                         False, k)
    # A POINT MASS AT ZERO IS NOT A SHAPE A CURVE CAN MAKE.
    #
    # A zero-inflated count - drugs on a visit, claims in a month,
    # items in a basket - is a spike at zero plus a distribution
    # above it. Drawn from its own marginal that comes out right,
    # because the inverse CDF reproduces the spike. Drawn as a
    # RELATIONSHIP CHILD it does not: the value arrives as a curve
    # prediction plus roughly symmetric noise, which is continuous,
    # and rounding a continuous distribution cannot land a point mass
    # where the source had one.
    #
    # Measured on a fixture whose count is 30.6% zeros: generation
    # kept the MEAN exactly (2.9206 against 2.9204) and produced 38.0%
    # zeros. On the real extract `active_drug_count` reads 31.4% in
    # source against 36.8% generated - and because the blueprint
    # declares `active_drug_count == active_drugs__n`, that count
    # dragged the SET with it, so `active_drugs` came out empty on
    # 36.8% too while the three set columns with no size partner were
    # within 0.004.
    #
    # The share is an aggregate over every row, so it says nothing
    # about any one of them.
    if out.get("integral"):
        arr0 = v.dropna().to_numpy(dtype=float)
        if len(arr0):
            z = float((arr0 == 0.0).mean())
            if z >= 0.02:
                out["zero_share"] = round(z, 6)
            # AND THE SAME THING WHEN THE MODE IS NOT ZERO.
            #
            # `zero_share` exists because a continuous model cannot
            # reproduce a POINT MASS, and it only knows about zero.
            # `procedure_quantity` on the real extract has NO zeros
            # at all - its mass sits on the value ONE, 52.8% of
            # rows - so nothing fired and the engine put 93% of
            # rows there instead. A fix that only knows about zero
            # cannot see a count whose mode is one.
            #
            # The floor is the published low bound, which is
            # already in the contract, and the share is an
            # aggregate over every row - so this discloses nothing
            # the grid did not, by exactly the argument
            # `zero_share` rests on.
            _flo = float(out["v"][0]) if out.get("v") else None
            if _flo is not None and _flo != 0.0:
                f = float((arr0 == _flo).mean())
                if f >= 0.02:
                    out["floor_share"] = round(f, 6)
    # EXTRA KNOTS INSIDE THE TOP SEGMENT, each a band of at least k
    # patients. The cap does not move - the outermost band IS the
    # cap - so nothing new is published; only the shape below it
    # gains resolution.
    if TAIL_BAND_KNOTS and groups is not None and len(inner):
        _bands = _tail_bands(
            v, groups, float(np.quantile(arr, inner[-1])),
            float(inner[-1]), k, max_bands=int(TAIL_BAND_KNOTS))
        if _bands:
            _q = list(out["q"])
            _v = list(out["v"])
            for _bq, _bv in _bands:
                _bv = min(max(_bv, lo), hi)
                if _q[-2] < _bq < 1.0 and _v[-2] <= _bv <= hi:
                    _q.insert(len(_q) - 1, round(float(_bq), 6))
                    _v.insert(len(_v) - 1, round(float(_bv), 6))
            out["q"] = _q
            out["v"] = _v
            out["tail_band_knots"] = len(_q) - len(inner) - 2
    # THE SEGMENT THE DRAW WILL BEND, read off the grid as it now
    # stands rather than from `inner[-1]`. With no extra knots the
    # two are the same value by construction, so this is
    # byte-identical at the default; with knots inserted they are
    # not, and publishing the wrong one made the engine bend a
    # segment whose own mean is 381.43 to average 102.24 and took
    # `delivered` from 0.65-0.80 down to 0.19-0.27 on four seeds.
    _hi_cut = float(out["v"][-2]) if len(out["v"]) >= 2 else None
    hi_mean = (_tail_mean(v, groups, _hi_cut, True, k)
               if _hi_cut is not None else None)
    if hi_mean is not None:
        out["tail_mean_high"] = round(hi_mean, 6)
        # AND ITS SPREAD, so the placement is chosen rather than
        # falling out of the mean. One aggregate over the same
        # patients the cap already averages.
        _hsd = _tail_sd(v, groups, _hi_cut, True, k, bound=hi)
        if _hsd is not None:
            out["tail_sd_high"] = round(_hsd, 6)
    if lo_mean is not None:
        out["tail_mean_low"] = round(lo_mean, 6)
    return out


def _categorical_marginal(s: pd.Series, groups=None,
                          k: int = 10,
                          raw: Optional[pd.Series] = None,
                          coded: bool = False
                          ) -> Dict[str, Any]:
    counts = s.dropna().astype(str).value_counts()
    counts_all = counts
    total = float(counts.sum()) or 1.0
    rare, rare_share = [], 0.0
    if groups is not None:
        # A LEVEL HELD BY FEW PATIENTS NAMES THEM. Counted in patients
        # rather than rows for the same reason the bounds are: one
        # person seen two hundred times would otherwise look like a
        # crowd.
        obs = s.dropna().astype(str)
        holders = pd.DataFrame(
            {"g": np.asarray(groups)[obs.index], "v": obs.to_numpy()}
        ).groupby("v")["g"].nunique()
        rare = [lv for lv in counts.index
                if int(holders.get(str(lv), 0)) < k]
        # Measured BEFORE the drop: what share of the column leaves
        # with those levels. Without it the published probabilities
        # sum to less than one and nothing says why, so `validate`
        # reported deliberate k-anonymity suppression as "a bug rather
        # than an edit" on six columns of a real run - a warning that
        # cries wolf every time teaches everyone to ignore warnings.
        rare_share = float(counts.reindex(rare).fillna(0).sum()) / total
        counts = counts.drop(index=rare, errors="ignore")
    if coded:
        # `__other__` IS NOT A CODE. It is the honest placeholder for
        # everything the level cap folded away, and on an ordinary
        # categorical it belongs in the output - it says "a value we
        # could not publish" rather than inventing one. In a column
        # a grouper reads it is the same failure as a fake code with
        # better manners: the row carries no usable diagnosis and the
        # recipient's tool still cannot process it.
        #
        # Dropping it here renormalises its mass over the codes that
        # DID clear the floor, so every released value is a real code
        # and the column stays dense. The cost is that the rare tail's
        # mass lands on commoner codes, which is what `withheld_codes`
        # below states.
        from .discover import OTHER as _OTHER
        counts = counts.drop(index=[_OTHER], errors="ignore")
    # A DECLARED CODE PUBLISHES EVERY VALUE THE k RULE PERMITS.
    # `MAX_LEVELS_KEPT` bounds an ordinary categorical so a 1,436-value
    # column does not explode the artifact, and a level outside it is
    # a real limit the `tail` record states. For a coded vocabulary
    # that cap is the wrong instrument twice over: the k screen has
    # ALREADY removed everything unpublishable, so what the cap cuts
    # is real codes that were cleared for release - and a recipient
    # asked for "full fidelity minus the privacy floor" gets the floor
    # plus an arbitrary cardinality limit. Measured on a 205-code
    # fixture: 115 codes cleared k and 60 were published.
    kept = counts if coded else counts.iloc[:MAX_LEVELS_KEPT]
    out = {
        "type": "levels",
        "levels": [{"value": str(k2), "p": round(float(v) / total, 6)}
                   for k2, v in kept.items()],
    }
    # HOW MUCH OF THIS COLUMN IS THE SENTINEL.
    #
    # A value outside the level cap becomes `__other__`, and a column
    # made mostly of it has been DESTROYED - not thinned, destroyed.
    # Dates did exactly this at 88% and every per-column check stayed
    # green, because coverage counts presence and the sentinel is
    # present. Measured since on a plainly tabular file: a currency
    # column and a time-of-day column each came out at 100%, both
    # generated as `__other__` on every row, both silent.
    #
    # This is the GENERAL form of that fault. Recording the share
    # means the next unparsed type announces itself without anybody
    # having anticipated it.
    from .discover import OTHER
    sentinel = 0.0
    for lv in out["levels"]:
        if lv["value"] == OTHER:
            sentinel = float(lv["p"])
    if sentinel > 0:
        out["sentinel_share"] = round(sentinel, 6)
    # PUBLISH THE SHAPE, INVENT THE LABELS.
    #
    # A level held by fewer than k patients cannot be published - a
    # code two people carry names them - and a column made of such
    # levels currently comes out as `__other__` on every row. That is
    # honest and it is also useless: a downstream model gets a
    # CONSTANT column where the source had 1,436 distinct values.
    # Codes, SKUs, postcodes, order ids and free text are all this
    # shape, so on an ordinary business table a large fraction of the
    # columns are thrown away.
    #
    # What CAN be published is the shape: how many distinct values
    # there were, what share of rows they covered, and the profile of
    # their frequencies. Those are aggregates over a crowd of values,
    # not any value's identity - the same reasoning that lets a
    # numeric column publish quantiles - and the extremes go through
    # the same k rule, so the profile never states one level's own
    # count.
    #
    # Generation then invents labels to match. Nothing real leaks,
    # because no label is real, and the column keeps the structure a
    # model needs: the right cardinality with the right skew, rather
    # than one repeated string. The artifact says the labels are
    # invented, because a synthetic code that LOOKS real is worse
    # than an obvious placeholder.
    # THE RAW COLUMN, because by the time it reaches here the frame
    # has already folded everything past `discover.MAX_LEVELS` into
    # `__other__`. Counting distinct values on the ENCODED column said
    # 200 where the source held 1,436, so the shape published would
    # have described the survivors rather than what was lost.
    unpub_counts = None
    if raw is not None:
        rc = raw.dropna().astype(str)
        rc = rc[rc.str.len() > 0]
        if len(rc):
            allc = rc.value_counts()
            pub = set(str(lv["value"]) for lv in out["levels"])
            unpub_counts = allc[[v not in pub for v in allc.index]]
    if unpub_counts is None:
        unpub_counts = counts_all.reindex(rare).dropna()
    # A DECLARED CODE IS NEVER INVENTED, AND THE REASON IS THAT
    # SOMEBODY LOOKS IT UP. The shape path below exists for a column
    # of order ids or free text, where no label is publishable and the
    # only thing worth carrying is the cardinality and the skew. An
    # ICD-10 code is the opposite: the label IS the content, it is
    # public reference data that names nobody, and a consumer feeds it
    # to a grouper or a validator. Cardinality is worth nothing to
    # either.
    #
    # Measured on the nairy release, which published 40 real
    # diagnosis codes AND INVENTED 401 MORE to reproduce the
    # distinct-count: 28.4% of released rows carried a code that does
    # not exist in ICD-10, on a file whose recipient had asked for DRG
    # work. Privacy never asked for that - the 40 are exactly what
    # cleared the floor, and the padding was pure harm.
    #
    # So a declared code publishes the levels the k rule permits and
    # NOTHING ELSE. The withheld share is reported rather than filled
    # in, because a stated limit costs nothing and a filled-in one
    # costs the recipient their evaluation.
    if coded:
        if len(rare):
            out["withheld_codes"] = {
                "distinct": int(len(rare)),
                "share": round(rare_share, 6),
                "min_patients": k,
                "note": "these are REAL codes held by fewer than {} "
                        "patients, so they are withheld rather than "
                        "published. They are NOT replaced by invented "
                        "labels: every code in this column is a real "
                        "code. Their share of rows is redistributed "
                        "over the codes that cleared the floor, so "
                        "the column stays dense and the rare tail is "
                        "absent rather than faked.".format(k),
            }
    elif len(unpub_counts) >= k:
        rare_counts = unpub_counts
        if True:
            arr = np.sort(rare_counts.to_numpy(dtype=float))
            # The extremes are one level's own count, so they go
            # through the k rule exactly as a numeric bound does.
            lo = float(arr[:k].mean())
            hi = float(arr[-k:].mean())
            prof = [float(np.quantile(arr, q)) for q in QUANTILES]
            prof = [min(max(x, lo), hi) for x in prof]
            tot = float(arr.sum()) or 1.0
            unpub_share = (float(arr.sum())
                           / float(len(raw.dropna())) if raw is not None
                           and len(raw.dropna()) else rare_share)
            out["invented_labels"] = {
                "distinct": int(len(rare_counts)),
                "share": round(unpub_share, 6),
                "profile_q": [round(float(q), 4) for q in QUANTILES],
                "profile_p": [round(x / tot, 8) for x in prof],
                "bounds_are_k_anonymous": k,
                "note": "these labels are INVENTED. The source's own "
                        "values could not be published - each is held "
                        "by fewer than {} patients - so the shape is "
                        "published instead and the labels are "
                        "generated. No value here appears in the "
                        "source.".format(k),
            }
    if rare:
        out["suppressed_levels"] = {
            "count": len(rare),
            "share": round(rare_share, 6),
            "min_patients": k,
            "note": "levels carried by fewer than {} patients are not "
                    "published and cannot be generated - a level one "
                    "person holds identifies them".format(k),
        }
    if len(counts) > MAX_LEVELS_KEPT:
        # Said plainly rather than silently truncated: a level outside
        # the list cannot be generated, so the tail is a real limit on
        # what the output can contain.
        out["tail"] = {
            "levels_omitted": int(len(counts) - MAX_LEVELS_KEPT),
            "share_omitted": round(
                float(counts.iloc[MAX_LEVELS_KEPT:].sum()) / total, 6),
            "note": "levels beyond the cap are not generated at all",
        }
    return out


# How far a parent's enrichment must sit from 1.0 before it is
# worth publishing. At a ratio near one the present rows are an
# ordinary sample of the parent and there is nothing for a mask to
# reproduce, so a field would be noise rather than a finding.
ENRICH_MIN = 0.25


def _presence_enrichment(X: pd.DataFrame, col: str, parents, groups,
                         k: int = 10):
    """How much MORE VARIABLE a parent is on the rows where this
    column was actually recorded.

    A column present on a fifth of rows is not present on a RANDOM
    fifth. On the real extract `procedure_quantity` is recorded on
    the admissions that had procedures, and those are the longer
    stays - so its rows carry a `span_days` that VARIES, where
    `span_days` is 98.38% zero overall. Measured there: 7.41% of
    the copy's present rows carry a nonzero span against 1.62% of
    all rows, an enrichment of 4.58x, and the engine's own mask is
    enriched 1.01x. That difference is 76% of the copied column's
    whole pair gap - the arithmetic is in the notebook - so a mask
    that reproduces it is the larger half of the fix and improving
    the dense column is the smaller one.

    VARIES means "not the parent's modal value", which is the
    quantity that bounds a rank correlation. On a continuous parent
    nearly every row varies, the ratio sits at one and nothing is
    published - the mechanism is inert exactly where the gap does
    not exist.

    Published as two SHARES rather than as the ratio, because the
    draw needs the target share and a ratio would have to be
    multiplied back out against a generated frame whose own
    variability differs. k screens on PATIENTS behind the
    present-and-varying rows, the same floor as everything else
    here."""
    if col not in X.columns:
        return None
    present = X[col].notna()
    cov = float(present.mean())
    if not (0.0 < cov < 0.999):
        return None
    g = pd.Series(np.asarray(groups)[X.index], index=X.index)
    out = {}
    for pcol in parents:
        if pcol == col or pcol not in X.columns:
            continue
        v = pd.to_numeric(X[pcol], errors="coerce")
        if int(v.notna().sum()) < 2:
            continue
        md = v.mode()
        if md.empty:
            continue
        varies = v.notna() & (v != md.iloc[0])
        share_all = float(varies.mean())
        if not (0.0 < share_all < 1.0):
            continue
        share_present = float(varies[present].mean())
        if share_all <= 0.0:
            continue
        if abs(share_present / share_all - 1.0) < ENRICH_MIN:
            continue
        pats = int(g[varies & present].nunique())
        if pats < k:
            continue
        out[pcol] = {
            "share_all": round(share_all, 6),
            "share_present": round(share_present, 6),
            "enrichment": round(share_present / share_all, 4),
            "patients": pats,
            "note": "share of rows whose {} differs from its most "
                    "common value, over ALL rows and over the rows "
                    "where {} was recorded. Published only where at "
                    "least {} patients stand behind the "
                    "present-and-varying rows.".format(pcol, col, k),
        }
    return out or None


def _presence_model(X: pd.DataFrame, col: str, groups,
                    k: int = 10) -> Optional[Dict[str, Any]]:
    """What makes this column get MEASURED at all.

    Presence has been drawn from a coverage share and a clustering
    dial and nothing else - so whether a lab exists on a row was
    independent of everything on that row. In an extract it is the
    opposite: the test was ordered BECAUSE the patient was unwell.
    Being measured is a signal, often a stronger one than the value,
    and generating it independently throws it away.

    Discovery already sees this and says so - `shapes.describe` has a
    presence-only shape reading "X does not depend on the VALUE of Y
    at all; it depends on whether Y was measured". It was discovered
    and never carried, which is the same gap that left dates as
    categories and identities broken.

    Non-parametric and cheap: bin a candidate, take the share present
    in each bin, and keep the candidate whose share moves most. Every
    published bin must be backed by k PATIENTS, for the same reason
    every other published number is."""
    from .discover import _source
    present = X[col].notna()
    cov = float(present.mean())
    if cov >= 0.99 or cov <= 0.01 or groups is None:
        return None
    g = pd.Series(np.asarray(groups)[X.index], index=X.index)
    best = None
    for cand in X.columns:
        if cand == col or _source(cand) == _source(col):
            continue
        s = X[cand]
        if s.notna().mean() < 0.5:
            continue
        try:
            if pd.api.types.is_numeric_dtype(s):
                binned = pd.qcut(s, 6, duplicates="drop")
            else:
                binned = s.astype(str)
        except (ValueError, TypeError):
            continue
        d = pd.DataFrame({"b": binned, "p": present, "g": g}).dropna(
            subset=["b"])
        if d.empty:
            continue
        grp = d.groupby("b", observed=True)
        share = grp["p"].mean()
        pats = grp["g"].nunique()
        keep = pats[pats >= k].index
        if len(keep) < 2:
            continue
        share = share.loc[keep]
        spread = float(share.max() - share.min())
        if best is None or spread > best[0]:
            best = (spread, cand, share, binned)
    if best is None or best[0] < 0.10:
        return None
    spread, cand, share, binned = best
    numeric = pd.api.types.is_numeric_dtype(X[cand])
    if numeric:
        mids = [float(iv.mid) for iv in share.index]
        order = np.argsort(mids)
        grid = [round(mids[i], 6) for i in order]
        resp = [round(float(share.iloc[i]), 6) for i in order]
    else:
        grid = [str(x) for x in share.index]
        resp = [round(float(x), 6) for x in share.to_numpy()]
    return {
        "parent": cand,
        "parent_kind": "numeric" if numeric else "categorical",
        "grid": grid,
        "response": resp,
        "spread": round(spread, 6),
        "base_coverage": round(cov, 6),
        "bins_are_k_anonymous": k,
        "note": "share of rows on which this column is present, by "
                "the parent's value. Bins carried by fewer than {} "
                "patients are not published.".format(k),
    }




def _visit_rhythm(df, group_by, time_col, k: int = 10):
    """How a patient's visits are SPACED, not how many there are.

    The span and the count were already published and the SPACING
    was not, and the spacing is the part that was wrong. Measured
    on the deliverable against its own source: the patient span
    lands (2,313 days against 2,478) and the mean gap lands (31.4
    against 34.6), while ONE SOURCE GAP IN EIGHT IS ZERO DAYS - a
    second encounter the same day - against one in twenty-eight
    generated. A patient drawing a random sample of the global
    date pool cannot produce a same-day pair, because the twelve
    rows sharing a date land on twelve different people.

    What is published is a SHAPE, never a person's dates: the
    share of consecutive gaps that are same-day, and the gap
    quantiles. Both are aggregates over every patient who has at
    least two visits, and the whole record is withheld unless k
    distinct patients stand behind it - the same floor the
    vocabulary and the bounds already use, counted in PATIENTS.
    """
    if not group_by or group_by not in df.columns or not time_col:
        return None
    if time_col not in df.columns:
        return None
    # THE COLUMN MAY ARRIVE AS A DATE OR AS DAYS. `build` is
    # called with the prepared frame in some paths and the raw one
    # in others, and generation sees dates as NUMBERS because the
    # sort before rendering is numeric. Reading one representation
    # as the other put every patient on a single instant, so this
    # takes whichever it is given and reduces both to DAYS.
    raw = df[time_col]
    d = pd.to_numeric(raw, errors="coerce")
    if d.notna().sum() < 20:
        d = pd.to_datetime(raw, errors="coerce")
        d = (d - d.min()).dt.days.astype(float)
    ok = d.notna()
    if int(ok.sum()) < 20:
        return None
    sub = pd.DataFrame({"g": df.loc[ok, group_by].astype(str),
                        "d": d[ok].astype(float)})
    sub = sub.sort_values(["g", "d"])
    gaps, spans, contributors = [], [], 0
    for _, grp in sub.groupby("g", sort=False):
        v = grp["d"].to_numpy()
        if len(v) < 2:
            continue
        contributors += 1
        dv = (v[1:] - v[:-1]).astype(float)
        gaps.extend(dv.tolist())
        # THE SPAN IS PUBLISHED BESIDE THE GAPS BECAUSE THE PASS
        # CAN BUY ONE BY SPENDING THE OTHER. A first cut scattered
        # each patient's runs across the whole pool: the same-day
        # share rose twelve-fold and the mean span went 858 days
        # to 2,519 against a source 916. A rhythm bought by
        # spending the range is a trade, not a gain, so the figure
        # the pass has to hold is published rather than inferred.
        spans.append(float(v[-1] - v[0]))
    # THE FLOOR IS PATIENTS, NEVER GAPS. One person seen two
    # hundred times would otherwise supply the whole distribution
    # alone, which is the rule this file states everywhere else.
    if contributors < k or len(gaps) < k:
        return None
    g = np.asarray(gaps, dtype=float)
    g = g[np.isfinite(g) & (g >= 0)]
    if len(g) < k:
        return None
    qs = [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
    sp = np.asarray(spans, dtype=float)
    sp = sp[np.isfinite(sp) & (sp >= 0)]
    return {"same_day_share": round(float((g == 0).mean()), 4),
            # THE MEAN GAP, because a patient's window has to be
            # sized from THEIR OWN visit count rather than from a
            # span drawn at random: a quantile picked blind gave a
            # fifty-visit patient the same room as a five-visit
            # one, and the mean span came out 549 days against a
            # source 916 - the window too tight where it had been
            # too loose.
            "gap_mean": round(float(g.mean()), 3),
            "gap_quantiles": [round(float(x), 2)
                              for x in np.quantile(g, qs)],
            "quantile_levels": qs,
            "span_quantiles": ([round(float(x), 1)
                                for x in np.quantile(sp, qs)]
                               if len(sp) >= k else None),
            "span_mean": (round(float(sp.mean()), 1)
                          if len(sp) >= k else None),
            "patients_counted": int(contributors),
            "counted_in": "patients, never rows of visits"}


def _list_marginal(raw: pd.Series, groups, k: int = 10):
    """A column holding a SET, modeled as one.

    CONFIRMED ON THE REAL EXTRACT, not assumed. `conditions` came out
    69% `__other__` and `active_drugs` 53%, and the diagnostic said
    why: 73% and 74% of their values contain a semicolon, across
    31,522 and 16,882 distinct COMBINATIONS. Every combination had
    become its own level, so almost all of them fell under k and the
    column was suppressed for being the wrong shape rather than for
    holding rare values.

    It cost structure too. Of ten categorical associations measured
    for the first time on that run, five were lost, and three of those
    five involved these columns - `condition_count <- conditions` fell
    from 0.54 to 0.03.

    So the set is modeled as a set: which tokens appear, how often
    each does, and how many of them a row carries. A token held by
    fewer than k PATIENTS is not published, for the same reason a
    level is not.

    WHAT THIS DOES NOT DO. Tokens are drawn independently given the
    set size, so co-occurrence is not modeled - two drugs always
    prescribed together will appear together only by chance. Said here
    rather than found later."""
    # THE VOCABULARY COMES FROM `sets.vocabulary`, NOT FROM A SECOND
    # COPY OF IT HERE. The defect this whole path exists to close is
    # discovery and generation disagreeing about what a set column
    # contains; screening tokens twice, in two files, is how that
    # disagreement comes back. This publishes MORE tokens than
    # discovery expands - the expansion cap is a cost control on model
    # fits and has nothing to do with what is safe to publish - so it
    # asks for every token that clears k.
    v = _sets.vocabulary(raw, groups, k=k, cap=MAX_SET_TOKENS)
    if v is None:
        return None
    return {
        "type": "list",
        "separator": v["separator"],
        "tokens": v["tokens"],
        "set_size": v["set_size"],
        # THE SIZE IS THE PUBLISHABLE SIZE, and what the source held
        # travels beside it so the report can name the difference
        # rather than leaving a reader to discover that generated
        # sets are shorter than real ones.
        "mean_set_size": v["mean_set_size"],
        "mean_set_size_source": v["mean_set_size_source"],
        "empty_after_k_share": v["empty_after_k_share"],
        "empty_in_source_share": v["empty_in_source_share"],
        "unpublishable_row_share": v["unpublishable_row_share"],
        "distinct_combinations": v["distinct_combinations"],
        "tokens_found": v["tokens_found"],
        "tokens_above_k": v["tokens_above_k"],
        "tokens_are_k_anonymous": k,
        "note": "tokens are drawn independently given the set size, "
                "so co-occurrence between them is NOT modeled",
    }


def _constraints(X: pd.DataFrame, k: int = 10) -> List[Dict[str, Any]]:
    """Orderings that hold on every row of the source.

    A visit does not end before it begins. Nothing in this document
    could say so: the blueprint carries marginals, curves and
    dynamics, and every one of them is a statement about a
    DISTRIBUTION. `visit_end >= visit_start` is a statement about each
    ROW, and generation drew the two columns from their own marginals
    with no idea they were related that way.

    That is the visible half of the identity problem. A file holding
    visits that end before they start loses a reader in the first
    minute whatever the statistics say.

    DISJOINT COLUMNS ARE NOT CONSTRAINED, they are just on different
    scales: `age_at_visit <= year_of_birth` holds on every row and
    means nothing, because 83 is below 1936 by construction. A real
    constraint needs the two ranges to overlap, so the ordering could
    have been violated and was not."""
    out: List[Dict[str, Any]] = []
    num = [c for c in X.columns
           if pd.api.types.is_numeric_dtype(X[c])]
    for a in num:
        for b in num:
            if a >= b:
                continue
            d = X[[a, b]].dropna()
            if len(d) < 100:
                continue
            va, vb = d[a].to_numpy(float), d[b].to_numpy(float)
            # THE NARROWER COLUMN SETS THE SCALE. Using the wider
            # one let anything slip through beside a broad column:
            # `glasgow_coma_score <= age_at_visit` came within 12 of
            # touching, which is nothing next to age's spread of 16
            # and everything next to a coma score's spread of 2. Two
            # quantities are comparable only if the gap is small on
            # the tighter of their scales.
            scale = min(float(va.std()), float(vb.std()))
            for lhs, rhs, lo, hi in ((a, b, va, vb), (b, a, vb, va)):
                share = float((lo <= hi).mean())
                # EXACT, NOT NEARLY EXACT. At 0.999 a real run found
                # 77 "constraints" of which most were scale
                # artifacts - span_days <= spo2 at 0.999838,
                # span_days <= systolic_blood_pressure at 0.99963 -
                # and the one that mattered was buried among them.
                # A rule the source breaks at all is not a rule.
                if share < 1.0:
                    continue
                gap = hi - lo
                # AND COMMENSURATE, because the repair is a SWAP.
                # Exchanging a span of 5 days with an oxygen
                # saturation of 97 would destroy both columns, so an
                # ordering only counts where the two quantities come
                # close on the scale they are measured at. The gap
                # between blood pressures gets within 1.4 standard
                # deviations of zero; the gap between a length of
                # stay and a saturation never gets within 14.
                if scale <= 0 or float(gap.min()) > 2.0 * scale:
                    continue
                out.append({
                    "lhs": lhs, "op": "<=", "rhs": rhs,
                    "holds_in_source": round(share, 6),
                    "rows": int(len(d)),
                    "equal_share": round(float((gap == 0).mean()), 4),
                })

    # BOTH DIRECTIONS MEANS EQUAL, NOT TWO RULES.
    #
    # `a <= b` and `b <= a` can only both hold on every row if the two
    # columns are the same wherever both are present. Emitted as two
    # orderings they CONTRADICT each other in repair: the real run
    # swapped 258 rows to satisfy one and then 10,328 to satisfy the
    # other, which undid the first and left it broken on 99.8% of
    # rows. Last one wins, and the report then blames the sampler.
    #
    # One column being a copy of another is worth saying outright, and
    # it is repaired by copying rather than by swapping.
    pairs = {(c["lhs"], c["rhs"]) for c in out}
    merged, seen = [], set()
    for c in out:
        key = frozenset([c["lhs"], c["rhs"]])
        if key in seen:
            continue
        if (c["rhs"], c["lhs"]) in pairs:
            seen.add(key)
            merged.append({
                "lhs": c["lhs"], "op": "==", "rhs": c["rhs"],
                "holds_in_source": c["holds_in_source"],
                "rows": c["rows"], "equal_share": c["equal_share"],
                "note": "the two columns are identical wherever both "
                        "are present - one is a copy of the other",
            })
        else:
            merged.append(c)
    return merged


# WHEN A LAG-CARRIED PARENT MAY STILL BE A SAME-VISIT PARENT.
# The gate's own floor for calling a pair related is 0.1, so this
# is the same bar: below it there is no same-visit relationship to
# express, and the fold has changed what the claim is about.
LAG_SAME_VISIT_MIN = 0.1

# AND HOW BIG A BEND COUNTS, in sd of the child. The deck calls a
# published curve DEPARTED at 0.35 sd of gap, so a same-visit
# conditional mean that MOVES by that much is a relationship worth
# expressing whatever its rank correlation says.
LAG_SAME_VISIT_BEND = 0.35


def _lag_carried(pred: Dict[str, Any]) -> bool:
    """Does a LAG of this column sit in the group that earned it?

    `discover` groups a column with its engineered features and
    permutes them TOGETHER - deliberately, because permuting one
    while its twin stays destroys their joint link to the target
    while preserving their link to each other. So the importance
    belongs to the FAMILY, and `via` names the engineered members
    the family stood for.

    SO THIS DOES NOT SAY THE LAG CARRIED IT. The base column is a
    member of its own group whenever it is a feature, and `via`
    merely excludes it - a first draft of this docstring claimed
    the base column "was not in the feature set", which is false
    and would have been the only justification for dropping on
    this flag alone. It says the importance MIGHT be the lag's,
    and which it is has to be asked of the SOURCE.
    """
    from .discover import LAG_SUFFIXES
    via = pred.get("via") or []
    return bool(via) and all(
        any(str(v).endswith(suf) for suf in LAG_SUFFIXES)
        for v in via)


def _same_visit_rho(X, a: str, b: str):
    """Rank correlation of two columns on the SAME row, or None.

    None means unanswerable - a non-numeric column or too few
    both-present rows - which is a different fact from zero, and
    the caller treats it as such.
    """
    if a not in X.columns or b not in X.columns:
        return None
    if not (pd.api.types.is_numeric_dtype(X[a])
            and pd.api.types.is_numeric_dtype(X[b])):
        return None
    u, v = X[a], X[b]
    m = u.notna() & v.notna()
    if int(m.sum()) < 50:
        return None
    r = u[m].corr(v[m], method="spearman")
    return None if not np.isfinite(r) else float(r)


def _same_visit_bend(X, a: str, b: str, gvals, k: int):
    """How much the child's mean MOVES across the parent's range.

    RANK CORRELATION CANNOT SEE A U-SHAPE, and this project
    already has that rule for the gate's `close` criterion. A
    U-shaped or threshold relationship at the SAME visit reads
    near zero on Spearman, so deciding a lag-carried parent on
    rank correlation alone would delete exactly the non-monotone
    same-visit relationships the fixtures plant on purpose.
    Found because a mutation making `_lag_carried` fire on every
    predictor broke NO check - the guard that saved it was
    `bool(via)`, not the measurement, and `bool(via)` is not a
    statement about the source at all.

    Measured in sd of the child, on the same k-screened binned
    conditional mean the deck and the shape criterion use, so
    there is one definition of a bend in this codebase rather
    than two. None means unanswerable.
    """
    if a not in X.columns or b not in X.columns:
        return None
    if not (pd.api.types.is_numeric_dtype(X[a])
            and pd.api.types.is_numeric_dtype(X[b])):
        return None
    from .curvecheck import cond_curve
    gs = None if gvals is None else pd.Series(gvals)
    pts = cond_curve(X[a], X[b], gs, k)
    if len(pts) < 3:
        return None
    ys = [y for _x, y in pts]
    sd = float(X[b].std())
    if not np.isfinite(sd) or sd <= 0:
        return None
    return float((max(ys) - min(ys)) / sd)


def time_column(bp: Dict[str, Any]) -> Optional[str]:
    """The time axis this blueprint was fitted against, or None.

    ONE ACCESSOR, BECAUSE NINE CALLERS WERE SPELLING THIS BY HAND
    AND FIVE OF THEM SPELLED IT WRONGLY. The axis is written into
    the `patients` block by `build`; `bp.get("time_column")` at
    the TOP level has never existed and returns None silently -
    so `repair_inversions` and `close_gap` re-measured the whole
    gate with NO axis, which took `dynamics tracked` from a
    stored 20/21 to 2/3 on the nairy run and read as a fidelity
    collapse rather than as a wrong key.

    None genuinely means the source had no time axis, so a caller
    cannot tell a missing axis from a missing KEY by the value -
    which is why this is a function rather than a convention.
    """
    return (bp.get("patients") or {}).get("time_column")


def build(df: pd.DataFrame,
          catalogue: Dict[str, Any],
          group_by: Optional[str] = None,
          max_predictors: int = 3,
          time_col: Optional[str] = None,
          k: int = 10,
          ordinals: Optional[Dict[str, Any]] = None,
          coded: Optional[Any] = None) -> Dict[str, Any]:
    """A spec from a frame and the catalogue discovered on it."""
    from .discover import _source, prepare
    from .dynamics import measure as measure_dynamics

    # A FILTERED FRAME STILL CARRIES ITS OLD INDEX, and everything
    # below pairs `X` with `gvals` POSITIONALLY. Handed a subset -
    # one cohort, a train/test split, anything a caller slices - the
    # labels run past the end of the array and the build dies with an
    # IndexError about a number nobody recognizes. Found by fitting on
    # half a cohort for a membership attack, which is an ordinary
    # thing to want to do.
    df = df.reset_index(drop=True)
    X, identifiers, dates, quantities, setspecs = prepare(
        df, group_by, ordinals=ordinals, k=k, coded=coded)
    n_rows = len(df)
    gvals = (df[group_by].astype(str).to_numpy()
             if group_by and group_by in df.columns else None)

    columns: Dict[str, Any] = {}
    for c in X.columns:
        if _source(c) != c:
            continue           # engineered scaffolding is not a column
        s = X[c]
        numeric = pd.api.types.is_numeric_dtype(s)
        # PATIENT-LEVEL OR VISIT-LEVEL. A generator that does not know
        # the difference gives a person a different gender at every
        # visit. Measured as "constant within nearly every patient"
        # rather than guessed from the name, because a name is not a
        # measurement and `race` and `heart_rate` look alike to a
        # string match.
        level = "visit"
        if group_by and group_by in df.columns:
            # From X, not df. A derived indicator exists only in the
            # prepared frame, and reaching into the raw one for it
            # raises a KeyError naming a column the operator never
            # wrote.
            per = pd.DataFrame({group_by: df[group_by], c: s}) \
                .groupby(group_by)[c].nunique(dropna=True)
            if float((per <= 1).mean()) >= 0.95:
                level = "patient"
        # SCAFFOLDING SAYS SO ABOUT ITSELF. An indicator is a fact
        # about a set column, not a column of the source, and every
        # consumer needs to know that without parsing a name: it is
        # derived rather than drawn, and it must not reach the output
        # file, where it would read as data the extract never had.
        _base = _sets.source_of(c)
        _derived = ({"column": _base,
                     "token": (None if c.endswith(_sets.SIZE)
                               else c.split(_sets.HAS, 1)[1]),
                     "what": ("how many tokens the set holds"
                              if c.endswith(_sets.SIZE)
                              else "whether the set holds this token"),
                     "note": "derived from the set column at "
                             "generation time and dropped before the "
                             "output is written; it exists so a "
                             "relationship can name WHICH token moved "
                             "a child"}
                    if _base is not None and _base in X.columns
                    else None)
        columns[c] = {
            "kind": "numeric" if numeric else "categorical",
            "derived_from": _derived,
            "level": level,
            "coverage": round(float(s.notna().mean()), 6),
            # A DECLARED CODE IS NOT A SET EITHER, AND THIS HALF HAS
            # TO AGREE WITH `prepare`. `_list_marginal` re-infers
            # set-ness from the RAW column, so suppressing the
            # expansion in `prepare` alone left the frame saying "one
            # value" and the blueprint saying "a bag of tokens" - the
            # two-halves-disagree fault this file records more than
            # any other, between the two halves of one dispatch.
            "marginal": (_numeric_marginal(s, gvals, k) if numeric
                         else (_list_marginal(df[c], gvals, k)
                               if (c in df.columns
                                   and not (coded and c in coded)
                                   and _list_marginal(df[c], gvals, k))
                               else _categorical_marginal(
                                   s, gvals, k,
                                   raw=(df[c] if c in df.columns
                                        else None),
                                   coded=bool(coded) and c in coded))),
            "dials": {
                "coverage": None,
                "shift": None if numeric else "n/a",
                "scale": None if numeric else "n/a",
                "persistence": None,
                "missing_clustering": None,
            },
        }
        # A DATE STAYS NUMERIC AND CARRIES ITS FORMAT. Everything
        # numeric - the quantile marginal, the effect curves, the
        # dynamics, shift and scale in DAYS - then applies to it
        # unchanged, and generation writes it back out as a date
        # instead of as days since an epoch. A field beside `kind`
        # rather than a third kind for exactly that reason: a new kind
        # would need every one of those paths taught about it.
        if c in dates:
            columns[c]["date"] = dates[c]
        # Same contract as `date`: the column is numeric here and
        # wears its punctuation again on the way out.
        if c in quantities:
            columns[c]["quantity"] = quantities[c]
        pm = _presence_model(X, c, gvals, k)
        if pm is not None:
            columns[c]["presence"] = pm

    # HOW EACH COLUMN BEHAVES ACROSS VISITS. Without this the output
    # has the right share of missing values scattered at random rather
    # than arriving in runs, and a patient's level is redrawn from
    # scratch at every visit.
    if group_by and group_by in df.columns:
        lvl_p = dict(
            (c, [l["p"] for l in (columns[c]["marginal"].get("levels")
                                  or [])])
            for c in columns if columns[c]["kind"] == "categorical")
        dyn = measure_dynamics(df, X, group_by, time_col, lvl_p)
        for c in columns:
            if c in dyn:
                columns[c]["dynamics"] = dyn[c]

    rels: List[Dict[str, Any]] = []
    lag_only_dropped: List[Dict[str, Any]] = []
    unmodelled_dropped: List[Dict[str, Any]] = []
    for cl in catalogue.get("claims", []):
        if cl["child"] not in columns:
            continue
        parents = []
        lag_parents: List[str] = []
        for p in cl["predictors"][:max_predictors]:
            if p["column"] == cl["child"]:
                continue
            # A PREDICTOR THE BLUEPRINT DOES NOT MODEL WAS
            # DROPPED BY A BARE `continue`, AND THE CLAIM COULD
            # SURVIVE NAMING A PARENT THAT DOES NOT DRIVE IT.
            #
            # The search and the contract can disagree about
            # which set tokens EXIST: `--expand-by signal`
            # expands the tokens that measure as related, while
            # the modelled columns are the first EXPAND_CAP by
            # FREQUENCY. So a relationship discovered on a
            # signal-picked token has no column to be published
            # on, and this loop skipped it in silence.
            #
            # Measured 2026-11-09 on a 300-patient fixture with
            # a 120-token middle band: the planted token-driven
            # relationship was FOUND with its driver at
            # importance 0.633 and skill 0.281, the driver was
            # dropped here, a co-predictor at importance 0.004
            # was kept, and the published claim named THAT as
            # the parent. In the output the relationship is
            # lost - a source lift of +2.530 arrives as +0.046.
            # An omitted category is invisible in any other
            # way, and this one could also rename a driver.
            if p["column"] not in columns:
                unmodelled_dropped.append({
                    "child": cl["child"],
                    "parent": p["column"],
                    "importance": p.get("importance"),
                    "why": "the search measured this column and "
                           "the blueprint does not model it, so "
                           "there is nothing to publish the "
                           "relationship on. A set token is "
                           "expanded for the SEARCH by the "
                           "--expand-by rule and modelled by "
                           "FREQUENCY, so the two can disagree "
                           "about which tokens exist"})
                continue
            # A LAG PARENT MUST NOT BECOME A SAME-VISIT PARENT.
            #
            # `discover._source` folds `x__prev` to `x` so the
            # catalogue reads in the operator's own column names -
            # "x moved this", which is what a reader needs. It
            # also erases WHEN, and that is the whole substance of
            # a lagged finding. The claim records the engineered
            # members it stood for in `via`, and this function
            # IGNORED that field: a relationship discovered on the
            # PREVIOUS visit's value arrived here as a predictor
            # named `x` and was applied as a same-visit curve.
            #
            # Measured on the bench with `--lags`, four seeds: the
            # output came back with a same-visit rank correlation
            # of 0.97 on a pair the SOURCE relates at 0.00, where
            # without the flag it correctly reads 0.00. An
            # invented relationship is worse than a missing one,
            # because it reads as a finding.
            #
            # The test is asked of the SOURCE rather than assumed:
            # when the importance came ONLY through lag members
            # and the source does not relate the pair at the same
            # visit, there is no same-visit curve the evidence
            # supports. A parent whose base column DOES relate at
            # the same visit is kept - the fold is only wrong when
            # it changes what the claim is about.
            if _lag_carried(p):
                rho = _same_visit_rho(X, p["column"], cl["child"])
                bend = _same_visit_bend(X, p["column"], cl["child"],
                                        gvals, k)
                # EITHER measure may support a same-visit curve. A
                # monotone relationship shows on the rank
                # correlation and a U-shape or a threshold does
                # not, so requiring the rank correlation alone
                # would delete the non-monotone same-visit
                # relationships this project plants on purpose.
                # AND A PARENT THE CLAIM'S INTERACTION PAIR
                # NAMES IS KEPT WHATEVER EITHER MEASURE SAYS.
                #
                # An interaction with NO main effect has near-zero
                # rank correlation AND near-zero bend in each
                # parent alone - that is the definition of it, and
                # this project plants exactly that shape on
                # purpose. Measured on a pure-product fixture
                # (c = 8ab, no main effects) with `--lags` on:
                # without this escape `c <- ['a', 'b']` became
                # `c <- ['a']`, dropping `b` at rho +0.014 and
                # bend 0.33 against a 0.35 bar. Half an
                # interaction pair cannot fire at generation, so
                # that is the same fault class this drop exists to
                # prevent - deleting a relationship the data has -
                # and it would have shipped.
                _pair = ((cl.get("interaction") or {}).get("pair")
                         or [])
                keep = (p["column"] in _pair
                        or (rho is not None
                            and abs(rho) >= LAG_SAME_VISIT_MIN)
                        or (bend is not None
                            and bend >= LAG_SAME_VISIT_BEND))
                # AND IF THERE IS NO SAME-VISIT EVIDENCE, THE CURVE
                # IS NOT WRONG - ONLY THE COLUMN IT IS READ FROM IS.
                #
                # `discover` measures the curve on the group, and on
                # a lagged finding that curve is the LAG's: on a
                # planted fixture whose same-visit pair reads 0.00,
                # the published curve for `x` comes back
                # `increasing` with a response range of 37 over a
                # child whose sd is 10. A same-visit curve there
                # would be flat. So the shape is already the right
                # one and applying it to the PREVIOUS visit's value
                # is what the evidence supports - which needs a
                # patient to shift within, and without a grouping
                # column a lag means nothing and the parent is
                # dropped as before.
                if not keep and group_by and group_by in df.columns:
                    lag_parents.append(p["column"])
                    parents.append(p)
                    continue
                if not keep:
                    lag_only_dropped.append({
                        "child": cl["child"],
                        "parent": p["column"],
                        "via": list(p.get("via") or []),
                        "same_visit_rho": (None if rho is None
                                           else round(rho, 4)),
                        "same_visit_bend_sd": (None if bend is None
                                               else round(bend, 4)),
                        "why": "the importance came only through a "
                               "LAG of this column and the source "
                               "does not relate the pair at the "
                               "same visit, so applying it as a "
                               "same-visit curve would invent a "
                               "relationship the data does not "
                               "have"})
                    continue
            parents.append(p)
        if not parents:
            continue
        rels.append({
            "child": cl["child"],
            "parents": [p["column"] for p in parents],
            "evidence": {
                "skill_out_of_sample": cl["skill"],
                # WHICH PARENTS ARE READ FROM THE PREVIOUS VISIT.
                # Absent or empty means every parent is same-visit,
                # which is every blueprint built before this field
                # existed - so the sampler's lag path cannot fire on
                # one of them and an older artifact still loads.
                "lag_parents": ([pp for pp in lag_parents
                                 if pp in [q["column"]
                                           for q in parents]]
                                or None),
                # HOW THE LEFTOVER SPREAD MOVES WITH THE PREDICTION.
                # Without it generation shrinks by one number for the
                # whole column, and a heteroscedastic column comes
                # out with the right marginal spread and the wrong
                # spread everywhere in particular.
                "residual_spread": cl.get("residual_spread"),
                "importance": dict((p["column"], p["importance"])
                                   for p in parents),
                "importance_sd": dict((p["column"], p.get("sd"))
                                      for p in parents),
                "effect": dict(
                    (p["column"], {
                        "shape": (p.get("effect") or {}).get("shape"),
                        "description": (p.get("effect") or {}).get(
                            "description"),
                        "effect_size": (p.get("effect") or {}).get(
                            "effect_size"),
                        "turning_point": (p.get("effect") or {}).get(
                            "turning_point"),
                        "centre": (p.get("effect") or {}).get(
                            "centre"),
                        # The absent-side response. Without it a
                        # presence-only effect keeps its SIZE and
                        # loses its SIGN - the direction survived
                        # only inside the description's prose, which
                        # no sampler reads.
                        "response_when_missing": (
                            p.get("effect") or {}).get(
                                "response_when_missing"),
                        "alone": (p.get("effect") or {}).get("alone"),
                        "reverses_when_controlled": (
                            p.get("effect") or {}).get(
                                "reverses_when_controlled"),
                        "grid": (p.get("effect") or {}).get("grid"),
                        "response": (p.get("effect") or {}).get(
                            "response"),
                        # WHAT THE GRID IS OVER. `measure_shapes`
                        # and the deck both read this off the
                        # published effect and both default it to
                        # "numeric" when absent - and it was never
                        # published, so a deliberate skip for a
                        # CATEGORICAL grid could not fire and those
                        # curves were absorbed by a different skip
                        # reason. The read-but-not-used fault, found
                        # by the check that every field discovery
                        # sets on an effect must reach here.
                        "grid_kind": (p.get("effect") or {}).get(
                            "grid_kind"),
                        "of_class": (p.get("effect") or {}).get(
                            "class_of_interest"),
                    })
                    for p in parents if p.get("effect")),
                "holdout_patients": cl.get("holdout_patients"),
                "holdout_rows": cl.get("n_holdout_rows"),
                "interaction": cl.get("interaction"),
                "near_deterministic": cl.get("near_deterministic"),
                "measured_as": cl.get("kind"),
            },
            "dials": {"strength": None},
        })

    # THE PAIRWISE STRENGTH OF EVERY RELATIONSHIP FOUND.
    #
    # The effect curves say what SHAPE a dependence has, and nothing
    # downstream of this document can read them: a TableSpec draws its
    # columns independently apart from declared correlations, so a
    # blueprint that crossed into one arrived right about its columns
    # and silent about their structure.
    #
    # A rank correlation is the part that CAN cross. It is imposed
    # there by reordering drawn values, which leaves every declared
    # marginal exactly as it was - so this buys structure without
    # spending any of the fidelity the rest of this file works for.
    # Spearman rather than Pearson for the same reason the fidelity
    # report uses it: a threshold or a saturation is monotone and a
    # line is not the point.
    correlations: List[Dict[str, Any]] = []
    seen_pair = set()
    for r in rels:
        child = r["child"]
        for par in r["parents"]:
            key = frozenset([child, par])
            if key in seen_pair or child == par:
                continue
            seen_pair.add(key)
            if child not in X.columns or par not in X.columns:
                continue
            if not (pd.api.types.is_numeric_dtype(X[child])
                    and pd.api.types.is_numeric_dtype(X[par])):
                continue
            a_, b_ = X[child], X[par]
            m_ = a_.notna() & b_.notna()
            if int(m_.sum()) < 50:
                continue
            rho = a_[m_].corr(b_[m_], method="spearman")
            if rho != rho or abs(float(rho)) < 0.1:
                continue
            correlations.append({"a": child, "b": par,
                                 "spearman": round(float(rho), 4)})

    # SAID EXPLICITLY, not left to be inferred from an absent key.
    #
    # Generation needs to know whether the entity structure is the
    # operator's or the sampler's scaffolding, so that flat data
    # comes back flat instead of carrying an invented identity
    # column. Reading that from a MISSING `id_column` broke every
    # hand-built blueprint that simply never set one - they expect
    # the old default and are right to. `None` present means "there
    # was no grouping column"; the key absent means "this blueprint
    # predates the question".
    # THE TIME AXIS IS RECORDED, because the dynamics were
    # MEASURED along it and generation has to be able to put its
    # output in the same order. Without this the sampler would
    # need its own detection rule, and two halves deciding
    # separately what the time axis is is how they come to
    # disagree - this project says that about token screening, the
    # scaffolding predicate and the two categorical draw paths.
    # None means the source had no time axis and the file's own
    # order is all there is.
    patients: Dict[str, Any] = {"rows": int(n_rows),
                                "id_column": None,
                                "time_column": time_col,
                                "visit_rhythm": _visit_rhythm(
                                    df, group_by, time_col, k)}
    if group_by and group_by in df.columns:
        per = df.groupby(group_by).size()
        # HOW OFTEN SOMEONE WAS SEEN IS ITSELF IDENTIFYING, and this
        # was the one distribution in the document that never went
        # through the bound rule. Storing the 0th and 100th percentile
        # of visits-per-patient publishes the exact visit count of the
        # least and most frequently seen person: measured on a
        # 400-patient fixture, `v[-1]` came out 438, held by exactly
        # one patient, while every numeric COLUMN's maximum was
        # correctly k-anonymized beside it. Someone seen 438 times is
        # findable, and this sits in the file described as
        # aggregates-only.
        #
        # Each value here belongs to one patient already, so
        # `_safe_bounds` with no group argument is exactly the right
        # rule: the bound becomes the MEAN of the k most extreme
        # patients' counts, and the interior quantiles are clamped
        # inside it, as they are for every other numeric column.
        vb = _safe_bounds(per, None, k)
        if vb is None:
            # Too few patients to publish a shape without describing
            # them. Everyone gets the average rather than nothing:
            # suppressing the block entirely would give every patient
            # a single visit and destroy the panel structure.
            lo = hi = float(per.mean())
        else:
            lo, hi = vb
        vv = [float(np.quantile(per.to_numpy(), x)) for x in QUANTILES]
        vv = [min(max(x, lo), hi) for x in vv]
        # THE TAIL'S OWN MEAN, for the same reason every numeric
        # column publishes one.
        #
        # Generation inverts this grid by interpolating between knots,
        # which assumes uniform density between them. On a
        # heavy-tailed count that assumption is the whole error: on a
        # dataset where one entity held half the rows, the grid
        # published [1,1,1,1,1,1,1,1,1,1,121] beside a mean of 1.9983
        # - and the grid implies 1.60, so generation came out 27%
        # short on ROWS with nothing saying why.
        #
        # Rows per entity is heavy-tailed in most real data - orders
        # per customer, events per session, claims per member - so
        # this is not a clinical special case. Columns were given
        # `tail_mean_high` when this was found for them; the group
        # size distribution never was.
        patients.update({
            "id_column": group_by,
            "count": int(per.shape[0]),
            "visits": {
                "mean": round(float(per.mean()), 4),
                "q": [round(float(x), 4) for x in QUANTILES],
                "v": [int(round(x)) for x in vv],
                "bounds_are_k_anonymous": k,
                "bounds_suppressed": vb is None,
            },
            "dials": {"count": None, "visits_scale": None},
        })


    # ARITHMETIC IDENTITIES, PUBLISHED SO GENERATION CAN ENFORCE
    # THEM.
    #
    # `tightness` has MEASURED these for months and the engine
    # never acted on one: a length of stay that IS the end date
    # minus the start held on 100% of source rows and **11.9%**
    # of generated ones, and `age_at_visit` against
    # `year_of_birth` is the same class. The neural path has
    # detected and enforced them since 2026-09-29 - so the
    # capability existed in the half that does NOT ship and was
    # absent from the half that does, which is this project's most
    # repeated fault. One module both engines call rather than two
    # implementations.
    #
    # A DATE IS NUMERIC HERE, which is the whole reason a
    # length-of-stay identity is reachable at all: `X` carries
    # dates as ordinals and they wear their format again on the
    # way out.
    _idnum = [(c, X[c]) for c in X.columns
              if c in columns
              and columns[c]["kind"] == "numeric"
              and pd.api.types.is_numeric_dtype(X[c])]
    # ONLY THE TIME AXIS IS PROTECTED, and which member of an
    # identity is computed turned out to matter a great deal.
    #
    # Avoiding EVERY date made `los` the child of
    # `visit_end_date - visit_start_date`, and the identity then
    # held on 100% of rows while `los` itself came out with
    # **mean 5.49 against a source 4.45 and sd 4.92 against
    # 2.28** - because the generated dates are not the source's
    # paired dates, so their difference is not distributed like a
    # length of stay. The arithmetic was true and the column was
    # wrong.
    #
    # Avoiding only the TIME AXIS makes the END DATE the child
    # instead: `los` keeps its own published marginal, the end
    # date is computed from the ordered start plus it, and all
    # three agree. The time axis still cannot be a child, because
    # the within-patient reordering owns it and two repairs that
    # each own one of the same columns undo each other.
    _ident = _identities.detect(
        _idnum, avoid_children=([time_col] if time_col else None))
    # A CHILD THAT IS ALSO A SET-SIZE PARTNER IS ALREADY COPIED
    # from the set's own length, and two rules computing one
    # column is how they come to chase each other.
    _ident = [r for r in _ident
              if not (columns.get(r["child"]) or {}).get(
                  "derived_from")]

    # HOW SEVERAL COLUMNS MOVE TOGETHER ACROSS VISITS.
    #
    # `dynamics` grades each column's own course one at a time, and
    # `generate`'s own report says a lagged cross-column effect is
    # carried only where a lag feature happened to be present at
    # discovery. So "a rise here is followed by a rise there next
    # visit" was neither measured nor recorded. The pair criteria
    # cannot see it either - they are correlations WITHIN a visit,
    # and on a planted fixture the same-visit reading of a strong
    # cross-lagged pair is 0.096 against a coefficient of 0.52.
    #
    # MEASURED AFTER THE IDENTITIES ON PURPOSE. The first real
    # reading's largest coupling was `visit_end_date -> age_at_visit`
    # at +0.330, and the age IS the visit date minus the year of
    # birth - an identity this contract already publishes. That is
    # arithmetic reappearing across visits, not a clinical finding,
    # and a reader who chases it is chasing a subtraction. Flagged
    # rather than dropped: the coupling is really in the data, and
    # removing it would be a moved denominator.
    if group_by and group_by in df.columns:
        from . import multivar as _mv
        _cl = _mv.measure(df, X, group_by, time_col, k=k,
                          identities=_ident)
        if _cl is not None:
            patients["cross_lag"] = _cl

    # WHAT A PATIENT CARRIES FROM ONE VISIT TO THE NEXT.
    #
    # A quarter of the real extract's diagnosis tokens recur at the
    # same patient's next visit and this engine reproduced 1.7% of
    # that - about what independent draws give by coincidence, so
    # the structure was ABSENT rather than weakened. Nothing in the
    # contract carried it, so generation had nothing to apply.
    #
    # IT IS k-SAFE FOR THE REASON THE TOKEN SHARES ARE: one
    # aggregate per COLUMN over every patient, never per token and
    # never per patient. And the COINCIDENCE FLOOR is published
    # beside the rate because the rate alone is not readable - a
    # next visit re-draws from the same vocabulary, so some tokens
    # repeat by chance, and how many is a property of the
    # vocabulary rather than of the generator. The EXCESS over that
    # floor is the carry-over, and it is the number generation aims
    # at.
    if group_by and group_by in df.columns:
        from . import persistence as _pers
        _sc = [c for c, cm in columns.items()
               if ((cm.get("marginal") or {}).get("type") == "list")]
        if _sc:
            _pm = _pers.measure(df, group_by, time_col, columns=_sc)
            for _c in _sc:
                _row = ((_pm or {}).get("columns") or {}).get(_c) or {}
                if not _row.get("readable"):
                    continue
                columns[_c]["marginal"]["carry"] = {
                    "recurrence": _row.get("recurrence"),
                    "coincidence_floor": _row.get("coincidence_floor"),
                    "excess": _row.get("excess"),
                    "pairs": _row.get("pairs"),
                }

    # WHICH TOKENS TRAVEL TOGETHER.
    #
    # About 110 of the 135 pairs the real extract's gate
    # relates are set-token pairs - roughly four fifths of
    # everything graded - and nothing in this contract said
    # which tokens co-occur, so generation drew them
    # independently and "a drug implies its route" survived
    # by chance. Published as k-screened LIFTS, with the
    # JOINT clearing the patient floor rather than the two
    # tokens separately: a pair held by three patients
    # describes those three people however common each
    # token is alone.
    _setcols = [c for c in df.columns
                if (columns.get(c) or {}).get("marginal", {})
                .get("type") == "list"]
    _cooc = _sets.cooccurrence(df, _setcols, gvals, k=k) \
        if _setcols else []
    # THE ENRICHMENT IS ATTACHED HERE, because it is a fact about a
    # (child, parent) PAIR and the parents are not known until the
    # relationships are assembled. A column with no published
    # relationship has no parent to be enriched in, so it gets
    # nothing rather than an empty dict.
    for _r in rels or []:
        _ch = _r.get("child")
        if not _ch or _ch not in columns:
            continue
        _enr = _presence_enrichment(
            X, _ch, list(_r.get("parents") or []), gvals, k)
        if _enr:
            columns[_ch]["presence_enrichment"] = _enr

    return {
        "blueprint_version": BLUEPRINT_VERSION,
        "token_cooccurrence": _cooc,
        "arithmetic_identities": _ident,
        "constraints": _constraints(X, k),
        "correlations": correlations,
        "columns": columns,
        "relationships": rels,
        "patients": patients,
        "excluded": {
            "identifiers": identifiers,
            "why": "a key identifies a row rather than describing it; "
                   "generating one would either collide or leak",
            "unexplained": catalogue.get("unexplained", []),
            "skipped": catalogue.get("skipped", []),
            # A CATEGORY WITH NO SECTION IS INVISIBLE IN ANY OTHER
            # WAY, which this project learned when ten dropped
            # relationships had no heading and no reader was told.
            # A lag-carried parent that cannot become a same-visit
            # parent is a relationship the search FOUND and the
            # contract cannot express - the operator should be able
            # to see that rather than wonder where it went.
            "lag_only_parents": lag_only_dropped,
            # AND A DROPPED DRIVER CAN LEAVE THE CLAIM STANDING
            # WITH A WEAKER PARENT IN ITS PLACE, so this names
            # the importance it carried - a reader comparing it
            # against the parents that WERE kept can see
            # whether the published claim still means what the
            # search found.
            "unmodelled_parents": unmodelled_dropped,
        },
        "privacy": {
            "k": k,
            "counted_in": "patients, never rows",
            "numeric_bounds": "the published minimum and maximum of "
                              "every numeric column are the MEAN of "
                              "the {} most extreme patients own "
                              "extremes, so no individual holds the "
                              "number. Storing the true 0th and 100th "
                              "percentile published single people's "
                              "values.".format(k),
            "rare_levels": "categorical levels carried by fewer than "
                           "{} patients are not published and cannot "
                           "be generated".format(k),
            "visits_per_patient": "the visit-count distribution is "
                                  "bounded the same way a column is: "
                                  "its extremes are the MEAN of the "
                                  "{} least and most frequently seen "
                                  "patients, never one person's own "
                                  "count. How often somebody was seen "
                                  "identifies them as readily as what "
                                  "was measured.".format(k),
            "tail_shape": "tail_mean_high and tail_mean_low say what "
                          "the extreme segments AVERAGE, so generation "
                          "does not draw a straight line to the bound. "
                          "Each is a mean over patients, one value per "
                          "patient, and is withheld unless {} patients "
                          "reach the segment - counted over rows "
                          "instead, one person with many visits would "
                          "set it to their own value.".format(k),
            "tail_shape_withheld": sorted(
                c for c, v in columns.items()
                if (v.get("marginal") or {}).get("type") == "quantiles"
                and "tail_mean_high" not in v["marginal"]),
            "columns_suppressed": sorted(
                c for c, v in columns.items()
                if (v.get("marginal") or {}).get("type")
                == "suppressed"),
            "levels_suppressed": dict(
                (c, (v["marginal"]["suppressed_levels"]["count"]))
                for c, v in columns.items()
                if (v.get("marginal") or {}).get("suppressed_levels")),
            "NOT_a_formal_guarantee": "this is k-anonymity on what "
                                      "gets published, not "
                                      "differential privacy, and the "
                                      "effect curves and dynamics "
                                      "have not been audited the same "
                                      "way. No membership-inference "
                                      "test has been run against this "
                                      "path.",
        },
        "dial_semantics": {
            "null": "use the measured value - an untouched spec "
                    "regenerates the source distribution",
            "strength": "0 removes a relationship, 1 is as measured, "
                        ">1 amplifies beyond anything observed",
            "coverage": "share of rows where the column is present",
            "shift_scale": "numeric only: (value + shift) * scale",
        },
    }


def validate(spec: Dict[str, Any]) -> List[str]:
    """Everything wrong with a spec, as plain sentences.

    A hand-edited document is the point of this design, so it WILL be
    edited wrongly. Every problem is returned rather than the first
    one, because a user fixing a spec should see the whole list."""
    problems: List[str] = []
    if spec.get("blueprint_version") != BLUEPRINT_VERSION:
        problems.append(
            "blueprint_version is {!r}, this build writes {}".format(
                spec.get("blueprint_version"), BLUEPRINT_VERSION))
    cols = spec.get("columns") or {}
    if not cols:
        problems.append("no columns: there is nothing to generate")

    for name, c in cols.items():
        d = c.get("dials") or {}
        cov = d.get("coverage")
        if cov is not None and not (0.0 <= _f(cov, -1) <= 1.0):
            problems.append(
                "{}: coverage dial {!r} is not between 0 and 1"
                .format(name, cov))
        if c.get("kind") == "numeric":
            sc = d.get("scale")
            if sc is not None and _f(sc, 1) <= 0:
                problems.append(
                    "{}: scale dial {!r} must be above 0 - a scale of "
                    "0 collapses the column to a constant and a "
                    "negative one inverts it".format(name, sc))
        else:
            m = c.get("marginal") or {}
            # EVERY SHARE OF THE COLUMN HAS TO BE ACCOUNTED FOR, not
            # just the published part. A categorical marginal loses
            # mass two legitimate ways - levels held by fewer than k
            # patients are suppressed, and levels past the cap are
            # truncated - and both are recorded beside the numbers.
            # Adding them back turns a warning that fired on every
            # real run into a check of the arithmetic: published plus
            # suppressed plus truncated must be the whole column.
            #
            # It previously waved through anything carrying a `tail`,
            # which hid genuine mismatches on exactly the wide columns
            # most likely to have one, and flagged suppression as "a
            # bug rather than an edit" when suppression is the point.
            tot = sum(_f(l.get("p"), 0) for l in m.get("levels") or [])
            tot += _f((m.get("suppressed_levels") or {}).get("share"), 0)
            tot += _f((m.get("tail") or {}).get("share_omitted"), 0)
            if m.get("levels") and abs(tot - 1.0) > 0.02:
                problems.append(
                    "{}: published + suppressed + truncated level "
                    "shares sum to {:.3f}, not 1"
                    .format(name, tot))

    for i, r in enumerate(spec.get("relationships") or []):
        where = "relationship {} ({} <- {})".format(
            i, r.get("child"), ", ".join(r.get("parents") or []))
        if r.get("child") not in cols:
            problems.append("{}: child is not a known column"
                            .format(where))
        for p in r.get("parents") or []:
            if p not in cols:
                problems.append("{}: parent {!r} is not a known column"
                                .format(where, p))
        if r.get("child") in (r.get("parents") or []):
            problems.append("{}: a column cannot explain itself"
                            .format(where))
        st = (r.get("dials") or {}).get("strength")
        if st is not None and _f(st, 0) < 0:
            problems.append(
                "{}: strength {!r} is negative; 0 removes the "
                "relationship and there is nothing below that"
                .format(where, st))
    return problems


def warnings(spec: Dict[str, Any]) -> List[str]:
    """Legal edits whose consequences the user should see first.

    Distinct from validate() on purpose. These are not errors - the
    user is entitled to ask for them - but a spec that silently
    extrapolates or empties a column would produce data nobody could
    account for."""
    out: List[str] = []
    for name, c in (spec.get("columns") or {}).items():
        d = c.get("dials") or {}
        cov, meas = d.get("coverage"), c.get("coverage")
        if cov is not None and meas is not None:
            if _f(cov, 0) == 0.0:
                out.append("{}: coverage dial 0 empties the column "
                           "entirely".format(name))
            elif meas > 0 and _f(cov, 0) / meas > 2.0:
                out.append(
                    "{}: coverage {:.0%} is more than double the "
                    "measured {:.0%} - the extra rows are invented, "
                    "not observed".format(name, _f(cov, 0), meas))
        sc = d.get("scale")
        if sc is not None and sc != "n/a" and \
                (_f(sc, 1) > 3.0 or _f(sc, 1) < 0.34):
            out.append("{}: scale {} moves the column far outside its "
                       "observed range".format(name, sc))
    for r in spec.get("relationships") or []:
        st = (r.get("dials") or {}).get("strength")
        lab = "{} <- {}".format(r.get("child"),
                                ", ".join(r.get("parents") or []))
        if st is None:
            continue
        if _f(st, 1) > 1.0:
            out.append(
                "{}: strength {} is an EXTRAPOLATION - it asks for a "
                "relationship stronger than any that was observed"
                .format(lab, st))
        elif _f(st, 1) == 0.0:
            out.append("{}: strength 0 removes this relationship from "
                       "the generated data".format(lab))
        sk = (r.get("evidence") or {}).get("skill_out_of_sample")
        if sk is not None and _f(st, 1) > 1.0 and _f(sk, 0) < 0.1:
            out.append(
                "{}: amplifying a relationship whose out-of-sample "
                "skill was only {:.2f} amplifies mostly noise"
                .format(lab, _f(sk, 0)))
    return out


def resolve(spec: Dict[str, Any]) -> Dict[str, Any]:
    """The spec with every dial replaced by the value to generate at.

    One place decides what a null means, so the generator never has to
    ask whether a missing dial means 'as measured' or 'zero'."""
    out = json.loads(json.dumps(spec))
    for name, c in (out.get("columns") or {}).items():
        d = c.get("dials") or {}
        c["target_coverage"] = (c.get("coverage")
                                if d.get("coverage") is None
                                else _f(d["coverage"], 0.0))
        if c.get("kind") == "numeric":
            c["target_shift"] = (0.0 if d.get("shift") in (None, "n/a")
                                 else _f(d["shift"], 0.0))
            c["target_scale"] = (1.0 if d.get("scale") in (None, "n/a")
                                 else _f(d["scale"], 1.0))
        dy = c.get("dynamics") or {}
        # `persistence` scales BOTH sources of steadiness together -
        # the patient's own level and the visit-to-visit drift - since
        # a user asking for "steadier" means the column overall, not
        # one variance component.
        pf = 1.0 if d.get("persistence") is None \
            else max(_f(d["persistence"], 1.0), 0.0)
        c["target_icc"] = min(_f(dy.get("icc"), 0.0) * pf, 0.98)
        c["target_within"] = min(_f(dy.get("within_lag1"), 0.0) * pf,
                                 0.98)
        c["target_stickiness"] = min(
            _f(dy.get("stickiness"), 0.0) * pf, 0.98)
        c["target_missing_clustering"] = (
            min(_f(dy.get("missing_clustering"), 0.0), 0.98)
            if d.get("missing_clustering") is None
            else min(max(_f(d["missing_clustering"], 0.0), 0.0), 0.98))
    for r in out.get("relationships") or []:
        st = (r.get("dials") or {}).get("strength")
        r["target_strength"] = 1.0 if st is None else _f(st, 1.0)
        # PER-EDGE strength. The record-level dial scales EVERY
        # parent's contribution at once - measured killing an
        # innocent neighbor edge (span~drug collapsed to 0.007
        # when span<-proc was dialed to 0) while the named pair
        # survived through the reverse record. An edge dial names
        # one parent and touches only that parent's share.
        es = (r.get("dials") or {}).get("edge_strength") or {}
        r["target_edge_strength"] = dict(
            (p2, max(_f(v, 1.0), 0.0)) for p2, v in es.items())
    p = out.get("patients") or {}
    pd_ = p.get("dials") or {}
    if "count" in p:
        p["target_count"] = (p["count"] if pd_.get("count") is None
                             else int(_f(pd_["count"], p["count"])))
    if "visits" in p:
        p["target_visits_scale"] = (
            1.0 if pd_.get("visits_scale") is None
            else _f(pd_["visits_scale"], 1.0))
    return out


def _f(v, default):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float(default)
