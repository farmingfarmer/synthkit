"""How SEVERAL columns move together across a patient's visits.

WHAT WAS MISSING. `dynamics.measure` grades each column's own course
- its icc and its within-patient autocorrelation - one column at a
time. Nothing measured whether a RISE IN ONE COLUMN IS FOLLOWED BY A
RISE IN ANOTHER at the next visit, and `generate`'s own report says so
in as many words: "a relationship between two columns is applied
within a visit; a lagged cross-column effect is carried only if a lag
feature was present at discovery". So a creatinine that climbs the
visit after a diuretic starts was neither measured, recorded, nor
graded, and a reader of the gate had no way to learn that.

The pair criteria do not cover it either. They are rank correlations
WITHIN a visit, so a relationship that acts only across visits reads
as absent there, and a same-visit relationship reads the same whether
or not the across-visit one survived.

WHAT THIS MEASURES. A first-order vector autoregression on the
WITHIN-PATIENT DEVIATIONS of k columns at once:

    d_t = d_(t-1) A + e           d = value minus that patient's own
                                      mean for that column

`A[i, j]` is the effect of column i at the previous visit on column j
at this visit, HOLDING EVERY OTHER COLUMN'S PREVIOUS VALUE FIXED.
That conditioning is the whole reason this is not k^2 separate pair
measurements: with correlated columns a marginal lag correlation
between two of them is largely the shared level moving, and reports
structure that is not there.

WHY DEVIATIONS RATHER THAN VALUES. A patient's level is already
published - it is `icc` - and a VAR fitted on raw values would
rediscover it in every entry of the matrix at once, so two columns
that merely sit high together in the same patients would read as
driving each other across time. Subtracting each patient's own mean
leaves only the course. This is the load-bearing choice in the file
and a mutation that removes it turns three checks red.

THE DIAGONAL IS NOT `within_lag1`, AND ASSERTING THAT THEY AGREE WAS
MY FIRST VERSION OF THIS FILE. Subtracting each patient's own mean
biases the coefficient on a column's OWN lag downward - the standard
within-transform bias, about (1 + rho) / (T - 1) for T visits per
patient. Measured here rather than cited, 400 patients, four seeds,
true rho 0.5 and a planted cross effect of 0.533 standardized:

    T       diag(a)    rho - (1+rho)/(T-1)     off-diagonal a->b
     4       -0.148          0.000                   0.422
     6        0.129          0.200                   0.499
     8        0.247          0.286                   0.530
    12        0.357          0.364                   0.543
    20        0.416          0.421                   0.551
    40        0.467          0.462                   0.555

So the law tracks from T = 8 upward, and THE OFF-DIAGONAL - the
thing this measurement exists for - is essentially unbiased there
while the diagonal is not. The diagonal is published as what it is,
a conditional demeaned coefficient, and is NOT compared against
`within_lag1`, which estimates a different quantity by a different
route. Below about six visits per patient neither is worth reading
and `measure` reports the visit count so a reader can tell.

COMPARING SOURCE AGAINST GENERATED IS STILL SOUND FOR EVERY ENTRY,
including the diagonal: the bias depends on visits per patient, which
both tables share when the generated panel has the shape the source
had - and the gate already grades that separately.

PRIVACY. Every entry is a regression coefficient over all patients
who contributed a consecutive pair - an aggregate of the same kind as
a published correlation, and screened the same way: at least k
DISTINCT PATIENTS, counted in patients and never rows, or nothing is
published. No per-patient quantity, no row count per cell, and no
residual is recorded.

NO RIDGE, AND THAT IS A MEASUREMENT RATHER THAN AN OMISSION.
Collinear predictors make a VAR's coefficients unstable, which is
the usual argument for one - and this project has already added a
ridge to a solve, built a fixture to justify it, and had the fixture
refute it. Here the FLOOR finds the instability on its own. On a
fixture carrying a collinear pair (d = 2c + noise) beside two clean
columns, the split-half floor reads:

    row            a        b        c        d
    a          0.027    0.027    0.045    0.046
    b          0.023    0.026    0.028    0.023
    c          0.119    0.169    0.248    0.219
    d          0.124    0.179    0.260    0.229

Every entry at or above the 0.15 bar is in the c or d row - six of
sixteen - so those are reported NOT READABLE and graded in neither
direction, while the clean rows are graded normally. A ridge would
have returned a confident small number for exactly the entries
nobody can estimate, which is the opposite of what is wanted.

WHAT IT DOES NOT DO. It does not make the engine reproduce any of
this. The measurement is reported so the gap is visible and countable
rather than implied; wiring it into generation is a separate change
with its own arm.
"""
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .dynamics import ordered_pairs

# How many columns the matrix may span.
#
# WHY 8 AND NOT 30, measured rather than guessed. On a frame at the
# real extract's shape - 800 patients, 69 visits, 55,200 rows, 30
# numeric columns offered - raising the cap costs almost nothing in
# POWER:
#
#     cap  kept  coeffs  pairs/param  floor mean  worst floor  secs
#       4     4      16         3400      0.0062       0.0100   0.5
#       8     8      64          850      0.0071       0.0160   0.6
#      12    12     144          378      0.0070       0.0161   0.6
#      20    20     400          136      0.0069       0.0161   0.7
#      30    30     900           60      0.0069       0.0173   0.8
#
# so at this cohort size the floor stays about 9x BELOW the 0.15
# bar however wide the matrix gets. What that sweep CANNOT show is
# collinearity: its columns are independent, and a correlated pair
# is what actually lifts the floor - measured separately at 0.12 to
# 0.26 against 0.023 for clean columns. So 8 is a readable-artifact
# default rather than a power limit, `cap` raises it, and the
# columns it leaves out are NAMED in `declined` rather than
# counted.
MAX_VARS = 8

# Pairs of consecutive visits needed per estimated coefficient.
# Below this the matrix is fitting noise and the floor measured by
# `split_floor` swamps every entry.
PAIRS_PER_PARAM = 10

# An entry counts as tracked when source and generated agree to
# within this, in units of a standardized coefficient. Same spirit as
# the 0.1 relate floor the pair criteria use: below it the two
# readings are not describing different behaviour.
BAR = 0.15

# Splits averaged when measuring the floor. ONE split is itself a
# noisy statistic - this project measured a single split reading
# 0.2335 at 300 rows and 0.3056 at 600, the wrong way round - so the
# floor is the mean of several.
FLOOR_SPLITS = 5


def _deviations(frame: pd.DataFrame, groups: np.ndarray,
                cols: List[str]) -> np.ndarray:
    """Each value minus that patient's own mean for that column."""
    out = np.empty((len(frame), len(cols)), dtype=float)
    gi = pd.Series(groups)
    for j, c in enumerate(cols):
        v = pd.to_numeric(frame[c], errors="coerce").astype(float)
        v = v.reset_index(drop=True)
        out[:, j] = (v - v.groupby(gi).transform("mean")).to_numpy()
    return out


def is_counter(v: np.ndarray, groups: np.ndarray,
               share: float = 0.99) -> bool:
    """Is this column the within-patient visit index wearing a name?

    A counter's lag structure is arithmetic rather than clinical -
    next visit is always this visit plus one - so it would enter the
    matrix with a perfect own-lag and drag every other coefficient
    through the shared trend. Detected rather than named, so a column
    called `seq` or `encounter_no` is caught as readily as
    `visit_number`.
    """
    ok = tot = 0
    for g, idx in pd.Series(range(len(groups))).groupby(
            pd.Series(groups), sort=False).indices.items():
        idx = np.asarray(idx)
        if len(idx) < 3:
            continue
        x = v[idx]
        if not np.all(np.isfinite(x)):
            continue
        tot += 1
        d = np.diff(x)
        # a constant positive step is a counter however it is scaled
        if np.allclose(d, d[0]) and abs(d[0]) > 1e-12:
            ok += 1
    return tot >= 3 and (ok / tot) >= share


def candidates(frame: pd.DataFrame, groups: np.ndarray,
               prev_i: np.ndarray, cur_i: np.ndarray,
               cap: int = MAX_VARS,
               time_col: Optional[str] = None
               ) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Which columns the matrix can span, and WHY each other one
    cannot - named, because a count of what was skipped is not
    something a reader can act on."""
    kept: List[Tuple[float, str]] = []
    declined: List[Dict[str, Any]] = []
    for c in frame.columns:
        s = frame[c]
        if time_col and c == time_col:
            # THE AXIS IS NOT A MEASUREMENT. Ordering the visits by
            # it and then asking how it predicts itself answers
            # nothing about the patient.
            declined.append({"column": c, "why": "the time axis"})
            continue
        if not pd.api.types.is_numeric_dtype(s):
            declined.append({"column": c, "why": "not numeric"})
            continue
        v = pd.to_numeric(s, errors="coerce").astype(float).to_numpy()
        both = np.isfinite(v[prev_i]) & np.isfinite(v[cur_i])
        n_pairs = int(both.sum())
        if n_pairs < 30:
            declined.append({"column": c, "why": "too few consecutive "
                             "visits carry a value", "pairs": n_pairs})
            continue
        dev = v - pd.Series(v).groupby(pd.Series(groups)).transform(
            "mean").to_numpy()
        sd = float(np.nanstd(dev))
        if is_counter(v, groups):
            declined.append({"column": c,
                             "why": "a within-patient counter - its "
                                    "lag structure is arithmetic"})
            continue
        if not np.isfinite(sd) or sd <= 1e-12:
            # A PATIENT-LEVEL COLUMN HAS NO COURSE TO MEASURE. Its
            # value never moves within a patient, so every deviation
            # is zero and the column would enter the solve as a
            # column of zeros.
            declined.append({"column": c,
                             "why": "constant within every patient "
                                    "- no within-patient variation"})
            continue
        kept.append((float(both.mean()), c))
    kept.sort(key=lambda t: (-t[0], t[1]))
    chosen = [c for _, c in kept[:cap]]
    for share, c in kept[cap:]:
        declined.append({"column": c,
                         "why": "beyond the {}-column cap".format(cap),
                         "coverage": round(share, 4)})
    return chosen, declined


def _fit(dev: np.ndarray, prev_i: np.ndarray, cur_i: np.ndarray
         ) -> Optional[np.ndarray]:
    """The standardized VAR(1) matrix, or None where it cannot be
    estimated."""
    P, C = dev[prev_i], dev[cur_i]
    ok = np.isfinite(P).all(axis=1) & np.isfinite(C).all(axis=1)
    P, C = P[ok], C[ok]
    if len(P) < 2:
        return None
    sd = P.std(axis=0)
    if not np.all(np.isfinite(sd)) or np.any(sd <= 1e-12):
        return None
    P = P / sd
    C = C / sd
    try:
        A, *_ = np.linalg.lstsq(P, C, rcond=None)
    except np.linalg.LinAlgError:
        return None
    return A if np.all(np.isfinite(A)) else None


def complete_mask(dev: np.ndarray, prev_i: np.ndarray,
                  cur_i: np.ndarray) -> np.ndarray:
    """Pairs usable by the JOINT solve - every column present at both
    visits. Reported, because a matrix fitted on a third of the pairs
    is a different measurement from one fitted on all of them."""
    return (np.isfinite(dev[prev_i]).all(axis=1)
            & np.isfinite(dev[cur_i]).all(axis=1))


def split_floor(dev: np.ndarray, groups: np.ndarray,
                prev_i: np.ndarray, cur_i: np.ndarray,
                splits: int = FLOOR_SPLITS, seed: int = 0
                ) -> Optional[np.ndarray]:
    """What two halves of the SAME data disagree by, per entry.

    Nothing is generated here, so whatever this reads is the
    measurement's own sampling noise. Split BY PATIENT: splitting
    rows would put the same person on both sides and the floor would
    read flatteringly low.
    """
    pats = np.unique(groups)
    if len(pats) < 8:
        return None
    rng = np.random.default_rng(seed)
    acc, n = None, 0
    for s in range(splits):
        pick = rng.permutation(pats)
        half = set(pick[:len(pick) // 2].tolist())
        in_a = np.array([g in half for g in groups[prev_i]])
        A1 = _fit(dev, prev_i[in_a], cur_i[in_a])
        A2 = _fit(dev, prev_i[~in_a], cur_i[~in_a])
        if A1 is None or A2 is None:
            continue
        d = np.abs(A1 - A2)
        acc = d if acc is None else acc + d
        n += 1
    if not n:
        return None
    return acc / n


def arithmetic_pairs(identities) -> set:
    """Column pairs bound by a published arithmetic identity.

    WHY A CROSS-LAG MEASURE CARES. The first real reading's largest
    coupling was `visit_end_date -> age_at_visit` at +0.330, and the
    age IS the visit date minus the year of birth. The coupling is
    genuinely in the data; what it is NOT is a clinical finding, and
    a reader who chases it is chasing a subtraction.

    Flagged rather than removed. Dropping these would turn a reading
    into a better one by changing what is counted, which is the
    moved-denominator fault this project records three times.
    """
    out = set()
    for rec in (identities or []):
        ch = rec.get("child")
        for pa in (rec.get("parents") or []):
            if ch and pa:
                out.add((ch, pa))
                out.add((pa, ch))
    return out


def measure(df: pd.DataFrame, X: pd.DataFrame, group_by: str,
            time_col: Optional[str] = None, k: int = 10,
            cap: int = MAX_VARS,
            identities: Optional[List[Dict[str, Any]]] = None,
            columns: Optional[List[str]] = None
            ) -> Optional[Dict[str, Any]]:
    """The cross-lag matrix for this cohort, or None with a reason.

    Returns aggregate coefficients and column names only.
    """
    if not group_by or group_by not in df.columns:
        return None
    frame, groups, prev_i, cur_i = ordered_pairs(df, X, group_by, time_col)
    if len(prev_i) == 0:
        return {"published": False,
                "why": "no patient has two visits, so there is no "
                       "course to measure"}
    frame = frame.reset_index(drop=True)
    cols, declined = candidates(frame, groups, prev_i, cur_i, cap,
                                time_col=time_col)
    # MEASURE ON THE COLUMN SET THE SOURCE WAS MEASURED ON.
    #
    # A VAR coefficient is CONDITIONAL on the other columns in the
    # model, so two matrices fitted on different column sets are
    # not the same quantity and must not be compared entry by
    # entry. Demonstrated rather than reasoned about: on a frame
    # where `c` drives both `a` and `b`, `a->b` reads 0.2379 with
    # `c` in the model and 0.3221 with it omitted - a gap of 0.084
    # that is pure omitted-variable bias and would be read as the
    # generator losing structure. A stronger confound clears the
    # bar outright and reports a FALSE MISS.
    #
    # Same rule, and the same reason, as `compare` passing
    # `blueprint_vocab` so the pair surface is the one the run was
    # measured on.
    missing: List[str] = []
    if columns is not None:
        want = list(columns)
        missing = [c for c in want if c not in cols]
        cols = [c for c in want if c in cols]
    if len(cols) < 2:
        return {"published": False,
                "why": "fewer than two columns vary within a patient",
                "declined": declined}

    dev = _deviations(frame, groups, cols)
    usable = complete_mask(dev, prev_i, cur_i)
    pi, ci = prev_i[usable], cur_i[usable]

    # COUNTED IN PATIENTS, NEVER ROWS. One person seen two hundred
    # times must not be able to supply a published coefficient alone.
    n_pat = int(len(np.unique(groups[pi]))) if len(pi) else 0
    if n_pat < k:
        return {"published": False,
                "why": "only {} patients contribute a complete "
                       "consecutive pair; the floor is {}".format(n_pat, k),
                "declined": declined}

    need = PAIRS_PER_PARAM * len(cols) * len(cols)
    if len(pi) < need:
        return {"published": False,
                "why": "{} usable pairs against {} needed for a "
                       "{}-column matrix".format(len(pi), need, len(cols)),
                "columns": cols, "declined": declined}

    A = _fit(dev, pi, ci)
    if A is None:
        return {"published": False,
                "why": "the matrix could not be estimated",
                "columns": cols, "declined": declined}
    floor = split_floor(dev, groups, pi, ci)

    ap = arithmetic_pairs(identities)
    arith = sorted({(a, b) for a in cols for b in cols
                    if a != b and (a, b) in ap})

    return {
        "published": True,
        "columns": cols,
        "matrix": [[round(float(x), 4) for x in row] for row in A],
        "floor": ([[round(float(x), 4) for x in row] for row in floor]
                  if floor is not None else None),
        "patients": n_pat,
        "pairs": int(len(pi)),
        "pairs_before_complete_case": int(len(prev_i)),
        "declined": declined,
        "requested_missing": missing,
        "arithmetic": [list(t) for t in arith],
        "note": "entry [i][j] is the effect of columns[i] at the "
                "previous visit on columns[j] at this visit, holding "
                "the other columns' previous values fixed, on "
                "within-patient deviations",
    }


# ------------------------------------------------------------------
# tracking
# ------------------------------------------------------------------
def compare(src: Optional[Dict[str, Any]],
            gen: Optional[Dict[str, Any]],
            bar: float = BAR) -> Dict[str, Any]:
    """Did the generated table keep the source's cross-lag structure?

    Graded entry by entry on the columns BOTH sides published, with
    each entry judged against the greater of the fixed bar and twice
    the source's own measured floor - the same two-rule shape the
    shape and surface criteria use. An entry whose floor reaches the
    bar is NOT READABLE and is counted in neither bucket: a reading
    taken where two halves of the source disagree by as much as the
    thing being measured is a statement about the cohort, not about
    the synthetic data.

    OFF-DIAGONAL AND DIAGONAL ARE COUNTED APART. The off-diagonal is
    the cross-column structure nothing else in this project measures;
    the diagonal restates each column's own course, which the
    `dynamics` criterion already grades. Pooling them would let a
    generator that reproduces persistence and none of the coupling
    report a healthy number.
    """
    out: Dict[str, Any] = {"compared": 0, "tracked": 0,
                           "not_readable": 0,
                           "off_compared": 0, "off_tracked": 0,
                           "diag_compared": 0, "diag_tracked": 0,
                           "off_arithmetic": 0,
                           "carried_compared": 0, "carried_tracked": 0,
                           "misses": [], "why": None}
    if not src or not src.get("published"):
        out["why"] = (src or {}).get("why") or "no source matrix"
        return out
    if not gen or not gen.get("published"):
        out["why"] = (gen or {}).get("why") or "no generated matrix"
        return out

    sc, gc = src["columns"], gen["columns"]
    shared = [c for c in sc if c in gc]
    if len(shared) < 2:
        out["why"] = "the two tables share fewer than two columns"
        return out
    # A DIFFERENT COLUMN SET IS A DIFFERENT ESTIMAND, SAID OUT LOUD.
    # The pipeline pins the generated matrix to the source's columns
    # so this should not arise; if it does, every entry below is
    # conditioned on a different set on each side and the reader
    # needs to know before acting on a miss.
    if sc != gc:
        out["column_sets_differ"] = {
            "source_only": [c for c in sc if c not in gc],
            "generated_only": [c for c in gc if c not in sc],
            "why": "a VAR coefficient is conditional on the other "
                   "columns in the model, so entries graded across "
                   "different column sets are not the same quantity"}
    si = {c: i for i, c in enumerate(sc)}
    gi = {c: i for i, c in enumerate(gc)}
    arith = {tuple(t) for t in (src.get("arithmetic") or [])}
    S = np.array(src["matrix"], dtype=float)
    G = np.array(gen["matrix"], dtype=float)
    F = (np.array(src["floor"], dtype=float)
         if src.get("floor") is not None else None)
    # THE FLOOR IS TWO-SIDED. Grading against the SOURCE's noise
    # alone reported 4/4 tracked on a generated file whose own
    # floor was 4.4x higher (0.0827 against 0.0187) - a clean
    # number from a side that could not support a reading, which
    # is the worst kind of pass. The readability test takes
    # whichever side is noisier.
    FG = (np.array(gen["floor"], dtype=float)
          if gen.get("floor") is not None else None)
    gidx = {c: i for i, c in enumerate(gc)}

    for a in shared:
        for b in shared:
            s_v = float(S[si[a]][si[b]])
            g_v = float(G[gi[a]][gi[b]])
            fl = float(F[si[a]][si[b]]) if F is not None else 0.0
            if FG is not None:
                fl = max(fl, float(FG[gidx[a]][gidx[b]]))
            diag = (a == b)
            if fl >= bar:
                out["not_readable"] += 1
                continue
            eff = max(bar, 2.0 * fl)
            ok = abs(s_v - g_v) <= eff
            out["compared"] += 1
            out["tracked"] += int(ok)
            # ONLY THE ENTRIES THE SOURCE ACTUALLY CARRIES.
            #
            # Most of a matrix is near zero on both sides, and
            # "both near zero" counts as tracked - so the ratio is
            # flattered by the empty majority. Measured at the real
            # extract's shape, where 1 of 30 off-diagonal entries
            # holds structure: a generator that DESTROYED that one
            # coupling still read 29/30 = 97%. On the extract
            # itself it is 3 of 56, so the headline would sit near
            # 95% whatever happened to the three that matter.
            #
            # Same rule and the same reason as the pair criteria's
            # own relate floor: grade what the SOURCE relates.
            # REPORTED BESIDE the full counts, never instead of
            # them - dropping the rest would move the denominator.
            if abs(s_v) >= eff:
                out["carried_compared"] += 1
                out["carried_tracked"] += int(ok)
            if diag:
                out["diag_compared"] += 1
                out["diag_tracked"] += int(ok)
            else:
                out["off_compared"] += 1
                out["off_tracked"] += int(ok)
                # COUNTED, NOT REMOVED. An arithmetic coupling is
                # really in the data; it is just not a clinical
                # finding, and a reader deserves to know which of
                # the surviving entries are subtraction.
                if (a, b) in arith:
                    out["off_arithmetic"] += 1
            if not ok:
                out["misses"].append({
                    "from": a, "to": b, "diagonal": diag,
                    "source": round(s_v, 4), "generated": round(g_v, 4),
                    "delta": round(g_v - s_v, 4),
                    "arithmetic": bool((a, b) in arith),
                    "bar": round(eff, 4)})
    out["misses"].sort(key=lambda m: -abs(m["delta"]))
    # AND A CAPPED LIST SAYS SO. This project already fixed this
    # exact fault on the dynamics criterion - 52 properties missed
    # and 40 listed, with nothing naming the gap, so a reader
    # counting the list concluded there were forty - and it was
    # reintroduced here one commit later.
    out["misses_total"] = len(out["misses"])
    out["misses"] = out["misses"][:20]
    out["misses_shown"] = len(out["misses"])
    out["columns"] = shared
    return out
