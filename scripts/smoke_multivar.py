"""Smoke: how SEVERAL columns move together across a patient's visits.

WHY THIS EXISTS. Every criterion the gate carried graded either one
column's own course (`dynamics tracked`) or two columns WITHIN one
visit (the pair criteria). A relationship that acts only ACROSS
visits was invisible to all of them, and `generate`'s own report said
so: "a lagged cross-column effect is carried only if a lag feature
was present at discovery".

The control arm is the whole argument. Shuffling one column WITHIN
each patient leaves its marginal byte-identical and destroys the
coupling; the shuffled file passes `dynamics tracked`, passes
`close`, and the gate reads MET, while the cross-lag coefficient
goes from about 0.52 to about 0.01.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from synthkit import multivar as MV          # noqa: E402
from synthkit import dynamics as DY          # noqa: E402

PASS = FAIL = 0


def check(label, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("ok  {:2d}  {}".format(PASS + FAIL, label))
    else:
        FAIL += 1
        print("FAIL: {}".format(label))


def panel(n_pat=260, n_vis=10, seed=1, beta=0.6, rho=0.4,
          counter=False, flat=False):
    """A panel with a PLANTED cross-lagged effect: a at the previous
    visit drives b at this one, and nothing drives a or c."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_pat):
        la, lb, lc = rng.normal(0, 1, 3)
        a = b = c = 0.0
        for v in range(n_vis):
            ea, eb, ec = rng.normal(0, 1, 3)
            a_n = rho * a + ea
            b_n = beta * a + 0.1 * b + eb
            c_n = 0.2 * c + ec
            a, b, c = a_n, b_n, c_n
            row = [f"P{p:04d}", v, la + a, lb + b, lc + c]
            if counter:
                row.append(v + 1)
            if flat:
                row.append(la)          # constant within a patient
            rows.append(tuple(row))
    cols = ["pid", "visit", "a", "b", "c"]
    if counter:
        cols.append("seq")
    if flat:
        cols.append("level")
    return pd.DataFrame(rows, columns=cols)


def mat(df, cols=("a", "b", "c"), **kw):
    return MV.measure(df, df[list(cols)], "pid", "visit", **kw)


# ---------------------------------------------------------------- 1
src = panel(seed=1)
r = mat(src)
check("a panel with a planted cross-lagged effect PUBLISHES a matrix",
      r and r.get("published"))
ci = {c: i for i, c in enumerate(r["columns"])}
A = np.array(r["matrix"])
ab = A[ci["a"]][ci["b"]]
check("the planted a->b effect is RECOVERED (standardizes to about "
      "0.53; read {:.3f})".format(ab), 0.40 <= ab <= 0.66)

# THE MEASUREMENT EARNS ITS PLACE ONLY IF NOTHING ELSE SEES IT.
same_visit = abs(float(src[["a", "b"]].corr().iloc[0, 1]))
check("...and the SAME-VISIT correlation is near zero ({:.3f}), so "
      "the pair criteria are blind to it".format(same_visit),
      same_visit < 0.20)

# DIRECTION IS THE CONTENT. b does not drive a.
ba = A[ci["b"]][ci["a"]]
check("the matrix is DIRECTED - b->a reads near zero ({:.3f}) where "
      "a->b reads {:.3f}".format(ba, ab), abs(ba) < 0.20)

check("an unrelated column couples to nothing",
      abs(A[ci["c"]][ci["a"]]) < 0.2 and abs(A[ci["c"]][ci["b"]]) < 0.2)

# ---------------------------------------------------------------- 2
# THE CONTROL ARM.
good = panel(seed=77)
bad = src.copy()
bad["b"] = bad.groupby("pid")["b"].transform(
    lambda s: s.sample(frac=1, random_state=5).to_numpy())
check("the destroyed arm's marginal is IDENTICAL - so every "
      "per-column measure reads it as perfect",
      np.allclose(sorted(src["b"]), sorted(bad["b"])))

g_ok = MV.compare(r, mat(good))
g_bad = MV.compare(r, mat(bad))
check("a faithful independent draw TRACKS on every off-diagonal "
      "entry ({}/{})".format(g_ok["off_tracked"], g_ok["off_compared"]),
      g_ok["off_compared"] > 0
      and g_ok["off_tracked"] == g_ok["off_compared"])
check("the destroyed arm does NOT ({}/{})".format(
      g_bad["off_tracked"], g_bad["off_compared"]),
      g_bad["off_tracked"] < g_bad["off_compared"])
_m = g_bad["misses"][0] if g_bad["misses"] else {}
check("...and the miss NAMES the destroyed pair, a->b",
      _m.get("from") == "a" and _m.get("to") == "b")

# ---------------------------------------------------------------- 3
# WHAT MUST NOT ENTER THE MATRIX.
rc = mat(panel(seed=1, counter=True), cols=("a", "b", "c", "seq"))
check("a within-patient COUNTER is excluded - detected by its "
      "arithmetic step, not by being called visit_number",
      "seq" not in rc["columns"]
      and any(d["column"] == "seq" for d in rc["declined"]))
check("the TIME AXIS is excluded by name",
      any(d["column"] == "visit" and "axis" in d["why"]
          for d in MV.measure(panel(seed=1),
                              panel(seed=1)[["a", "b", "visit"]],
                              "pid", "visit")["declined"]))
rf = mat(panel(seed=1, flat=True), cols=("a", "b", "c", "level"))
check("a PATIENT-LEVEL column is excluded - it has no course, so "
      "its deviations are all zero",
      "level" not in rf["columns"])

# ---------------------------------------------------------------- 4
# PRIVACY AND POWER - refusals, with reasons.
thin = panel(n_pat=6, n_vis=10, seed=2)
rt = mat(thin, k=10)
check("fewer than k PATIENTS publishes NOTHING, and says why",
      rt and not rt["published"] and "patients" in (rt.get("why") or ""))
check("...counted in PATIENTS, never rows - 6 patients x 10 visits "
      "is 54 pairs and still refused",
      rt and not rt["published"])

short = panel(n_pat=40, n_vis=2, seed=3)
rs = mat(short, k=10)
check("a matrix with too few pairs per coefficient is REFUSED "
      "rather than fitted to noise",
      rs and (not rs["published"]
              or rs.get("pairs", 0) >= MV.PAIRS_PER_PARAM
              * len(rs.get("columns") or []) ** 2))

flat_df = panel(n_pat=200, n_vis=1, seed=4)
rx = mat(flat_df, k=10)
check("CROSS-SECTIONAL data publishes nothing and names the reason "
      "rather than returning zeros",
      rx and not rx["published"] and "two visits" in (rx.get("why") or ""))

# NO PER-PATIENT ANYTHING TRAVELS.
import json as _json                                   # noqa: E402
blob = _json.dumps(r)
check("the record carries aggregates and column names only - no "
      "per-patient or per-row array",
      "P0000" not in blob and "residual" not in blob
      and all(not isinstance(v, list) or len(v) <= len(r["columns"]) + 1
              for v in r.values() if isinstance(v, list)))

# ---------------------------------------------------------------- 5
# THE NOISE FLOOR.
f_small = mat(panel(n_pat=60, seed=6))["floor"]
f_big = mat(panel(n_pat=400, seed=6))["floor"]
check("the floor FALLS as more patients are measured - it is "
      "sampling noise, not a constant ({:.3f} -> {:.3f})".format(
          float(np.mean(f_small)), float(np.mean(f_big))),
      float(np.mean(f_big)) < float(np.mean(f_small)))
check("...and the planted effect stands well clear of it",
      ab > 4 * float(np.mean(f_big)))

# AN ENTRY NOBODY CAN JUDGE IS NEITHER TRACKED NOR MISSED.
noisy = dict(r)
noisy["floor"] = [[9.0] * len(r["columns"]) for _ in r["columns"]]
rn = MV.compare(noisy, mat(good))
check("an entry whose own floor reaches the bar is NOT READABLE and "
      "counted in neither bucket",
      rn["not_readable"] == len(r["columns"]) ** 2
      and rn["compared"] == 0)

# ---------------------------------------------------------------- 6
# ABSENT IS NOT ZERO.
old = MV.compare(None, mat(good))
check("an older blueprint with no matrix reports a REASON rather "
      "than a clean zero",
      old["compared"] == 0 and old["why"])

# THE DIAGONAL IS NOT within_lag1 - the file says so and the
# numbers must keep saying so, or the docstring is a comment about
# code that changed.
dyn = DY.measure(src, src[["a", "b", "c"]], "pid", "visit")
diag_a = A[ci["a"]][ci["a"]]
check("the diagonal is the DEMEANED conditional coefficient and "
      "sits BELOW within_lag1 ({:.3f} < {:.3f}), which is the "
      "within-transform bias the module documents".format(
          diag_a, dyn["a"]["within_lag1"]),
      diag_a < dyn["a"]["within_lag1"] + 0.05)

# ---------------------------------------------------------------- 7
# WHY IT MUST BE A JOINT SOLVE AND NOT PAIR READINGS.
#
# One driver, two followers: a at the previous visit drives BOTH b
# and c at this one, and b and c have no relationship to each other
# at all. A pairwise lag reading of b -> c then sees a coupling that
# is not there, because both sides carry a's influence. Holding
# every other column's previous value fixed is the only thing that
# separates them, and that is what "more than two at once" buys.
def confound(n_pat=320, n_vis=10, seed=11):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_pat):
        la, lb, lc = rng.normal(0, 1, 3)
        a = b = c = 0.0
        for v in range(n_vis):
            ea, eb, ec = rng.normal(0, 1, 3)
            # THE DRIVER MUST BE PERSISTENT or the confound is not
            # reachable: the spurious b->c path runs through
            # corr(a_(t-2), a_(t-1)), so at rho 0.4 the pairwise
            # reading is only 0.078 and the fixture cannot exercise
            # the thing the check is about. At 0.8 it is ~0.4.
            a_n = 0.8 * a + ea
            b_n = 0.7 * a + eb          # a drives b
            c_n = 0.7 * a + ec          # a drives c, NOT b
            a, b, c = a_n, b_n, c_n
            rows.append((f"P{p:04d}", v, la + a, lb + b, lc + c))
    return pd.DataFrame(rows, columns=["pid", "visit", "a", "b", "c"])


cf = confound()
rc2 = mat(cf)
ci2 = {c: i for i, c in enumerate(rc2["columns"])}
A2 = np.array(rc2["matrix"])
check("with one driver and two followers, BOTH planted effects are "
      "recovered (a->b {:.3f}, a->c {:.3f})".format(
          A2[ci2["a"]][ci2["b"]], A2[ci2["a"]][ci2["c"]]),
      A2[ci2["a"]][ci2["b"]] > 0.35 and A2[ci2["a"]][ci2["c"]] > 0.35)

# the naive PAIRWISE reading, which is what measuring two at a time
# would give - computed here so the contrast is measured, not argued
_f, _g, _pi, _ci_ = DY.ordered_pairs(cf, cf[["a", "b", "c"]], "pid",
                                     "visit")
_dev = MV._deviations(_f.reset_index(drop=True), _g, ["a", "b", "c"])
_pair_bc = float(np.corrcoef(_dev[_pi][:, 1], _dev[_ci_][:, 2])[0, 1])
_joint_bc = A2[ci2["b"]][ci2["c"]]
check("a PAIRWISE b->c reading sees a coupling that is not there "
      "({:.3f}) where the JOINT solve correctly reads near zero "
      "({:.3f})".format(_pair_bc, _joint_bc),
      abs(_pair_bc) > 0.12 and abs(_joint_bc) < 0.12)

check("...so the matrix spans more than two columns at once - this "
      "run holds {} of a {}-column cap".format(
          len(rc2["columns"]), MV.MAX_VARS),
      len(rc2["columns"]) >= 3 and MV.MAX_VARS > 2)

# ---------------------------------------------------------------- 8
# AN ARITHMETIC COUPLING IS FLAGGED, NOT DROPPED.
#
# The first reading on the real extract put
# `visit_end_date -> age_at_visit` at +0.330 on top of the list -
# and the age IS the visit date minus the year of birth, an identity
# the contract already publishes. The coupling is really there; it
# is a subtraction rather than a clinical finding, and a reader who
# chases it is chasing arithmetic.
_ids = [{"child": "b", "parents": ["a", "c"]}]
r_ar = MV.measure(src, src[["a", "b", "c"]], "pid", "visit", k=10,
                  identities=_ids)
_pairs = {tuple(t) for t in (r_ar.get("arithmetic") or [])}
check("a pair bound by a published arithmetic identity is FLAGGED "
      "in the record", ("a", "b") in _pairs and ("b", "a") in _pairs)
check("...and an unrelated pair is NOT flagged",
      ("a", "c") not in _pairs)
check("...and the matrix is UNCHANGED by the flag - counted, not "
      "removed, because dropping it would move the denominator",
      r_ar["matrix"] == r["matrix"])
_cmp_ar = MV.compare(r_ar, mat(good))
check("the comparison reports how many SURVIVING cross-column "
      "entries are arithmetic ({} of {})".format(
          _cmp_ar["off_arithmetic"], _cmp_ar["off_compared"]),
      _cmp_ar["off_arithmetic"] >= 1
      and _cmp_ar["off_arithmetic"] <= _cmp_ar["off_compared"])
check("...and a run with no identities reports zero rather than "
      "the key being absent",
      MV.compare(r, mat(good))["off_arithmetic"] == 0)

print()
if FAIL:
    print("{} of {} checks failed.".format(FAIL, PASS + FAIL))
    sys.exit(1)
print("All {} checks passed.".format(PASS))
