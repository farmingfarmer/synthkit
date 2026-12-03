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
      "per-column measure reads it as perfect. ASSERTED EXACTLY, "
      "because the claim in the notebook is byte-identical and a "
      "check weaker than its claim is not backing it",
      np.array_equal(np.sort(src["b"].to_numpy()),
                     np.sort(bad["b"].to_numpy())))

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

# ---------------------------------------------------------------- 9
# RED TEAM. Three faults found by attacking this module after it
# was written and green, each reproduced before being fixed.
#
# (1) A VAR COEFFICIENT IS CONDITIONAL ON THE OTHER COLUMNS, so two
# matrices fitted on different column sets are not the same
# quantity. With a shared driver omitted, one entry read 0.2379
# against 0.3221 - omitted-variable bias that would be read as the
# generator losing structure.
def confound2(n_pat=400, n_vis=10, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_pat):
        la, lb, lc, ld = rng.normal(0, 1, 4)
        a = b = c = d = 0.0
        for v in range(n_vis):
            ea, eb, ec, ed = rng.normal(0, 1, 4)
            a_n = 0.5 * a + ea
            c_n = 0.8 * a + 0.2 * c + ec      # c driven by a
            b_n = 0.3 * a + 0.7 * c + 0.1 * b + eb
            d_n = 0.5 * d + ed
            a, b, c, d = a_n, b_n, c_n, d_n
            rows.append((f"P{p:04d}", v, la + a, lb + b, lc + c, ld + d))
    return pd.DataFrame(rows, columns=["pid", "visit", "a", "b", "c", "d"])


cf2 = confound2()
_with = MV.measure(cf2, cf2[["a", "b", "c"]], "pid", "visit", k=10)
_without = MV.measure(cf2, cf2[["a", "b", "d"]], "pid", "visit", k=10)
_wi = {x: i for i, x in enumerate(_with["columns"])}
_wo = {x: i for i, x in enumerate(_without["columns"])}
_ab_with = _with["matrix"][_wi["a"]][_wi["b"]]
_ab_without = _without["matrix"][_wo["a"]][_wo["b"]]
check("omitting a shared driver MOVES a coefficient ({:.3f} vs "
      "{:.3f}) - so column sets must match or the comparison is "
      "of two different quantities".format(_ab_with, _ab_without),
      abs(_ab_with - _ab_without) > 0.05)

_pinned = MV.measure(cf2, cf2[["a", "b", "c", "d"]], "pid", "visit",
                     k=10, columns=_with["columns"])
_pi = {x: i for i, x in enumerate(_pinned["columns"])}
check("...and pinning the column set makes them the SAME estimand "
      "again ({:.4f})".format(_pinned["matrix"][_pi["a"]][_pi["b"]]),
      _pinned["columns"] == _with["columns"]
      and abs(_pinned["matrix"][_pi["a"]][_pi["b"]] - _ab_with) < 1e-9)

_short = MV.measure(cf2, cf2[["a", "b"]], "pid", "visit", k=10,
                    columns=_with["columns"])
check("a pinned column that cannot be supplied is NAMED, not "
      "silently dropped", _short.get("requested_missing") == ["c"])
check("...and compare FLAGS a surviving mismatch rather than "
      "grading across it",
      bool(MV.compare(_with, _short).get("column_sets_differ")))

# (2) THE FLOOR WAS ONE-SIDED. A generated file 4.4x noisier than
# the source graded 4/4 tracked against the SOURCE's floor alone.
_big = panel(n_pat=600, seed=1)
_tiny = panel(n_pat=25, seed=2)
_B = mat(_big)
_T = mat(_tiny)
_cmp_f = MV.compare(_B, _T)
# THE FIXTURE SIZE IS SEARCHED, NOT CHOSEN. Readability is decided
# PER ENTRY, so a generated mean floor under the bar changes no
# verdict and the check passes without exercising anything - the
# first version did exactly that and reported (9,0) against (9,0).
# Swept over generated cohorts: 25 patients reads a max floor of
# 0.148 on one seed and 0.153 on the next, either side of the bar,
# which is the seed-dependent-fixture fault this project records.
# 20 patients reaches it on both.
_T20 = panel(n_pat=20, seed=2)
_T20m = mat(_T20)
_blind = dict(_T20m)
_blind["floor"] = None
_with_gf = MV.compare(_B, _T20m)
_without_gf = MV.compare(_B, _blind)
check("the generated side's own floor is CONSULTED - its max floor "
      "is {:.3f} against the source's {:.3f}, and ignoring it would "
      "grade {} entries that nobody can judge".format(
          float(np.max(_T20m["floor"])), float(np.max(_B["floor"])),
          _with_gf["not_readable"] - _without_gf["not_readable"]),
      _with_gf["not_readable"] > _without_gf["not_readable"])

# (3) A CAPPED LIST MUST SAY SO. This project fixed exactly this
# on the dynamics criterion and it was reintroduced here.
check("the miss list records its TRUE total beside what it shows",
      "misses_total" in _cmp_f and "misses_shown" in _cmp_f
      and _cmp_f["misses_shown"] <= _cmp_f["misses_total"])

# ---------------------------------------------------------------- 10
# THE GATE MUST NOT SILENTLY DROP A FIELD. It copies a FIXED key
# list out of the comparison, so a field added to `compare` and
# not to that list never reaches the page a reader sees - which is
# the value-wired-to-nothing fault, and the red-team pass found
# four fields in exactly that state.
import re as _re                                       # noqa: E402
_gsrc = (ROOT / "synthkit" / "gate.py").read_text(encoding="utf-8")
_m = _re.search(r'"cross_lag": dict' + r'\(\s*' + r'\(k, _cl\.get'
                + r'\(k\)\) for k in ' + r'\(([^)]*)\)',
                _gsrc, _re.S)
_carried = set(_re.findall(r'"([a-z_]+)"', _m.group(1))) if _m else set()
_produced = {k for k in MV.compare(r, mat(good)).keys()}
check("every field the comparison produces is carried through the "
      "gate - missing: {}".format(sorted(_produced - _carried) or "none"),
      _m is not None and not (_produced - _carried))

# ---------------------------------------------------------------- 11
# THE RATIO IS FLATTERED BY THE EMPTY MAJORITY.
#
# Most of a matrix is near zero on BOTH sides, and "both near
# zero" counts as tracked. Measured at the real extract's shape -
# one real coupling among thirty off-diagonal entries - a
# generator that DESTROYED that coupling still read 29/30 = 97%.
# On the extract itself it is three of fifty-six, so the headline
# would sit near 95% whatever happened to the three that matter.
def sparse_panel(n_pat=400, n_vis=10, seed=1, keep=True):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_pat):
        lv = rng.normal(0, 1, 6)
        x = [0.0] * 6
        for v in range(n_vis):
            e = rng.normal(0, 1, 6)
            nx = [0.0] * 6
            nx[0] = 0.4 * x[0] + e[0]
            nx[1] = (0.7 * x[0] if keep else 0.0) + 0.1 * x[1] + e[1]
            for j in range(2, 6):
                nx[j] = 0.3 * x[j] + e[j]
            x = nx
            rows.append(tuple([f"P{p:04d}", v]
                              + [lv[j] + x[j] for j in range(6)]))
    return pd.DataFrame(
        rows, columns=["pid", "visit"] + [f"c{j}" for j in range(6)])


_sc = [f"c{j}" for j in range(6)]
_ssrc = sparse_panel(seed=1, keep=True)
_S6 = MV.measure(_ssrc, _ssrc[_sc], "pid", "visit", k=10)
_gone = sparse_panel(seed=1, keep=False)
_G6 = MV.measure(_gone, _gone[_sc], "pid", "visit", k=10,
                 columns=_S6["columns"])
_r6 = MV.compare(_S6, _G6)
check("a generator that destroyed the ONLY real coupling still "
      "reads {}/{} on the full off-diagonal - the empty majority "
      "flatters it".format(_r6["off_tracked"], _r6["off_compared"]),
      _r6["off_tracked"] / max(_r6["off_compared"], 1) > 0.90)
# ASSERTED ON THE DISCRIMINATION, not merely on "some entry
# missed". With the gate removed the subset becomes every entry
# and `tracked < compared` is STILL true, so that weaker form
# passed the mutation - the property is that the two ratios
# SEPARATE, and that the subset is small.
_full_pct = _r6["off_tracked"] / max(_r6["off_compared"], 1)
_car_pct = _r6["carried_tracked"] / max(_r6["carried_compared"], 1)
check("...and the CARRIED subset catches it: {}/{} = {:.0%} "
      "against the full {:.0%}, on a subset {}x smaller".format(
          _r6["carried_tracked"], _r6["carried_compared"], _car_pct,
          _full_pct, round(_r6["off_compared"]
                           / max(_r6["carried_compared"], 1))),
      _r6["carried_compared"] > 0
      and _car_pct <= 0.6 and _full_pct > 0.9
      and _r6["carried_compared"] * 3 < _r6["off_compared"])
_keptg = sparse_panel(seed=99, keep=True)
_GK = MV.measure(_keptg, _keptg[_sc], "pid", "visit", k=10,
                 columns=_S6["columns"])
_rk = MV.compare(_S6, _GK)
check("...while a faithful draw is FULL MARKS on the carried "
      "subset ({}/{}), so the subset is not simply strict".format(
          _rk["carried_tracked"], _rk["carried_compared"]),
      _rk["carried_compared"] > 0
      and _rk["carried_tracked"] == _rk["carried_compared"])
check("the full counts are still reported beside it - dropping "
      "them would move the denominator",
      _r6["off_compared"] > _r6["carried_compared"])

print()
if FAIL:
    print("{} of {} checks failed.".format(FAIL, PASS + FAIL))
    sys.exit(1)
print("All {} checks passed.".format(PASS))
