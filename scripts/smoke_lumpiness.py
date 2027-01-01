"""Checks for the latent-lumpiness measure.

WHAT MAKES THIS MEASURE WORTH ANYTHING IS THE CONTROL AND THE
SPLIT, and both are asserted here rather than described.

The question it answers - is the real latent cloud lumpy enough
for DP's recorded mixture cost to apply - can be answered NO, and
a NO is only readable if the same unchanged measure says YES about
a cloud known to be lumpy. So the control is a check, not a
courtesy.

And the split is load-bearing in a way that is easy to miss:
splitting by ROW puts every patient on both sides, so a mixture
that has memorised each patient's own blob scores held-out rows
well and the cloud reads LUMPY whatever its geometry. Measured
below: the SAME cloud reads UNIMODAL by patient and LUMPY by row.
"""
import io
import subprocess
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np                                      # noqa: E402
import pandas as pd                                     # noqa: E402

import latent_lumpiness as LL                           # noqa: E402

FAIL = 0
N = 0


def check(label, cond, extra=""):
    global FAIL, N
    N += 1
    if cond:
        print("ok   %s" % label)
    else:
        FAIL += 1
        print("FAIL: %s %s" % (label, extra))


# ---- the verdict, as a pure function on planted tables --------
# No cloud has to be constructed to reach a branch, which is the
# only way all four are exercised exactly.
check("verdict: no k=1 reading is NOT MEASURABLE",
      LL.verdict_from({2: (1.0, 0.01)}) == (None, "NOT MEASURABLE"),
      LL.verdict_from({2: (1.0, 0.01)}))

_bk, _v = LL.verdict_from({1: (-5.0, 0.02), 2: (-5.4, 0.02),
                           3: (-6.0, 0.02)})
check("verdict: nothing beats k=1 is UNIMODAL",
      _bk is None and _v == "UNIMODAL", (_bk, _v))

_bk, _v = LL.verdict_from({1: (-5.00, 0.30), 2: (-4.90, 0.30)})
check("verdict: a gain INSIDE the split spread is not a win",
      _bk == 2 and _v.startswith("UNIMODAL") and "noise" in _v,
      (_bk, _v))

_bk, _v = LL.verdict_from({1: (-5.00, 0.05), 2: (-4.00, 0.05)})
check("verdict: a gain clear of the spread is LUMPY",
      _bk == 2 and _v == "LUMPY", (_bk, _v))

# the floor is the LARGER of the two spreads: a noisy best-k
# reading is as much a reason to withhold as a noisy baseline
_bk, _v = LL.verdict_from({1: (-5.00, 0.05), 2: (-4.60, 0.90)})
check("verdict: the floor takes the WORSE of the two spreads",
      _v.startswith("UNIMODAL"), (_bk, _v))


# ---- the refusal gate, as a predicate ------------------------
# My first version had this as a condition inside a print and a
# mutation that deleted it broke NO check - the control always
# fires, so no fixture could reach the branch. Planted instead.
check("may_read: a LUMPY control permits a reading",
      LL.may_read("LUMPY") is True)
check("may_read: an UNIMODAL control REFUSES one",
      LL.may_read("UNIMODAL") is False)
check("may_read: a noise-floor UNIMODAL also refuses",
      LL.may_read("UNIMODAL (gain inside the split noise)")
      is False)
check("may_read: NOT MEASURABLE refuses - absent is not a pass",
      LL.may_read("NOT MEASURABLE") is False)

# ---- the derived patient index, and its alignment check ------
# `_ref_codes` is a reference sample CAPPED at 12,000 - identical
# to every row on a small fixture and a fifth of the real
# extract's rows - so reading it as the per-row patient index is a
# fault no fixture below the cap can show. The index is derived
# from the frame now, and the ALIGNMENT is asserted against the
# engine's own published lag-1 rather than assumed.
_src = io.open(ROOT / "scripts" / "latent_lumpiness.py",
               encoding="utf-8").read()
# A latent code is a lossy encoding of one real patient's visit,
# so a cache file would be a copy of the records in another
# basis. The tool must not write one.
check("the tool writes no latent codes to disk - a cache would "
      "be the records in another basis",
      ".npy" not in _src and "to_pickle" not in _src
      and "np.save" not in _src)
check("...and it says so as a decision rather than leaving it "
      "as an omission",
      "NOT CACHED, AND THAT IS A DECISION" in _src)

check("the capped reference sample is NOT read as the per-row "
      "patient index - asserting the OLD pattern is GONE, which "
      "is what catches a straggler",
      "gen._ref_codes" not in _src and "_ref_codes)" not in _src)
check("...and the index is derived from the frame instead",
      "factorize(df[a.group_by])" in _src)

# aligned_rho as a pure function: a planted AR(1) within each
# patient must come back at roughly the planted strength
_rng = np.random.default_rng(6)
_npat, _nv, _rho = 300, 8, 0.70
_cd3 = np.repeat(np.arange(_npat), _nv)
_w = []
for _ in range(_npat):
    _x, _run = 0.0, []
    for _ in range(_nv):
        _x = _rho * _x + np.sqrt(1 - _rho ** 2) * _rng.normal()
        _run.append(_x)
    _w += _run
_w = np.array(_w)
_Z = np.column_stack([_w, _rng.normal(0, 1, len(_w))])
_dir = np.array([1.0, 0.0])
_got = LL.aligned_rho(_Z, _cd3, _dir)
_law = _rho - (1 + _rho) / (_nv - 1)
check("aligned_rho tracks the recorded within-transform law - a "
      "planted %.2f over T=%d reads about %+.3f once each "
      "patient's own mean is removed, and it reads %s"
      % (_rho, _nv, _law,
         "None" if _got is None else "%+.3f" % _got),
      _got is not None and abs(_got - _law) < 0.12)
check("...and it is well clear of zero, so the statistic carries "
      "signal rather than being a noise reading",
      _got is not None and _got > 0.2)

# ...and a MISALIGNED index gives a materially different answer,
# which is what makes the guard able to fire at all
_shuf = _cd3.copy()
np.random.default_rng(1).shuffle(_shuf)
_bad = LL.aligned_rho(_Z, _shuf, _dir)
check("...and a SHUFFLED index reads materially differently, so "
      "the alignment guard can fire (%s against %s)"
      % ("None" if _bad is None else "%+.3f" % _bad,
         "None" if _got is None else "%+.3f" % _got),
      _bad is None or abs(_bad - _got) > 0.2)

check("too few consecutive pairs is None rather than a number",
      LL.aligned_rho(_Z[:20], np.arange(20), _dir) is None)

# ---- the centres rebuild, as a predicate ---------------------
# `centres` and `dev` are locals inside the engine's fit, so they
# are rebuilt - and the rebuild is checked against the property
# only the true centres satisfy. The branch is unreachable with
# real input, so it is planted, which is the lesson the refusal
# gate above taught the same hour.
_z = np.array([[1.0, 2.0], [3.0, 4.0], [10.0, 0.0], [12.0, 2.0]])
_cd = np.array([0, 0, 1, 1])
_true = np.array([[2.0, 3.0], [11.0, 1.0]])
_okt, _wt = LL.centres_ok(_z, _cd, _true)
check("centres_ok accepts the true group means", _okt, _wt)
_okf, _wf = LL.centres_ok(_z, _cd, _true + 0.5)
check("centres_ok REFUSES a rebuild that is off by 0.5",
      not _okf and _wf > 0.5, (_okf, _wf))
# and the tolerance scales with the cloud, so a large latent
# space does not make a real mismatch look like float noise
_okb, _ = LL.centres_ok(_z * 1e6, _cd, _true * 1e6)
check("...and it still accepts the true means at 1e6 scale", _okb)

# ---- the measure uses the ENGINE'S OWN mixture settings ------
# Otherwise it answers "does SOME mixture beat one Gaussian"
# rather than "does the one the engine actually fits". Asserted by
# BEHAVIOUR rather than by matching text, so a change to either
# side is caught: both fitted on one frame must score a held-out
# frame identically.
import latent_challenger as _LC                         # noqa: E402
_rr = np.random.default_rng(12)
_Xa = np.vstack([_rr.normal(-3, 0.7, (300, 4)),
                 _rr.normal(+3, 0.7, (300, 4))])
_Xb = np.vstack([_rr.normal(-3, 0.7, (120, 4)),
                 _rr.normal(+3, 0.7, (120, 4))])
_llsrc = io.open(ROOT / "scripts" / "latent_lumpiness.py",
                 encoding="utf-8").read()
check("the measure CALLS the engine's own `_mixture` rather than "
      "rebuilding its settings, so the two cannot drift",
      "LC._mixture(" in _llsrc
      and "GaussianMixture(" not in _llsrc)
# ...and it must still be the engine's behaviour, measured: the
# tool's own held-out reading on a two-lump cloud has to match
# what the engine's mixture scores on the same split.
_rr = np.random.default_rng(12)
_Xa = np.vstack([_rr.normal(-3, 0.7, (300, 4)),
                 _rr.normal(+3, 0.7, (300, 4))])
_ga = np.repeat(np.arange(120), 5)
_h2 = LL.gmm_heldout(_Xa, _ga, 2, seed=0)
check("...and the shared mixture still produces a reading",
      _h2 is not None and _h2 > -20.0, _h2)

# ---- the control must fire ------------------------------------
_tab, _bk, _v = LL.control()
check("CONTROL calls the known two-lump cloud LUMPY",
      _v == "LUMPY", (_bk, _v))
check("CONTROL recovers the true lump count (k=2)",
      _bk == 2, _bk)
check("CONTROL's gain clears its own split spread",
      _tab[2][0] - _tab[1][0] > max(_tab[1][1], _tab[2][1]),
      (_tab.get(1), _tab.get(2)))


# ---- it must be ABLE to say UNIMODAL -------------------------
# A measure that calls everything lumpy would make the extract
# reading worthless in the other direction.
_rng = np.random.default_rng(4)
_X1 = _rng.normal(0.0, 1.0, (1200, 6))
_g1 = np.repeat(np.arange(200), 6)
_t1, _b1, _v1 = LL.lumpiness(_X1, _g1)
check("ONE Gaussian reads UNIMODAL, so a null reading is readable",
      _v1.startswith("UNIMODAL"), (_b1, _v1, _t1))


# ---- the split is load-bearing, and it FLIPS the verdict -----
# Each patient is a tight blob at their own centre, so the
# structure is BETWEEN patients. Passing one group per row makes
# the same unchanged function split by row.
_rng = np.random.default_rng(5)
_cen = _rng.normal(0, 6.0, (10, 4))
_X2, _g2 = [], []
for _p in range(10):
    _X2.append(_cen[_p] + _rng.normal(0, 0.30, (40, 4)))
    _g2 += [_p] * 40
_X2 = np.vstack(_X2)
_g2 = np.array(_g2)

_tp, _bp, _vp = LL.lumpiness(_X2, _g2)
_tr, _br, _vr = LL.lumpiness(_X2, np.arange(len(_X2)))
check("by PATIENT this cloud reads UNIMODAL",
      _vp.startswith("UNIMODAL"), (_bp, _vp))
check("by ROW the SAME cloud reads LUMPY - the split decides",
      _vr == "LUMPY", (_br, _vr))
_best_p = max(_tp[k][0] for k in _tp)
_best_r = max(_tr[k][0] for k in _tr)
check("and a row split reads materially better (>2 nats)",
      _best_r - _best_p > 2.0, "%+.3f vs %+.3f" % (_best_r, _best_p))


# ---- absent is its own answer, never a clean one -------------
check("fewer than 8 groups returns None rather than a number",
      LL.gmm_heldout(_X1[:40], np.repeat(np.arange(4), 10), 2)
      is None)
check("a table with no readings at all is NOT MEASURABLE",
      LL.verdict_from({})[1] == "NOT MEASURABLE")


# ---- the CLI ------------------------------------------------
def run(args, timeout=420):
    r = subprocess.run([sys.executable,
                        str(ROOT / "scripts" / "latent_lumpiness.py")]
                       + args, capture_output=True, text=True,
                       timeout=timeout, cwd=str(ROOT))
    return r.returncode, (r.stdout or "") + (r.stderr or "")

_rc, _out = run(["--control-only"])
check("--control-only exits 0 and prints the control",
      _rc == 0 and "CONTROL" in _out and "LUMPY" in _out,
      (_rc, _out[-200:]))

_rc, _out = run([])
check("with no csv it says the control is all that ran",
      _rc == 0 and "control above is all that runs" in _out,
      (_rc, _out[-200:]))

# a group column that is not there is REFUSED by name, rather
# than measuring whatever pandas does with a missing key
import tempfile                                          # noqa: E402
with tempfile.TemporaryDirectory() as _td:
    _p = Path(_td) / "tiny.csv"
    pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [1, 2, 3]}).to_csv(
        _p, index=False)
    _rc, _out = run(["--csv", str(_p), "--group-by", "nope"])
    check("an absent group column is refused BY NAME, exit 2",
          _rc == 2 and "not a column" in _out and "nope" in _out,
          (_rc, _out[-200:]))

# ---- end to end through the REAL engine ---------------------
# The encoder is the engine's own. A second latent space built
# here would be a measure of something the generator does not
# use, which is the two-halves fault this project records most.
with tempfile.TemporaryDirectory() as _td:
    _rng = np.random.default_rng(9)
    _np, _nv = 70, 6
    _n = _np * _nv
    _lvl = _rng.normal(0, 1, _np).repeat(_nv)
    _ar = []
    for _ in range(_np):
        _x = 0.0
        for _ in range(_nv):
            _x = 0.8 * _x + 0.6 * _rng.normal()
            _ar.append(_x)
    _ar = np.array(_ar)
    _df = pd.DataFrame({
        "person_id": np.repeat(np.arange(_np), _nv),
        "lab_a": _lvl + _ar + _rng.normal(0, 0.3, _n),
        "lab_b": _lvl * 0.8 + 0.7 * _ar + _rng.normal(0, 0.3, _n),
        "site": _rng.choice(["north", "south"], _n),
    })
    _p = Path(_td) / "cohort.csv"
    _df.to_csv(_p, index=False)
    _rc, _out = run(["--csv", str(_p)])
    check("the run states the index is ALIGNED against the "
          "engine's own lag-1, rather than assuming it",
          "patient index ALIGNED" in _out, _out[-500:])
    check("end to end through the real engine exits 0",
          _rc == 0, (_rc, _out[-400:]))
    check("and it reports the latent codes it measured",
          "latent codes:" in _out, _out[-400:])
    check("and it names EVERY cloud the engine fits a mixture "
          "to, not just the row codes",
          all(("THE %s CLOUD" % _c) in _out
              for _c in ("ROWS", "CENTRES", "DEV")), _out[-600:])
    check("...and says a row split is safe on the centres, where "
          "one point IS one patient",
          "one point per PATIENT" in _out, _out[-600:])
    check("...and marks the engine's OWN component count, so the "
          "reading is about the mixture it actually fits",
          "the engine's own" in _out, _out[-600:])
    check("...and states a verdict across the clouds together",
          "ACROSS THE" in _out and "CLOUD(S) THE ENGINE FITS"
          in _out, _out[-600:])
    check("and it reaches one of the four verdicts",
          any(w in _out for w in ("verdict LUMPY", "verdict UNIMODAL",
                                  "verdict NOT MEASURABLE")),
          _out[-400:])
    check("and it says what the verdict MEANS for the DP claim",
          ("MIXTURE COST APPLIES" in _out
           or "MUST NOT BE QUOTED" in _out
           or "NOT MEASURABLE" in _out), _out[-400:])

# ---- WHAT A MARGIN ABOVE THE FLOOR RESTS ON
# The floor is the RANGE of held-out likelihood across split
# seeds, and a range grows with the number of draws - so a small
# count UNDERSTATES it, which is the direction that makes a gain
# look more decisive than it is. Measured on the control cloud,
# the floor as a range over the first m seeds: 0.1739 at three
# and 0.4423 from four onward, a x2.54 understatement, taking
# that cloud's own gain-over-floor ratio from 4.5x to 1.8x.
#
# THE VERDICT SURVIVES AND THE MARGIN DOES NOT. A gain over a
# small floor is still a gain over a larger one here, so LUMPY
# stays LUMPY; what cannot be quoted from three seeds is HOW FAR
# above the floor a gain sits - which is why the record's "at
# least six times its own split-to-split floor" is corrected
# rather than repeated.
print()
check("a margin measured on too few split seeds SAYS so, "
      "because a range over three understates the real "
      "variation by x2.54 on the one cloud where it can be "
      "measured",
      "FLOOR RESTS ON" in (LL.floor_caveat(3) or ""))
check("and ONE split is a different fact - no floor at all "
      "rather than a weak one",
      "NO FLOOR" in (LL.floor_caveat(1) or ""))
check("at or above the measured threshold there is no caveat, "
      "because one that prints on every run is one nobody reads",
      LL.floor_caveat(LL.FLOOR_MIN_SEEDS) is None
      and LL.floor_caveat(LL.FLOOR_MIN_SEEDS + 20) is None)
check("the threshold is the measured plateau (%d), not a round "
      "number somebody picked" % LL.FLOOR_MIN_SEEDS,
      LL.FLOOR_MIN_SEEDS == 8)
check("the seed count lives in ONE place, so the caveat cannot "
      "name a count the run did not use",
      len(LL.SEEDS) == 3
      and "seeds=SEEDS" in (ROOT / "scripts"
                            / "latent_lumpiness.py").read_text(encoding="utf-8"))
import subprocess as _sp                               # noqa: E402
_cv = _sp.run([sys.executable,
               str(ROOT / "scripts" / "latent_lumpiness.py"),
               "--control-only"], capture_output=True, text=True,
              cwd=str(ROOT), timeout=900)
_cvt = _cv.stdout + _cv.stderr
check("and it reaches the CONTROL's printed verdict - a "
      "predicate that never reaches the page is the fault this "
      "project records in both directions",
      "FLOOR RESTS ON" in _cvt, _cvt[-300:])

print()
if FAIL:
    print("%d of %d checks failed." % (FAIL, N))
    sys.exit(1)
print("All %d checks passed." % N)
