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
    _df = pd.DataFrame({
        "person_id": np.repeat(np.arange(_np), _nv),
        "lab_a": _lvl + _rng.normal(0, 0.5, _n),
        "lab_b": _lvl * 0.8 + _rng.normal(0, 0.5, _n),
        "site": _rng.choice(["north", "south"], _n),
    })
    _p = Path(_td) / "cohort.csv"
    _df.to_csv(_p, index=False)
    _rc, _out = run(["--csv", str(_p)])
    check("end to end through the real engine exits 0",
          _rc == 0, (_rc, _out[-400:]))
    check("and it reports the latent codes it measured",
          "latent codes:" in _out and "THE REAL LATENT CLOUD" in _out,
          _out[-400:])
    check("and it reaches one of the four verdicts",
          any(w in _out for w in ("verdict LUMPY", "verdict UNIMODAL",
                                  "verdict NOT MEASURABLE")),
          _out[-400:])
    check("and it says what the verdict MEANS for the DP claim",
          ("MIXTURE COST APPLIES" in _out
           or "MUST NOT BE QUOTED" in _out
           or "NOT MEASURABLE" in _out), _out[-400:])

print()
if FAIL:
    print("%d of %d checks failed." % (FAIL, N))
    sys.exit(1)
print("All %d checks passed." % N)
