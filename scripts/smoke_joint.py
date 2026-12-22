"""The residual a cycle leaves behind.

WHAT THIS GUARDS, and why each check exists rather than the
obvious one beside it.

`_order` trims edges until a cycle can be sampled, and the
refinement sweep puts the trimmed parents back by re-ranking each
cyclic column onto its own marginal draw. The ordering it ranks
on is `mean + systematic + shrink * noise`, and `noise` is that
column's OWN INDEPENDENT draw - so a trimmed edge's dependence is
discarded rather than weakened. `--joint-residual` permutes that
residual to follow a joint draw of the rank structure
`blueprint.correlations` already publishes.

Measured on an extract-shaped fixture (61,121 rows, 800 patients,
86 columns, a planted ring of eight), paired, three seeds, the
DENOMINATOR UNMOVED at 76 curves and 22 surfaces:

    seed        shapes tracked      surfaces      close
    11            44 -> 54          13 -> 14     33 -> 33
    37            45 -> 56          13 -> 15     33 -> 32
    20260731      44 -> 56          13 -> 14     33 -> 33

Ten to twelve curves on every seed, on the criterion the engine
fails, for one close pair on one seed of three. INVERTED stays
zero on all six arms.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from synthkit import joint as J

FAIL = []


OK = []


def check(name, ok, detail=""):
    if ok:
        OK.append(name)
        print("  ok   {}".format(name))
    else:
        print("FAIL: {} {}".format(name, detail))
        FAIL.append(name)


def bp_with(pairs, cols):
    return {"correlations": [{"a": a, "b": b, "spearman": r}
                             for a, b, r in pairs],
            "columns": {c: {} for c in cols}}


print("-- target_matrix reads the published pairs --")
cols = ["a", "b", "c"]
C = J.target_matrix(bp_with([("a", "b", 0.8), ("b", "c", -0.4)], cols), cols)
check("symmetric with a unit diagonal",
      np.allclose(C, C.T) and np.allclose(np.diag(C), 1.0))
check("a published pair reaches the matrix",
      abs(C[0][1] - 0.8) < 1e-9 and abs(C[1][2] + 0.4) < 1e-9,
      "got {} {}".format(C[0][1], C[1][2]))
# A PAIR THE CONTRACT DOES NOT PUBLISH READS ZERO. The source
# relates it below the gate's own 0.1 floor; inventing a number
# there would manufacture structure the evidence does not carry.
check("an unpublished pair reads ZERO, not a guess",
      C[0][2] == 0.0, "got {}".format(C[0][2]))
# A column the contract names but this matrix does not cover must
# not shift the others - the wrong-key fault wears exactly this shape.
C2 = J.target_matrix(bp_with([("a", "b", 0.8), ("x", "y", 0.9)], cols), cols)
check("a pair over columns outside `cols` is ignored",
      abs(C2[0][1] - 0.8) < 1e-9 and C2[0][2] == 0.0)

print("-- the field is marginally standard normal --")
counts = np.array([7] * 300)
F = J.residual_field(cols, C, counts, [0.0, 0.0, 0.0], seed=3)
check("one column per name, one row per visit",
      F.shape == (2100, 3), "shape {}".format(F.shape))
check("every column is standard normal",
      all(abs(F[:, j].mean()) < 0.1 and abs(F[:, j].std() - 1.0) < 0.1
          for j in range(3)),
      "means {}".format([round(float(F[:, j].mean()), 3) for j in range(3)]))
# THE WHOLE POINT: the field must CARRY the published structure.
# A field that is merely normal in each column and independent
# across them is the thing the engine already had.
r_ab = float(np.corrcoef(F[:, 0], F[:, 1])[0][1])
check("the field reproduces a published pair",
      abs(r_ab - 0.8) < 0.08, "asked 0.8, carried {:.3f}".format(r_ab))
r_ac = float(np.corrcoef(F[:, 0], F[:, 2])[0][1])
check("an unpublished pair stays near zero in the field",
      abs(r_ac) < 0.1, "got {:.3f}".format(r_ac))

print("-- the icc split puts structure where the contract says --")
# A patient-level column's field must be CONSTANT down a patient's
# rows, and a visit-level one must not be. A single row-level field
# would put a cyclic column's whole dependence inside the visit.
Fp = J.residual_field(["p"], np.eye(1), counts, [0.98], seed=5)
Fv = J.residual_field(["v"], np.eye(1), counts, [0.0], seed=5)
code = np.repeat(np.arange(len(counts)), counts)
spread = lambda A: float(np.mean([A[code == i, 0].std()
                                  for i in range(len(counts))]))
check("icc 0.98 is nearly constant within a patient",
      spread(Fp) < 0.25, "within-patient sd {:.3f}".format(spread(Fp)))
check("icc 0 varies within a patient",
      spread(Fv) > 0.8, "within-patient sd {:.3f}".format(spread(Fv)))

print("-- a non-PSD matrix is repaired and REPORTED --")
# Assembled from independently measured pairs, the matrix need not
# be PSD and a Cholesky factor would not exist. Repairing in
# silence would hide how far the contract's own pairs are from
# jointly possible.
bad = np.array([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]])
check("the impossible matrix really is non-PSD",
      float(np.linalg.eigvalsh(bad).min()) < 0,
      "min eigenvalue {:.3f}".format(float(np.linalg.eigvalsh(bad).min())))
rep = {}
J.residual_field(cols, bad, counts, [0.0] * 3, seed=1, report=rep)
check("the repair is reported, not silent",
      rep.get("joint_residual", {}).get("psd_repair_max", 0) > 0,
      "report {}".format(rep.get("joint_residual")))

print("-- reorder_to is a PERMUTATION --")
# THE WHOLE SAFETY ARGUMENT. `_apply_numeric` computes its shrink
# against the draw's own spread and the sweep places
# `np.sort(draw[ok])`; a permutation cannot move either, so the
# published marginal is safe by construction rather than by care.
v = np.random.RandomState(0).standard_normal(500) * 3 + 7
f = np.random.RandomState(1).standard_normal(500)
out = J.reorder_to(v, f)
check("the multiset is identical",
      np.array_equal(np.sort(v), np.sort(out)))
check("the order now follows the field",
      float(np.corrcoef(np.argsort(np.argsort(out)),
                        np.argsort(np.argsort(f)))[0][1]) > 0.99)
check("it actually moved something",
      not np.array_equal(v, out))
nanv = v.copy()
nanv[:50] = np.nan
outn = J.reorder_to(nanv, f)
check("a row with no draw keeps its place",
      bool(np.all(np.isnan(outn[:50]))),
      "non-finite rows moved")
check("the finite multiset is still identical",
      np.array_equal(np.sort(nanv[~np.isnan(nanv)]),
                     np.sort(outn[~np.isnan(outn)])))

print("-- the refuted alternative stays recorded --")
# A capability wired to nothing is this project's most-recorded
# fault, so the blend was DELETED - and the measurement that
# refuted it is kept where the code was, or the next person builds
# it again.
src = open(os.path.join(os.path.dirname(J.__file__), "joint.py")).read()
check("the blended ordering is gone from the module",
      "def blend_order" not in src)
check("its refutation is recorded with the numbers",
      "REFUTED" in src and "1.151" in src and "13/16" in src)
gsrc = open(os.path.join(os.path.dirname(J.__file__),
                         "generate.py")).read()
check("generate carries no reference to the deleted blend",
      "blend_order" not in gsrc and "_jr_w" not in gsrc)

print("-- the dial is off, and its off position is exact --")
check("JOINT_RESIDUAL defaults to False",
      "\nJOINT_RESIDUAL = False\n" in gsrc)
check("a run records what the sampler was holding",
      '"joint_residual"' in open(
          os.path.join(os.path.dirname(J.__file__),
                       "pipeline.py")).read())

print("-- END TO END: the flag reaches generate and changes the draw --")
# THE CHECKS ABOVE TEST THE MODULE AND THE TEXT. A mutation that
# severs the WIRING - `_jfield = None` inside the sweep - breaks
# none of them, which is indistinguishable from a check that
# cannot fail. This arm is the one that bites.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smoke_cycles as RING
from synthkit.generate import generate

bp = RING.ring()
# `correlations` is what the field is assembled FROM, and a ring
# blueprint carries none, so a run over it would draw an identity
# field and change nothing - green about a condition the fixture
# does not contain.
cs = RING.COLS
bp["correlations"] = [{"a": cs[i], "b": cs[(i + 1) % len(cs)],
                       "spearman": 0.6} for i in range(len(cs))]
rep_off, rep_on = {}, {}
g_off = generate(bp, seed=7, report=rep_off, joint_residual=False)
g_on = generate(bp, seed=7, report=rep_on, joint_residual=True)
check("the off arm records no joint field",
      "joint_residual" not in rep_off)
check("the on arm records the field it drew",
      int((rep_on.get("joint_residual") or {}).get("rows") or 0) > 0,
      "report {}".format(rep_on.get("joint_residual")))
check("the field covers the ring's columns",
      len((rep_on.get("joint_residual") or {}).get("columns") or []) >= 2,
      "columns {}".format((rep_on.get("joint_residual") or {}).get("columns")))
moved = [c for c in cs
         if not np.array_equal(np.asarray(g_off[c], dtype=float),
                               np.asarray(g_on[c], dtype=float))]
check("the flag CHANGES the output - the wiring is live",
      len(moved) >= 2, "columns moved: {}".format(moved))
# AND THE MARGINAL IS SAFE, asserted on the written columns rather
# than argued from the permutation.
same = [c for c in cs
        if np.array_equal(np.sort(np.asarray(g_off[c], dtype=float)),
                          np.sort(np.asarray(g_on[c], dtype=float)))]
check("every ring column keeps its exact multiset",
      len(same) == len(cs),
      "kept {} of {}".format(len(same), len(cs)))
# ACYCLIC IS UNTOUCHED: the sweep only runs on cyclic columns, so a
# chain must be BYTE-IDENTICAL with the flag on. A change that
# acted everywhere would be a sampler rewrite wearing a dial.
ch = RING.chain()
ch["correlations"] = [{"a": "a", "b": "b", "spearman": 0.6},
                      {"a": "c", "b": "d", "spearman": 0.5}]
c_off = generate(ch, seed=7, joint_residual=False)
c_on = generate(ch, seed=7, joint_residual=True)
check("an acyclic blueprint is BYTE-IDENTICAL with the flag on",
      all(np.array_equal(np.asarray(c_off[c], dtype=float),
                         np.asarray(c_on[c], dtype=float))
          for c in ["a", "b", "c", "d"]))


# THE FIELD CANNOT CARRY A PAIR WHOSE TWO COLUMNS HAVE DIFFERENT
# icc, AND THAT IS A CEILING RATHER THAN A BUG - pinned here as a
# CHARACTERIZATION TEST so whoever removes it has to come back and
# rewrite this block.
#
# `residual_field` builds each column as
#     sqrt(i_j) B_j + sqrt(1 - i_j) W_j
# with B drawn once per PATIENT and W per row, and both passed
# through the same Cholesky factor. So the cross-covariance picks
# up a factor the diagonal does not:
#
#     Cov(F_j, F_k) = [ sqrt(i_j i_k)
#                     + sqrt((1-i_j)(1-i_k)) ] * C_jk
#
# which is exactly 1 when the two iccs are EQUAL and below it
# otherwise. The diagonal is unaffected (j = k gives i + 1 - i = 1),
# which is why every column stays marginally standard normal and
# the pass is still safe to use as an ordering - the loss is in the
# PAIR the field was assembled to carry.
#
# Measured against the closed form, 4,000 patients x 8 visits,
# three seeds, asking +0.6:
#
#     icc_a  icc_b   factor   achieved   target x factor
#      0.50   0.50    1.000     +0.592        +0.600
#      0.90   0.90    1.000     +0.587        +0.600
#      0.90   0.10    0.600     +0.354        +0.360
#      0.98   0.00    0.141     +0.084        +0.085
#      0.70   0.30    0.917     +0.542        +0.550
#      0.80   0.20    0.800     +0.473        +0.480
#
# AND IT DOES NOT BITE ON THE REAL EXTRACT, which is why nothing is
# built for it. Of the 12 published pairs whose BOTH members are
# cyclic numeric on a run of `phase2_800/tidy_visits.csv`, the
# median factor is 1.00, the best is 1.00 and the worst is 0.85 -
# ONE pair under 0.90. The cyclic columns' iccs are close enough
# that the ceiling is inert there. A compensation would be a fix
# for a gap this cohort does not have.
_cnt = np.full(4000, 8, dtype=int)
_T = 0.6
_C = np.array([[1.0, _T], [_T, 1.0]])


def _achieved(ia, ib):
    got = []
    for sd in (1, 2, 3):
        F = J.residual_field(["a", "b"], _C, _cnt, [ia, ib], sd)
        got.append(float(np.corrcoef(F[:, 0], F[:, 1])[0, 1]))
    return float(np.mean(got))


def _factor(ia, ib):
    return float(np.sqrt(ia * ib) + np.sqrt((1 - ia) * (1 - ib)))


check("equal iccs carry the published pair in full",
      abs(_achieved(0.9, 0.9) - _T) < 0.03,
      "achieved {:+.3f} against {:+.3f}".format(
          _achieved(0.9, 0.9), _T))
# THE LAW, not merely the direction. A check that only asserted
# "unequal is lower" would pass on any attenuation at all and so
# could not tell this ceiling from a different one.
_cells = [(0.9, 0.1), (0.98, 0.0), (0.7, 0.3), (0.8, 0.2)]
_err = max(abs(_achieved(ia, ib) - _T * _factor(ia, ib))
           for ia, ib in _cells)
check("and an unequal pair is attenuated by EXACTLY "
      "sqrt(i.i') + sqrt((1-i)(1-i')) - the closed form, not just "
      "a direction",
      _err < 0.02, "worst departure from the law {:.4f}".format(_err))
check("the attenuation is real and large at the extreme - 0.98 "
      "against 0.00 delivers about a seventh of the ask, so this "
      "block is pinning a CEILING rather than rounding",
      _achieved(0.98, 0.0) < 0.2 * _T,
      "achieved {:+.3f} against an asked {:+.3f}".format(
          _achieved(0.98, 0.0), _T))
# AND THE MARGINAL IS UNHARMED BY IT, which is what keeps the pass
# usable as an ordering: the diagonal term is i + (1 - i) = 1.
_Fx = J.residual_field(["a", "b"], _C, _cnt, [0.98, 0.0], 1)
check("every column stays marginally standard normal whatever the "
      "iccs are, so the loss is in the PAIR and not in the column",
      all(abs(float(_Fx[:, i].std()) - 1.0) < 0.05 for i in (0, 1)),
      "sd {:.3f} {:.3f}".format(float(_Fx[:, 0].std()),
                                float(_Fx[:, 1].std())))


# THE MARGINAL CLAIM IS EXACT PER VISIT AND PER PATIENT, NOT PER
# ROW - and the difference is the same patient/row distinction this
# project applies to k.
#
# The pass permutes a cyclic column's residual, so the pool
# `_apply_numeric` places is `np.sort(draw[ok])` either way and a
# VISIT-level column's row multiset cannot move. A PATIENT-level
# column is one value per person repeated down their rows, and
# people have different visit counts - so moving values between
# people preserves the PATIENT-weighted multiset exactly and moves
# the ROW-weighted one.
#
# Measured on an extract-shaped fixture, 28 permuted columns:
# 27 keep their row multiset exactly and the one that moves is
# `year_of_birth`, the only patient-level column among them, whose
# PER-PATIENT multiset is unchanged. On a second fixture the binary
# patient-level `planted_simpson_g` moved SIX ROWS of 865 - 0.7%,
# and toward the published mean (0.3965 -> 0.4035 against a
# published 0.4191), not away from it.
#
# Pinned as a CHARACTERIZATION TEST: whoever makes the pass permute
# patient-level columns at PATIENT level - which would make both
# marginals exact - has to come back and rewrite this block.
_pl = RING.ring()
_pcs = RING.COLS
_pl["correlations"] = [{"a": _pcs[i], "b": _pcs[(i + 1) % len(_pcs)],
                        "spearman": 0.6} for i in range(len(_pcs))]
# one member of the ring declared PATIENT-level, so the pass has a
# patient-level column to permute at all - the ring is visit-level
# throughout and could not reach this.
_pl["columns"][_pcs[0]] = dict(_pl["columns"][_pcs[0]])
_pl["columns"][_pcs[0]]["level"] = "patient"
_po = generate(_pl, seed=7, joint_residual=False)
_pn = generate(_pl, seed=7, joint_residual=True)


def _mset_same(x, y):
    return np.array_equal(np.sort(np.asarray(x, dtype=float)),
                          np.sort(np.asarray(y, dtype=float)),
                          equal_nan=True)


_visit = [c for c in _pcs[1:]
          if not _mset_same(_po[c], _pn[c])]
check("every VISIT-level permuted column keeps its exact ROW "
      "multiset, so the published marginal cannot move there",
      not _visit, "moved: {}".format(_visit))
# AND THE PATIENT-LEVEL ONE IS EXACT PER PATIENT. Taking one value
# per person is the honest comparison for a column that HAS one
# value per person; comparing its rows would be comparing how many
# visits each person happened to get.
_pid = _po["person_id"]
_fa = {}
_fb = {}
for _i, _k in enumerate(list(_pid)):
    _fa.setdefault(_k, float(np.asarray(_po[_pcs[0]])[_i]))
    _fb.setdefault(_k, float(np.asarray(_pn[_pcs[0]])[_i]))
# ...AND IT ACTUALLY MOVED, or the check below passes on a column
# the pass never touched, which reads identically to a column it
# touched safely.
check("the patient-level column's arrangement DID move, so the "
      "per-patient check below is not green about a column the "
      "pass left alone",
      not np.array_equal(np.asarray(_po[_pcs[0]], dtype=float),
                         np.asarray(_pn[_pcs[0]], dtype=float),
                         equal_nan=True))
check("and a PATIENT-level permuted column keeps its exact "
      "PER-PATIENT multiset - the values move between people, "
      "never out of the column",
      _mset_same(list(_fa.values()), list(_fb.values())),
      "patients {} / {}".format(len(_fa), len(_fb)))
# AND IT IS ONE VALUE PER PERSON IN BOTH ARMS, or the comparison
# above is of something other than a patient-level column.
check("...and the fixture's patient-level column really does hold "
      "ONE value per person in both arms, or the check above is "
      "measuring a visit-level column",
      all(len(set(np.asarray(g[_pcs[0]], dtype=float)[
          np.asarray(list(_pid)) == k])) == 1
          for g in (_po, _pn)
          for k in list(_fa)[:5]))

if FAIL:
    print("\n{} of check(s) failed.".format(len(FAIL)))
    sys.exit(1)
print("\nAll {} checks passed.".format(len(OK)))
