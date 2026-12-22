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

if FAIL:
    print("\n{} of check(s) failed.".format(len(FAIL)))
    sys.exit(1)
print("\nAll {} checks passed.".format(len(OK)))
