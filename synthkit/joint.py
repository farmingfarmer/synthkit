"""The residual a cycle leaves behind.

WHY THIS EXISTS, MEASURED RATHER THAN ARGUED.

A cycle cannot be ordered, so `_order` trims edges until one
exists and the refinement sweep puts the trimmed parents back by
re-ranking each cyclic column onto its own marginal draw. The
ordering it ranks on is `mean + systematic + shrink * noise`, and
`noise` is the column's OWN INDEPENDENT marginal draw - so the
dependence the trim removed has nowhere left to live. It is not
weakened by the trim; it is discarded.

Measured on an extract-shaped fixture (61,121 rows, 800 patients,
86 columns) carrying a planted ring of eight mutually-predicting
columns, against the project's own `curvecheck.shape_gap` with a
0.35 sd bar, three seeds:

    arm                       ring pairs inside bar   median gap
    the shipped sweep              13 of 16             0.210
    a joint draw of the same       16 of 16          0.032-0.049
      columns

The joint arm lands every ring pair on every seed at about a
fifth of the gap. The difference is not the curves - both arms
apply the same published curves - it is that one carries the
cross-column structure in its residual and the other throws it
away.

WHAT THIS IS NOT. It is not `--impose-correlations`, which was
refuted on the real extract (five close pairs and eight shapes
lost). That pass imposed the WHOLE published matrix as a
post-pass over every column, BEFORE the bound pin, the constraint
repair, the date reorder and the identity enforcement - so its
arrangement was overwritten while whatever it cost the curves was
not, and two thirds of what it aimed at were derived token
indicators a permutation cannot reach at all. This acts INSIDE
the sweep, on CYCLIC NUMERIC columns only, and changes which
residual a row gets rather than imposing any correlation on the
finished column.

WHY THE MARGINAL CANNOT MOVE. The residual is PERMUTED, never
replaced: `_apply_numeric` still receives the column's own
marginal draw, reordered so its rank follows the joint field. The
multiset is identical, so `shrink * noise` has the same variance
it always had, and the sweep then places the marginal's own
sorted values at the resulting ranks. Two independent reasons the
published marginal survives exactly, and both are asserted.

WHAT WAS BUILT AND REFUTED, recorded here so the next person
does not build it again. Blending the joint field into the
ORDERING SCORE the sweep sorts - rather than permuting the
residual it sorts on - has leverage wherever the curve dominates,
which is where the residual has none: a ring member's published
skill is 0.91, so its residual carries under a third of the
order. Measured on the same fixture, weights 0 / .25 / .5 / .75
/ 1, planted curves inside the 0.35 sd bar:

    weight   all      ring in-bar   ring median
      0      24/34      13/16          0.210
      0.25   18/34       6/16          0.434
      1.0    11/34       0/16          1.151

It destroys the thing it was aimed at. The field is a
FREE-STANDING draw, not one conditioned on what the neighbours
actually hold, so ordering a column by it FIGHTS the systematic
term rather than completing it. A copula wins a ring because
every column comes FROM the field; blending gives the field the
order while the values still come from the curve, and the two
disagree. The residual permutation leaves the curve its full say.

WHAT THIS THEREFORE DOES NOT FIX, named rather than implied: a
well-explained cyclic column. Closing that needs the cyclic
columns DRAWN from the field - values mapped through their own
published grids - rather than ordered by it, which is a change to
the draw and not to the sweep, and it is not built.

WHAT IS PUBLISHED. Nothing new. `blueprint.correlations` already
carries every numeric pair the SOURCE relates at 0.1 or more -
the gate's own floor - and has since the field was added. This is
the first consumer of it inside the sweep.
"""
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

__all__ = ["target_matrix", "residual_field", "reorder_to"]


def target_matrix(bp: Dict[str, Any], cols: Sequence[str]) -> np.ndarray:
    """The published rank correlations over `cols`, as a matrix.

    A pair the contract does not publish reads ZERO rather than
    being guessed at - the source relates it below the gate's own
    0.1 floor, and inventing a number there would manufacture
    structure the evidence does not carry.

    Repaired to the nearest positive semi-definite matrix, because
    a matrix assembled from independently measured pairs need not
    be one and a Cholesky factor of a non-PSD matrix does not
    exist. The repair is REPORTED by `residual_field` rather than
    done in silence."""
    idx = {c: i for i, c in enumerate(cols)}
    C = np.eye(len(cols), dtype=float)
    for p in (bp.get("correlations") or []):
        a, b = p.get("a"), p.get("b")
        if a in idx and b in idx:
            r = p.get("spearman")
            if r is None:
                continue
            r = float(np.clip(float(r), -0.999, 0.999))
            C[idx[a], idx[b]] = C[idx[b], idx[a]] = r
    return C


def _psd(C: np.ndarray):
    """Nearest PSD matrix with a unit diagonal, and how far it moved."""
    w, V = np.linalg.eigh(C)
    if float(w.min()) >= 1e-8:
        return C, 0.0
    fixed = V @ np.diag(np.clip(w, 1e-8, None)) @ V.T
    d = np.sqrt(np.clip(np.diag(fixed), 1e-12, None))
    fixed = fixed / np.outer(d, d)
    np.fill_diagonal(fixed, 1.0)
    return fixed, float(np.abs(fixed - C).max())


def residual_field(cols: Sequence[str], C: np.ndarray,
                   counts: Sequence[int], icc: Sequence[float],
                   seed: int,
                   report: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """One jointly-correlated standard-normal column per `cols`.

    SPLIT BETWEEN PATIENT AND VISIT, because a cyclic column's
    dependence has both parts and a single row-level field would
    put all of it inside the visit. A patient-level draw is made
    once per person and repeated down their rows; the visit-level
    draw is per row; they combine at `sqrt(icc)` and
    `sqrt(1 - icc)`, which is the decomposition the engine's own
    `icc` field already names and the same arithmetic
    `_solve_within` uses.

    Returns an (n_rows, n_cols) array. Every column is marginally
    standard normal by construction, which is what lets the caller
    use it as a pure ORDERING and keep its own values."""
    counts = np.asarray(counts, dtype=int)
    icc = np.clip(np.asarray(icc, dtype=float), 0.0, 0.98)
    n_pat = len(counts)
    total = int(counts.sum())
    C2, moved = _psd(np.asarray(C, dtype=float))
    L = np.linalg.cholesky(C2 + 1e-12 * np.eye(len(cols)))
    rng = np.random.RandomState(seed)
    code = np.repeat(np.arange(n_pat), counts)
    B = (rng.standard_normal((n_pat, len(cols))) @ L.T)[code, :]
    W = rng.standard_normal((total, len(cols))) @ L.T
    F = np.sqrt(icc) * B + np.sqrt(1.0 - icc) * W
    if report is not None:
        report["joint_residual"] = {
            "columns": list(cols),
            "rows": total,
            "patients": n_pat,
            "pairs_published": int(
                (np.abs(np.triu(C2, 1)) > 1e-9).sum()),
            "psd_repair_max": round(moved, 6),
            "note": "the residual of a CYCLIC numeric column carries "
                    "the published rank structure the cycle trim "
                    "discarded. The residual is PERMUTED, never "
                    "replaced, so the column's own marginal draw "
                    "reaches `_apply_numeric` with its multiset "
                    "intact and the published marginal cannot move.",
        }
    return F


def reorder_to(values: np.ndarray, field: np.ndarray) -> np.ndarray:
    """`values` rearranged so its rank follows `field`'s.

    A PERMUTATION, which is the whole safety argument: the
    returned array holds the identical multiset, so whatever
    variance the caller's shrink factor was computed against is
    unchanged. Non-finite entries keep their place - a row with no
    draw has no residual to move."""
    out = np.array(values, dtype=float, copy=True)
    ok = np.isfinite(out) & np.isfinite(np.asarray(field, dtype=float))
    if int(ok.sum()) < 2:
        return out
    order = np.argsort(np.argsort(np.asarray(field, dtype=float)[ok]))
    out[ok] = np.sort(out[ok])[order]
    return out

