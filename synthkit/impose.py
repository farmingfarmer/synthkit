"""Impose the published joint correlation structure on an output.

WHY THIS EXISTS. `blueprint.build` publishes `correlations` -
every numeric pair the SOURCE relates at 0.1 or more, which is
the gate's own floor - and until 2026-12-11 the fitted path never
read it. Generation applies parent curves column by column and
breaks cycles by trimming; the JOINT object the `close` criterion
measures was published and unconsumed. The authored path has had
a correlation imposition (Iman-Conover) in `tableplan.py` the
whole time.

Measured on three frames x two generate seeds, unconditionally:
close 62.5-100% -> 100% on six of six, shapes 9-17/18 -> 18/18 on
six of six, marginals identical. And then two costs that decide
the design:

  A GLOBAL REORDER EMPTIES THE PATIENTS. Values move between
  people, so icc fell 0.83 -> 0.12 while every graded criterion
  improved and the gate still read MET - `dynamics tracked` is
  conditional and was not graded on that frame.

  AN UNCONDITIONAL PASS BREAKS WHAT ALREADY WORKS. On the one
  frame of three where generation had already nailed the curves,
  shapes went 14/15 -> 8/15 and 15/15 -> 10/15: a Gaussian rank
  structure replaces a curved relationship with a monotone one
  even when the rank correlation is unchanged.

SO TWO RULES, both from those measurements rather than from
taste. The permutation moves whole PATIENT BLOCKS, so each
patient's course rides along and icc cannot move. And it acts
only on pairs the output currently MISSES, so a frame that is
already right is left alone - on that third frame there are no
missing pairs and the pass is a no-op by construction.

WHERE IT SITS IN THE PASS ORDER, AND WHAT THAT COSTS. The
imposition runs BEFORE the bound pin, the constraint repair,
the within-patient date reorder and the arithmetic identity
enforcement - so anything
those passes rewrite, they rewrite afterwards and the imposed
arrangement for that column is DISCARDED. That is the correct
ordering rather than an oversight: a declared identity and a
patient's dates being in order are statements about a ROW, and a
correlation is a statement about a distribution; the row-level
facts have to win. The consequence is that the pass cannot help
an identity CHILD or a date column, and should not be read as
having tried. Measured on the real extract, which has both; the
fixtures here have neither.

A SECOND IMPLEMENTATION OF THE ARITHMETIC, DELIBERATELY. The
authored path's version is stdlib-only because that engine
targets Python 3.8 with no numpy, which this project's
conventions require; dragging numpy in there to share this would
break that. The checks assert the two agree on a shared case so
they cannot drift apart unnoticed.
"""
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def pair_drift(published: float, achieved: Optional[float]) -> Optional[float]:
    """How far a pair sits from what the contract published."""
    if achieved is None or achieved != achieved:
        return None
    return abs(float(published) - float(achieved))


def select_pairs(corr: Sequence[Dict[str, Any]],
                 achieved: Dict[frozenset, Optional[float]],
                 bar: float) -> Tuple[List[Dict[str, Any]], List[str]]:
    """The pairs worth acting on, and the columns they involve.

    A pair already inside the bar is LEFT ALONE. That is the whole
    of the second rule: on a frame where nothing misses, this
    returns nothing and the caller does nothing - which is what
    makes the pass unable to damage a frame that was already
    right.
    """
    miss = []
    for o in corr:
        d = pair_drift(o.get("spearman"),
                       achieved.get(frozenset([o.get("a"), o.get("b")])))
        if d is not None and d > bar:
            miss.append(o)
    names: List[str] = []
    for o in miss:
        for k in ("a", "b"):
            if o[k] not in names:
                names.append(o[k])
    return miss, sorted(names)


def target_matrix(names: Sequence[str],
                  corr: Sequence[Dict[str, Any]],
                  achieved: Dict[frozenset, Optional[float]],
                  miss_keys: Sequence[frozenset]
                  ) -> Optional[np.ndarray]:
    """The correlation to aim at, over `names`.

    A MISSING pair takes the PUBLISHED value - that is the repair.
    A pair already satisfied takes the value the output ALREADY
    HAS, so the solve preserves it rather than dragging it toward
    a published figure it is already close enough to. Anything
    unpublished is left at zero, which is what "the source relates
    them below the floor" means.
    """
    k = len(names)
    if k < 2:
        return None
    idx = {c: i for i, c in enumerate(names)}
    R = np.eye(k)
    for o in corr:
        a_, b_ = o.get("a"), o.get("b")
        if a_ not in idx or b_ not in idx:
            continue
        key = frozenset([a_, b_])
        if key in miss_keys:
            v = float(o.get("spearman"))
        else:
            cur = achieved.get(key)
            if cur is None or cur != cur:
                continue
            v = float(cur)
        v = max(-0.999, min(0.999, v))
        R[idx[a_], idx[b_]] = R[idx[b_], idx[a_]] = v
    # NEAREST POSITIVE DEFINITE. A matrix profiled from real data
    # pair by pair need not be one, and a Cholesky of it would
    # either raise or return nonsense.
    w, V = np.linalg.eigh(R)
    R = V @ np.diag(np.clip(w, 1e-6, None)) @ V.T
    d = np.sqrt(np.diag(R))
    return R / np.outer(d, d)


def block_permute(values: Dict[str, np.ndarray],
                  groups: np.ndarray,
                  names: Sequence[str],
                  R: np.ndarray,
                  rng) -> Dict[str, np.ndarray]:
    """Move whole patient BLOCKS so the between-patient structure
    matches `R`, with each patient's own course carried along.

    BLOCKS ARE SWAPPED ONLY AMONG PATIENTS OF THE SAME VISIT
    COUNT. A ragged swap would change how many visits somebody
    had, which is a fact about that person rather than a
    rearrangement of their values.
    """
    pats, first = np.unique(groups, return_index=True)
    pats = pats[np.argsort(first)]
    blocks = {g: np.flatnonzero(groups == g) for g in pats}
    by_size: Dict[int, List[Any]] = {}
    for g, b in blocks.items():
        by_size.setdefault(len(b), []).append(g)
    prow = {g: i for i, g in enumerate(pats)}
    S = rng.standard_normal((len(pats), len(names))) @ np.linalg.cholesky(R).T
    out = {}
    for j, c in enumerate(names):
        v = np.asarray(values[c], dtype=float)
        nv = v.copy()
        for _sz, gs in by_size.items():
            if len(gs) < 2:
                continue
            means = np.array([np.nanmean(v[blocks[g]]) for g in gs])
            if not np.isfinite(means).all():
                continue
            want = np.array([S[prow[g], j] for g in gs])
            src = [gs[i] for i in np.argsort(means)]
            dst = [gs[i] for i in np.argsort(want)]
            for a_, b_ in zip(src, dst):
                nv[blocks[b_]] = v[blocks[a_]]
        out[c] = nv
    return out
