"""Put time in the COLUMNS so the engine can model it.

WHY THIS SHAPE. This file's own record names four things blocking
sequence generation, and the first is that "genuine mutual temporal
dependence appears to the engine as a CYCLE in the column graph,
because there is no way to express 'acyclic in time but cyclic in
columns'". Widening IS that expression: once the previous visit is
a different COLUMN, `count <- count__lag1` is an ordinary acyclic
relationship, and the generation loop - which is column-at-a-time
over every row and works precisely because a parent column is
already complete - needs no change at all.

AND IT MAKES THE STRUCTURE GRADEABLE, which is the second recorded
blocker: "Nothing in the gate grades a sequence ... so it could be
built and not verified, which this file's own standard forbids."
A widened pair is graded by `close`, `direction kept` and
`shapes tracked` for free, with no new instrument.

WHAT IT DOES NOT FIX, said here so nobody reads this as a privacy
change: the k screen is unmoved. A transition is a PAIR and pairs
are rarer than values, so code-level transitions still will not
clear ten patients. What widening buys is the COARSE layer - does
this patient come back with what they had - which is an aggregate
over the cohort and already clears k today.

AND SCREENING AFTER THE UNFOLD IS SOUND FOR ONE POSTURE ONLY,
which is worth stating because the obvious reading is that it
rescues the sub-k joints. It does not rescue the BLUEPRINT: the
screen decides what may be PUBLISHED, so a fit on an unscreened
widened frame has already put the joint into the contract, and
unfolding the output afterwards cannot take it back out of an
artifact that travels. It IS sufficient where the model is
destroyed and only the rows are released - this file's own
prune-after reasoning, recorded in as many words: "a sub-k
pattern is learned, it is in the weights, and the model would
reproduce it given further draws", so deleting the drawn
instances is cosmetic for a release that includes the model and
genuine for one that does not. Either way the k ARITHMETIC is
unchanged, because the floor counts PATIENTS and a widened row
belongs to exactly one patient.

THE SUFFIX IS `__lag1`, NOT `__prev`, AND THAT IS LOAD-BEARING.
`discover.LAG_SUFFIXES` is `("__prev", "__delta")` and
`discover._source` FOLDS such a column to its base name, which is
right for an engineered feature standing in for one column and
wrong here: a widened column is a column in its own right. This
file already records that fold erasing WHEN a relationship
happened and a claim being applied at the same visit as a result.
Naming these `__prev` would have made the experiment measure its
own naming choice.
"""
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .dates import numeric_days


def lag_name(col: str, k: int) -> str:
    """The widened name for `col` as it stood k visits earlier."""
    return "{}__lag{}".format(col, int(k))


def gap_name(k: int) -> str:
    """Days between the current visit and the one k visits earlier."""
    return "__gap{}".format(int(k))


def patient_level(df: pd.DataFrame, group_by: str) -> List[str]:
    """Columns that never change within one patient.

    A WIDENED COPY OF ONE OF THESE IS VACUOUS. It equals its own
    base column on every row, so discovery publishes a perfect
    relationship that is true and says nothing - and it spends a
    predictor slot and a relationship budget doing it. Measured on
    the extract-shaped fixture: 6 of 40 columns are patient-level
    and all 6 lagged copies matched their base column on every
    row, which is how `gender <- gender__lag1` came to be
    published beside the findings worth having.
    """
    if group_by not in df.columns:
        return []
    g = df.groupby(df[group_by].astype(str))
    out = []
    for c in df.columns:
        if c == group_by:
            continue
        try:
            if bool((g[c].nunique(dropna=False) <= 1).all()):
                out.append(c)
        except Exception:
            continue
    return out


def _order_within(df: pd.DataFrame, group_by: str,
                  time_col: str) -> Dict[Any, List[int]]:
    """Each group's row positions, oldest visit first.

    ORDERED BY THE CLOCK, NOT THE ROW LAYOUT. This file records
    that a source file's own row order is monotone within a
    patient on only 47.5% of patients, so the dates are the only
    sequence there is.
    """
    t = numeric_days(df[time_col])
    if t is None:
        raise ValueError(
            "widen needs a readable time axis: {!r} parsed as "
            "neither numbers nor dates".format(time_col))
    g = df[group_by].astype(str).to_numpy()
    tv = np.asarray(t, dtype=float)
    out: Dict[Any, List[int]] = {}
    for i in range(len(df)):
        out.setdefault(g[i], []).append(i)
    for key, idx in out.items():
        # stable, so equal timestamps keep their file order rather
        # than being reordered arbitrarily
        out[key] = [idx[j] for j in np.argsort(
            [tv[i] for i in idx], kind="stable")]
    return out


def windows(order: List[int], lags: int, overlap: bool) -> List[List[int]]:
    """The row positions each widened row is built from, oldest first.

    OVERLAP IS FOR FITTING AND NON-OVERLAP IS FOR UNFOLDING, and
    the two are different questions rather than a preference. A
    sliding window lets the model see EVERY transition. But every
    visit then appears as `current` in one row and as `__lag1` in
    another, as two independent draws - so unfolding overlapping
    rows means reconciling contradictory versions of one visit,
    and taking only the current slot throws away the very lag that
    was modelled. Non-overlapping blocks unfold with no ambiguity
    and lose only the transitions that straddle a block boundary.
    """
    b = int(lags) + 1
    n = len(order)
    if n < b:
        return []
    if overlap:
        return [order[i - lags:i + 1] for i in range(lags, n)]
    return [order[s:s + b] for s in range(0, n - b + 1, b)]


def widen(df: pd.DataFrame, group_by: str, time_col: str,
          lags: int = 1, overlap: bool = True,
          report: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """One row per window: this visit, the gap, and the previous one.

    A window needs every slot filled, so a patient's FIRST visit
    never becomes a `current` row and no structurally-absent cell
    is ever created. That is deliberate: this project has paid
    repeatedly for confusing "no such visit" with "nobody recorded
    it", and the cleanest way not to is to emit neither.
    """
    if lags < 1:
        raise ValueError("lags must be at least 1")
    order = _order_within(df, group_by, time_col)
    tv = np.asarray(numeric_days(df[time_col]), dtype=float)
    cols = [c for c in df.columns if c != group_by]
    # A patient-level column is carried on the CURRENT side only.
    # Lagging it would publish a relationship that cannot be
    # wrong, which is worse than no relationship because it
    # occupies the budget a real one needs.
    fixed = set(patient_level(df, group_by))
    moving = [c for c in cols if c not in fixed]
    if report is not None:
        report["patient_level"] = sorted(fixed)
        report["lagged"] = list(moving)

    rows = []
    for key in df[group_by].astype(str).drop_duplicates():
        for win in windows(order.get(key, []), lags, overlap):
            cur = win[-1]
            rec: Dict[str, Any] = {group_by: df[group_by].iloc[cur]}
            for c in cols:
                rec[c] = df[c].iloc[cur]
            for k in range(1, lags + 1):
                src = win[-1 - k]
                for c in moving:
                    rec[lag_name(c, k)] = df[c].iloc[src]
                rec[gap_name(k)] = float(tv[cur] - tv[src])
            rows.append(rec)
    if not rows:
        return pd.DataFrame(columns=([group_by] + cols))
    return pd.DataFrame(rows)


def unfold(wide: pd.DataFrame, group_by: str, time_col: str,
           lags: int = 1,
           report: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """Back to one row per visit, oldest first within each patient.

    Only meaningful on rows built with `overlap=False`, or on
    GENERATED rows, which are independent by construction. On
    overlapping rows it would emit each visit more than once.
    """
    base = [c for c in wide.columns
            if c != group_by and "__lag" not in c
            and not c.startswith("__gap")]
    # A BASE COLUMN NEED NOT HAVE A LAG PARTNER, and the first real
    # run died on exactly that - the engine INVENTS `visit_number`
    # where entities repeat, so a GENERATED widened frame carries a
    # base column the fitted frame never had. The round-trip check
    # could not see it, because widen and unfold on one frame are
    # symmetric by construction. Carrying the current value back is
    # CORRECT for a patient-level column, which is the usual reason
    # a partner is absent, and a GUESS for anything else - so the
    # columns it happened to is reported rather than assumed read.
    carried = [c for c in base if lag_name(c, 1) not in wide.columns]
    if report is not None:
        report["carried_forward"] = list(carried)
        report["unfolded"] = [c for c in base if c not in carried]
    out = []
    for i in range(len(wide)):
        for k in range(lags, 0, -1):
            rec = {group_by: wide[group_by].iloc[i]}
            for c in base:
                nm = lag_name(c, k)
                rec[c] = (wide[nm].iloc[i] if nm in wide.columns
                          else wide[c].iloc[i])
            out.append(rec)
        rec = {group_by: wide[group_by].iloc[i]}
        for c in base:
            rec[c] = wide[c].iloc[i]
        out.append(rec)
    return pd.DataFrame(out, columns=([group_by] + base))


def census(wide: pd.DataFrame, group_by: str) -> Dict[str, Any]:
    """What the reshape cost in width, which is the first risk.

    This engine has already died once allocating 1.5 GiB at 4,326
    encoded dimensions, and set expansion means a column count
    understates the real width by a wide margin.
    """
    lagged = [c for c in wide.columns if "__lag" in c]
    gaps = [c for c in wide.columns if c.startswith("__gap")]
    return {
        "rows": int(len(wide)),
        "columns": int(len(wide.columns)),
        "lagged_columns": int(len(lagged)),
        "gap_columns": int(len(gaps)),
        "patients": int(wide[group_by].astype(str).nunique())
        if group_by in wide.columns else None,
        "note": "columns here are FILE columns; set expansion "
                "multiplies this before the encoder sees it, and "
                "that is the number that decides whether a fit "
                "fits in memory",
    }
