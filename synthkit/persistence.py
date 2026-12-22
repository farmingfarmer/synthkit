"""Do a patient's SET tokens carry over to their next visit?

WHY THIS EXISTS, and why it is not covered by anything else here.

The gate has nine criteria - direction, close, inverted, coverage,
set token shares, set EMPTY rate, shapes, interaction surfaces,
dynamics - and NOT ONE of them asks whether the same patient keeps
a diagnosis from one visit to the next. `dynamics` grades each
NUMERIC column's own course; `multivar` grades how numeric columns
move together across visits; the set criteria grade each token's
SHARE OF ROWS and the empty rate, both of which are pooled over
every patient and blind to which patient held what when.

So a released file in which no patient ever keeps a diagnosis
passes every criterion. Measured on the real extract by hand, that
is close to what happens: a quarter of real diagnosis tokens recur
at the patient's next visit and about one in sixty of ours does.
A clinician reading charts notices immediately that a readmitted
patient came back for something unrelated, which is the failure
this measure exists to make visible before a recipient finds it.

WHAT IS MEASURED. Over consecutive visit pairs of one patient, the
share of the LATER visit's tokens that the patient also held at
the EARLIER one. One aggregate per column, over every patient.

WHY CONSECUTIVE COMES FROM `dynamics`. `ordered_pairs` is the
engine's own definition of adjacency and its docstring says why
there is only one: two halves each deciding what adjacency means
is how they come to disagree about the same patient's visits. The
tokens come from `sets.split_cells` for the same reason - six call
sites once did `str.split(sep)` and inherited one fault.

WHY IT IS k-SAFE. The published figure is a RATIO over every
patient in the cohort, not a per-token or per-patient rate. A
token's own recurrence would be a statement about the handful of
people who hold it, which is exactly what the k screen governs, so
nothing per-token is published.

REPORTED, NEVER GATED. A bar here would move a release verdict on
a threshold nobody has measured a basis for, which this project
does not do in the same commit as the measurement. The same
posture `multivar` took for the cross-lag matrix.
"""
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from synthkit import sets as _SETS
from synthkit.dynamics import ordered_pairs

__all__ = ["measure", "compare"]

# A column needs this many consecutive-visit pairs that carry a
# token before its recurrence is reported at all. Below it the
# ratio is a statement about a handful of visits.
MIN_PAIRS = 30

# How many times the later visits are reshuffled to estimate the
# coincidence floor. A mean, not an extreme: this project measured
# that a floor taken as a MAXIMUM or a RANGE has no asymptote and
# understated itself by up to 6.29x at three seeds, while a MEAN
# converges.
FLOOR_SHUFFLES = 5

# How far apart two readings may sit before the pair is called a
# miss. REPORTED only - nothing refuses a release on it.
BAR = 0.10


def _tokens_by_row(raw: pd.Series) -> List[set]:
    """Each row's token set, or None where the row is absent.

    PRESENT-AND-EMPTY IS NOT MISSING, which this project draws
    deliberately for set columns: a visit with no drugs genuinely
    has an empty list, and that is a fact about the visit rather
    than an unknown. An empty row contributes a pair (nothing can
    recur into it) and a MISSING row contributes none.
    """
    # `declared=True` IS LOAD-BEARING AND NOT A DETAIL. The
    # separator is inferred from how many cells hold two things,
    # which is a fact about the DATA - and a generated set column
    # is emptier than its source. On the real extract `procedures`
    # sits at 0.4068 in the source and 0.2546 in the generated
    # against a SEP_SHARE of 0.30, so inferring it per-frame
    # returns None on the generated side, `split_cells` then reads
    # the whole cell as ONE token, and recurrence would be measured
    # on garbage while reporting a confident number. The CALLER
    # knows this column is a set, so it says so - which is the fix
    # this project already paid for once.
    txt = raw.astype(str)
    sep = _SETS._separator(txt[txt.str.len() > 0], declared=True)
    cells = _SETS.split_cells(raw, sep)
    out: List[Optional[set]] = []
    for i, v in enumerate(raw):
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            out.append(None)
            continue
        s = str(v).strip()
        if s.lower() in ("nan", "none", "null"):
            out.append(None)
            continue
        toks = cells[i] if i < len(cells) else []
        out.append(set(t for t in (toks or []) if str(t).strip()
                       and str(t) != _SETS.EMPTY))
    return out


def _overlap(rows, prev_i, cur_i, order=None):
    """Tokens of the later visit the earlier visit also held.

    `order` remaps WHICH later-visit set is paired with each
    earlier one, which is how the coincidence floor is taken.
    """
    pairs = later = rec = 0
    n = len(prev_i)
    for j in range(n):
        p = prev_i[j]
        q = cur_i[j if order is None else order[j]]
        a, b = rows[p], rows[q]
        if a is None or b is None:
            continue
        pairs += 1
        if not b:
            continue
        later += len(b)
        rec += len(b & a)
    return pairs, later, rec


def _floor(rows, prev_i, cur_i, seed: int) -> Optional[float]:
    """Recurrence a column gets by COINCIDENCE alone.

    WHY THIS IS NOT OPTIONAL. A patient's next visit re-draws from
    the same vocabulary, so some tokens repeat by chance - and how
    many depends entirely on how big that vocabulary is and how
    many tokens a visit carries. On a fixture with eight tokens and
    three per visit, a column built with ZERO carry-over still
    reads 0.29. Judging a recurrence against zero would call that
    file persistent; judging it against its own floor calls it what
    it is.

    Estimated by PERMUTING which later visit is paired with each
    earlier one. That holds the column's multiset, its set sizes
    and its token shares EXACTLY - every quantity but the pairing -
    so the difference is the carry-over and nothing else. The same
    destroyed-structure control this project uses for cross-table
    couplings and for the split-half noise floors.
    """
    rng = np.random.RandomState(seed)
    n = len(prev_i)
    if n < 2:
        return None
    got = []
    for _ in range(FLOOR_SHUFFLES):
        order = rng.permutation(n)
        _p, later, rec = _overlap(rows, prev_i, cur_i, order)
        if later:
            got.append(rec / later)
    return round(float(np.mean(got)), 6) if got else None


def measure(df: pd.DataFrame, group_by: str,
            time_col: Optional[str] = None,
            columns: Optional[List[str]] = None,
            seed: int = 20260731) -> Dict[str, Any]:
    """Cross-visit token recurrence, per set column.

    Returns aggregates and column names only.
    """
    if not group_by or group_by not in df.columns:
        return {"published": False,
                "why": "no patient column, so there is no patient "
                       "whose visits could carry anything over"}
    frame, groups, prev_i, cur_i = ordered_pairs(df, df, group_by,
                                                 time_col)
    if len(prev_i) == 0:
        return {"published": False,
                "why": "no patient has two visits, so nothing can "
                       "carry over"}
    frame = frame.reset_index(drop=True)
    cand = columns
    if cand is None:
        cand = [c for c in frame.columns
                if c != group_by
                and not _SETS.is_scaffolding(c)
                and _SETS.looks_like_set(frame[c])]
    cols: Dict[str, Any] = {}
    for c in cand:
        if c not in frame.columns:
            continue
        rows = _tokens_by_row(frame[c])
        # A MISSING VISIT CARRIES NOTHING AND PROVES NOTHING, so a
        # pair with either side absent is skipped rather than
        # counted as a non-recurrence - that would read as the
        # engine losing structure where the source simply did not
        # record the visit.
        pairs, later_tokens, recurring = _overlap(rows, prev_i, cur_i)
        rate = (round(recurring / later_tokens, 6)
                if later_tokens else None)
        fl = _floor(rows, prev_i, cur_i, seed=seed)
        cols[c] = {
            "pairs": pairs,
            "tokens_at_later_visit": later_tokens,
            "recurring": recurring,
            "recurrence": rate,
            # THE FLOOR AND THE EXCESS OVER IT. The rate alone is
            # not readable: a next visit re-draws from the same
            # vocabulary, so some tokens repeat by chance, and how
            # many is a property of the vocabulary rather than of
            # the generator. The EXCESS is the carry-over.
            "coincidence_floor": fl,
            "excess": (None if (rate is None or fl is None)
                       else round(rate - fl, 6)),
            # THE DENOMINATOR'S OWN TEST, named rather than folded
            # in: a column with too few carrying pairs has a ratio
            # that is a statement about a handful of visits.
            "readable": later_tokens > 0 and pairs >= MIN_PAIRS,
        }
    return {"published": True, "columns": cols,
            "visit_pairs": int(len(prev_i)),
            "patients": int(len(set(groups.tolist()))),
            "note": "share of a visit's tokens that the same patient "
                    "also held at their PREVIOUS visit. One aggregate "
                    "per column over every patient - nothing "
                    "per-token or per-patient is published."}


def compare(src: Optional[Dict[str, Any]],
            gen: Optional[Dict[str, Any]],
            bar: float = BAR) -> Dict[str, Any]:
    """Did the generated table keep the source's carry-over?

    Graded on the columns BOTH sides report as readable. A column
    one side could not read is counted apart rather than failed -
    absent is not the same fact as lost, which this project draws
    for `id_column`, for empty sets and for a control that cannot
    fire.
    """
    out: Dict[str, Any] = {"compared": 0, "tracked": 0,
                           "not_readable": 0, "misses": [],
                           "why": None}
    if not src or not src.get("published"):
        out["why"] = (src or {}).get("why") or "no source reading"
        return out
    if not gen or not gen.get("published"):
        out["why"] = (gen or {}).get("why") or "no generated reading"
        return out
    sc, gc = src.get("columns") or {}, gen.get("columns") or {}
    shared = [c for c in sc if c in gc]
    if not shared:
        out["why"] = "the two tables share no set column"
        return out
    for c in shared:
        a, b = sc[c], gc[c]
        if not (a.get("readable") and b.get("readable")):
            out["not_readable"] += 1
            continue
        # GRADED ON THE EXCESS, not the raw rate. Two tables with
        # different vocabularies have different coincidence floors,
        # so comparing raw rates would read a vocabulary difference
        # as a carry-over difference - and the k screen guarantees
        # the generated vocabulary is the thinner one.
        if a.get("excess") is None or b.get("excess") is None:
            out["not_readable"] += 1
            continue
        s_v, g_v = float(a["excess"]), float(b["excess"])
        ok = abs(s_v - g_v) <= bar
        out["compared"] += 1
        out["tracked"] += int(ok)
        if not ok:
            out["misses"].append({
                "column": c,
                "source": round(s_v, 4),
                "generated": round(g_v, 4),
                "delta": round(g_v - s_v, 4),
                # DIRECTION, because losing carry-over and
                # INVENTING it are different faults with different
                # fixes, and a magnitude alone cannot tell them
                # apart.
                "direction": "lost" if g_v < s_v else "overstated"})
    out["misses"].sort(key=lambda m: -abs(m["delta"]))
    out["misses_total"] = len(out["misses"])
    return out
