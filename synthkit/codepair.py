"""A coded column DERIVED from the one that determines it.

WHY THIS EXISTS. A DRG code and its description are one fact wearing
two columns: `HEART FAILURE AND SHOCK WITH MCC` IS 291. Drawn as two
independent categoricals they agree only by coincidence - measured on
the nairy release, ZERO of the 25 rows carrying both held a pairing
the source contains, and one of them read `962` beside
`SEPTICEMIA OR SEVERE SEPSIS WITHOUT MV >96 HOURS WITH MCC`. A
recipient's grouper then disagrees with our own answer key on every
row, and the disagreement is OURS, which reads as THEIR failure.

`coherence.py` MEASURES that; this fixes it. The cure is not a joint
draw but a derivation: where the source makes the child a FUNCTION of
the parent, the child is not drawn at all - it is looked up. Then the
two cannot disagree by construction, which is the same reason an `==`
constraint is enforced by COPYING rather than by drawing twice.

WHICH WAY ROUND IS MEASURED, NOT ASSUMED. On the nairy source every
description maps to exactly one identifier while three identifiers map
to two descriptions each - so description -> identifier is a function
and the reverse is not. `learn` REFUSES a direction that is not one,
because deriving across a one-to-many edge would silently pick
whichever value came first.

AND THE MAP IS SCREENED BY WHAT WAS ALREADY RELEASED, which is
`codemap`'s rule and it applies here for the same reason: a map built
from the raw source carries codes the k rule refused to publish, and a
file naming those says a patient in this cohort has that rare
condition. Restricted to parent values the RELEASED file already
contains, the child adds no disclosure - the parent cleared the floor,
so the pair it belongs to is a property of at least k patients.

A parent value with no entry leaves the child EMPTY rather than
guessed. Absent is a fact; an invented pairing is the thing this
module exists to remove.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


def parse(spec: str) -> Tuple[str, str]:
    """`CHILD=PARENT` into its two column names."""
    if "=" not in str(spec):
        raise ValueError(
            "a pair reads CHILD=PARENT, naming the column to DERIVE "
            "and the column that determines it - got {!r}".format(spec))
    child, parent = str(spec).split("=", 1)
    child, parent = child.strip(), parent.strip()
    if not child or not parent:
        raise ValueError(
            "both sides of CHILD=PARENT must be column names - "
            "got {!r}".format(spec))
    if child == parent:
        raise ValueError(
            "{!r} cannot be derived from itself".format(child))
    return child, parent


def _vals(frame, col):
    s = frame[col].astype(str)
    return s.str.strip()


def learn(src, child: str, parent: str,
          released=None) -> Dict[str, Any]:
    """The parent -> child map the SOURCE carries.

    `released` is the generated frame: when given, the map keeps only
    parent values that already appear in it.
    """
    for c in (child, parent):
        if c not in src.columns:
            raise ValueError(
                "{!r} is not a column in the source".format(c))
    p, c = _vals(src, parent), _vals(src, child)
    ok = (p != "") & (c != "")
    p, c = p[ok], c[ok]
    pairs = {}
    ambiguous = []
    for pv, cv in zip(p, c):
        if pv in pairs and pairs[pv] != cv:
            ambiguous.append(pv)
        else:
            pairs[pv] = cv
    if ambiguous:
        raise ValueError(
            "{!r} is NOT a function of {!r} in the source - {} parent "
            "value(s) carry more than one child, so deriving would "
            "pick whichever came first. Declare the pair the other "
            "way round, or not at all.".format(
                child, parent, len(set(ambiguous))))
    withheld = 0
    if released is not None and parent in released.columns:
        have = set(v for v in _vals(released, parent) if v)
        withheld = sum(1 for k in pairs if k not in have)
        pairs = {k: v for k, v in pairs.items() if k in have}
    return {"child": child, "parent": parent, "map": pairs,
            "pairs_known": len(pairs),
            "pairs_withheld_not_in_release": int(withheld)}


def apply(gen, spec: Dict[str, Any]) -> Dict[str, Any]:
    """Overwrite the child from the parent. Returns what it did."""
    child, parent, m = spec["child"], spec["parent"], spec["map"]
    if child not in gen.columns or parent not in gen.columns:
        return {"child": child, "parent": parent, "ran": False,
                "reason": "a column is absent from the output"}
    p = _vals(gen, parent)
    before = _vals(gen, child)
    new = p.map(lambda v: m.get(v, ""))
    unmapped = int(((p != "") & (new == "")).sum())
    changed = int((before != new).sum())
    gen[child] = new
    return {"child": child, "parent": parent, "ran": True,
            "rows_set": int((new != "").sum()),
            "rows_changed": changed,
            "rows_parent_unmapped_so_child_left_empty": unmapped}


def verify(src, gen, child: str, parent: str) -> Dict[str, Any]:
    """Is every (parent, child) pairing in the output one the SOURCE
    contains? NOTHING JUDGED IS ITS OWN ANSWER: a release where no row
    carries both reports NOT JUDGED rather than a clean 100% over no
    rows."""
    if child not in gen.columns or parent not in gen.columns:
        return {"judged": 0, "verdict": "NOT JUDGED - a column is "
                                        "absent from the output"}
    sp, sc = _vals(src, parent), _vals(src, child)
    ok = (sp != "") & (sc != "")
    known = set(zip(sp[ok], sc[ok]))
    gp, gc = _vals(gen, parent), _vals(gen, child)
    both = (gp != "") & (gc != "")
    n = int(both.sum())
    if n == 0:
        return {"judged": 0,
                "verdict": "NOT JUDGED - no row carries both columns"}
    bad = sum(1 for a, b in zip(gp[both], gc[both])
              if (a, b) not in known)
    return {"judged": n, "unsupported": int(bad),
            "supported_share": round((n - bad) / float(n), 6),
            "verdict": ("COHERENT" if bad == 0
                        else "INCOHERENT - %d of %d pairings do not "
                             "occur in the source" % (bad, n))}


def audit_values(src, gen, blueprint=None,
                 skip=()) -> Dict[str, Any]:
    """Does every released categorical value occur in the SOURCE?

    THE QUESTION NOBODY WAS ASKING. The package verifier asserts no
    PHI, no real identifier and no out-of-bounds value; the gate
    grades distributions. Neither asks whether a released code IS a
    code, so a file carrying 401 invented diagnosis labels and 352
    interpolated DRG identifiers verified CLEAN - truthfully, because
    a clean verdict from a check that does not ask the question is
    not a statement about the thing.

    Reported per column and never gated, because a SET column's cells
    are token combinations and a legitimately-invented identifier is a
    different matter. What it names is the thing a recipient's
    validator will reject.
    """
    import pandas as pd  # noqa: F401
    cols = (blueprint or {}).get("columns") or {}
    out = []
    for c in gen.columns:
        if c in skip or c not in src.columns:
            continue
        spec = cols.get(c) or {}
        if spec and spec.get("kind") == "numeric":
            continue
        m = spec.get("marginal") or {}
        # A SET column's CELL is a combination of tokens and is
        # near-unique by construction, so comparing cells reports
        # every set column at zero real whatever the tokens are. This
        # file already records that false alarm; sets are compared by
        # TOKEN or not at all.
        if m.get("type") == "list":
            continue
        g = _vals(gen, c)
        sv = set(v for v in _vals(src, c) if v)
        gv = [v for v in g if v]
        if not gv:
            continue
        strangers = sorted(set(v for v in gv if v not in sv))
        if not strangers:
            continue
        rows = sum(1 for v in gv if v not in sv)
        out.append({
            "column": c,
            "distinct_not_in_source": len(strangers),
            "rows_affected": int(rows),
            "share_of_populated_rows": round(rows / float(len(gv)), 6),
            # THE VALUES THEMSELVES ARE NOT REPORTED. A placeholder is
            # harmless to print and a real-looking stranger is not
            # necessarily, so the shape is reported and the value is
            # not - the rule `scrub` already follows.
            "look_like_placeholders": sum(
                1 for v in strangers if v.startswith("synthetic_")),
        })
    out.sort(key=lambda d: -d["rows_affected"])
    return {"columns_with_strangers": len(out), "detail": out,
            "verdict": ("EVERY released value occurs in the source"
                        if not out else
                        "%d column(s) release a value the source does "
                        "not contain" % len(out))}
