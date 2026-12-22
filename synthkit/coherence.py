"""Is the answer key coherent with the row it sits on?

WHY THIS EXISTS, and why it is a different question from every
other measure here.

The Prente pilot scores six of its nine capabilities as "agreement
with the data set", so the release has to CARRY the answers - a
DRG, the principal diagnosis and procedure codes, the length of
stay. Those are not independent facts. A grouper DERIVES the DRG
from the codes, so if the label and the codes it comes from are
generated independently the recipient's tool disagrees with the
key on most rows, and **the disagreement is OUR artifact**: the
pilot then measures our synthesis rather than their tool, and it
reads as their failure. That is the worst outcome available.

Every other measure in this package asks about a DISTRIBUTION -
a marginal, a pair correlation, a curve. This one asks about a
ROW: does the pairing this row carries occur in the source at
all? A file can match every marginal and every correlation and
still pair a label with a code the source never pairs it with.

WHAT IT DOES NOT NEED: a grouper. Checking against the real
grouper is the stronger test and we do not have one; checking
whether the pairing occurs in the SOURCE is a floor on it, needs
nothing but the two files, and is the check the lab notebook
named to run on the first file rather than assume.

WHAT IT REPORTS AND WHY IT DOES NOT GATE. A bar here would move a
release verdict on a threshold nobody has measured a basis for,
which this project does not do in the same commit as the
measurement. The share is reported with its DENOMINATOR and the
rows it could not judge are named by reason - a measure that
silently narrows its own denominator reads as every row being
fine.

WHAT IT PUBLISHES. Counts, column names, and the UNSUPPORTED
pairings. An unsupported pairing is by definition one the source
does not contain, so naming it discloses nothing about a real
patient; a SUPPORTED pairing held by few patients is exactly what
the k screen governs, so those are counted and never listed. A
report that carried them would move the disclosure rather than
measure it, which is the fault `scrub` already refuses.
"""
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = ["measure", "parse_pair"]

# How many unsupported pairings to name before the list is cut.
# A list with no total reads as "this is all of them", which is
# the silent-truncation fault this project records, so the total
# is always carried beside it.
MAX_NAMED = 20


def parse_pair(text: str) -> Tuple[str, str]:
    """`LABEL=CODE` into its two column names.

    Refused by name rather than guessed: which column is the
    grouper's LABEL and which carries the code it was derived
    from is a declaration the operator makes, and inverting it
    measures a different question that would still return a
    plausible number.
    """
    if "=" not in str(text):
        raise ValueError(
            "a pair reads LABEL=CODE, naming the answer-key column "
            "and the column it is derived from - got {!r}".format(text))
    a, _, b = str(text).partition("=")
    a, b = a.strip(), b.strip()
    if not a or not b:
        raise ValueError(
            "both sides of LABEL=CODE must be column names - "
            "got {!r}".format(text))
    if a == b:
        raise ValueError(
            "the label and the code column must differ; a column "
            "is trivially coherent with itself")
    return a, b


def _present(v) -> bool:
    """A cell that carries a value.

    Empty and missing are the same thing HERE, deliberately: a
    row with no label has no answer key to be coherent with,
    which is a different fact from an incoherent one and is
    counted separately either way.
    """
    if v is None:
        return False
    s = str(v).strip()
    return s != "" and s.lower() not in ("nan", "none", "null")


def measure(src, gen, pairs: Sequence[str],
            report: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """For each declared pair, the share of GENERATED rows whose
    (label, code) pairing occurs in the SOURCE at all.

    `src` and `gen` are anything with `__getitem__` by column name
    returning a sequence - a pandas frame or a dict of lists.
    """
    out: Dict[str, Any] = {"pairs": [], "note": (
        "a row is coherent when the (label, code) pairing it "
        "carries occurs in the SOURCE at all. This is a FLOOR on "
        "what a real grouper would say, not a substitute for it: "
        "a pairing the source contains can still be wrong for "
        "this row's other codes.")}
    for spec in pairs:
        lab, code = parse_pair(spec)
        row: Dict[str, Any] = {"label": lab, "code": code}
        missing = [c for c in (lab, code)
                   if c not in getattr(src, "columns", src)
                   or c not in getattr(gen, "columns", gen)]
        if missing:
            # ABSENT IS NOT INCOHERENT. A column the file does not
            # carry cannot be judged, and reporting it as a
            # failure would send a reader after the generator for
            # a column nobody asked it to produce.
            row["judged"] = None
            row["skipped"] = "not in both files: {}".format(
                ", ".join(sorted(set(missing))))
            out["pairs"].append(row)
            continue
        known = set()
        sl, sc = list(src[lab]), list(src[code])
        for i in range(min(len(sl), len(sc))):
            if _present(sl[i]) and _present(sc[i]):
                known.add((str(sl[i]).strip(), str(sc[i]).strip()))
        gl, gc = list(gen[lab]), list(gen[code])
        judged = 0
        supported = 0
        no_label = 0
        no_code = 0
        bad: Dict[Tuple[str, str], int] = {}
        for i in range(min(len(gl), len(gc))):
            has_l, has_c = _present(gl[i]), _present(gc[i])
            if not has_l:
                no_label += 1
                continue
            if not has_c:
                no_code += 1
                continue
            judged += 1
            key = (str(gl[i]).strip(), str(gc[i]).strip())
            if key in known:
                supported += 1
            else:
                bad[key] = bad.get(key, 0) + 1
        row.update({
            "source_pairings": len(known),
            "rows_judged": judged,
            "rows_supported": supported,
            "rows_unsupported": judged - supported,
            # THE DENOMINATOR'S OTHER TERMS, named rather than
            # folded into the judged count: a row with no label
            # carries no answer key, and a row with a label and no
            # code has an answer nothing can be checked against -
            # different findings, different fixes.
            "rows_no_label": no_label,
            "rows_no_code": no_code,
            "share_supported": (round(supported / judged, 6)
                                if judged else None),
            "distinct_unsupported": len(bad),
            "unsupported_named": [
                {"label": k[0], "code": k[1], "rows": n}
                for k, n in sorted(bad.items(),
                                   key=lambda kv: -kv[1])[:MAX_NAMED]],
            "unsupported_total": len(bad),
            "judged": judged > 0,
        })
        if not judged:
            # NOTHING SCORED IS ITS OWN ANSWER. Reporting 100%
            # over zero rows is the worst kind of clean.
            row["skipped"] = (
                "no generated row carries both columns, so the "
                "pairing could not be judged on any row")
        out["pairs"].append(row)
    # AN EMPTY REQUEST IS REFUSED RATHER THAN REPORTED CLEAN, for
    # the same reason: a run that declared no pair has not been
    # checked, which is a different fact from one that passed.
    out["declared"] = len(list(pairs))
    out["judged_any"] = any(p.get("judged") for p in out["pairs"])
    if report is not None:
        report["answer_key_coherence"] = out
    return out
