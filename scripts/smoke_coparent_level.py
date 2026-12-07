"""A PATIENT-LEVEL co-parent inflates a VISIT-LEVEL child's pair.

WHAT THIS DOCUMENTS. The worst researcher-facing close miss on the
re-scored deliverable is an OVERSHOOT - `777_3 <- 6690_2`, source
+0.444 against a generated +0.721 - and an invented correlation is
the half this project treats as worse than a lost one, because it
reads as a finding.

Chased on fixtures, three mechanisms died by measurement before
this one survived: correlated parents (the child's pairs FADE and
the parents' own pair overshoots), a sparse pair on a small
fixture (seed noise), and a sparse pair at 20,000 rows (it fades).

THE SURGERY IS THE EVIDENCE, not the seed sweep. One frame, one
seed, only the BLUEPRINT edited:

    lab_b <- age, lab_a           +0.228
    lab_b <- lab_a                -0.012
    lab_b <- age, lab_a, n_proc   +0.228

`age` is declared patient-level and everything else visit-level,
so it is the LEVEL of the co-parent rather than the number of
parents - a row-level one beside it changes nothing.

AND NARROWING IT TO AN *IRRELEVANT* CO-PARENT WAS TRIED AND
REFUTED, so the next person need not repeat it. Two arms read
+0.1954 with `age` independent against -0.0177 with `age` driving
`lab_b`, which looks decisive - and a dose-response over five beta
values showed the CONTROL arm, with no age parent at all,
inflating at +0.2023 in one cell. Changing beta changes the FRAME,
so every cell re-rolls the bimodal regime this file records (eight
seeds 0.386-0.453, two at 0.648 and 0.661), and one seed per cell
cannot read through it. **The surgery below holds the frame AND
the seed fixed and edits only the blueprint, which is why it is
the evidence and the sweep is not.** Settling relevance needs
about ten seeds per cell.

THIS IS A CHARACTERIZATION TEST. It asserts the defect is STILL
HERE, so the shared net stays green for the team while the fault
is open. **Fixing the engine turns these red** - which is the
point: whoever fixes it must come back and rewrite the record,
and a limitation nobody pinned is one that gets re-litigated.
To arm it afterwards, flip the two assertions marked ARM ME.

AND THE SEED SWEEP IS WHY THIS LOOKS LIKE NOISE. Ten seeds of the
same construction: eight land 0.386 to 0.453 and two jump to
0.648 and 0.661, and both outliers carry exactly that blueprint
shape. A six-seed sample missed both and gave a clean 1/sqrt(n)
noise floor that was simply wrong - the distribution is two
regimes, not one.
"""
import copy
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np                                      # noqa: E402
import pandas as pd                                     # noqa: E402

from synthkit.blueprint import build                    # noqa: E402
from synthkit.discover import discover                  # noqa: E402
from synthkit.generate import generate                  # noqa: E402
from synthkit.pipeline import compare                   # noqa: E402

PASS = FAIL = 0
N_PAT, N_VIS, SEED, PAIR_R = 400, 6, 22, 0.45


def check(label, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("ok  {:3d}  {}".format(PASS, label))
    else:
        FAIL += 1
        print("FAIL: {}".format(label))


def fixture():
    rng = np.random.default_rng(1000 + SEED)
    n = N_PAT * N_VIS
    load = np.sqrt(PAIR_R)
    k = np.sqrt(1 - load ** 2)
    d = rng.normal(0, 1, n)
    return pd.DataFrame({
        "person_id": np.repeat(np.arange(N_PAT), N_VIS),
        "lab_a": 90 + 8 * (load * d + k * rng.normal(0, 1, n)),
        "lab_b": 40 + 5 * (load * d + k * rng.normal(0, 1, n)),
        # PATIENT-LEVEL and independent of both labs, so any
        # inflation it causes is an IRRELEVANT parent moving a
        # pair - the worse case, though not the only one.
        "age": np.repeat(rng.integers(30, 85, N_PAT),
                         N_VIS).astype(float),
        "n_proc": rng.poisson(2, n).astype(float)})


def forced(bp, parents):
    """The same blueprint with lab_b's parents replaced."""
    b = copy.deepcopy(bp)
    for r in b.get("relationships") or []:
        if str(r.get("child")) != "lab_b":
            continue
        r["parents"] = list(parents)
        ev = r.get("evidence") or {}
        for key in ("effect", "importance"):
            if isinstance(ev.get(key), dict):
                for kk in list(ev[key]):
                    if kk not in parents:
                        ev[key].pop(kk, None)
    return b


def arm(df, bp, parents):
    b = forced(bp, parents)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = generate(b, n_patients=N_PAT, seed=SEED)
        fid = compare(df, g, b, "person_id", None)
    for p in (fid.get("relationships") or {}).get("pairs") or []:
        if {"lab_a", "lab_b"} == {str(p.get("child")),
                                  str(p.get("parent"))}:
            return p.get("source"), p.get("generated")
    return None, None


def main():
    df = fixture()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cat = discover(df, group_by="person_id")
        bp = build(df, cat, group_by="person_id")

    lvl = {c: (m or {}).get("level")
           for c, m in (bp.get("columns") or {}).items()}
    check("the fixture is the shape the claim is about - `age` is "
          "declared PATIENT-level and the labs VISIT-level, or "
          "this measures something else (got {})".format(
              {k: lvl.get(k) for k in ("age", "lab_a", "lab_b")}),
          lvl.get("age") == "patient"
          and lvl.get("lab_a") == "visit"
          and lvl.get("lab_b") == "visit")

    with_age = arm(df, bp, ["age", "lab_a"])
    without = arm(df, bp, ["lab_a"])
    plus_row = arm(df, bp, ["age", "lab_a", "n_proc"])

    check("all three arms published the pair, so none of the "
          "comparisons below is between a number and an absence",
          all(a[0] is not None and a[1] is not None
              for a in (with_age, without, plus_row)))
    if any(a[0] is None for a in (with_age, without, plus_row)):
        print("\n{} FAILED".format(FAIL or 1))
        sys.exit(1)

    dep = lambda a: a[1] - a[0]                      # noqa: E731
    check("the SOURCE reading is identical across arms - one "
          "frame, so any difference below is the BLUEPRINT and "
          "not the data ({:.3f} / {:.3f} / {:.3f})".format(
              with_age[0], without[0], plus_row[0]),
          abs(with_age[0] - without[0]) < 1e-9
          and abs(with_age[0] - plus_row[0]) < 1e-9)

    # ARM ME: when the engine is fixed, these two flip.
    check("ARM ME - a PATIENT-level co-parent still inflates the "
          "pair ({:+.3f}); fixing the engine turns this red and "
          "the record must be rewritten".format(dep(with_age)),
          dep(with_age) > 0.08)
    check("ARM ME - and a ROW-level co-parent beside it does not "
          "cancel it ({:+.3f}), so it is the co-parent's LEVEL "
          "rather than the number of parents".format(dep(plus_row)),
          dep(plus_row) > 0.08)

    check("CONTROL - with the patient-level co-parent REMOVED the "
          "same frame and seed land the pair ({:+.3f}), which is "
          "what makes this the co-parent and not the "
          "fixture".format(dep(without)),
          abs(dep(without)) < 0.08)
    check("...and the two arms SEPARATE by more than the close "
          "band is wide at its tightest ({:.3f})".format(
              dep(with_age) - dep(without)),
          dep(with_age) - dep(without) > 0.10)

    print()

    # ---- THE EXTRACT READ, WHICH IS A BLUEPRINT QUERY ----
    #
    # Whether the extract's own misses have this SHAPE is a
    # property of artifacts already on disk, so `peek coparent`
    # answers it in seconds where a paired arm costs half an hour -
    # the precedent is `peek rerank`, which refuted a flag without
    # running it. Exercised on PLANTED artifacts so all three
    # branches run, which no single real run can be relied on to
    # contain.
    import importlib.util
    _sp = importlib.util.spec_from_file_location(
        "_pk", str(Path(__file__).resolve().parent / "peek.py"))
    _pk = importlib.util.module_from_spec(_sp)
    _sp.loader.exec_module(_pk)

    _bp = {"columns": {"age": {"level": "patient"},
                       "lab_a": {"level": "visit"},
                       "lab_b": {"level": "visit"},
                       "n_proc": {"level": "visit"}},
           "relationships": [
               {"child": "lab_b", "parents": ["age", "lab_a"],
                "evidence": {"importance": {"age": 0.03,
                                            "lab_a": 0.71}}},
               {"child": "n_proc", "parents": ["lab_a"],
                "evidence": {"importance": {"lab_a": 0.4}}}]}
    _fid = {"relationships": {"pairs": [
        {"child": "lab_b", "parent": "lab_a",
         "source": 0.444, "generated": 0.721},
        {"child": "n_proc", "parent": "lab_a",
         "source": 0.30, "generated": 0.22},
        {"child": "lab_b", "parent": "age",
         "source": float("nan"), "generated": 0.1}]}}
    _rows = _pk.coparent_rows(_bp, _fid)
    _by = {(r["child"], r["parent"]): r for r in _rows}

    check("the view finds the OVERSHOOT and names its "
          "patient-level co-parent with the published importance "
          "beside it",
          _by[("lab_b", "lab_a")]["patient_level"] == [("age", 0.03)]
          and abs(_by[("lab_b", "lab_a")]["departure"] - 0.277)
          < 1e-9)

    check("a pair whose child has NO patient-level co-parent "
          "reports none - without that control the view would "
          "flag everything",
          _by[("n_proc", "lab_a")]["patient_level"] == []
          and _by[("n_proc", "lab_a")]["departure"] < 0)

    # A NaN is neither an overshoot nor a fade, and counting it
    # either way moves a denominator - the fault this project
    # records across the receipts, the gate and the deck.
    check("an UNMEASURABLE pair is neither, so it cannot be "
          "counted as an overshoot",
          _by[("lab_b", "age")]["departure"] is None)

    # The co-parent is the child's OTHER parents: listing the pair
    # parent itself would make every multi-parent child look like
    # it has a co-parent of its own level.
    check("the PAIR parent is not listed as its own co-parent",
          "lab_a" not in _by[("lab_b", "lab_a")]["coparents"]
          and "age" in _by[("lab_b", "lab_a")]["coparents"])

    # IT ENCODES NO VERDICT, because the attempt to narrow the
    # defect to an IRRELEVANT co-parent was refuted by its own
    # control. A tool that had baked in the sharpened question
    # would now be wrong.
    _src = (Path(__file__).resolve().parent / "peek.py").read_text(
        encoding="utf-8")
    check("the view reports the importance and does NOT classify "
          "on it - the sharpened question is not established",
          "encodes no verdict" in _src.lower()
          and "imp {:.3f}" in _src)

    # ---- THE CONTROL ARM, WHICH THE REAL EXTRACT DEMANDED ----
    #
    # The first version of the view printed the overshoot share
    # with no fade arm beside it, and on the real extract that
    # would have let a reader draw the wrong conclusion: 16 of 66
    # overshoots carry a patient-level co-parent, which reads as a
    # finding until you see that 33 of 150 FADES carry one too.
    # Two and a bit points of separation against a twenty-point
    # bar. This project records the same fault in the curve census,
    # where one control arm refuted a caveat that sounded rigorous.
    #
    # PURE, because the whole content of that section is the branch
    # it chose, and this file records three reader-facing branches
    # whose mutation broke no check.
    _pts, _v = _pk.separates(66, 16, 150, 33)
    check("the REAL EXTRACT's own reading does NOT separate - 16 of "
          "66 overshoots against 33 of 150 fades, {:.2f} points, "
          "which is the measurement that stopped this becoming a "
          "diagnosis".format(_pts),
          _v == "DOES NOT SEPARATE" and abs(_pts - 2.24) < 0.01)

    check("a shape that genuinely separates is called so, or the "
          "verdict could never be positive and the section would "
          "be decoration",
          _pk.separates(66, 40, 150, 5)[1] == "SEPARATES")

    # An absent control is NOT a clean reading - the same branch the
    # linkage verdict already draws, and the reason a zero there
    # must not be read as safety.
    check("an EMPTY control arm is its own answer rather than a "
          "verdict - a share with nothing to compare against is "
          "not evidence in either direction",
          _pk.separates(66, 16, 0, 0) == (None, "NO CONTROL")
          and _pk.separates(0, 0, 150, 33)[1] == "NO CONTROL")

    check("the bar is the twenty points the curve census already "
          "uses, so two halves cannot come to disagree about what "
          "separating means",
          abs(_pk.SEPARATES_PTS - 20.0) < 1e-9)

    if FAIL:
        print("{} FAILED".format(FAIL))
        sys.exit(1)
    print("All {} checks passed.".format(PASS))


if __name__ == "__main__":
    main()
