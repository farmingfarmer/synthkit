"""Putting time in the columns, and getting the visits back out.

THE ROUND TRIP IS THE FOUNDATION. Every number this approach
produces downstream is read off an unfolded frame, so if the
reshape loses a visit, reorders one, or invents a cell, the whole
experiment measures its own plumbing. That check is first and the
fixture is built so it can actually fail.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from synthkit import widen as W                      # noqa: E402
from synthkit.discover import LAG_SUFFIXES           # noqa: E402

PASS = FAIL = 0


def check(label, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("ok  {:3d}  {}".format(PASS, label))
    else:
        FAIL += 1
        print("FAIL: {}".format(label))


def fixture(seed=11):
    """Three patients with RAGGED visit counts, rows OUT OF ORDER.

    Both properties are load-bearing. Ragged counts mean a block
    size of two cannot divide evenly, so the remainder path is
    exercised rather than assumed. Rows out of clock order mean a
    reshape that trusts the FILE layout gets a different answer
    from one that reads the dates - and this file records a real
    source whose rows are monotone within a patient on only 47.5%
    of patients.
    """
    r = np.random.RandomState(seed)
    # BIG ENOUGH FOR THE DATE PARSER TO CALL IT A DATE. `dates.
    # numeric_days` needs 20 readable values before it will treat
    # a column as a clock, and the first version of this fixture
    # had eleven rows - so the reshape refused, correctly, and the
    # suite died instead of testing anything.
    rows = []
    for pid, nvis in (("P01", 4), ("P02", 5), ("P03", 2),
                      ("P04", 3), ("P05", 6), ("P06", 2),
                      ("P07", 5), ("P08", 4)):
        for v in range(nvis):
            rows.append({
                "person_id": pid,
                "visit_date": "2021-%02d-%02d" % (1 + v, 1 + 2 * v),
                "n_cond": int(3 + v),
                "site": "A" if v % 2 else "B",
                "sev": float(r.normal(10, 1)),
                # CONSTANT WITHIN THE PATIENT, so its lagged copy
                # would equal itself on every row. The fixture had
                # none and could not exercise the exclusion.
                "sex": "F" if pid in ("P01", "P03", "P05", "P07") else "M",
            })
    df = pd.DataFrame(rows)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def main():
    df = fixture()
    GB, TC = "person_id", "visit_date"

    # the fixture must contain the thing the checks are about
    counts = df.groupby("person_id").size().to_dict()
    check("the fixture has RAGGED visit counts, so a block size of "
          "two cannot divide evenly and the remainder path is "
          "exercised: {}".format(counts),
          any(n % 2 for n in counts.values()))
    byrow = df.groupby("person_id")[TC].apply(
        lambda s: list(s) == sorted(s)).to_dict()
    check("...and the rows are OUT of clock order, so a reshape "
          "that trusts the file layout gives a different answer "
          "from one that reads the dates",
          not all(byrow.values()))

    # ---- THE ROUND TRIP.
    wide = back = None
    raised = None
    try:
        wide = W.widen(df, GB, TC, lags=1, overlap=False)
        back = W.unfold(wide, GB, TC, lags=1)
    except Exception as exc:                        # noqa: BLE001
        raised = "{}: {}".format(type(exc).__name__, exc)
    check("the reshape RUNS at all - a raise here would kill the "
          "suite before any FAIL line, which reads the same as a "
          "check that never ran{}".format(
              "" if raised is None else " (" + raised + ")"),
          wide is not None and back is not None)
    if wide is None:
        print()
        print("1 of {} checks failed.".format(PASS + FAIL))
        sys.exit(1)

    def ordered(frame):
        f = frame.copy()
        f["_t"] = pd.to_datetime(f[TC])
        f = f.sort_values([GB, "_t"], kind="stable")
        return f.drop(columns=["_t"]).reset_index(drop=True)

    src = ordered(df)
    keep = []
    for pid, grp in src.groupby(GB, sort=False):
        keep.append(grp.iloc[:(len(grp) // 2) * 2])
    src_blocks = pd.concat(keep).reset_index(drop=True)
    got = ordered(back)

    check("UNFOLD(WIDEN(x)) returns exactly the visits it kept, in "
          "clock order, cell for cell - the foundation every "
          "number downstream rests on ({} rows)".format(len(got)),
          len(got) == len(src_blocks)
          and all(
              str(got[c].iloc[i]) == str(src_blocks[c].iloc[i])
              for c in src_blocks.columns
              for i in range(len(got))))
    check("...and it drops ONLY the remainder visit a block cannot "
          "hold, rather than silently losing more: {} of {}".format(
              len(got), len(df)),
          len(df) - len(got) == sum(n % 2 for n in counts.values()))

    # ---- NO INVENTED CELLS.
    check("the reshape introduces no empty cell - a window needs "
          "every slot filled, so 'no such visit' is never written "
          "as 'nobody recorded it'",
          int(wide.isna().sum().sum()) == 0)

    # ---- THE SUFFIX IS NOT ONE DISCOVERY FOLDS AWAY.
    lagged = [c for c in wide.columns if "__lag" in c]
    check("the widened columns do NOT end with a suffix discovery "
          "folds to the base name - `__prev` and `__delta` are "
          "scaffolding standing in for one column, and a widened "
          "column is a column in its own right ({} columns)".format(
              len(lagged)),
          lagged and not any(c.endswith(s)
                             for c in lagged for s in LAG_SUFFIXES))

    # ---- THE GAP IS EXACT ARITHMETIC, so the identity tier can
    # find and enforce it rather than drawing it independently.
    d_cur = pd.to_datetime(wide[TC])
    d_lag = pd.to_datetime(wide[W.lag_name(TC, 1)])
    days = (d_cur - d_lag).dt.days.astype(float)
    check("the gap column is exactly current minus previous in "
          "days, which is what lets the engine's own arithmetic "
          "identity detection bind the three together",
          bool(np.allclose(days.to_numpy(),
                           wide[W.gap_name(1)].to_numpy())))
    check("...and every gap is positive, so the window really is "
          "ordered oldest-first",
          bool((wide[W.gap_name(1)] > 0).all()))

    # ---- OVERLAP SEES EVERY TRANSITION; BLOCKS LOSE THE SEAMS.
    wo = W.widen(df, GB, TC, lags=1, overlap=True)
    adjacent = sum(n - 1 for n in counts.values())
    check("a sliding window sees EVERY adjacent transition, which "
          "is why fitting uses it: {} of {}".format(
              len(wo), adjacent),
          len(wo) == adjacent)
    check("...and non-overlapping blocks see fewer, because the "
          "transitions straddling a seam are not modelled - the "
          "cost of an unambiguous unfold, measured rather than "
          "assumed: {} of {}".format(len(wide), adjacent),
          0 < len(wide) < len(wo))

    # ---- A PATIENT TOO SHORT FOR A WINDOW CONTRIBUTES NOTHING.
    short = pd.DataFrame([{
        "person_id": "P99", "visit_date": "2021-01-01",
        "n_cond": 1, "site": "A", "sev": 1.0}])
    w2 = W.widen(pd.concat([df, short], ignore_index=True),
                 GB, TC, lags=1, overlap=False)
    check("a patient with a single visit contributes no widened "
          "row at all, rather than a row half full of blanks",
          "P99" not in set(w2[GB].astype(str)))

    # ---- THE WIDTH IS REPORTED, because it is the first risk.
    cen = W.census(wide, GB)
    check("the reshape reports what it cost in width - this "
          "engine has died once at 4,326 encoded dimensions, and "
          "a file column count understates that ({} columns from "
          "{})".format(cen["columns"], len(df.columns)),
          cen["columns"] > len(df.columns)
          and cen["lagged_columns"] > 0 and cen["gap_columns"] == 1)

    # ---- A PATIENT-LEVEL COLUMN MUST NOT BE LAGGED. Its lagged
    # copy is IDENTICAL to itself on every row, so discovery
    # publishes a perfect relationship that is true and vacuous -
    # and it spends a predictor slot and a relationship on it.
    # Measured on the extract-shaped fixture: 6 of 40 columns are
    # patient-level and all 6 lagged copies matched their own base
    # column on every row.
    rep = {}
    try:
        w3 = W.widen(df, GB, TC, lags=1, overlap=True, report=rep)
        wraise = None
    except Exception as exc:
        w3, wraise = None, "{}: {}".format(type(exc).__name__, exc)
    check("the reshape accepts a report dict at all ({})".format(
              wraise or "ok"),
          wraise is None and w3 is not None)
    if w3 is None:
        w3 = W.widen(df, GB, TC, lags=1, overlap=True)
        rep = {}
    plevel = [c for c in df.columns
              if c != GB
              and (df.groupby(GB)[c].nunique(dropna=False) <= 1).all()]
    check("a column that is CONSTANT within a patient is not "
          "lagged - its lag equals itself, so the relationship "
          "would be vacuous ({} patient-level: {})".format(
              len(plevel), plevel[:4]),
          len(plevel) >= 1
          and not any(W.lag_name(c, 1) in w3.columns for c in plevel))

    check("and the reshape SAYS which columns it declined to lag, "
          "because a column silently absent from the widening is "
          "indistinguishable from one nobody looked at",
          sorted(rep.get("patient_level") or []) == sorted(plevel))

    check("while every VISIT-level column still gets its lag - a "
          "blanket exclusion would be the fix removing the thing "
          "it is for",
          all(W.lag_name(c, 1) in w3.columns
              for c in df.columns
              if c != GB and c not in plevel))

    # ---- UNFOLD MUST SURVIVE A MISSING LAG PARTNER. Generation
    # does not return the frame it was given: the engine INVENTS
    # `visit_number` where entities repeat, so a generated widened
    # frame carries a base column with no `__lag1` beside it. The
    # real run died on exactly that KeyError, and the round-trip
    # check could not see it because widen/unfold on one frame is
    # symmetric by construction.
    gen_like = w3.drop(columns=[W.lag_name("sev", 1)])
    rep2 = {}
    try:
        back2 = W.unfold(gen_like, GB, TC, lags=1, report=rep2)
        crashed = None
    except Exception as exc:
        back2, crashed = None, "{}: {}".format(type(exc).__name__, exc)
    check("unfolding a frame whose base column lost its lag "
          "partner does not raise - the engine changes the column "
          "set between fit and generate ({})".format(
              crashed or "no raise"),
          crashed is None and back2 is not None)

    check("and the columns it could only carry forward are NAMED, "
          "because carrying a current value backwards is right for "
          "a patient-level column and a guess for anything else",
          "sev" in set(rep2.get("carried_forward") or []))

    print()
    if FAIL:
        print("{} of {} checks failed.".format(FAIL, PASS + FAIL))
        sys.exit(1)
    print("All {} checks passed.".format(PASS))


if __name__ == "__main__":
    main()
