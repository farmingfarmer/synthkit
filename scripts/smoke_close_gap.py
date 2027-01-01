"""Smoke: the close-gap diagnostic, which had no checks at all.

WHY THIS EXISTS, AND WHY IT IS LATE. `close_gap.py` was
written to answer one question - why the gate counts more
related pairs than a re-measure does - and then every number
it printed was quoted in a report. It had NO checks. This
project already recorded that exact fault for `peek.py` and
for `repair_inversions.py`: discipline applied to the
numerical path and not to the tooling that reads it.

THE LOAD-BEARING CHECK IS THE PROVENANCE GUARD. A whole
session of measurement was spent against an extract that
never produced the run being measured - 23,092 rows passed
where the run had recorded 55,428 - and every number looked
reasonable. The guard is what makes that loud, so it is
tested on a file deliberately holding the wrong row count,
and it must refuse BEFORE doing any work.

AND THE SIGN TEST IS THE ONE THAT KILLED A HYPOTHESIS. The
cap story survived for a session on sizes alone; the
arithmetic that refutes it is that a narrowed surface cannot
relate MORE pairs than the original. It is a function here so
a check can pin it, rather than a sentence inside a print.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import close_gap as CG                                 # noqa: E402

PASS = FAIL = 0


def check(label, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("ok  {:3d}  {}".format(PASS, label))
    else:
        FAIL += 1
        print("FAIL: {}".format(label))


def main():
    # ---- THE SIGN, WHICH IS THE WHOLE REFUTATION
    check("a re-measure relating MORE pairs than the run "
          "recorded reads `more` - the arithmetic that rules "
          "out a narrower token surface, since a cap that "
          "removed columns cannot add pairs",
          CG.surface_verdict(148, 137) == "more")
    check("...and FEWER reads `fewer`, which is the only "
          "shape a cap could produce",
          CG.surface_verdict(57, 137) == "fewer")
    check("...and equal counts read `same`, so a run with no "
          "surface difference does not get an explanation it "
          "does not need",
          CG.surface_verdict(137, 137) == "same")

    # ---- THE THREE BUCKETS ARE THREE DIFFERENT FINDINGS
    named = {"conds__has__A"}
    pairs = [("conds__has__A", "n"),        # named
             ("conds__has__Z", "n"),        # an indicator, unnamed
             ("age", "weight")]             # plain
    b = CG.classify_pairs(pairs, named, has="__has__")
    check("a pair touching an indicator the blueprint NAMES "
          "is bucketed `named` - both surfaces should hold "
          "it, so its absence from one is a defect rather "
          "than a surface difference",
          b["named"] == [("conds__has__A", "n")])
    check("...a pair on an indicator it does NOT name is "
          "`unnamed` - the re-measure deriving its own "
          "columns, which is a different finding",
          b["unnamed"] == [("conds__has__Z", "n")])
    check("...and a pair on plain columns is `plain`, so it "
          "cannot be quietly absorbed into either token "
          "explanation",
          b["plain"] == [("age", "weight")])
    check("the three buckets PARTITION the input - every pair "
          "lands in exactly one, so a census cannot report a "
          "total a reader can check and have it not add up",
          len(b["named"]) + len(b["unnamed"]) + len(b["plain"])
          == len(pairs))

    # ---- WHERE THE EXTRA TOKENS SIT, which is what decides
    #      whether the run's vocabulary explains the difference
    order = {"conds": ["t{:02d}".format(i) for i in range(40)]}
    tr = CG.token_ranks(
        [("conds__has__t30", "n"), ("conds__has__t05", "n"),
         ("conds__has__ZZZ", "n"), ("age", "weight")],
        order, 24, has="__has__")
    check("a token past a capped expansion's reach is bucketed "
          "BEYOND - if every extra token lands there, the "
          "vocabulary the run was built with accounts for all "
          "of them",
          [r[2] for r in tr["beyond"]] == ["t30"])
    check("...one INSIDE the cap refutes that for its pair, "
          "because a capped expansion would have reached it "
          "anyway",
          [r[2] for r in tr["inside"]] == ["t05"])
    check("...a token absent from the published list is "
          "counted apart rather than folded into either, "
          "since it is a third thing and a total a reader can "
          "check must add up",
          tr["unknown"] == 1)
    check("...and a pair with no indicator at all contributes "
          "nothing, so plain pairs cannot inflate the census",
          len(tr["beyond"]) + len(tr["inside"]) + tr["unknown"]
          == 3)

    # ---- A SOURCE THAT IS NOT A NUMBER IS A THIRD CASE
    _ex = [("a", "b"), ("c", "d"), ("e", "f"), ("g", "h")]
    _sx = {("a", "b"): 0.12, ("c", "d"): float("nan"),
           ("e", "f"): None}
    _cs = CG.strength_census(_ex, _sx)
    check("a weak but real source correlation is counted as a "
          "NUMBER - the only case the training-split "
          "explanation can reach",
          _cs["numeric"] == [0.12])
    check("...a NaN source is counted as UNMEASURABLE rather "
          "than folded into 0.0, which is what hid it and "
          "stopped either summary branch from firing",
          _cs["nan"] == 2)
    check("...and a pair with no source figure at all is a "
          "third thing again",
          _cs["absent"] == 1)
    check("the three counts ADD UP to the pairs handed in, so "
          "the report states a total a reader can check "
          "against its own categories",
          len(_cs["numeric"]) + _cs["nan"] + _cs["absent"]
          == len(_ex))

    # ---- IS THE PAIR IN THE CONTRACT? the fourth candidate,
    #      and the one that decides whether the gap is a defect
    #      or two surfaces answering different questions.
    _bp_e = {"relationships": [
        {"child": "y", "parents": ["x", "w"]},
        {"child": "q", "parents": ["r"]}]}
    _E, _N = CG.edge_index(_bp_e)
    check("every DECLARED edge is indexed from the contract, "
          "both directions kept distinct - `y <- x` and "
          "`x <- y` are different claims",
          ("y", "x") in _E and ("x", "y") not in _E
          and len(_E) == 3)
    check("...and every column taking part in a relationship "
          "is NAMED, parents included",
          _N == {"y", "x", "w", "q", "r"})
    check("a pair that IS a declared edge reads `declared` - "
          "the outcome that would make this gap a defect, "
          "since the run's own contract claims it",
          CG.edge_status(("y", "x"), _E, _N) == "declared")
    check("...the same pair reversed is marked as such rather "
          "than as absent, so an orientation difference cannot "
          "masquerade as a missing claim",
          CG.edge_status(("x", "y"), _E, _N)
          == "declared-reversed")
    check("...two declared columns with no edge BETWEEN them "
          "read `both-named-no-edge` - a correlation the "
          "contract never claimed, which is a difference of "
          "scope and not a loss",
          CG.edge_status(("y", "q"), _E, _N)
          == "both-named-no-edge")
    check("...one declared column reads `one-named`",
          CG.edge_status(("y", "zz"), _E, _N) == "one-named")
    check("...and neither declared reads `neither-named`, "
          "which would mean the re-measure is relating columns "
          "the blueprint knows nothing about",
          CG.edge_status(("aa", "zz"), _E, _N)
          == "neither-named")
    check("the five outcomes are DISTINCT, because collapsing "
          "any two of them hides the distinction the question "
          "turns on",
          len({CG.edge_status(pr, _E, _N) for pr in
               [("y", "x"), ("x", "y"), ("y", "q"),
                ("y", "zz"), ("aa", "zz")]}) == 5)

    # ---- AN ORIENTATION ARTIFACT IS NOT A MISSING PAIR
    check("a pair the run recorded the OTHER WAY ROUND is "
          "counted as an orientation artifact, not as a pair "
          "the run was missing - keying on (child, parent) "
          "would inflate the difference with pairs that are in "
          "both sets",
          CG.orientation_artifacts([("a", "b")], [("b", "a")])
          == 1)
    check("...and a genuinely new pair is NOT counted as one, "
          "so the explanation cannot absorb a real difference",
          CG.orientation_artifacts([("a", "b")], [("c", "d")])
          == 0)
    check("...and a pair present in the same direction counts "
          "as neither",
          CG.orientation_artifacts([("a", "b")], [("a", "b")])
          == 0)

    # ---- THE ORDER MAP, BUILT FROM A LIVE BLUEPRINT
    #
    # The census read `token` where a list marginal writes
    # `value`, so every lookup returned None and 29 real
    # published tokens were reported as unpublished. The first
    # check written for it asserted only that the FIELD exists
    # and did NOT go through the builder - so restoring the bug
    # produced zero failures and the fail-first said the fix
    # was untested. A check that cannot see the defect it was
    # written for is the fault this project keeps re-finding.
    # This drives `published_order` itself.
    import numpy as _np
    import pandas as _pd
    from synthkit import blueprint as _B
    from synthkit.discover import discover as _disc
    _n, _v = 40, 4
    _rng = _np.random.default_rng(3)
    _tok = ["t{:02d}".format(i) for i in range(6)]
    _sets = [";".join(sorted(_rng.choice(
        _tok, size=2, replace=False))) for _ in range(_n * _v)]
    _df = _pd.DataFrame({
        "person_id": _np.repeat(
            ["P{:03d}".format(i) for i in range(_n)], _v),
        "conds": _sets,
        "num": _np.round(_rng.normal(0, 1, _n * _v), 3)})
    _bpl = _B.build(_df, _disc(_df, group_by="person_id",
                               seed=1), group_by="person_id")
    _ord = CG.published_order(_bpl)
    check("the order map is built from a LIVE blueprint and "
          "names the set column it published",
          "conds" in _ord and bool(_ord["conds"]))
    check("...and its entries are the REAL token labels, not "
          "`None` - the check that was missing, and the reason "
          "a misspelled field reported 29 published tokens as "
          "unpublished",
          all(t in _tok for t in _ord["conds"])
          and "None" not in _ord["conds"])
    check("...so a token the blueprint published RESOLVES "
          "through the census rather than falling into the "
          "unknown bucket, which is the observable the fault "
          "actually changed. The token comes from the SOURCE "
          "data, not from the map - taking it from the map "
          "made the check self-fulfilling, since under the bug "
          "the map held `None` and `None` then resolved",
          CG.token_ranks(
              [("conds__has__" + _tok[0], "num")],
              _ord, 99, has="__has__")["unknown"] == 0)

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        run = d / "run"
        run.mkdir()
        (run / "blueprint.json").write_text(
            json.dumps({"id_column": "pid",
                        "relationships": [],
                        "columns": {}}), encoding="utf-8")
        (run / "fidelity.json").write_text(
            json.dumps({"relationships":
                        {"compared": 2,
                         "pairs": [{"child": "a",
                                    "parent": "b",
                                    "kind": "numeric",
                                    "source": 0.5,
                                    "delta": 0.0}]}}),
            encoding="utf-8")
        (run / "generated.csv").write_text(
            "pid,a,b\n1,1,2\n", encoding="utf-8")
        # THE RUN SAYS IT READ FOUR ROWS. The source below
        # holds two, which is the fault being reproduced.
        (run / "provenance.json").write_text(
            json.dumps({"rows_read": 4}), encoding="utf-8")
        wrong = d / "wrong.csv"
        wrong.write_text("pid,a,b\n1,1,2\n2,3,4\n",
                         encoding="utf-8")

        rc = CG.pair_diff(str(run), str(wrong))
        check("the PROVENANCE GUARD refuses a source whose row "
              "count is not the one the run recorded reading - "
              "the check that would have saved a whole session "
              "of measurement against the wrong extract",
              rc == 2)

        r = subprocess.run(
            [sys.executable, str(ROOT / "scripts"
                                 / "close_gap.py"),
             str(run), "--pairs", str(wrong)],
            capture_output=True, text=True, timeout=600)
        # THE GUARD NOW PREFERS A CONTENT DIGEST, because a
        # basename cannot identify a file when six of that name
        # AND that row count sit on the machine holding the
        # data. The refusal is the property; which test produced
        # it is reported rather than assumed.
        out_all = (r.stdout or "") + (r.stderr or "")
        check("...and it says so through the process boundary, "
              "naming the reason rather than printing a bare "
              "refusal",
              "STOPPED" in out_all
              and ("digests differ" in out_all
                   or "recorded reading" in out_all))

        # AND IT MUST REFUSE BEFORE DOING THE WORK. A guard
        # that fires after a ten-minute `compare()` has
        # already spent the ten minutes, and on a real extract
        # that is the whole cost it exists to avoid.
        check("...and it refuses WITHOUT re-measuring - no "
              "fidelity output appears, so the guard runs "
              "before the expensive compare rather than after "
              "it",
              "THE TWO PAIR SETS" not in r.stdout)

        # ---- THE DECLARED MODE, END TO END ON A REAL RUN
        #
        # The account is written by whatever build produced a
        # run, so a run whose artifacts PREDATE it carries
        # none - and the only way to see it for such a run is
        # to measure again. This mode is how any run directory
        # answers the question that cost a week. The guard
        # must still come first.
        rcD = CG.declared(str(run), str(wrong))
        check("the declared mode carries the SAME provenance "
              "guard, so it cannot answer the question against "
              "a source that never produced the run",
              rcD == 2)

        # A real little run, built here, so the mode is
        # exercised rather than asserted.
        import numpy as _np2
        import pandas as _pd2
        from synthkit import blueprint as _B2
        from synthkit.discover import discover as _d2
        from synthkit.generate import generate as _g2
        _n2, _v2 = 120, 4
        _N2 = _n2 * _v2
        _r2 = _np2.random.default_rng(5)
        _x2 = _r2.normal(0, 1, _N2)
        _df2 = _pd2.DataFrame({
            "person_id": _np2.repeat(
                ["P{:03d}".format(i) for i in range(_n2)], _v2),
            "visit": _np2.tile(_np2.arange(_v2), _n2),
            "x": _np2.round(_x2, 3),
            "y": _np2.round(2 * _x2
                            + _r2.normal(0, 0.4, _N2), 3)})
        _bp2 = _B2.build(_df2, _d2(_df2, group_by="person_id",
                                   seed=1),
                         group_by="person_id")
        _rd2 = d / "live"
        _rd2.mkdir()
        (_rd2 / "blueprint.json").write_text(
            json.dumps(_bp2), encoding="utf-8")
        _g2(_bp2, n_patients=_n2, seed=3).to_csv(
            _rd2 / "generated.csv", index=False)
        _sp2 = d / "live_src.csv"
        _df2.to_csv(_sp2, index=False)
        import io as _io2
        import contextlib as _cx2
        _buf = _io2.StringIO()
        with _cx2.redirect_stdout(_buf):
            _rc2 = CG.declared(str(_rd2), str(_sp2))
        _out2 = _buf.getvalue()
        check("...and on a live run it PRINTS the account, "
              "reading it off a fresh measure rather than "
              "needing the run to have carried it",
              _rc2 == 0 and "DECLARED-EDGE ACCOUNT" in _out2
              and "declared" in _out2)
        check("...including whether it BALANCES, which is the "
              "line that says no edge is dropped by a path "
              "nothing counts",
              "balances" in _out2 and "YES" in _out2)
        check("...and it renders the gate through the GATE's "
              "own reporter, so this mode cannot drift from "
              "the terminal or the bench",
              "M0 gate on" in _out2)

        # ---- USAGE NAMES EVERY MODE
        r2 = subprocess.run(
            [sys.executable, str(ROOT / "scripts"
                                 / "close_gap.py")],
            capture_output=True, text=True, timeout=300)
        check("no arguments prints the usage for ALL modes "
              "including --pairs, rather than running "
              "something - an unknown argument falling through "
              "to a default ran a five-seed demo on this "
              "project once",
              r2.returncode == 2
              and "--pairs" in r2.stdout
              and "--surface" in r2.stdout)

        # ---- A MISSING OUTPUT IS A SENTENCE, NOT A STACK
        bare = d / "bare"
        bare.mkdir()
        (bare / "blueprint.json").write_text(
            json.dumps({"relationships": []}),
            encoding="utf-8")
        (bare / "fidelity.json").write_text(
            json.dumps({"relationships": {}}),
            encoding="utf-8")
        rc3 = CG.pair_diff(str(bare), str(wrong))
        check("a run with no generated.csv is refused with the "
              "reason rather than raising",
              rc3 == 1)

    # ---- THE THIRD BUCKET, which a count by SUBTRACTION
    #      cannot have. close was derived as
    #      `len(strong) - len(miss)`, so a pair whose generated
    #      correlation is NOT FINITE - the output never emitted
    #      that token, so there is nothing to correlate - landed
    #      in CLOSE, the flattering side. On the real extract
    #      that read 130 against the gate's 127, on three pairs
    #      of one never-emitted indicator.
    def _plant(tmp, pairs_close):
        run = tmp / "run"
        run.mkdir()
        (run / "blueprint.json").write_text(
            json.dumps({"id_column": "pid",
                        "relationships": [], "columns": {}}),
            encoding="utf-8")
        rows = []
        for i in range(6):                     # inside 0.2
            rows.append({"child": "c{}".format(i), "parent": "p",
                         "kind": "numeric", "source": 0.5,
                         "delta": 0.05})
        for i in range(3):                     # genuine misses
            rows.append({"child": "m{}".format(i), "parent": "p",
                         "kind": "numeric", "source": 0.5,
                         "delta": 0.45})
        for i in range(2):                     # NOT MEASURABLE
            rows.append({"child": "x__has__T{}".format(i),
                         "parent": "p", "kind": "numeric",
                         "source": 0.5,
                         "generated": float("nan"),
                         "delta": float("nan")})
        (run / "fidelity.json").write_text(
            json.dumps({"summary": {"pairs_close": pairs_close},
                        "relationships": {"compared": len(rows),
                                          "pairs": rows}}),
            encoding="utf-8")
        return run

    def _cg(run):
        r = subprocess.run(
            [sys.executable,
             str(ROOT / "scripts" / "close_gap.py"), str(run)],
            capture_output=True, text=True, timeout=600)
        return r.returncode, (r.stdout or "") + (r.stderr or "")

    with tempfile.TemporaryDirectory() as td:
        rc, out = _cg(_plant(Path(td), 6))
        check("a pair whose delta is NOT FINITE is reported NOT "
              "MEASURABLE - neither close nor a miss, because "
              "the output has no variation to correlate",
              "NOT MEASURABLE: 2 [two]" in out)
        check("...so the CLOSE headline is the direct count, "
              "not the subtraction - six of eleven, where "
              "subtracting the three misses gives eight and "
              "silently counts the unmeasurable pairs as close",
              "(CLOSE): 6 [six]" in out
              and "(CLOSE): 8 [eight]" not in out)
        check("...and the three buckets are reported together, "
              "so a reader can check they add up rather than "
              "being handed one derived number",
              "MISSING close: 3 [three]" in out)
        check("...and the run is accepted when its own "
              "pairs_close agrees",
              rc == 0 and "BY MECHANISM" in out)
        # THE MECHANISM COUNT DECIDES WHERE A FIX WOULD PAY, so
        # it crosses in words. Unspelled, the real extract's
        # largest group - ten cross-set token pairs - rendered
        # as "1" on the data machine's screen and read as the
        # smallest, which is the opposite instruction.
        mech = [l for l in out.splitlines()
                if "worst drift" in l]
        check("every BY MECHANISM line spells its COUNT, not "
              "only its drift - a dropped zero turned the "
              "biggest group into the smallest on the one "
              "channel this number is read over",
              bool(mech) and all("[three]" in l or "[" in
                                 l.split("worst drift")[0]
                                 for l in mech))

    # AND THE HEADLINE IS CROSSED AGAINST THE NUMBER IT IS
    # EXPLAINING. The docstring claimed this tool could not
    # disagree with the gate, which is how a three-pair
    # disagreement went unnoticed; a mechanism table printed
    # beside a count the release verdict does not share is a
    # breakdown of a different pair set.
    with tempfile.TemporaryDirectory() as td:
        rc, out = _cg(_plant(Path(td), 8))
        check("a run whose recorded pairs_close DISAGREES with "
              "the recomputed headline is refused by name - the "
              "self-check the false docstring stood in for",
              rc == 2 and "disagrees with the gate" in out)
        check("...and the mechanism table is WITHHELD rather "
              "than printed under a contradicting number, the "
              "rule `curve_why` already follows",
              "BY MECHANISM" not in out)

    # AN ABSENT FIELD IS A WEAKER ANSWER, NOT A MISMATCH - an
    # older run cannot be judged on a field it predates.
    with tempfile.TemporaryDirectory() as td:
        run = _plant(Path(td), 6)
        f = json.loads((run / "fidelity.json").read_text(encoding="utf-8"))
        f.pop("summary")
        (run / "fidelity.json").write_text(json.dumps(f),
                                           encoding="utf-8")
        rc, out = _cg(run)
        check("a run that records no pairs_close is still read, "
              "saying the headline could not be crossed - absent "
              "is not the same fact as a mismatch",
              rc == 0 and "could not be crossed" in out
              and "BY MECHANISM" in out)

    print()
    if FAIL:
        print("{} FAILED".format(FAIL))
        sys.exit(1)
    print("All {} checks passed.".format(PASS))


if __name__ == "__main__":
    main()
