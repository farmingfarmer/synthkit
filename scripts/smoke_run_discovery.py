"""Smoke: the one command a person actually types, run as a person
would type it.

This is the only suite that exercises the CLI as a SUBPROCESS. Every
other check imports the modules directly, which cannot catch an
argument that does not parse, an import that only resolves on this
machine, or a file that never gets written. The path this tests is the
one that runs where it cannot be debugged.

Failure messages are checked too. A traceback on a Windows terminal
five hundred miles away costs a round trip; a sentence does not.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
# A SCRIPT'S sys.path[0] IS ITS OWN DIRECTORY, not the tree root, so
# a late `from synthkit import ...` inside main() works only where
# the package happens to be INSTALLED. On the data machine - which
# runs a zipball extract with no install, the flow docs/WINDOWS.md
# documents - this suite CRASHED after 58 passing checks. A crash
# emits no `FAIL:` line at all, so a grep for failures found none
# and only the net's own per-suite verdict named it.
sys.path.insert(0, str(ROOT))
CLI = str(ROOT / "scripts" / "run_discovery.py")

PASS = FAIL = 0


def check(label, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("ok  {:2d}  {}".format(PASS + FAIL, label))
    else:
        FAIL += 1
        print("FAIL: {}".format(label))


def run(args):
    return subprocess.run([sys.executable, "-W", "ignore", CLI] + args,
                          capture_output=True, text=True, cwd=str(ROOT))


def build(path, n_pat=90, n_vis=6, seed=4):
    r = np.random.RandomState(seed)
    rows = []
    vid = 0
    for p in range(n_pat):
        sex = r.choice(["F", "M"])
        for v in range(n_vis):
            vid += 1
            x = r.uniform(0, 10)
            rows.append({
                "person_id": "P{:04d}".format(p),
                "visit_id": vid,
                "visit_start_date": "2021-{:02d}-{:02d}".format(
                    (v % 12) + 1, (v % 27) + 1),
                # ~6% IMPOSSIBLE DAYS - counted on vid, the per-ROW
                # counter, not on v, which only runs 0..5 and would
                # make one row in six bad. That is 16.7%, over the 0.9
                # bar, so the column stops being a date at all and
                # there is nothing left to warn about. Real extracts carry typing
                # errors, those rows become MISSING, and a coverage
                # loss that size passes the 0.05 bar silently - which
                # is the direction a whole column was destroyed in
                # once. The run has to say so out loud.
                "collected_date": ("2021-02-30" if vid % 16 == 0
                                   else "2021-{:02d}-{:02d}".format(
                                       (v % 12) + 1, (v % 27) + 1)),
                "sex": sex,
                "x": round(x, 4),
                "y": round(2.5 * x + r.normal(0, 0.8), 4),
                "lab": (round(r.normal(40, 6), 3)
                        if r.random_sample() < 0.5 else ""),
            })
    pd.DataFrame(rows).to_csv(path, index=False)



def _cp_off_by_build(gen):
    """True when this run simply had no copied column to model.

    ABSENT IS NOT THE SAME FACT AS OFF. The tier records a row per
    column it chose rows for, so a blueprint declaring no `==`
    constraint produces no field at all - and demanding the key
    unconditionally would fail every run on a frame with no
    copies, which is most fixtures.
    """
    return not (gen.get("copied_columns") or gen.get("copies"))

def main():
    tmp = Path(tempfile.mkdtemp(prefix="synthkit_cli_"))
    src = tmp / "tidy.csv"
    build(src)

    # ---- the failures a person will actually hit -----------------
    r = run(["--src", str(tmp / "nope.csv"), "--out", str(tmp / "a")])
    check("a missing input file is a SENTENCE, not a traceback - a "
          "stack trace on a terminal that cannot be debugged costs a "
          "round trip",
          r.returncode == 2 and "no such file" in r.stderr
          and "Traceback" not in r.stderr)

    r = run(["--src", str(src), "--out", str(tmp / "b"),
             "--group-by", "not_a_column"])
    check("a wrong --group-by names the column AND lists what is "
          "there, so the fix does not need another round trip",
          r.returncode == 2 and "not_a_column" in r.stderr
          and "person_id" in r.stderr)

    # ---- the real run --------------------------------------------
    out = tmp / "run"
    r = run(["--src", str(src), "--out", str(out), "--generate",
             "--patients", "80"])
    check("the command completes", r.returncode == 0)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])

    for name in ("catalogue.json", "blueprint.json", "findings.txt",
                 "generated.csv", "fidelity.json", "provenance.json"):
        check("it writes {}".format(name), (out / name).exists())

    check("the run echoes the settings it actually received, so a "
          "flag that never arrived is visible in the log instead of "
          "being mistaken for a broken fix",
          "invocation:" in r.stdout and "--src" in r.stdout)
    check("...and says plainly when no --time-col was given, which is "
          "the case that looked identical to the flag being ignored",
          "the axis will be DETECTED" in r.stdout)
    check("progress is reported with a clock, so a run that takes "
          "minutes does not look hung",
          "columns," in r.stdout or "searching" in r.stdout)
    check("the run NAMES the columns it read as dates and the format "
          "it read them under - a date silently typed as something "
          "else is how 88% of one column became a sentinel",
          "read as dates:" in r.stdout
          and "visit_start_date (%Y-%m-%d)" in r.stdout)
    check("...and WARNS when values did not parse, because those rows "
          "become missing and a coverage loss that size clears the "
          "0.05 bar without anyone seeing it",
          "WARNING collected_date:" in r.stdout
          and "became MISSING" in r.stdout)
    check("...and does NOT warn about a column whose dates are all "
          "valid, or the warning means nothing",
          "WARNING visit_start_date:" not in r.stdout)
    check("nothing is written outside the directory the user chose",
          sorted(p.name for p in tmp.iterdir())
          == ["b", "run", "tidy.csv"])

    bp = json.loads((out / "blueprint.json").read_text(encoding="utf-8"))
    check("the blueprint validates - it was just built, so a problem "
          "here is a bug and not an edit",
          bp.get("blueprint_version") is not None)
    check("the identifier was dropped rather than modeled",
          "visit_id" in (bp["excluded"]["identifiers"]))
    check("dynamics were measured into it, so the generator can "
          "reproduce missingness runs and steadiness",
          "dynamics" in bp["columns"]["lab"])

    # WHAT MADE THIS. A synthetic file that circulates without its
    # provenance is one somebody eventually analyses believing it is
    # real, or compares against a run it has nothing to do with.
    prov = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    check("the run records what produced it - source, settings, seed "
          "and the code fingerprint",
          prov["source"]["name"] == src.name
          and prov["settings"]["seed"] is not None
          and prov["settings"]["group_by"] == "person_id"
          and prov["source"]["rows_read"] > 0)
    # WHICH STACK IT RAN ON, not just which commit.
    #
    # This project has twice been bitten by a version it had not
    # recorded - pandas 3 turning a FutureWarning into a TypeError,
    # and Python 3.14 turning a latent help-string bug into a crash
    # - and both were diagnosed after the fact by asking a machine
    # what was installed. It matters more in a container, where the
    # IMAGE is the environment: measured, the deployment image
    # carries pandas 3.1.1 where this machine and the data machine
    # both run 3.0.5, because the Dockerfile pins the interpreter
    # and pip resolves the libraries fresh.
    import numpy as _np_v
    import pandas as _pd_v
    _stk = prov.get("stack") or {}
    check("the run records the STACK it ran on, not only the "
          "commit - two runs of the same code can differ by a "
          "library nobody wrote down",
          set(_stk) >= {"python", "pandas", "numpy", "sklearn",
                        "scipy"})

    check("...and the recorded versions are the ones ACTUALLY "
          "installed, so a stale or wrongly-keyed write cannot "
          "pass - a provenance field nobody checks is the "
          "read-but-not-used fault in the one file a reviewer "
          "trusts",
          _stk.get("pandas") == _pd_v.__version__
          and _stk.get("numpy") == _np_v.__version__
          and _stk.get("python", "").startswith(
              "{}.{}".format(*__import__("sys").version_info[:2])))

    check("...and nothing in that block is a path or a machine "
          "name, because this file travels with the output",
          all(v is None or (len(str(v)) < 24 and "/" not in str(v)
                            and "\\" not in str(v))
              for v in _stk.values()))

    check("...and names the source rather than pathing it, because "
          "this file travels with the output and the path on that "
          "machine carries a work login",
          "\\" not in prov["source"]["name"]
          and "/" not in prov["source"]["name"]
          and "Users" not in json.dumps(prov))
    check("...and records the k its privacy rests on",
          prov["privacy"]["k"] == 10)


    # A LIST-VALUED COLUMN GETS ITS OWN FIXTURE AND ITS OWN RUN.
    #
    # It was briefly added to the shared one above, which shifted the
    # skill estimate on the planted pair by about two points - enough
    # to push it over the 97% near-deterministic cut and break three
    # unrelated checks. A fixture many checks depend on is not the
    # place to add a column.
    lst = tmp / "listy.csv"
    with lst.open("w", encoding="utf-8", newline="") as fh:
        fh.write("person_id,active_drugs,v\n")
        rr = np.random.RandomState(2)
        opts = ["asp", "met", "ins", "war", "sta", "ome"]
        for p_ in range(120):
            for _v in range(6):
                combo = ";".join(sorted(rr.choice(
                    opts, rr.randint(1, 4), replace=False)))
                fh.write("P{:04d},{},{}\n".format(
                    p_, combo, round(float(rr.normal(10, 2)), 3)))
    rl = run(["--src", str(lst), "--out", str(tmp / "lout"),
              "--group-by", "person_id"])
    # This was a WARNING while nothing could model a set-valued
    # column. Now that one is modeled as a set, the honest report is
    # what it became - and warning about a solved problem would be
    # the validator mistake again.
    check("a column holding SEVERAL values in one field is modeled "
          "as a SET and the run says so, rather than leaving it to "
          "look like rare labels",
          "SET of" in rl.stdout and "active_drugs" in rl.stdout)
    check("...and it is NOT still reported as a problem, because it "
          "is no longer one",
          "could NOT be modeled as sets" not in rl.stdout)
    check("...while a plain categorical is not called a set either",
          "SET of" not in r.stdout)

    # THE CHEAP CHECK SHOULD NOT RUN LAST. Every silent fault this
    # tool has had was a column read as the wrong type, and the
    # listing that catches them sat behind minutes of discovery. On a
    # file nobody has looked at, that is the wrong way round.
    tout = tmp / "typesonly"
    rt = run(["--src", str(src), "--out", str(tout),
              "--group-by", "person_id", "--types-only"])
    check("--types-only reports how every column was typed",
          rt.returncode == 0 and "column types:" in rt.stdout
          and "visit_start_date" in rt.stdout)
    check("...and STOPS there - no catalogue, no blueprint, nothing "
          "generated, which is the whole point of it being quick",
          not (tout / "catalogue.json").exists()
          and not (tout / "generated.csv").exists())
    check("...and says so, rather than leaving a half-finished "
          "directory looking like a failed run",
          "Nothing was discovered" in rt.stdout
          or "nothing was generated" in rt.stdout)

    txt = (out / "findings.txt").read_text(encoding="utf-8")
    # THE COUNTS DO NOT NAME THE COLUMNS. Five different subsets of
    # columns fail five different checks, and answering "can I use
    # this one" meant cross-referencing fidelity.json by hand.
    check("findings.txt ends with a per-COLUMN verdict, so a reader "
          "learns which columns to distrust rather than only how many",
          "WHICH COLUMNS TO BE CAREFUL WITH" in txt)
    check("...and says what a column's ABSENCE from that list means, "
          "so a clean run is not read as a guarantee",
          "passed every check this run makes" in txt
          and "not the same as being" in txt)
    check("findings.txt states the relationship in words a reader can "
          "act on, naming the columns", "y <- x" in txt or "x <- y" in txt)
    check("...and says the evidence was measured on held-out patients",
          "held-out patients" in txt)
    check("...and tells the reader how to change it",
          "blueprint.json" in txt and "strength 0" in txt)
    check("a relationship true in BOTH directions is shown once and "
          "named, not printed twice as if it were two findings",
          txt.count("y <- x") + txt.count("x <- y") == 1)

    g = pd.read_csv(out / "generated.csv")
    check("the generated table has the source's columns and none of "
          "its identifiers",
          "x" in g.columns and "y" in g.columns
          and "visit_id" not in g.columns)
    check("...and the requested number of patients",
          g["person_id"].nunique() == 80)
    s = pd.DataFrame({"a": g["x"], "b": g["y"]}).dropna()
    check("...and the relationship actually survived into the file "
          "that gets handed on", float(s.a.corr(s.b)) > 0.6)

    # RELATIONSHIP FIDELITY. Every other number in this file checks
    # one column at a time, and a table can pass all of them while
    # carrying no structure between columns - the classic way a
    # synthetic generator looks right and is useless. Worse still is
    # an INVERTED relationship, which reads as a finding.
    fidall = json.loads((out / "fidelity.json").read_text(encoding="utf-8"))
    rel = fidall.get("relationships") or {}
    check("the run measures whether RELATIONSHIPS survived, not only "
          "whether each column looks right on its own",
          rel.get("compared", 0) >= 1)
    check("...and none came out INVERTED - the opposite sign to the "
          "source is worse than a missing relationship{}".format(
              "" if not rel.get("inverted") else
              " -- " + "; ".join(
                  "{}~{} {:+.2f}->{:+.2f}".format(
                      r["child"], r["parent"], r["source"],
                      r["generated"])
                  for r in rel["inverted"][:4])),
          not rel.get("inverted"))
    check("...most keep their direction",
          rel["sign_kept"] >= 0.8 * rel["compared"])
    check("the run PRINTS the relationship result, so it is visible "
          "without opening a JSON file",
          "RELATIONSHIPS:" in r.stdout)

    fid = fidall["summary"]
    check("fidelity is reported as counts over columns, so a wide "
          "extract is readable at a glance",
          fid["columns"] > 0 and fid["coverage_ok"] <= fid["columns"])
    check("...and most columns keep their coverage",
          fid["coverage_ok"] >= 0.8 * fid["columns"])

    # ---- what will NOT reach the generated data ------------------
    # A catalogue holds relationships in both directions and can hold
    # loops; a sampler cannot. On the real extract 12 of 22 were
    # dropped and nothing told the reader which - so a relationship
    # shown as a finding could be absent from the file they were
    # handed, with no way to know.
    check("findings.txt states what the sampler had to discard",
          "WILL NOT REACH THE GENERATED DATA" in txt)
    check("...and separates a RESTATEMENT, which loses nothing, from "
          "a parent REMOVED to break a loop, which loses that "
          "parent's contribution, from a column left with NO parent "
          "at all",
          "(nothing was dropped)" in txt
          # RESTATEMENT may be singular: the identity-twin exclusion
          # removed the date pair's mutual claims, so this fixture
          # dropped from two restatements to one - correctly, the
          # dates are now COPIED rather than claimed - and a matcher
          # that only knew the plural read the section as absent.
          or any(w in txt for w in ("RESTATEMENT", "SOME PARENTS "
                                    "REMOVED", "NO parent")))
    # THE COUNTS MUST ADD UP. On the real extract the section said
    # "2 were mirrors" while the run reported 12 dropped: ten had some
    # parents removed to break a loop, a category the report had no
    # section for at all, so ten relationships lost a parent and the
    # reader was never told. A total that a reader can check against
    # the parts is what makes an omission visible.
    import re as _re
    if "WILL NOT REACH" in txt:
        tail = txt.split("WILL NOT REACH")[1]
        tot = _re.search(r"(\d+) (?:were|was) dropped", tail)
        parts = [int(x) for x in _re.findall(
            r"^(\d+) (?:RESTATEMENTS?|had SOME|left their|were "
            r"dropped for)", tail, _re.M)]
        check("the dropped-edge section states a TOTAL and the "
              "categories beneath it sum to exactly that - a category "
              "with no section is invisible any other way",
              tot is not None and parts
              and sum(parts) == int(tot.group(1)))

    rep_d = json.loads(
        (out / "fidelity.json").read_text(encoding="utf-8"))["generation"]

    # WHAT THE REFINEMENT SWEEP DID MUST REACH THE RUN DIRECTORY.
    # It reported a COUNT and nothing else, so a cyclic column it
    # silently skipped was invisible - and a skipped column gets no
    # re-rank from the acyclic path either, which skips it for
    # being cyclic, so its marginal is whatever curve plus noise
    # produced. This project has already lost a measurement to a
    # generate-report field that never reached fidelity.json.
    for _k in ("refinements_applied", "refinement_refined",
               "refinement_skipped"):
        check("the run directory carries `generation.{}`, so what "
              "the sweep did is readable from the artifacts rather "
              "than only from a terminal on the machine that holds "
              "the data".format(_k),
              _k in rep_d)
    check("...and the two accounts cannot contradict each other - "
          "no column is reported both refined and skipped",
          not (set(rep_d.get("refinement_refined") or [])
               & set(rep_d.get("refinement_skipped") or {})))

    # DOES EACH NUMERIC COLUMN MATCH ITS OWN PUBLISHED MARGINAL?
    # Nothing asked until this existed: every per-column criterion
    # is about PRESENCE, CENTRE or SPREAD, and the pair criteria
    # are rank correlations, so a column could put most of its rows
    # on one value and no number would move.
    _fidall = json.loads((out / "fidelity.json").read_text(encoding="utf-8"))
    _mg = _fidall.get("marginals") or {}
    check("the run carries a `marginals` block, so marginal shape "
          "is readable from the artifacts rather than from a "
          "separate tool somebody has to remember to run",
          isinstance(_mg.get("columns_measured"), int))
    # WHICH CASE THIS FIXTURE IS IN, said out loud, because the
    # measure refuses a column whose own sampling noise exceeds
    # the bar - and on a small fixture that can be every column.
    _np_list = _mg.get("no_power") or []
    check("the block reports EITHER measured columns or the ones "
          "it refused to read, never silence - {} measured, {} "
          "with too few rows for the bar to mean anything".format(
              _mg.get("columns_measured"), len(_np_list)),
          bool(_mg.get("columns_measured")) or bool(_np_list))
    if _mg.get("columns_measured"):
        check("...and this fixture DOES measure at least one "
              "column, so the per-column checks below are not "
              "passing on an empty list",
              len(_mg.get("columns") or []) >= 1)
    else:
        check("...and this fixture measures NONE, so the "
              "per-column checks below pass on an empty list - "
              "said rather than left silent",
              all(r.get("noise_floor", 1.0) >= (
                  _mg.get("tolerance") or 0.05)
                  for r in _np_list))

    # NO CELL IS PUBLISHED. A bin count is a count of people, and
    # a bin holding three describes those three - the same rule
    # the deck follows when it suppresses sparse source bins.
    _allowed = {"column", "grid_vs_source", "grid_vs_output",
                "source_vs_output", "worst_band", "noise_floor",
                "bar_used", "verdict"}
    _rows = _mg.get("columns") or []
    check("...and publishes DISTANCES and column names only - no "
          "bin count reaches the artifact, because a bin holding "
          "three patients describes those three",
          all(set(r) <= _allowed for r in _rows))
    check("...and says of itself that it is reported rather than "
          "gated, so nobody reads it as a release verdict",
          "NOT GATED" in (_mg.get("note") or ""))

    from synthkit import gate as _gt_mg
    _vm = _gt_mg.assess(_fidall)
    _lm, _ = _gt_mg.report(_vm, "run_x")
    check("...and the gate PRINTS it, so it is seen by a reader "
          "who never opens the JSON",
          any("marginal shape (not a criterion)" in x for x in _lm))

    # AND THE WORST FIGURE ON THAT LINE HAS TO BE THE REAL ONE.
    # `gate.assess` renamed the measure's `worst_source_vs_output`
    # to `worst` on the way into its verdict, both renderers read
    # the measure's name, and the line printed `worst 0.0000` on
    # every run that had an off-source column - a number a reader
    # cannot act on, in the block written so a reader would not
    # have to open the JSON.
    _mgb = (_fidall.get("marginals") or {})
    _offc = _mgb.get("off_source") or []
    _wline = [x for x in _lm if "worst " in x]
    if _offc:
        check("...and when a column IS off the source the printed "
              "worst figure is the measured one rather than a "
              "zero from a renamed field ({} off, line: {})"
              .format(len(_offc),
                      (_wline[0].strip()[:60] if _wline
                       else "NO WORST LINE")),
              bool(_wline)
              and "0.0000" not in _wline[0]
              and "{:.4f}".format(
                  _mgb.get("worst_source_vs_output") or 0.0)
              in _wline[0])
    else:
        check("the fixture has NO off-source column, so the worst "
              "figure is not exercised here - said rather than "
              "passing silently",
              not _wline)

    # WHICH within-patient properties were lost. This criterion
    # reads 35 of 92 on the real extract - the worst on the file -
    # and recorded a bare COUNT.
    _summ = _fidall.get("summary") or {}
    # A TIER THAT CANNOT PROVE IT EXECUTED HAS NOT BEEN DEPLOYED.
    # Three generate-report fields had no plumbing into
    # fidelity.json, so a run's own artifacts could not say
    # whether the copy-presence tier, the presence re-rank or a
    # refinement skip had happened - and a paired arm against an
    # older build then differs by a DEFAULT nobody can see, which
    # is the cross-build fault this project has already paid a
    # night for.
    # EVERY DIAL THE ENGINE WAS HOLDING, in the one file a
    # reviewer trusts. `settings` recorded eight fields and not
    # one dial, so two runs could differ in what the sampler DID
    # and agree in every recorded field - which is how a
    # cross-build control arm came to be invisible.
    _prov = json.loads((out / "provenance.json")
                       .read_text(encoding="utf-8"))
    _dials = _prov.get("dials") or {}
    check("the run records the engine's dials, so a reader can "
          "tell what the sampler was holding rather than inferring "
          "it from a build id",
          isinstance(_dials, dict)
          and "generate" in _dials and "blueprint" in _dials)
    check("...and it ENUMERATES them rather than naming a list, "
          "so a dial added tomorrow appears with no edit ({} "
          "generate, {} blueprint)".format(
              len(_dials.get("generate") or {}),
              len(_dials.get("blueprint") or {})),
          len(_dials.get("generate") or {}) >= 8
          and len(_dials.get("blueprint") or {}) >= 4)
    import synthkit.generate as _gmod
    check("...and the recorded values are the INSTALLED ones - a "
          "dial recorded from argv would miss a flag that never "
          "reached the program, which is this project's oldest "
          "recorded fault",
          all((_dials.get("generate") or {}).get(k)
              == getattr(_gmod, k)
              for k in ("COPY_PRESENCE_FROM_SOURCE",
                        "PRESENCE_RERANK", "TAIL_SPREAD")))
    check("...and no non-scalar sneaks in - a quantile grid is "
          "the contract rather than a setting and the blueprint "
          "already carries it",
          all(isinstance(v, (bool, int, float, str))
              for grp in _dials.values() for v in grp.values()))

    # AND THE WHOLE GENERATE REPORT IS ALREADY THERE, which is
    # worth asserting rather than re-plumbing. `fid["generation"]
    # = rep` carries every field the sampler recorded, so the
    # copy-presence tier and the presence re-rank are readable
    # from a run directory - and adding a second route for them
    # under `summary` would have given one quantity two places,
    # which is the fault the gate's own verdict block just had.
    _gen = _fidall.get("generation") or {}
    check("the generate report reaches fidelity.json WHOLE, so a "
          "new sampler field needs no plumbing of its own and "
          "cannot acquire a second name on the way",
          isinstance(_gen, dict) and len(_gen) >= 3)
    check("...and the copy-presence tier is readable from it by "
          "name, so an arm run against an older build cannot "
          "differ by a default nobody can see",
          "copy_presence_modeled" in _gen
          or _cp_off_by_build(_gen))

    check("the run NAMES the dynamics misses rather than counting "
          "them, because a count cannot say which patient "
          "property was lost",
          isinstance(_summ.get("dynamics_detail"), list))
    _dd = _summ.get("dynamics_detail") or []
    # THE LIST MAY LEGITIMATELY BE EMPTY, and then every `all()`
    # below passes on nothing. Say which case this fixture is in,
    # so a vacuous pass is visible rather than silent.
    check("the detail list is either non-empty OR the run "
          "genuinely missed nothing - stated, because every "
          "per-row check below passes vacuously on an empty list",
          bool(_dd)
          or (_summ.get("dynamics_ok")
              == _summ.get("dynamics_compared")))
    _keys = {"column", "measure", "source", "generated", "delta",
             "direction", "ok", "scaffolding"}
    check("...each with its source and generated value, so the "
          "size of the miss is readable and not just its name",
          all(set(r) == _keys for r in _dd))
    check("...and its DIRECTION, because losing a patient's "
          "course and INVENTING one are different faults with "
          "different fixes",
          all(r["direction"] in ("flattened", "overstated")
              for r in _dd))
    check("...and whether the column is scaffolding the reader "
          "never receives, which four fifths of the graded "
          "surface is on the real extract",
          all(isinstance(r["scaffolding"], bool) for r in _dd))
    check("...listing only the MISSES, so the list is the action "
          "rather than the whole surface",
          all(r["ok"] is False for r in _dd))

    import subprocess as _sp_dy
    _dy = _sp_dy.run(
        [sys.executable, "scripts/peek.py", str(out), "dynamics"],
        capture_output=True, text=True, cwd=str(ROOT))
    check("...and `peek dynamics` reads it back, separating "
          "flattened from overstated because they take opposite "
          "fixes",
          _dy.returncode == 0
          and "dynamics tracked" in _dy.stdout
          and ("FLATTENED" in _dy.stdout
               or "nothing missed" in _dy.stdout))
    for d in rep_d.get("edges_dropped") or []:
        check("every dropped edge says whether its child kept any "
              "other parent, which is what decides if it matters",
              "child_keeps_parents" in d and "skill" in d)
        break
    else:
        check("nothing was dropped on this fixture, and the report "
              "says so rather than omitting the section",
              "(nothing was dropped)" in txt)

    # ---- arithmetic is sorted out of the findings ----------------
    # On the real extract the top two entries were
    # `returned_within_30d <- days_to_next_visit` at 100% and
    # `age_at_visit <- year_of_birth` at 98% - a threshold and a
    # subtraction, both computed by the wrangler - which pushed
    # haematocrit-from-haemoglobin at 96%, the one nobody planted,
    # onto the second page.
    src2 = tmp / "tidy2.csv"
    d = pd.read_csv(src)
    d["x_doubled"] = d["x"] * 2.0          # pure arithmetic
    d.to_csv(src2, index=False)
    out3 = tmp / "arith"
    r3 = run(["--src", str(src2), "--out", str(out3)])
    check("a run with an arithmetic column completes",
          r3.returncode == 0)
    t3 = (out3 / "findings.txt").read_text(encoding="utf-8")
    check("a column that is another one doubled is filed as "
          "NEAR-DETERMINISTIC rather than reported as a discovery",
          "NEAR-DETERMINISTIC" in t3)
    head = t3.split("NEAR-DETERMINISTIC")[0]
    check("...so it does not sit above the real relationship in the "
          "findings section",
          "x_doubled" not in head)
    check("...and it is still PRINTED, because sorting is not hiding",
          "x_doubled" in t3)
    check("...and the cut is named as a rule of thumb with the "
          "numbers behind it, not stated as a law",
          "rule of thumb" in t3 and "96%" in t3)

    # ---- --time-col must actually be used ------------------------
    # It was carried into the blueprint and then ignored when the lag
    # features were built - which is what every temporal statistic is
    # measured on - so passing it changed nothing and the message
    # still named the detected column. On the real extract detection
    # chose visit_END_date, which misorders overlapping stays.
    out6 = tmp / "tcol"
    r6 = run(["--src", str(src), "--out", str(out6), "--lags",
              "--time-col", "visit_start_date"])
    check("an explicit --time-col is honored and SAID to be, naming "
          "what detection would have chosen instead",
          r6.returncode == 0
          and ("AS REQUESTED" in r6.stdout
               or "as requested" in r6.stdout))
    r7 = run(["--src", str(src), "--out", str(tmp / "z2"), "--lags",
              "--time-col", "sex"])
    check("...and a column that cannot order visits is refused with a "
          "sentence rather than silently sorted by it",
          r7.returncode == 2 and "sequence" in r7.stderr)
    r8 = run(["--src", str(src), "--out", str(tmp / "z3"), "--lags",
              "--time-col", "no_such_col"])
    check("...and one that does not exist is refused too",
          r8.returncode == 2 and "no_such_col" in r8.stderr)

    r4 = run(["--src", str(src), "--out", str(tmp / "z"),
              "--exclude", "not_there"])
    check("--exclude naming a column that does not exist is refused "
          "with a sentence",
          r4.returncode == 2 and "not_there" in r4.stderr)
    out5 = tmp / "excl"
    r5 = run(["--src", str(src), "--out", str(out5), "--exclude",
              "lab"])
    check("--exclude actually removes the column from everything "
          "downstream", r5.returncode == 0
          and "lab" not in json.loads(
              (out5 / "blueprint.json").read_text(encoding="utf-8"))["columns"])

    # ---- the quick first pass ------------------------------------
    out2 = tmp / "quick"
    r2 = run(["--src", str(src), "--out", str(out2), "--max-rows",
              "120"])
    check("--max-rows gives a cheap first pass before committing to a "
          "full extract", r2.returncode == 0
          and (out2 / "findings.txt").exists())

    # ---- attribution fragility is NAMED, never silently rolled --
    # A parent under 2% of its claim's top importance flickers in
    # and out with the seed; on the triangle fixture one asymmetric
    # appearance flipped the generated file's SHAP attribution.
    # Cutting such parents was measured and REVERTED (pressure
    # surfaces 0/5 -> 3/5 seeds failing, bench recall down); the
    # claim flags them instead, and the run says so out loud.
    import numpy as _np
    import pandas as _pd
    import sys as _sy
    from pathlib import Path as _P
    _sy.path.insert(0, str(_P(__file__).resolve().parent.parent))
    from synthkit.discover import discover as _disc
    _r = _np.random.RandomState(5)
    _n = 900
    _g = _np.repeat(_np.arange(150), 6)
    _dom = _r.normal(0, 1, _n)
    _tiny = _r.normal(0, 1, _n)
    _dfF = _pd.DataFrame({
        "person_id": ["P{:03d}".format(i) for i in _g],
        "dom": _np.round(_dom, 3),
        "tiny": _np.round(_tiny, 3),
        # tiny's coefficient puts its importance INSIDE the
        # borderline band: past the absolute inclusion gate,
        # under 2% of dom's - the band the flag is about, which
        # the first cut of this fixture missed entirely (0.18
        # never cleared inclusion and the flag read None).
        "child": _np.round(10 + 5.0 * _dom + 0.5 * _tiny
                           + _r.normal(0, 0.6, _n), 3),
        "peer_a": _np.round(_r.normal(0, 1, _n), 3),
    })
    _dfF["peer_b"] = _np.round(
        0.9 * _dfF["peer_a"] + 0.9 * _r.normal(0, 1, _n), 3)
    _catF = _disc(_dfF, group_by="person_id", seed=2)
    _byc = dict((c["child"], c) for c in _catF["claims"])
    _ch = _byc.get("child") or {}
    _fr = _ch.get("attribution_fragile_parents") or []
    check("a parent under 2% of its claim's top importance is "
          "FLAGGED on the claim, kept in the predictors, with its "
          "share of top stated",
          any(f["column"] == "tiny" and f["share_of_top"] < 0.02
              for f in _fr)
          and any(q["column"] == "tiny"
                  for q in _ch.get("predictors") or []))
    _pb = _byc.get("peer_b") or {}
    check("...and a claim whose parents are comparable carries no "
          "flag - the flag means fragile, not merely second",
          not _pb.get("attribution_fragile_parents"))

    print()
    if FAIL:
        print("{} FAILED".format(FAIL))
        sys.exit(1)
    print("All {} checks passed.".format(PASS))


if __name__ == "__main__":
    main()
