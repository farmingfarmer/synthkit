"""Smoke: the key/released pair, the cipher, and reading an answer
back.

WHY THIS EXISTS. The release dials have existed for weeks and the
run threw the full-fidelity frame AWAY, keeping only the
perturbed file. That did not merely leave the architecture
unbuilt - it made it impossible: you cannot read a vendor's
answer against a reference you did not keep. One run now writes
key.csv, generated.csv and cipher.json.

THE CLAIM THIS SUITE DEFENDS. Every dial is a PERMUTATION of one
column's values across rows, so:

    each perturbed column holds the IDENTICAL multiset in both
    files, every column with no cipher entry is byte-identical,
    and the recorded arrangement inverts EXACTLY.

That is what makes a re-pointed file a legitimate test article
rather than damaged data, and it is the sentence somebody will
say to a governance board, so it is asserted and not described.

AND THE ONE MEASURED DESIGN RULE: DIAL THE OUTCOME, NOT THE
COVARIATES. Measured on a fixture whose outcome genuinely reads
the perturbed column, skill on our own truth over held-out rows:

    dial the OUTCOME     0.970 -> -1.657   denied 2.627
                         recovery EXACT (their model reads only
                         untouched predictors)
    dial a COVARIATE     0.970 ->  0.892   denied 0.078
                         recovery 0.102 sd by surrogate, 0.482
                         if the distortion is ignored

34x the protection and exact recovery, because a model routes
around one corrupted covariate through the others while a
corrupted LABEL leaves it nothing to learn. Both branches of
`rehearse` are exercised here, because the OBSERVABLE is the
same in each - no perturbed predictor - and the conclusion is
the opposite.
"""
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

PASS = FAIL = 0
PY = sys.executable
LC = str(ROOT / "scripts" / "latent_challenger.py")
DB = str(ROOT / "scripts" / "dialback.py")


def check(label, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("ok  {:2d}  {}".format(PASS + FAIL, label))
    else:
        FAIL += 1
        print("FAIL: {}".format(label))


def fixture(path, npat=110, seed=5):
    """An outcome that genuinely reads the column we perturb.

    A fixture whose target does not depend on the dialed column
    could not tell the two arrangements apart, and telling them
    apart is the whole result.
    """
    rng = np.random.RandomState(seed)
    rows = []
    for i in range(npat):
        pid = "P%03d" % i
        b = rng.randint(1940, 2005)
        base = rng.normal(0, 1)
        for v in range(rng.randint(3, 8)):
            age = 2026 - b + v
            span = float(20 + 6 * (0.7 * (age - 60) / 15.0
                                   + 0.7 * base
                                   + rng.normal(0, 0.6)))
            lab = float(0.5 * age + rng.normal(0, 8))
            risk = float(0.045 * span + 0.020 * (age - 60)
                         + 0.010 * (lab - 40)
                         + rng.normal(0, 0.25))
            # A TIED AND HEAVILY SKEWED COLUMN, because the
            # real extract has one and no continuous fixture
            # can reach either fault it causes. span_days holds
            # FIVE distinct values over 56,065 rows, which
            # bounds the rank correlation to about [-0.4, +0.4]
            # however the values are arranged - AND is skewed
            # enough that a permutation leaves 86.9% of rows
            # holding the value they already had.
            #
            # THE FIRST VERSION OF THIS COLUMN WAS COARSE BUT
            # EVEN (5 levels from a span cut), which moved 63%
            # of rows - so it reached the band fault and NOT
            # the flattered-recovery one. A fixture must carry
            # the shape the check is about, and "coarse" was
            # not the shape; "coarse AND dominated by one
            # level" is.
            rows.append(dict(person_id=pid, age_at_visit=age,
                             tied=(0 if rng.random() < 0.93
                                   else int(rng.randint(1, 5))),
                             span_days=round(span, 2),
                             lab=round(lab, 2),
                             other=round(float(
                                 rng.normal(50, 9)), 2),
                             risk=round(risk, 3)))
    pd.DataFrame(rows).to_csv(path, index=False)
    return len(rows)


def run_cli(src, out, *dials):
    """THROUGH THE DISK, because the reader is part of the path.

    Every in-memory fixture in this repo's history passed a
    DataFrame straight to fit, which is exactly why nothing here
    could catch a reader fault. The pair is two FILES; it is
    tested as two files.
    """
    cmd = [PY, "-u", LC, "csv", str(src), "--group-by",
           "person_id", "--k", "10", "--seeds", "0",
           "--out", str(out)] + list(dials)
    r = subprocess.run(cmd, capture_output=True, text=True,
                       timeout=1800)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def db(*args):
    r = subprocess.run([PY, "-u", DB] + [str(a) for a in args],
                       capture_output=True, text=True,
                       timeout=1800)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def main():
    from fidelity_deck import read_frame
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = td / "src.csv"
        fixture(src)

        # ---- a run with NO dial has no second file and says so
        rc, log = run_cli(src, td / "plain")
        check("a run with no dial writes no key.csv - a "
              "full-fidelity run has one file and needs no "
              "cipher",
              rc == 0
              and not (td / "plain" / "key.csv").exists()
              and not (td / "plain" / "cipher.json").exists())
        rc, out = db("verify", td / "plain")
        # THE PROPERTY, NOT THE WORDING. This asserted "no
        # key.csv" and went red when the refusal was reordered to
        # name cipher.json FIRST - correctly, because the cipher
        # is the record that says WHICH key/released pair the
        # directory holds, so without it there is no pair to go
        # looking for. What matters is that a full-fidelity run
        # is refused by name with the reason, not which of the
        # three absent files is named.
        check("...and dialback REFUSES it by name rather than "
              "crashing or inventing an empty record",
              rc != 0 and "cipher.json" in out
              and "needs no cipher" in out
              and str(td / "plain") in out)

        # ---- the dialed run: outcome re-pointed AND a column
        #      both re-pointed and suppressed, to exercise
        #      composition
        rc, log = run_cli(
            src, td / "r",
            "--poison", "span_days~risk=-0.60",
            "--poison", "age_at_visit~lab=0.0",
            "--suppress", "age_at_visit~lab")
        check("a dialed run writes key.csv, generated.csv and "
              "cipher.json",
              rc == 0
              and (td / "r" / "key.csv").exists()
              and (td / "r" / "generated.csv").exists()
              and (td / "r" / "cipher.json").exists())
        k = read_frame(td / "r" / "key.csv")
        g = read_frame(td / "r" / "generated.csv")
        c = json.loads((td / "r" / "cipher.json").read_text(
            encoding="utf-8"))
        cols = c.get("columns") or {}
        check("the pair is row-aligned and column-identical - "
              "two unrelated files could carry no cipher",
              len(k) == len(g) and len(k) > 0
              and list(k.columns) == list(g.columns))
        check("the perturbed columns are the ones the dials "
              "named: risk and lab",
              set(cols) == {"risk", "lab"})

        exact = {}
        same = {}
        for col, tf in cols.items():
            tf = np.asarray(tf, dtype=np.int64)
            rec = np.empty(len(g), dtype=object)
            rec[tf] = g[col].to_numpy()
            exact[col] = np.array_equal(
                np.asarray(rec, dtype=str),
                k[col].to_numpy().astype(str))
            a = np.sort(pd.to_numeric(
                k[col], errors="coerce").dropna())
            b = np.sort(pd.to_numeric(
                g[col], errors="coerce").dropna())
            same[col] = (len(a) == len(b)
                         and np.allclose(a, b))
        check("the cipher inverts EXACTLY on every perturbed "
              "column - the key is reconstructible from the "
              "released file value for value",
              bool(exact) and all(exact.values()))
        check("...including `lab`, which was re-pointed AND "
              "THEN suppressed - the record describes the round "
              "trip, not just the last step",
              exact.get("lab") is True)
        check("every perturbed column holds the IDENTICAL "
              "multiset in both files - a dial rearranges and "
              "never moves a distribution",
              bool(same) and all(same.values()))
        untouched = [x for x in g.columns if x not in cols]
        moved = [x for x in untouched
                 if not np.array_equal(
                     g[x].to_numpy().astype(str),
                     k[x].to_numpy().astype(str))]
        check("every column with no cipher entry is "
              "byte-identical in both files - nothing changed "
              "that the record does not name",
              len(untouched) > 2 and not moved)
        check("the cipher states that DILUTION is not covered "
              "and not invertible - a record that silently "
              "covered three of four controls would be the "
              "read-but-not-used fault in a governance file",
              "DILUTION" in (c.get("not_covered") or "")
              and "not invertible" in (c.get("not_covered")
                                       or ""))
        check("the cipher carries requested beside achieved "
              "for every re-pointed pair",
              len(c.get("repointed") or []) >= 2
              and all("requested" in r and "achieved" in r
                      for r in c["repointed"]))

        rc, out = db("verify", td / "r")
        check("`verify` passes a sound pair and states the "
              "claim: a faithful rearrangement, not damaged "
              "data",
              rc == 0 and "VERIFIED" in out
              and "not damaged data" in out)

        # ---- FAIL-FIRST ON THE REAL CLAIM. Move one value in
        #      the released file: the permutation claim is now
        #      false, and verify must say so. A check that only
        #      ever saw a sound pair has never been read.
        tamper = td / "tam"
        tamper.mkdir()
        for f in ("key.csv", "generated.csv", "cipher.json"):
            (tamper / f).write_bytes(
                (td / "r" / f).read_bytes())
        gt = read_frame(tamper / "generated.csv")
        col = sorted(cols)[0]
        # read_frame gives str columns (keep_default_na=False),
        # and writing a float into one is a TypeError on pandas 3
        gt.loc[gt.index[0], col] = "999999.0"
        gt.to_csv(tamper / "generated.csv", index=False)
        rc, out = db("verify", tamper)
        check("one moved value in the released file makes "
              "`verify` FAIL and name the column - the "
              "permutation claim is checked, not described",
              rc != 0 and "NOT VERIFIED" in out
              and col in out)
        check("...and it reports the distribution MOVED, which "
              "is the specific thing a dial may never do",
              "MOVED" in out)

        # ---- THE OUTCOME-ONLY RUN, which is the whole
        #      design rule. With only the label dialed, every
        #      predictor the target reads is faithful - so a
        #      vendor model that SCORES our rows returns the key
        #      answer exactly, while a vendor that TRAINS on it
        #      learns nothing. The run above dials `lab` too,
        #      which is a predictor of risk, so it cannot reach
        #      this branch - isolating it needs its own run.
        rc, log = run_cli(src, td / "lab_only",
                          "--poison", "span_days~risk=-0.60")
        check("the outcome-only run writes its own pair",
              rc == 0
              and (td / "lab_only" / "cipher.json").exists())
        rc, out = db("rehearse", td / "lab_only",
                     "--target", "risk",
                     "--group-by", "person_id")
        check("`rehearse` on a dialed OUTCOME reports recovery "
              "EXACT with no surrogate, because every predictor "
              "it reads is untouched",
              rc == 0 and "EXACT" in out
              and "PERTURBED" in out)
        check("...and MEASURES the protection rather than "
              "asserting it - a vendor trained on the released "
              "file scores worse on our truth",
              rc == 0 and "denied to a vendor" in out)
        pr = [ln for ln in out.splitlines()
              if "denied to a vendor" in ln]
        denied = float(pr[0].split()[-1]) if pr else 0.0
        check("the measured denial on a dialed outcome is "
              "large (> 0.5 of skill), which is the number the "
              "whole arrangement is chosen for: got "
              "{:+.3f}".format(denied), denied > 0.5)

        # ---- and the WEAK case, measured rather than
        #      inferred: a target nobody can predict has
        #      nothing to protect, and the tool says so instead
        #      of reporting a ratio of two noise numbers.
        rc, out = db("rehearse", td / "lab_only",
                     "--target", "other",
                     "--group-by", "person_id")
        check("a target nobody can predict is REFUSED with its "
              "own skill quoted - a recovery ratio between two "
              "noise numbers would read as a result",
              rc == 0 and "NOBODY CAN PREDICT" in out)

        # ---- THE BENCH'S OWN REPLY, pinned at the decision
        #      site. smoke_gui asserts the page READS
        #      `result.pair`; deleting the field the server
        #      sends broke nothing there, which is this repo's
        #      named non-fail-first - a mutation that changes a
        #      reported field no assertion depends on. The
        #      server side is therefore checked here, where real
        #      runs already happen.
        from synthkit import gui as _gui
        rw = _gui._latent_work({
            "src": str(src), "out": str(td / "bw"),
            "group_by": "person_id", "seed": "0", "k": "10",
            "poison": "span_days~risk=-0.60"})
        check("the bench's own run reports the pair is on disk "
              "- the page can only show a key it is told about",
              "error" not in rw and rw.get("pair") is True)
        rp = _gui._latent_work({
            "src": str(src), "out": str(td / "bp"),
            "group_by": "person_id", "seed": "0", "k": "10"})
        check("...and reports no pair for an undialed run, so "
              "the panel cannot claim a key that was never "
              "written",
              "error" not in rp and rp.get("pair") is False)
        check("the bench carries the dial through to the CLI - "
              "the dialed bench run wrote a cipher and the "
              "plain one did not",
              (td / "bw" / "cipher.json").exists()
              and not (td / "bp" / "cipher.json").exists())

        # ---- A DIAL CANNOT EXCEED THE PAIR'S TIE CEILING,
        #      AND MUST SAY SO. Found on the real extract: a
        #      request of -0.60 landed at -0.29 and read as a
        #      sampler miss, when -0.60 does not EXIST for a
        #      5-distinct-value column.
        rc, log = run_cli(src, td / "tied",
                          "--poison", "risk~tied=-0.95")
        check("a re-point whose request the pair cannot "
              "represent NOTES the reachable band in the run, "
              "naming the distinct-value count that bounds it",
              rc == 0 and "OUTSIDE what this pair can represent"
              in log and "distinct values" in log)
        ct = json.loads((td / "tied" / "cipher.json").read_text(
            encoding="utf-8"))
        rp = (ct.get("repointed") or [{}])[0]
        check("...and the band is RECORDED beside requested and "
              "achieved, so the answer key shows the ask was "
              "impossible rather than the dial weak",
              "reachable" in rp and len(rp["reachable"]) == 2
              and abs(rp["reachable"][0]) < 0.95)
        rc, out = db("verify", td / "tied")
        check("...and `verify` prints the band and marks the "
              "ask as outside it - a reader seeing asked -0.95 "
              "beside landed much less will hunt a sampler bug "
              "without it",
              rc == 0 and "reachable band" in out
              and "as far as the pair allows" in out)
        # THE BAND MUST CARRY WHAT BOUNDS IT. verify is the
        # audit record read weeks after the run's console is
        # gone, and a bare [-0.39, +0.39] is a number nobody can
        # check against anything. The run's NOTE already names
        # the distinct-value count; this asserts verify does too.
        check("...and the band NAMES the distinct-value count "
              "that bounds it, so the ceiling can be checked "
              "rather than taken on trust",
              "distinct value" in out
              and str(rp.get("distinct_child")) in out)
        # ABSENT IS NOT KNOWN-TO-BE-FINE. A cipher written
        # before the band was recorded must SAY it cannot
        # answer, rather than printing nothing - silence there
        # reads as "no ceiling", the one reading that sends
        # somebody hunting a sampler bug for an impossible ask.
        old = td / "tied_old"
        old.mkdir()
        for nm in ("key.csv", "generated.csv"):
            (old / nm).write_bytes(
                (td / "tied" / nm).read_bytes())
        ct_old = json.loads(
            (td / "tied" / "cipher.json").read_text(
                encoding="utf-8"))
        for e in (ct_old.get("repointed") or []):
            e.pop("reachable", None)
            e.pop("distinct_child", None)
        (old / "cipher.json").write_text(
            json.dumps(ct_old), encoding="utf-8")
        rc, out_old = db("verify", old)
        check("...and a cipher with NO band recorded says so by "
              "name instead of printing nothing - absent is not "
              "known-to-be-representable",
              rc == 0 and "NOT RECORDED" in out_old
              and "reachable band" not in out_old.replace(
                  "reachable band NOT RECORDED", ""))

        # ---- ROUTE B IS A RANGE, NOT A NUMBER. The first
        #      measurement of this route used a LINEAR stand-in
        #      vendor and read 0.041 sd on the real extract -
        #      the easiest case ever constructed, quoted as if
        #      it described the route. The sweep spans model
        #      shapes so the honest answer is a range.
        import subprocess as _sp
        rb = _sp.run([PY, "-u",
                      str(ROOT / "scripts" / "route_b_sweep.py"),
                      str(td / "lab_only"), "risk", "span_days",
                      "--group-by", "person_id"],
                     capture_output=True, text=True, timeout=1800)
        out = (rb.stdout or "") + (rb.stderr or "")
        check("the route-B sweep runs across model shapes and "
              "reports every one, so no single stand-in can "
              "stand for the route",
              rb.returncode == 0
              and all(n in out for n in
                      ("linear", "curved", "interaction",
                       "threshold", "xor-like")))
        check("...and it reports DEPENDENCE beside the error - "
              "a model that barely reads the moved column needs "
              "no recovery, which is a different fact from a "
              "surrogate that recovers well",
              "dependence" in out)
        check("...and it names the WORST shape rather than "
              "leaving a reader to take the best row",
              "The worst shape here is" in out)
        check("...and it states that route A stays exact, so "
              "the range is never read as the best available "
              "option",
              "route A remains exact" in out)
        # THE MEASUREMENT REFUTED THE GUESS, and the module now
        # says so: the surrogate is a TREE, so a threshold is
        # native and easy while a PRODUCT across the perturbed
        # and untouched columns is the hard case. Pinned,
        # because the first version of that file asserted the
        # opposite as if it were known.
        check("...and the module records that the sweep refuted "
              "its own prior rather than quietly rewriting it",
              "refuted it on its first run" in io.open(
                  str(ROOT / "scripts" / "route_b_sweep.py"),
                  encoding="utf-8").read())

        check("...and the sweep reports how much the dial "
              "actually MOVED, which is the number that makes "
              "every error below interpretable",
              "rows the dial actually MOVED" in out)
        # A COARSE COLUMN FLATTERS THE ROUTE, and that has to be
        # said where the numbers are read. On the real extract
        # span_days holds five distinct values and 86.9% of rows
        # came through UNCHANGED - the same fact that made an
        # ask of -0.60 impossible also left route B with little
        # to recover. The fine fixture above moves 99.9% of
        # rows and does NOT warn; the tied one must.
        rbt = _sp.run([PY, "-u",
                       str(ROOT / "scripts" / "route_b_sweep.py"),
                       str(td / "tied"), "tied", "risk",
                       "--group-by", "person_id"],
                      capture_output=True, text=True, timeout=1800)
        tout = (rbt.stdout or "") + (rbt.stderr or "")
        check("...and a COARSE dialed column is called out as "
              "flattering the route - most rows were never "
              "changed, so the errors are the easy end",
              rbt.returncode == 0
              and "A COARSE COLUMN FLATTERS THIS ROUTE" in tout)
        check("...while a fine column does NOT carry that "
              "warning, so it marks a real property rather than "
              "printing on everything",
              "A COARSE COLUMN FLATTERS THIS ROUTE" not in out)

        # ---- recover refuses what it cannot relate
        bad = td / "bad.csv"
        pd.DataFrame({"score": [1.0, 2.0, 3.0]}).to_csv(
            bad, index=False)
        rc, out = db("recover", td / "r", "--scores", bad)
        check("`recover` refuses a returned file whose row "
              "count does not match the released one - row "
              "order is the only thing relating them",
              rc != 0 and "one per released" in out)

        # ---- THE CIPHER SAYS WHICH FILES IT DESCRIBES --------
        #
        # `pattern_dials --apply` COMPOSES a second arrangement
        # into the same cipher - correctly, and mutation-tested -
        # and `verify` HARDCODED key.csv and generated.csv, so it
        # inverted the wrong file and reported a correct pipeline
        # as corrupted. An invented corruption reads as a
        # finding, which is worse than a missing one, and this is
        # the one tool whose job is to certify that a released
        # file is a faithful rearrangement rather than damaged
        # data.
        import json as _js
        import numpy as _np

        def chain(name, name_the_file, drop_field=False,
                  missing=False):
            d = td / name
            d.mkdir()
            n = 40
            rg = _np.random.default_rng(3)
            key = pd.DataFrame({
                "pid": ["P%03d" % i for i in range(n)],
                "score": ["%.3f" % x for x in rg.normal(10, 2, n)]})
            p1 = rg.permutation(n)
            gen = key.copy()
            gen["score"] = key["score"].to_numpy()[p1]
            p2 = rg.permutation(n)
            dial = gen.copy()
            dial["score"] = gen["score"].to_numpy()[p2]
            key.to_csv(d / "key.csv", index=False)
            gen.to_csv(d / "generated.csv", index=False)
            if not missing:
                dial.to_csv(d / "generated_dialled.csv",
                            index=False)
            tf = [int(p1[int(x)]) for x in p2]   # the composition
            rec = {"rows": n, "key_file": "key.csv",
                   "released_file": "generated.csv",
                   "columns": {"score": tf}, "repointed": [{}]}
            if name_the_file:
                rec["released_file"] = "generated_dialled.csv"
            if drop_field:
                rec.pop("released_file")
                rec.pop("key_file")
                rec["columns"]["score"] = [int(x) for x in p1]
            (d / "cipher.json").write_text(_js.dumps(rec),
                                           encoding="utf-8")
            return db("verify", d)

        rc, out = chain("ch_true", True)
        check("a cipher that COMPOSES a second arrangement "
              "verifies when it names the file it now describes "
              "- two faithful permutations are still a faithful "
              "permutation",
              rc == 0 and "VERIFIED" in out
              and "does not invert" not in out)
        rc, out = chain("ch_stale", False)
        check("...and a record naming the WRONG file is refused "
              "rather than silently inverting the wrong one, "
              "which is what made a correct pipeline read as "
              "corrupted",
              rc != 0 and "does not invert" in out)
        rc, out = chain("ch_old", False, drop_field=True)
        check("...and a cipher written BEFORE those fields "
              "existed still verifies against the recorded pair, "
              "because absent is not a default somebody chose",
              rc == 0 and "VERIFIED" in out)
        rc, out = chain("ch_gone", True, missing=True)
        check("...and a cipher naming a file the directory does "
              "not hold is REFUSED BY NAME rather than crashing "
              "- absent is not a mismatch",
              rc != 0 and "generated_dialled.csv" in out
              and "not in" in out)

        # AND THE WRITER MUST NAME IT, asserted on the source
        # because the merge path needs an engine-written cipher
        # to compose into and this suite builds no dialled run.
        _pd_src = io.open(str(ROOT / "scripts" / "pattern_dials.py"),
                          encoding="utf-8").read()
        check("...and `pattern_dials` NAMES the file its "
              "composed arrangement describes at every apply "
              "site, so the record cannot go stale the moment it "
              "is written",
              _pd_src.count(
                  'rec["released_file"] = "generated_dialled.csv"')
              == _pd_src.count('cols_rec = rec.setdefault'))

    print()
    if FAIL:
        print("{} FAILED".format(FAIL))
        sys.exit(1)
    print("All {} checks passed.".format(PASS))


if __name__ == "__main__":
    main()
