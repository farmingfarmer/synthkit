"""Smoke: the fixture reproduces the MEASURED shape and knows its
own answers.

A fixture is only worth having if it is faithful. Every property
asserted here has a measured counterpart from the real extract, named
in make_tidy_fixture, and the assertion is against that number rather
than against a guess.
"""
import csv
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# THE ROOT ITSELF, NOT JUST THE SCRIPTS DIRECTORY.
#
# This used to insert only `ROOT / "scripts"`, so `synthkit`
# was never on the path and the suite only ran where the
# package happened to be INSTALLED. On the data machine's
# documented no-install tree it died with
# ModuleNotFoundError inside main(). A wrong path is worse
# than a missing one, because every check for the PRESENCE of
# an insert passes.
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from make_tidy_fixture import VITALS, LABS, VISIT_Q   # noqa: E402
from emit_fixture_spec import icc as icc_of           # noqa: E402

PASS = FAIL = 0


def check(label, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("ok  {:2d}  {}".format(PASS + FAIL, label))
    else:
        FAIL += 1
        print("FAIL: {}".format(label))


def run(*args):
    return subprocess.run([sys.executable] + list(args),
                          capture_output=True, text=True, cwd=str(ROOT))


def load(d):
    with (d / "tidy_visits_labeled.csv").open(
            encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "fx"
        r = run("scripts/make_tidy_fixture.py", "-o", str(d),
                "--patients", "300", "--max-visits", "200")
        if r.returncode:
            print(r.stdout, r.stderr)
        check("fixture generator runs", r.returncode == 0)
        rows = load(d)
        truth = json.loads((d / "ground_truth.json")
                           .read_text(encoding="utf-8"))
        by = defaultdict(list)
        for x in rows:
            by[x["person_id"]].append(x)

        # ---- the visit distribution -------------------------------
        vc = sorted(len(v) for v in by.values())
        p50 = vc[len(vc) // 2]
        check("visits per patient reproduce the measured median of 31",
              abs(p50 - 31) <= 3)
        check("the heavy tail survives - p90 near the measured 179",
              abs(vc[int(0.90 * len(vc))] - 179) <= 25)
        check("a handful of patients carry hundreds of visits, as they "
              "do in the real extract", vc[-1] >= 150)

        # ---- coverage and per-patient level -----------------------
        cov_err, icc_err, n = 0.0, 0.0, 0
        worst_cov = ("", 0.0)
        for spec in VITALS:
            name, cov, _cl, icc = spec[0], spec[1], spec[2], spec[3]
            present = [x for x in rows if str(x.get(name, "")).strip()]
            got_cov = len(present) / float(len(rows))
            cov_err += abs(got_cov - cov)
            if abs(got_cov - cov) > worst_cov[1]:
                worst_cov = (name, abs(got_cov - cov))
            groups = []
            for g in by.values():
                xs = [num(x.get(name)) for x in g]
                xs = [v for v in xs if v is not None]
                if xs:
                    groups.append(xs)
            got_icc = icc_of(groups)
            if got_icc is not None:
                icc_err += abs(got_icc - icc)
                n += 1
        check("every column's COVERAGE lands on its measured value "
              "(mean error under 2 points)",
              cov_err / len(VITALS) < 0.02)
        check("...including the 0.2%-coverage invasive pressures, "
              "which a naive missingness model overshoots badly",
              worst_cov[1] < 0.05)
        check("per-patient level lands near its measured ICC (mean "
              "error under 0.15) - the anchor is what steadiness "
              "rests on", n and icc_err / n < 0.15)

        # ---- missingness clusters ---------------------------------
        name = "heart_rate_monitored"
        same = tot = 0
        for g in by.values():
            st = [bool(str(x.get(name, "")).strip()) for x in g]
            for i in range(len(st) - 1):
                tot += 1
                same += 1 if st[i] == st[i + 1] else 0
        # Independence must be computed from the coverage MEASURED
        # here, not the target. They differ by a point or two, and
        # using the target makes the excess wrong by more than the
        # excess itself.
        cov = sum(1 for x in rows
                  if str(x.get(name, "")).strip()) / float(len(rows))
        ind = cov * cov + (1 - cov) ** 2
        exc = (same / float(tot) - ind) / (1 - ind)
        # The real extract's EXCESS clustering runs 0.09-0.20. The raw
        # match rate of 0.904 for this column is almost all coverage:
        # independence alone gives 0.894.
        check("missingness CLUSTERS above what independence gives - "
              "the property whose absence broke fix 3a, and the "
              "measured excess here is 0.094 not the raw 0.904",
              0.03 < exc < 0.30)

        # ---- ground truth -----------------------------------------
        kinds = {r_["kind"] for r_ in truth["relationships"]}
        check("the planted answers cover every pattern KIND, so recall "
              "can be broken out by kind rather than averaged",
              {"linear", "nonlinear-u", "threshold",
               "interaction-with-main-effect",
               "interaction-no-main-effect",
               "lagged-cross-column", "subgroup-conditional",
               "saturating", "three-way", "heterogeneous",
               "simpsons-reversal"} <= kinds)
        check("the no-main-effect interaction is recorded as expected "
              "to be MISSED, so the blind spot is measured rather "
              "than assumed",
              any("cannot see this" in (r_.get("note") or "")
                  for r_ in truth["relationships"]))
        check("noise columns are named, so a false positive is "
              "identifiable rather than arguable",
              len(truth["noise_columns"]) >= 5)

        # the planted relationships must actually be IN the data
        def corr(xs, ys):
            m1, m2 = sum(xs) / len(xs), sum(ys) / len(ys)
            nu = sum((a - m1) * (b - m2) for a, b in zip(xs, ys))
            de = (sum((a - m1) ** 2 for a in xs)
                  * sum((b - m2) ** 2 for b in ys)) ** 0.5
            return nu / de if de else 0.0
        lx = [num(x["planted_linear_x"]) for x in rows]
        ly = [num(x["planted_linear_y"]) for x in rows]
        check("the planted LINEAR relationship is really there",
              corr(lx, ly) > 0.9)
        ux = [num(x["planted_ushape_x"]) for x in rows]
        uy = [num(x["planted_ushape_y"]) for x in rows]
        check("the planted U-SHAPE is really there, and is INVISIBLE "
              "to correlation - which is the point of it",
              abs(corr(ux, uy)) < 0.10
              and corr([abs(v - 0.5) for v in ux], uy) > 0.8)
        # The Simpson pair must genuinely REVERSE, or it is not the
        # test it claims to be: negative inside each stratum, positive
        # when pooled.
        sx = [num(x["planted_simpson_x"]) for x in rows]
        sy = [num(x["planted_simpson_y"]) for x in rows]
        pooled = corr(sx, sy)
        within = []
        for g in ("0", "1"):
            gx = [num(x["planted_simpson_x"]) for x in rows
                  if str(x["planted_simpson_g"]) == g]
            gy = [num(x["planted_simpson_y"]) for x in rows
                  if str(x["planted_simpson_g"]) == g]
            if len(gx) > 30:
                within.append(corr(gx, gy))
        check("the Simpson pair really does REVERSE - positive pooled, "
              "negative inside every stratum - or it is not testing "
              "what it claims",
              pooled > 0.3 and within and all(w < -0.3 for w in within))
        # The lagged pair must be lagged: y follows the PREVIOUS x, so
        # the same-visit correlation is near zero.
        lx = [num(x["planted_lag_x"]) for x in rows]
        ly = [num(x["planted_lag_y"]) for x in rows]
        check("the lagged pair shows NO same-visit correlation, which "
              "is what makes it invisible to a within-visit search",
              abs(corr(lx, ly)) < 0.10)
        n0 = [num(x["noise_00"]) for x in rows]
        check("a noise column really is unrelated to a planted one",
              abs(corr(n0, ly)) < 0.10)

        # ---- harder -----------------------------------------------
        d2 = Path(td) / "fx2"
        run("scripts/make_tidy_fixture.py", "-o", str(d2),
            "--patients", "300", "--max-visits", "200",
            "--harder", "2.0")
        rows2 = load(d2)
        c1 = sum(1 for x in rows
                 if str(x.get("spo2", "")).strip()) / float(len(rows))
        c2 = sum(1 for x in rows2
                 if str(x.get("spo2", "")).strip()) / float(len(rows2))
        check("--harder makes the data harder rather than different: "
              "the same column comes out sparser", c2 < c1 * 0.75)

        r3 = run("scripts/make_tidy_fixture.py", "-o",
                 str(Path(td) / "x"), "--harder", "0")
        check("an impossible setting fails readably",
              r3.returncode != 0 and "Traceback" not in (r3.stderr or ""))

    # THE FIXTURE COULD NOT REACH THE SHAPE THAT BROKE ON REAL DATA.
    #
    # Its set columns drew twelve common items and a long rare tail,
    # so exactly TWELVE tokens ever cleared the k floor. No cap on
    # the published vocabulary could bind, and nothing here could
    # show what one costs - which is how a cap of 60 came to send
    # every published share about 3x high on the extract while the
    # whole net stayed green. The extract has 1,050 of 7,974 tokens
    # above k on `conditions`; this fixture had 12 of 2,709.
    #
    # `--set-vocab N` adds a MIDDLE band: common enough to clear k,
    # outside the top twelve. How many actually clear it depends on
    # patients x visits, so this asserts the CONSEQUENCE - that a
    # 60-cap now binds - rather than the requested number.
    import pandas as _pd
    from synthkit import sets as _S
    from synthkit.blueprint import MAX_LEVELS_KEPT as _CAP
    with tempfile.TemporaryDirectory() as _td:
        _d3 = Path(_td) / "vocab"
        run("scripts/make_tidy_fixture.py", "-o", str(_d3),
            "--patients", "300", "--max-visits", "10",
            "--seed", "11", "--set-vocab", "150")
        _f3 = _d3 / "tidy_visits_labeled.csv"
        check("--set-vocab writes a fixture", _f3.exists())
        if _f3.exists():
            # READ IT THE WAY THE PIPELINE DOES. With pandas defaults
            # a blank field becomes NaN and every present-but-empty
            # set row disappears - which is exactly how this fixture
            # was measured as having none, three times, and reported
            # as blind when it was not.
            _df3 = _pd.read_csv(_f3, encoding="utf-8-sig",
                                low_memory=False, dtype=str,
                                keep_default_na=False)
            _g3 = _df3["person_id"].values
            _above = {}
            for _c in ("conditions", "active_drugs", "procedures"):
                _v = _S.vocabulary(_df3[_c], _g3, k=10, cap=0)
                _above[_c] = _v["tokens_above_k"] if _v else 0
            check("...where a set column now clears the k floor with "
                  "more tokens than the level cap ({}): conditions "
                  "{}, active_drugs {} - it was 12 for every column "
                  "before, so no cap could bind".format(
                      _CAP, _above["conditions"], _above["active_drugs"]),
                  _above["conditions"] > _CAP
                  and _above["active_drugs"] > _CAP)
            _emp = float((_df3["procedures"].astype(str).str.strip()
                          == "").mean())
            check("...and the present-but-EMPTY rows are still there "
                  "({:.0%} of `procedures`, against 80.7% on the "
                  "extract) - read with pandas defaults this reads "
                  "0%, which is what made it look blind".format(_emp),
                  _emp > 0.5)

    # THE REPRODUCTION FIXTURES CONTAIN THE MECHANISMS THEY CLAIM.
    # Both were aimed at statistics MEASURED on the real extract
    # (2026-09-10): the colinear pressure family behind the seed-37
    # inversions and departed surfaces, and the attribution
    # triangle behind the SHAP flip. A fixture that misses its aim
    # reproduces a different fault than the one that exists.
    sys.path.insert(0, str(Path(__file__).parent))
    from repro_mechanisms import build_pressure, build_triangle
    _pf = build_pressure()
    check("the pressure fixture hits its measured aims - S-D near "
          "+0.888, the two weak negatives near -0.304 and -0.126, "
          "and a tight MAP identity",
          0.80 <= _pf["systolic"].corr(_pf["diastolic"]) <= 0.95
          and -0.40 <= _pf["span_days"].corr(_pf["map_calc"])
          <= -0.20
          and -0.25 <= _pf["proc_count"].corr(_pf["diastolic"])
          <= -0.05
          and float(((_pf["systolic"] + 2 * _pf["diastolic"]) / 3
                     - _pf["map_calc"]).abs().mean()) < 1.0)
    _tf = build_triangle()
    check("the triangle fixture is mutually correlated (a cycle "
          "for discovery) with the lead driver dominant, and both "
          "builders are deterministic",
          _tf["span_like"].corr(_tf["proc_like"]) > 0.7
          and _tf["span_like"].corr(_tf["drug_like"]) > 0.6
          and _tf["proc_like"].corr(_tf["drug_like"]) > 0.6
          and build_pressure().equals(_pf)
          and build_triangle().equals(_tf))

    # `synthkit sample` exists so a LIVE demo can fit real data in
    # real time - and it must sample PATIENTS, never rows: a row
    # sample breaks visit counts, persistence, and every
    # within-patient statistic. Whole patients, seeded, values
    # untouched.
    import subprocess as _sp2
    import sys as _sys2
    import tempfile as _tf2
    import pandas as _pd2
    _root2 = Path(__file__).resolve().parent.parent
    with __import__("tempfile").TemporaryDirectory() as _ts2:
        _src2 = Path(_ts2) / "src.csv"
        _pd2.DataFrame({
            "pid": ["P{}".format(i // 4) for i in range(120)],
            "val": [str(i * 3) for i in range(120)],
            "note": ["", "x;y", "nan", "ok"] * 30,
        }).to_csv(_src2, index=False)
        _o1 = Path(_ts2) / "s1.csv"
        _o2 = Path(_ts2) / "s2.csv"
        _r1 = _sp2.run([_sys2.executable, "-m", "synthkit.cli",
                        "sample", str(_src2), "--group-by", "pid",
                        "--patients", "7", "-o", str(_o1)],
                       capture_output=True, text=True,
                       cwd=str(_root2))
        _sp2.run([_sys2.executable, "-m", "synthkit.cli",
                  "sample", str(_src2), "--group-by", "pid",
                  "--patients", "7", "-o", str(_o2)],
                 capture_output=True, text=True, cwd=str(_root2))
        _s1 = _pd2.read_csv(_o1, dtype=str, keep_default_na=False)
        check("sample takes WHOLE patients - 7 requested gives "
              "exactly 7 ids at 4 rows each, deterministic under "
              "the seed, settings echoed, and the values pass "
              "through byte-for-byte (a blank stays a blank, a "
              "literal 'nan' stays itself)",
              _r1.returncode == 0
              and "--patients 7 --seed 7" in _r1.stdout
              and _s1["pid"].nunique() == 7 and len(_s1) == 28
              and _o1.read_bytes() == _o2.read_bytes()
              and sorted(set(_s1["note"])) == ["", "nan", "ok",
                                               "x;y"])
        _r3 = _sp2.run([_sys2.executable, "-m", "synthkit.cli",
                        "sample", str(_src2), "--group-by",
                        "wrong", "--patients", "7", "-o",
                        str(Path(_ts2) / "s3.csv")],
                       capture_output=True, text=True,
                       cwd=str(_root2))
        _r4 = _sp2.run([_sys2.executable, "-m", "synthkit.cli",
                        "sample", str(_src2), "--group-by", "pid",
                        "--patients", "99", "-o",
                        str(Path(_ts2) / "s4.csv")],
                       capture_output=True, text=True,
                       cwd=str(_root2))
        _r5 = _sp2.run([_sys2.executable, "-m", "synthkit.cli",
                        "sample", str(Path(_ts2) / "absent.csv"),
                        "--group-by", "pid", "--patients", "3",
                        "-o", str(Path(_ts2) / "s5.csv")],
                       capture_output=True, text=True,
                       cwd=str(_root2))
        check("...a missing source file refuses in a sentence "
              "naming the path - found as a raw traceback on the "
              "first real use, the day it shipped",
              _r5.returncode == 2
              and "could not read" in _r5.stderr
              and "Traceback" not in _r5.stderr)
        check("...an unknown group column refuses in a sentence "
              "naming the real columns, and asking for more "
              "patients than exist SAYS it copied rather than "
              "sampling",
              _r3.returncode == 2 and "wrong" in _r3.stderr
              and "pid" in _r3.stderr
              and "Traceback" not in _r3.stderr
              and _r4.returncode == 0
              and "copy, not a sample" in _r4.stdout)

    # THE TEAM TEST KIT assembles a folder a teammate runs and
    # tries to break - and its START_HERE was executed VERBATIM,
    # end to end through both artifacts, before this check was
    # written. The check holds the kit's structure and that its
    # commands name things the CLI actually has, so a renamed
    # subcommand cannot quietly strand the kit.
    import subprocess as _sp
    import sys as _sys
    import tempfile as _tf
    _root = Path(__file__).resolve().parent.parent
    with __import__("tempfile").TemporaryDirectory() as _tk:
        _rk = _sp.run([_sys.executable,
                       str(_root / "scripts" / "make_testkit.py"),
                       "-o", _tk],
                      capture_output=True, text=True)
        _kit = Path(_tk)
        _sh = (_kit / "START_HERE.md").read_text(encoding="utf-8")             if (_kit / "START_HERE.md").exists() else ""
        _tb = (_kit / "TRY_TO_BREAK.md").read_text(
            encoding="utf-8")             if (_kit / "TRY_TO_BREAK.md").exists() else ""
        check("make_testkit assembles the four pieces - data, "
              "answer key, start-here, try-to-break",
              _rk.returncode == 0
              and (_kit / "clinic" / "demo_clinic.csv").exists()
              and "ANSWER KEY" in (_kit / "answer_key.txt")
              .read_text(encoding="utf-8")
              and len(_sh) > 500 and len(_tb) > 500)
        _help = _sp.run([_sys.executable, "-m", "synthkit.cli",
                         "--help"], capture_output=True,
                        text=True, cwd=str(_root)).stdout
        _cmds = ["types", "fit", "gui", "scrub", "exam",
                 "gate", "signoff", "bridge",
                 "plant", "campaign-compile", "campaign-run",
                 "showdown"]
        check("...and every CLI command the kit teaches exists in "
              "the installed CLI - a renamed subcommand cannot "
              "quietly strand the kit",
              all(c in _sh for c in _cmds)
              and all(c in _help for c in _cmds)
              and "report_card.html" in _sh
              and "scripts/" not in _sh
              # THE KIT MUST CARRY WHAT THE TOOL CARRIES. It
              # taught the rules engine only, while the neural
              # engine was the one being developed - and it never
              # told a reader they could point any of it at their
              # OWN csv, which is the first thing a teammate
              # wants to do.
              and "02 Generate" in _sh
              and "YOUR OWN DATA" in _sh
              and "23 dataset shapes" in _sh)

    # THE SELF-CONTAINED BUNDLE. A teammate's machine may have
    # no network and no prior installs, so the bundle carries
    # the kit, the enterprise-clean source, offline wheels, and
    # install steps - and it SCANS ITSELF before finishing,
    # because a bundle that cannot prove it is clean does not
    # ship. Wheels are skipped here (network); the scan and the
    # assembly are what the check is about.
    import subprocess as _sb
    import tempfile as _tb
    with _tb.TemporaryDirectory() as _bt:
        _bd = Path(_bt) / "bundle"
        _rb = _sb.run(
            [sys.executable,
             str(_root / "scripts" / "make_team_bundle.py"),
             "-o", str(_bd), "--wheels", "skip"],
            capture_output=True, text=True, cwd=str(_root))
        _src = _bd / "synthkit_src"
        check("the team bundle assembles - filtered source, the "
              "kit, INSTALL.md and the honest AI page - and its "
              "self-scan prints CLEAN",
              _rb.returncode == 0
              and "self-scan: CLEAN" in _rb.stdout
              and (_bd / "kit" / "START_HERE.md").exists()
              and (_bd / "INSTALL.md").exists()
              and (_bd / "OLLAMA_OPTIONAL.md").exists()
              and (_src / "synthkit" / "gui.py").exists())
        check("...the exclusions held: no internal runbook or "
              "lab notebook content in the source, the stub "
              "CONVENTIONS.md stands in for the ten comment "
              "references, and the personal-scan suite stayed "
              "home",
              not (_src / "RUNBOX.md").exists()  # noqa: bundle-scan
              and not (_src / "docs" / "SPRIN"  # noqa: bundle-scan
                       "T.md").exists()
              and not (_src / "scripts"
                       / "smoke_no_personal.py").exists()
              and "internal development repo" in
                  (_src / "CONVENTIONS.md").read_text(
                      encoding="utf-8"))
        check("...INSTALL.md is offline-first and honest about "
              "the AI: the measure route needs no model, and "
              "the hospital cloud path is named before any "
              "local install",
              "--no-index" in (_bd / "INSTALL.md").read_text(
                  encoding="utf-8")
              and "NOTHING in the measure route uses a language "
                  "model" in (_bd / "OLLAMA_OPTIONAL.md"
                              ).read_text(encoding="utf-8"))
        # fail-first ON THE SCANNER, the piece everything rests
        # on: plant a dirty file and watch the scan name it
        import importlib.util as _ilu
        _spec = _ilu.spec_from_file_location(
            "mtb", str(_root / "scripts" / "make_team_bundle.py"))
        _mtb = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_mtb)
        (_src / "planted.md").write_text(
            "see RUNBOX.md for details",  # noqa: bundle-scan
            encoding="utf-8")
        _hits = _mtb.scan_tree(_src)
        # THE DATA MACHINE HAS NO GIT. Its checkout is a zipball
        # extract, and the first cut's `git ls-files` returned
        # an EMPTY list there - an empty source tree whose
        # self-scan passes trivially, the worst kind of clean.
        # The fallback walks the extract; it was verified to
        # produce a tree IDENTICAL to the git path, and it
        # refuses by name any .csv outside the tracked data
        # roots, because a stray output - possibly real-derived
        # - must never ride a bundle.
        import shutil as _sh2
        # enumerate with the script's OWN lister, not a bare
        # `git ls-files` - the first cut of this check used git
        # directly, so on a git-less extract the tree it built
        # was EMPTY and the subprocess below died on a missing
        # directory: the check for git-lessness required git.
        _gl = _mtb._list_files()
        check("the file lister returns a non-empty tree on "
              "THIS machine, git or no git - an empty "
              "enumeration builds an empty bundle whose scan "
              "passes trivially",
              len(_gl) > 50 and "synthkit/gui.py" in _gl)
        _ng = Path(_bt) / "nogit"
        for _rel in _gl:
            _dst2 = _ng / _rel
            _dst2.parent.mkdir(parents=True, exist_ok=True)
            _sh2.copy2(_root / _rel, _dst2)
        # a zipball's BUILD_SHA.txt arrives SUBSTITUTED - plant
        # that state so the stage must prove it resets the stamp
        _fake_sha = "a" * 40
        (_ng / "BUILD_SHA.txt").write_text(_fake_sha + "\n",
                                           encoding="utf-8")
        _no = Path(_bt) / "nogit_out"
        _r4 = _sb.run(
            [sys.executable,
             str(_ng / "scripts" / "make_team_bundle.py"),
             "-o", str(_no), "--wheels", "skip"],
            capture_output=True, text=True, cwd=str(_ng))
        check("the bundle builds from a GIT-LESS tree - the "
              "data machine's zipball extract - via the walk "
              "fallback, with the same source files present "
              "and the self-scan still CLEAN",
              _r4.returncode == 0
              and "self-scan: CLEAN" in _r4.stdout
              and (_no / "synthkit_src" / "synthkit"
                   / "gui.py").exists())
        _lb = _no / "START_SYNTHKIT.bat"
        _cb = _no / "RUN_CHECKS.bat"
        check("the bundle ships double-click launchers - "
              "START_SYNTHKIT.bat makes the venv, installs from "
              "the offline wheels and opens the bench; "
              "RUN_CHECKS.bat runs the net - and both PAUSE so "
              "an error is a readable window, not a vanished one",
              _lb.exists() and _cb.exists()
              and "--no-index" in _lb.read_text(encoding="ascii")
              and "wheels" in _lb.read_text(encoding="ascii")
              and "pause" in _lb.read_text(encoding="ascii")
              and "run_all_smokes" in
                  _cb.read_text(encoding="ascii")
              and "pause" in _cb.read_text(encoding="ascii"))
        check("...INSTALL.md leads with the double-click, and "
              "the wheel list carries setuptools - a modern venv "
              "ships no build backend, so the offline install "
              "this kit promises fails without it (measured both "
              "ways on a fresh 3.14 venv)",
              "START_SYNTHKIT.bat" in
              (_no / "INSTALL.md").read_text(encoding="utf-8")
              and '"setuptools", "wheel"' in
              (_ng / "scripts" / "make_team_bundle.py"
               ).read_text(encoding="utf-8"))
        check("...and the staged BUILD_SHA.txt is the RAW "
              "placeholder, not the substituted sha the zipball "
              "arrived with - a stamp naming OUR commit, "
              "committed to the team repo, makes that repo's "
              "own archives name a commit that is not in it "
              "(the verify clone's smoke_buildid went red on "
              "exactly this)",
              (_no / "synthkit_src" / "BUILD_SHA.txt"
               ).read_text(encoding="utf-8").strip()
              == "$Format:%H$"
              and _fake_sha not in
              (_no / "synthkit_src" / "BUILD_SHA.txt"
               ).read_text(encoding="utf-8"))
        (_ng / "stray_output.csv").write_text("pid,val\n1,2\n",
                                              encoding="utf-8")
        _no2 = Path(_bt) / "nogit_out2"
        _r5 = _sb.run(
            [sys.executable,
             str(_ng / "scripts" / "make_team_bundle.py"),
             "-o", str(_no2), "--wheels", "skip"],
            capture_output=True, text=True, cwd=str(_ng))
        check("...and a stray .csv outside the tracked data "
              "roots REFUSES the whole build by name - on the "
              "machine that holds real extracts, sweeping an "
              "unexpected file into a bundle is the one failure "
              "that must be loud",
              _r5.returncode != 0
              and "stray_output.csv" in
                  (_r5.stdout + _r5.stderr)
              and "never ride a bundle" in
                  (_r5.stdout + _r5.stderr))
        check("...and the self-scan CAN fail: a planted "
              "reference to an internal runbook is found by "
              "name - a scanner that cannot go red proves "
              "nothing about the bundles it blessed",
              any("planted.md" in h[0] for h in _hits))

    # THE EXTRACT'S DOMINANT RELATIONSHIP KIND IS IN THE ANSWER KEY
    # NOW, AND THE REASON IT IS MISSED IS THE CAP AND NOT THE SEARCH.
    #
    # `set_driven_y` was planted for as long as --set-vocab existed
    # and named in NEITHER the answer key nor the noise list, so the
    # instrument that scores recall could neither credit nor penalise
    # it. Token-driven relationships are about 110 of the 135 pairs
    # the real extract's gate relates, so the recall score had no
    # coverage of its largest group.
    with tempfile.TemporaryDirectory() as _td:
        _dd = Path(_td) / "plain"
        _dm = Path(_td) / "mid"
        run("scripts/make_tidy_fixture.py", "-o", str(_dd),
            "--patients", "120", "--max-visits", "10", "--seed", "5")
        # 250 patients x 40 visits, MEASURED as the cheapest shape
        # that reaches the cap condition: at 120 patients and 10
        # visits only 65 of 120 midband tokens clear k and the
        # driver lands at rank 23, INSIDE the cap of 24, so that
        # scale cannot exercise the thing these checks are about.
        # Builds in under a second either way.
        run("scripts/make_tidy_fixture.py", "-o", str(_dm),
            "--patients", "250", "--max-visits", "40", "--seed", "5",
            "--set-vocab", "120")
        _tp = json.loads((_dd / "ground_truth.json").read_text(encoding="utf-8"))
        _tm = json.loads((_dm / "ground_truth.json").read_text(encoding="utf-8"))
        _kp = {r["kind"] for r in _tp["relationships"]}
        _km = {r["kind"] for r in _tm["relationships"]}

        # The DEFAULT fixture must be untouched - every other suite
        # reads it, and this file's own rule is not to add a thing to
        # a fixture other checks depend on.
        check("the default fixture's answer key does NOT gain the "
              "token kind ({} kinds, unchanged) - `set_driven_y` "
              "only exists when --set-vocab plants a middle band, "
              "and every other suite reads the default".format(
                  len(_kp)),
              "set-token-driven" not in _kp
              and not any(r["child"] == "set_driven_y"
                          for r in _tp["relationships"]))

        check("...and a --set-vocab fixture's key DOES name it, with "
              "its parent - a planted relationship the answer key "
              "does not name is a relationship the recall score "
              "silently ignores",
              "set-token-driven" in _km
              and any(r["child"] == "set_driven_y"
                      and r["parents"] == ["conditions"]
                      for r in _tm["relationships"]))

        # A FIXTURE MUST CONTAIN THE THING THE CHECK IS ABOUT. The
        # effect has to be in the DATA, not only in the key.
        _dfm = _pd.read_csv(_dm / "tidy_visits_labeled.csv",
                            encoding="utf-8-sig", low_memory=False,
                            dtype=str, keep_default_na=False)
        _drv = "cond_m{}".format(120 // 3)
        _hit = _dfm["conditions"].astype(str).str.contains(
            _drv, regex=False)
        _y = _pd.to_numeric(_dfm["set_driven_y"], errors="coerce")
        _lift = (float(_y[_hit].mean()) - float(_y[~_hit].mean())
                 if int(_hit.sum()) > 10 else 0.0)
        check("...and the effect is in the DATA: `{}` is on {} of "
              "{} rows and lifts the child by {:+.2f} against a "
              "planted noise sd of 0.35 - plentiful and strong, so a "
              "miss is not a detectability limit".format(
                  _drv, int(_hit.sum()), len(_dfm), _lift),
              int(_hit.sum()) > 30 and _lift > 1.5)

        # THE LOAD-BEARING ONE. What makes this a CAP finding is that
        # the driver clears the k floor comfortably and still sits
        # outside EXPAND_CAP by frequency. If this goes red because
        # the cap rose past the driver, the fixture needs a DEEPER
        # driver - it would no longer be exercising the cap at all,
        # which is this file's cap-no-fixture-reaches fault.
        _vv = _S.vocabulary(_dfm["conditions"],
                            _dfm["person_id"].values, k=10, cap=0)
        _toks = [t["value"] for t in (_vv["tokens"] if _vv else [])]
        _rank = _toks.index(_drv) if _drv in _toks else -1
        check("...and the driver CLEARS k at published rank {} of {} "
              "while EXPAND_CAP keeps {} - so no indicator column "
              "exists and the relationship cannot be examined at "
              "all. Red here means the cap rose past the driver and "
              "the fixture needs a deeper one, not that the cap is "
              "fixed".format(_rank, len(_toks), _S.EXPAND_CAP),
              _rank >= 0 and _rank >= _S.EXPAND_CAP)

    # ---- the wrangler's column selection is REPORTED ----------
    # Four populated source fields sat uncarried for a month
    # because the allow-list was silent, not because it was wrong.
    # What is pinned is the REPORT, so a future narrowing is loud.
    import subprocess as _sp, tempfile as _tf, os as _os
    _wr = ROOT / "scripts" / "omop_wrangle.py"
    _fx = ROOT / "data" / "mimic_omop"
    if _wr.exists() and _fx.exists():
        _td = _tf.mkdtemp()
        _out = _os.path.join(_td, "t.csv")
        _r = _sp.run([sys.executable, str(_wr), "--src", str(_fx),
                      "-o", _out, "--report"],
                     capture_output=True, text=True, timeout=300)
        _txt = (_r.stdout or "") + (_r.stderr or "")
        check("wrangle: the run REPORTS columns it did not carry",
              "NOT carried" in _txt and "not carried:" in _txt)
        _hdr = ""
        if _os.path.exists(_out):
            with open(_out, encoding="utf-8") as _f:
                _hdr = _f.readline()
        for _c in ("discharged_to", "reason_for_visit", "med_service",
                   "conditions_admitting", "condition_descs"):
            check("wrangle: carries {}".format(_c), _c in _hdr)
        check("wrangle: diagnosis status is counted in the report",
              "diagnosis status:" in _txt)
    else:
        print("NOTE: wrangler or mimic fixture absent - "
              "column-report checks skipped")

    print()
    if FAIL:
        print("{} FAILED".format(FAIL))
        sys.exit(1)
    print("All {} checks passed.".format(PASS))


if __name__ == "__main__":
    main()
