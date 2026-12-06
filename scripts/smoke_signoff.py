"""Smoke: the page somebody puts their name to.

WHY THIS EXISTS, AND WHY IT IS LATE. `scripts/signoff.py` rolls up
the gate, the contradictions and the disobedience into one page a
decision-maker signs - and nothing tested it. This project has
recorded that exact gap for `peek.py` and for `close_gap.py`:
discipline applied to the numerical path and not to the tooling
that presents it.

THE LOAD-BEARING CHECK IS WHAT THE PAGE SAYS WHEN IT HAS NOTHING.
For a long time the page described the attack posture in prose -
"membership and attribute-disclosure attacks are run with positive
controls" - and carried NO measured attack numbers at all, because
it reads blueprint.json, fidelity.json and provenance.json and
nothing else. A reader signing it could reasonably believe the
results were accounted for. An omission that reads as reassurance
is the fault this project refuses everywhere, and it was sitting
on the one artifact that carries a signature.

AND A RESULT WITHOUT ITS CONTROL IS NOT EVIDENCE. A clean number
from an attack that cannot fail is the worst kind of clean, so a
supplied result whose battery recorded no control is NAMED as
such rather than rendered as a pass.
"""
import json
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np                                      # noqa: E402
import pandas as pd                                     # noqa: E402

from signoff import build_signoff                       # noqa: E402

PASS = FAIL = 0


def check(label, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("ok  {:3d}  {}".format(PASS, label))
    else:
        FAIL += 1
        print("FAIL: {}".format(label))


def a_run(td):
    """A real run directory, built by the real path."""
    from synthkit.discover import discover
    from synthkit.blueprint import build
    from synthkit.pipeline import compare
    rng = np.random.default_rng(7)
    n = 600
    a = rng.normal(0, 1, n)
    src = pd.DataFrame({
        "person_id": np.repeat(np.arange(n // 3), 3),
        "a": a, "b": 0.9 * a + rng.normal(0, 0.4, n),
        "c": rng.normal(0, 1, n)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cat = discover(src, group_by="person_id")
        bp = build(src, cat, group_by="person_id")
        fid = compare(src, src.copy(), bp, "person_id", None)
    for nm, o in (("blueprint.json", bp), ("fidelity.json", fid),
                  ("catalogue.json", cat)):
        (td / nm).write_text(json.dumps(o, default=str),
                             encoding="utf-8")
    (td / "provenance.json").write_text(json.dumps(
        {"source": {"name": "s.csv", "rows_read": n}}),
        encoding="utf-8")
    return td


def supplied(td, **kw):
    """Call build_signoff with attack artifacts, defensively.

    A MISSING PARAMETER MUST BE A RED CHECK, NOT A TRACEBACK. The
    first version of this suite called the keyword form directly,
    so against a build_signoff that did not take it the suite
    CRASHED after four passing checks - and a crash emits no
    `FAIL:` line at all, which a grep cannot tell from a check
    that never ran. This project records that trap more than any
    other and this suite had it.
    """
    try:
        return build_signoff(td, **kw)[0]
    except TypeError as e:
        return "SIGNOFF_REFUSED_THE_ARGUMENT: {}".format(e)


def main():
    with tempfile.TemporaryDirectory() as d:
        td = a_run(Path(d))

        html, meta = build_signoff(td)
        check("the page builds from a run's own artifacts",
              isinstance(html, str) and len(html) > 2000)
        check("...and returns a meta dict beside it, so a caller "
              "is not left parsing its own HTML",
              isinstance(meta, dict))

        # the load-bearing one
        check("WITH NO ATTACK ARTIFACTS the page says so in those "
              "words, rather than leaving its posture paragraph to "
              "read as a result on this run",
              "CARRIES NO MEASURED" in html)
        check("...and points at what produces them, so the "
              "sentence is actionable rather than a disclaimer",
              "determination" in html)

        mp = td / "membership.json"
        mp.write_text(json.dumps({
            "worst_auc_max": 0.52,
            "positive_control": [{"caught": True, "auc": 1.0}]}),
            encoding="utf-8")
        h2 = supplied(td, membership=str(mp))
        check("a SUPPLIED attack result reaches the page",
              "0.52" in h2)
        check("...with its positive control beside it - a result "
              "without one is not evidence",
              "positive control" in h2)
        check("...and the page STOPS saying it carries none, so "
              "the two statements cannot both be on it",
              "CARRIES NO MEASURED" not in h2)

        nc = td / "nocontrol.json"
        nc.write_text(json.dumps({"worst_auc_max": 0.52}),
                      encoding="utf-8")
        h3 = supplied(td, membership=str(nc))
        check("an attack that recorded NO CONTROL is named as "
              "such rather than rendered as a pass - a clean "
              "number from a test that cannot fail is the worst "
              "kind of clean",
              "NOT RECORDED" in h3)

        bad = td / "nope.json"
        h4 = supplied(td, membership=str(bad))
        check("a path that does not exist does not take the page "
              "down - a sign-off that dies on a missing optional "
              "file is worse than one that says it is missing",
              isinstance(h4, str) and "CARRIES NO MEASURED" in h4)

        # properties the page must not lose
        check("the page still states that this is NOT a formal "
              "determination", "determination" in html.lower())
        check("the page still states the k rule in patients",
              "patients" in html)

        rc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "signoff.py"),
             "--help"], capture_output=True, text=True, timeout=60)
        check("the CLI exposes the three attack flags, so the "
              "numbers can actually be supplied (exit {})".format(
                  rc.returncode),
              rc.returncode == 0
              and all(f in rc.stdout for f in
                      ("--membership", "--attribute", "--linkage")))

    print()
    if FAIL:
        print("{} FAILED".format(FAIL))
        sys.exit(1)
    print("All {} checks passed.".format(PASS))


if __name__ == "__main__":
    main()
