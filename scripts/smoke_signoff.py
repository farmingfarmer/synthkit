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

        # ---- VISIT SPACING REACHES THE PAGE SOMEBODY SIGNS.
        # The measure reached fidelity.json and the gate's block
        # and stopped; the one surface a governance reader looks
        # at said nothing about it. This run has NO time axis, so
        # it exercises the refusal branch - an absent reading is
        # not a clean one, which is the distinction this project
        # draws for every other measure.
        check("with no time axis the page says the spacing is NOT "
              "READABLE rather than omitting the section, so a "
              "reader cannot mistake absent for fine",
              "Visit spacing" in html
              and "NOT READABLE" in html)

        # ...and the READABLE branch, driven through the real
        # builder on a PLANTED block, because reaching it from a
        # fit would need a second cohort with a date axis and the
        # branch under test is the renderer's.
        fp = td / "fidelity.json"
        _fid = json.loads(fp.read_text(encoding="utf-8"))
        _fid.setdefault("summary", {})["visit_spacing"] = {
            "same_day_drift": 0.0918,
            "source": {"same_day_share": 0.1279},
            "generated": {"same_day_share": 0.0361}}
        fp.write_text(json.dumps(_fid), encoding="utf-8")
        h3, _ = build_signoff(td)
        check("...and a readable spacing reaches the page with "
              "BOTH shares, so the number has its source beside "
              "it rather than standing alone",
              "3.6%" in h3 and "12.8%" in h3)
        check("...and it is named as NOT A CRITERION, because a "
              "paired real arm moved it to zero and left all nine "
              "identical - a reader must not take it for a bar",
              "Visit spacing (not a criterion)" in h3)
        fp.write_text(json.dumps(
            json.loads(fp.read_text(encoding="utf-8"))),
            encoding="utf-8")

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

    # THE PAGE MUST READ THE BATTERIES' OWN FIELD NAMES.
    # `_atk_result` looked for `excess` and
    # `attribute_disclosure.py` writes `excess_mean`, so a run
    # that HAD the measurement rendered "no headline field this
    # page recognises" - and `_atk_control` preferred
    # `positive_control`, which in that battery is the PER-SEED
    # list, so a table cell got three dicts where a reader needs
    # one number. Both on the page somebody signs. This file
    # already records the identical wrong-key fault for the
    # determination package, and the prescribed fix is to assert
    # the names against the thing that writes them.
    from signoff import _atk_result, _atk_control
    shaped = {"control_fired": True, "control_bar": 0.03,
              "control_mean_excess": 0.3344,
              "excess_mean": 0.0074,
              "positive_control": [{}, {}, {}]}
    r, c = _atk_result(shaped), _atk_control(shaped)
    check("the page renders an attribute result rather than "
          "'no headline field' ({})".format(r),
          "0.0074" in r and "no headline field" not in r)
    check("the control renders ONE number and whether it fired, "
          "not a per-seed list ({})".format(c),
          "0.3344" in c and "FIRED" in c and "{}" not in c)
    # AND THE FAILING CONTROL MUST SAY SO ON THE PAGE. A clean
    # number from an attack that could not fail is the worst kind
    # of clean, and the battery refuses its own result in that
    # case - the page has to agree with it.
    dead = dict(shaped, control_fired=False,
                control_mean_excess=0.0259)
    c2 = _atk_control(dead)
    check("a control that did not fire is named as such",
          "DID NOT FIRE" in c2 and "not evidence" in c2)
    # Coupled to the writer: if the battery renames its field,
    # this fires here rather than on somebody's signature page.
    ad = (ROOT / "scripts" / "attribute_disclosure.py").read_text(
        encoding="utf-8")
    for key in ("excess_mean", "control_mean_excess",
                "control_fired", "control_bar"):
        check("attribute_disclosure still writes {!r}".format(key),
              '"{}"'.format(key) in ad)

    print()
    if FAIL:
        print("{} FAILED".format(FAIL))
        sys.exit(1)
    print("All {} checks passed.".format(PASS))


if __name__ == "__main__":
    main()
