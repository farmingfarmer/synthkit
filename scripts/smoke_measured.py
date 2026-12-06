"""Smoke: a NaN must never choose a branch for us.

WHY THIS EXISTS. A comparison is never true for NaN, so an
unmeasurable value takes whichever branch is the `else`. Three
separate faults in one week were that one shape, and they landed in
three different buckets - the flattering one, the alarming one, and
nowhere at all. This suite pins the shared predicate and the two
consumers whose verdicts a reader acts on.

THE CONTROLS ARE THE POINT. Every "a NaN must not fire this" check
sits beside "a genuinely bad value MUST still fire it". Without
that pair, the fix could be a rule quietly turned off and the suite
would stay green - which is the worst kind of clean, and this
project has shipped it before.
"""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np                                      # noqa: E402

from synthkit.measured import measured, all_measured    # noqa: E402
from synthkit import receipts as RC                     # noqa: E402
from synthkit import contradictions as CD               # noqa: E402

NAN = float("nan")
PASS = FAIL = 0


def check(label, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("ok  {:3d}  {}".format(PASS, label))
    else:
        FAIL += 1
        print("FAIL: {}".format(label))


def pair(src, gen, **kw):
    d = {"child": "a", "parent": "b", "source": src, "generated": gen}
    d.update(kw)
    return d


def main():
    # ---- the predicate itself -------------------------------------
    check("measured() accepts an ordinary float", measured(0.5))
    check("measured() accepts zero, which IS a measurement",
          measured(0.0))
    check("measured() refuses NaN", not measured(NAN))
    check("measured() refuses both infinities",
          not measured(float("inf")) and not measured(float("-inf")))
    check("measured() refuses None - absent is not unmeasurable, "
          "and the caller must still tell them apart",
          not measured(None))
    check("measured() refuses bool - True is an Integral and is "
          "never a measurement", not measured(True))
    check("measured() refuses a string", not measured("0.5"))
    # the old `isinstance(v, (int, float))` test refused float32
    check("measured() accepts numpy scalars INCLUDING float32, "
          "which the old type test silently refused",
          measured(np.float64(1.5)) and measured(np.float32(1.5))
          and measured(np.int64(7)))
    check("measured() refuses a numpy NaN",
          not measured(np.float64("nan")))
    check("all_measured() is False if ANY argument is not",
          all_measured(1, 2.0) and not all_measured(1, NAN))

    # ---- receipts: the verdict a reader acts on -------------------
    check("receipts: an unmeasurable GENERATED value reads 'not "
          "measured', not INVERTED - 33 pairs in the archive read "
          "INVERTED, the one verdict that means stop the release",
          RC._verdict(pair(0.50, NAN)) == "not measured")
    check("receipts: an unmeasurable SOURCE value reads 'not "
          "measured', not 'overshot' - 101 in the archive",
          RC._verdict(pair(NAN, 0.50)) == "not measured")
    check("receipts: both unmeasurable reads 'not measured'",
          RC._verdict(pair(NAN, NAN)) == "not measured")
    check("receipts: an absent value still reads 'not measured'",
          RC._verdict(pair(0.5, None)) == "not measured")
    check("receipts: CONTROL - a genuine sign flip STILL reads "
          "INVERTED, so the fix is not the rule turned off",
          RC._verdict(pair(0.50, -0.40)) == "INVERTED")
    check("receipts: CONTROL - a genuine close pair still reads kept",
          RC._verdict(pair(0.50, 0.48)) == "kept")
    check("receipts: CONTROL - a genuine fade still reads faded",
          RC._verdict(pair(0.90, 0.20)) == "faded")

    # ---- contradictions: fires on bad data, silent on no data -----
    def tight(t):
        return CD.find({"relationships": {"pairs": [
            pair(0.5, 0.4, tightness_generated=t)]}})

    check("contradictions: an unmeasurable tightness does NOT "
          "manufacture a contradiction - the comparison sits inside "
          "not(...), which is what flipped the NaN branch",
          tight(NAN) == [])
    check("contradictions: CONTROL - a tightness genuinely outside "
          "[0,1] STILL fires",
          any("tightness" in (h.get("rule") or "") for h in tight(1.7)))
    check("contradictions: CONTROL - a healthy tightness is silent",
          tight(0.98) == [])
    check("contradictions: an absent tightness is silent",
          tight(None) == [])

    def corr(v):
        return CD.find({"relationships": {"pairs": [pair(v, 0.4)]}})

    check("contradictions: an unmeasurable correlation is silent",
          corr(NAN) == [])
    check("contradictions: CONTROL - a correlation outside [-1,1] "
          "STILL fires",
          any("outside" in (h.get("rule") or "") for h in corr(1.8)))

    # ---- the gate's own three buckets -----------------------------
    # A pair whose generated side could not be measured is NEITHER
    # close NOR a miss. Both numerators already excluded it (every
    # comparison on NaN is False) while the DENOMINATOR still
    # counted it, so the criterion was pessimistic by exactly that
    # many pairs - recorded on run_vr_off as direction 134 where
    # the honest reading is 137.
    # imported defensively: a missing function must be a RED CHECK,
    # not a traceback. A crashed suite emits no FAIL line at all and
    # reads exactly like a check that never ran.
    try:
        from synthkit.pipeline import pair_buckets           # noqa
    except ImportError:
        pair_buckets = None

    strong = [
        {"source": 0.50, "generated": 0.48, "delta": -0.02},   # close
        {"source": 0.60, "generated": 0.10, "delta": -0.50},   # miss
        {"source": 0.40, "generated": NAN,  "delta": NAN},     # nomeas
    ]
    check("gate: pipeline exposes pair_buckets as a pure function, "
          "so the decision can be pinned rather than living inside "
          "a comprehension nobody can test",
          pair_buckets is not None)
    cl, ms, nm = pair_buckets(strong) if pair_buckets else ([], [], [])
    check("gate: the three buckets separate close, miss and "
          "not-measurable", (len(cl), len(ms), len(nm)) == (1, 1, 1))
    check("gate: the three buckets SUM to the pairs related, so no "
          "pair can fall through into whichever side was not "
          "counted - that subtraction is what made the close "
          "headline wrong by a factor of two",
          len(cl) + len(ms) + len(nm) == len(strong))
    check("gate: an unmeasurable pair is not counted close",
          all(r["generated"] == r["generated"] for r in cl))
    check("gate: CONTROL - with every pair measurable, nothing "
          "lands in the not-measurable bucket",
          pair_buckets is not None and pair_buckets(strong[:2])[2] == [])

    # ---- end to end, through the real compare() -------------------
    # A CONTENT CHECK CANNOT SEE DEAD PLUMBING. This project has
    # had a field written by generate and never reach fidelity.json,
    # where reading the key off a run returned None and that was
    # misread as the mechanism never firing. So the field is
    # asserted on a REAL compare() of a frame built to produce the
    # fault: a column that is CONSTANT on the generated side, whose
    # correlation is therefore undefined - which is exactly the
    # shape `procedures__has__Oxygen Therapy` had on the extract.
    import warnings
    import numpy as _np
    import pandas as _pd
    from synthkit.discover import discover as _disc
    from synthkit.blueprint import build as _build
    from synthkit.pipeline import compare as _compare

    _rng = _np.random.default_rng(7)
    _n = 600
    _a = _rng.normal(0, 1, _n)
    _src = _pd.DataFrame({
        "pid": _np.repeat(_np.arange(_n // 3), 3),
        "a": _a,
        "b": 0.9 * _a + _rng.normal(0, 0.4, _n),
        "c": _rng.normal(0, 1, _n)})
    _gen = _src.copy()
    _gen["b"] = 1.0                      # constant -> undefined corr
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _cat = _disc(_src, group_by="pid")
        _bp = _build(_src, _cat, group_by="pid")
        _fid = _compare(_src, _gen, _bp, "pid", None)
    _s = _fid["summary"]
    check("end to end: the fixture really does produce an "
          "unmeasurable pair, so this check is not vacuous",
          (_s.get("pairs") or 0) >= 1)
    check("end to end: `pairs_not_measurable` REACHES the summary "
          "a reader and the gate both read",
          _s.get("pairs_not_measurable") == 1)
    check("end to end: the unmeasurable pair is counted in NEITHER "
          "close NOR sign-kept",
          _s.get("pairs_close") == 0 and _s.get("pairs_sign_ok") == 0)
    check("end to end: and it is NOT reported as INVERTED - the "
          "absolute stop must never be manufactured from a value "
          "nobody could measure",
          _s.get("pairs_inverted") == 0)
    check("end to end: the denominator is NOT moved - the pair is "
          "still counted in `pairs`, because the bars were set "
          "against that total",
          _s.get("pairs") == 1)

    # ---- the DECK, which is the page a stakeholder reads ---------
    # Its gate-issues section is titled "Every drifted pair" -
    # a claim of completeness - and `abs(nan) > 0.2` is False,
    # so a pair nobody could measure was dropped SILENTLY and a
    # reader saw fewer issues than the run had. Same shape as
    # the receipts verdict and the close headline, on the one
    # surface that leaves the building.
    sys.path.insert(0, str(ROOT / "scripts"))
    import json as _json, tempfile as _tmp, os as _os
    try:
        from fidelity_deck import build_deck as _bd
    except Exception:
        _bd = None
    check("the deck module imports", _bd is not None)
    if _bd is not None:
        _d = _tmp.mkdtemp()
        _sp = _os.path.join(_d, "src.csv")
        _src.to_csv(_sp, index=False)
        _gen.to_csv(_os.path.join(_d, "generated.csv"), index=False)
        for _nm, _o in (("blueprint.json", _bp),
                        ("fidelity.json", _fid),
                        ("catalogue.json", _cat)):
            _json.dump(_o, open(_os.path.join(_d, _nm), "w"),
                       default=str)
        _json.dump({"source": {"name": "src.csv", "rows_read": 600}},
                   open(_os.path.join(_d, "provenance.json"), "w"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _html, _ = _bd(_sp, _d, group_by="person_id")
        check("the deck NAMES the unmeasurable pair rather than "
              "dropping it from a table that claims to list every "
              "drifted pair",
              "could not be measured at all" in _html)
        check("...and names the pair itself, so a reader can go "
              "and look at it",
              "b &larr; a" in _html)

    # ---- the misleading name cannot come back ---------------------
    src = (ROOT / "synthkit" / "contradictions.py").read_text(
        encoding="utf-8")
    check("contradictions no longer carries a guard named `_num` - "
          "the name read as a numeric check and admitted NaN, which "
          "is precisely how nine rules went quiet",
          "_num(" not in src)
    check("contradictions imports the shared predicate rather than "
          "defining a second one",
          "from .measured import" in src or
          "from synthkit.measured import" in src)

    print()
    if FAIL:
        print("{} FAILED".format(FAIL))
        sys.exit(1)
    print("All {} checks passed.".format(PASS))


if __name__ == "__main__":
    main()
