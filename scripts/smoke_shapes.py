"""Smoke: the effect curve says what a parent DOES, not just that it
matters.

Four shapes are planted whose names a reader would use - rising,
U-shaped, threshold, saturating - and the extractor has to come back
with those names. A curve that merely exists proves nothing; the test
is whether the description would let somebody who has never seen the
data say something true about it.

The turning points are planted at known values too, so a threshold
reported in the wrong place fails rather than passes for being
approximately shaped right.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from synthkit.discover import discover                # noqa: E402
from synthkit.shapes import describe, effect_curve    # noqa: E402

PASS = FAIL = 0


def check(label, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("ok  {:2d}  {}".format(PASS + FAIL, label))
    else:
        FAIL += 1
        print("FAIL: {}".format(label))


def build(n_pat=300, n_vis=8, seed=9):
    r = np.random.RandomState(seed)
    rows = []
    for p in range(n_pat):
        for _v in range(n_vis):
            xr = r.uniform(0, 10)         # rising
            xu = r.uniform(-3, 3)         # U
            xt = r.uniform(0, 100)        # threshold at 60
            xs = r.uniform(0, 20)         # saturating
            xf = r.uniform(0, 5)          # flat / unrelated
            xa, xb = r.uniform(0, 1), r.uniform(0, 1)
            rows.append({
                "person_id": "P{:04d}".format(p),
                # a pure interaction: no main effect on either side
                "x_a": round(xa, 4),
                "x_b": round(xb, 4),
                "y_xor": round((1.0 if (xa > 0.5) != (xb > 0.5)
                                else 0.0) + r.normal(0, 0.06), 4),
                "x_rise": round(xr, 4),
                "y_rise": round(2.0 * xr + r.normal(0, 0.6), 4),
                "x_u": round(xu, 4),
                "y_u": round(xu * xu + r.normal(0, 0.4), 4),
                "x_thr": round(xt, 4),
                "y_thr": round((10.0 if xt > 60 else 0.0)
                               + r.normal(0, 0.5), 4),
                "x_sat": round(xs, 4),
                "y_sat": round(10.0 * (1.0 - np.exp(-xs / 1.5))
                               + r.normal(0, 0.25), 4),
                "x_flat": round(xf, 4),
            })
    return pd.DataFrame(rows)


def curve_for(cat, child, parent):
    for cl in cat["claims"]:
        if cl["child"] != child:
            continue
        for p in cl["predictors"]:
            if p["column"] == parent:
                return p.get("effect")
    return None


def main():
    df = build()
    cat = discover(df, group_by="person_id", seed=4)

    rise = curve_for(cat, "y_rise", "x_rise")
    check("a rising relationship is found AND carries a curve, not "
          "just an importance number",
          rise is not None and len(rise["grid"]) > 5)
    check("...and is NAMED as increasing",
          rise and rise["shape"] == "increasing" and rise["monotone"])
    check("...and the sentence names both columns, so it reads "
          "without the schema beside it",
          rise and "x_rise" in rise["description"]
          and "y_rise" in rise["description"])

    u = curve_for(cat, "y_u", "x_u")
    check("a U-shape is named U-shaped rather than reported as a weak "
          "linear effect - a correlation would call this nothing",
          u is not None and u["shape"] == "u-shaped")
    check("...and its lowest point is located near the planted "
          "minimum of 0",
          u is not None and abs(u["turning_point"]) < 0.8)

    thr = curve_for(cat, "y_thr", "x_thr")
    check("a threshold is named a threshold - most of the change "
          "happening at one point is a different fact from a slope",
          thr is not None and thr["shape"] == "threshold")
    check("...and it is located near the planted cut of 60, so a "
          "wrongly placed threshold FAILS rather than passing for "
          "being roughly the right shape",
          thr is not None and 50 <= thr["turning_point"] <= 70)

    sat = curve_for(cat, "y_sat", "x_sat")
    check("a saturating curve is distinguished from a plain rising "
          "one, because 'more buys little past here' is the "
          "actionable part",
          sat is not None and sat["shape"] == "saturating")

    check("a column unrelated to everything contributes no curve "
          "anywhere",
          all(p["column"] != "x_flat"
              for cl in cat["claims"] for p in cl["predictors"]))

    # the grid must not leave the observed range
    for name, cur in (("x_rise", rise), ("x_thr", thr)):
        if not cur:
            continue
        obs = df[name].astype(float)
        check("the {} grid stays inside the observed range - a curve "
              "must never claim territory the data did not "
              "cover".format(name),
              min(cur["grid"]) >= obs.min()
              and max(cur["grid"]) <= obs.max())

    # effect size is reported and ordered sensibly
    check("the effect size is reported, so two relationships can be "
          "compared by how much they actually move the child",
          rise and thr and rise["effect_size"] > 0
          and thr["effect_size"] > 0)

    # a flat response must be CALLED flat, not given a shape
    flatc = {"grid": [0.0, 1.0, 2.0, 3.0],
             "response": [5.0, 5.001, 4.999, 5.0],
             "grid_kind": "numeric", "class_of_interest": None}
    d = describe(flatc, "p", "c", child_spread=2.0)
    check("a response that barely moves is called FLAT rather than "
          "given a direction - noise with a shape name attached is "
          "the failure this whole layer exists to prevent",
          d["shape"] == "flat")

    # ---- a relationship carried by ABSENCE ----------------------
    # The real extract produced `is_last_visit <- days_to_next_visit`
    # explaining 100% of it with a FLAT curve - an internal
    # contradiction, because days_to_next_visit is missing on exactly
    # the last visit. The value never mattered; being measured did.
    pres = {"grid": [1.0, 2.0, 3.0, 4.0],
            "response": [5.0, 5.01, 4.99, 5.0],
            "grid_kind": "numeric", "class_of_interest": None,
            "response_when_missing": 30.0}
    dp = describe(pres, "p", "c", child_spread=6.0)
    check("a flat curve whose response JUMPS when the parent is "
          "absent is named presence-only, not flat - the value does "
          "nothing and being measured does everything",
          dp["shape"] == "presence-only"
          and "whether" in dp["description"])
    pres2 = dict(pres, response_when_missing=5.0)
    check("...and a flat curve that does NOT jump on absence is still "
          "just flat, so the new reading is not handed out for free",
          describe(pres2, "p", "c", child_spread=6.0)["shape"]
          == "flat")

    # ---- the interaction, which no single curve can show ----
    # A one-parent curve for a pure exclusive-or is correctly flat,
    # and two flat curves under a relationship scoring 0.95 is a true
    # and useless answer. Reporting the joint surface is the only way
    # this system explains the pattern it was built to find.
    xor = None
    for cl in cat["claims"]:
        if cl["child"] == "y_xor":
            xor = cl
    check("the interaction is FOUND at all", xor is not None
          and xor["skill"] > 0.5)
    it = (xor or {}).get("interaction")
    check("...and carries a JOINT surface, because neither "
          "one-parent curve can express it",
          it is not None and len(it.get("response") or []) >= 3)
    check("...named as OPPOSING - high when exactly one factor is "
          "high, which is what an exclusive-or is",
          it is not None and it["pattern"] == "opposing")
    check("...with the corners a reader can check by hand: the two "
          "disagreeing corners high, the two agreeing corners low",
          it is not None
          and min(it["corners"]["low_high"],
                  it["corners"]["high_low"])
          > max(it["corners"]["low_low"],
                it["corners"]["high_high"]) + 0.3)
    check("...and the surface is reported BECAUSE it travels further "
          "than either parent alone - a measurement, not a guess "
          "about which shape name survived the noise",
          it is not None and it["beyond_single"] > 3.0)

    # AN INTERACTION HIDING UNDER A DOMINANT MAIN EFFECT.
    # The real extract produced exactly this and the report explained
    # nothing: `body_mass_index_measured <- height,
    # peripheral_pulse_rate, temperature_oral` named height saturating
    # and then said only that the other two were "carried by something
    # other than this parent alone". Two separate causes - a trigger
    # that compared surface TRAVEL against the best single curve,
    # which a dominant parent makes unclearable, and a pair search
    # that only ever looked at the top two parents, one slot of which
    # height held permanently.
    r2 = np.random.RandomState(8)
    rows2 = []
    for p in range(300):
        for _v in range(8):
            big = r2.uniform(0, 10)
            aa, bb = r2.uniform(0, 1), r2.uniform(0, 1)
            rows2.append({
                "person_id": "P{:04d}".format(p),
                "big": round(big, 4), "a2": round(aa, 4),
                "b2": round(bb, 4),
                "y2": round(5.0 * big
                            + 6.0 * ((aa > 0.5) != (bb > 0.5))
                            + r2.normal(0, 0.5), 4)})
    c2 = discover(pd.DataFrame(rows2), group_by="person_id", seed=2)
    cl2 = [c for c in c2["claims"] if c["child"] == "y2"]
    check("a dominant main effect is found beside the interaction, "
          "and it is large enough that a travel-based trigger could "
          "never clear it",
          cl2 and max((p["effect"]["effect_size"]
                       for p in cl2[0]["predictors"]), default=0) > 30)
    it2 = cl2[0].get("interaction") if cl2 else None
    check("the interaction is still found UNDER it, because the "
          "trigger is departure from ADDITIVITY rather than distance "
          "traveled",
          it2 is not None and set(it2["pair"]) == {"a2", "b2"})
    check("...and the departure is close to the interaction actually "
          "planted, so the number means something",
          it2 is not None
          and abs(it2["departure_from_additive"] - 6.0) < 2.0)
    check("...which required testing a pair NEITHER of which is the "
          "strongest parent - the top two would have been the "
          "dominant one and a factor",
          it2 is not None and "big" not in it2["pair"])

    lin = [c for c in cat["claims"] if c["child"] == "y_rise"]
    check("a plainly ADDITIVE relationship reports no interaction, so "
          "the surface is not offered for everything with two parents",
          lin and lin[0].get("interaction") is None)

    # A SPARSE BINARY PARENT HAD NO CURVE AT ALL, SO A RELATIONSHIP
    # THE SEARCH FOUND COULD NOT BE APPLIED AT GENERATION.
    #
    # `_grid_for` sweeps the 2nd to 98th percentile, so an indicator
    # that is 1 on under 2% of rows has EVERY quantile at 0, the grid
    # collapses to one point and `effect_curve` returns None. The
    # parent is then kept with no curve and generation has nothing to
    # apply. Measured 2026-11-09: a set token on 0.81% of 22,910 rows
    # driving its child by 7.2 sd was found at importance 0.633,
    # published as a parent by name, and arrived in the output at
    # 1.4% of its source strength. An arm at search cap 60 published
    # it correctly and still delivered 1.4% for 3.8x the wall clock -
    # so the cap was never what bound this.
    from synthkit.shapes import _grid_for, N_GRID    # noqa: E402

    _n = 20000
    _rng2 = np.random.default_rng(11)
    for _share, _label in ((0.008, "0.8%"), (0.13, "13%")):
        _b = (_rng2.random(_n) < _share).astype(float)
        _g, _k = _grid_for(pd.Series(_b), N_GRID)
        check("a binary parent at {} gets a TWO-point grid - a column "
              "with two values by construction is not a thing to take "
              "quantiles of, and below a 2% share every quantile is 0 "
              "so the curve came back None".format(_label),
              _k == "numeric" and len(_g) == 2
              and sorted(float(x) for x in _g) == [0.0, 1.0])

    # AND IT IS ADDITIVE, WHICH IS WHAT MAKES IT SAFE TO SHIP. Above a
    # 2% share the quantile grid ALREADY returned [0, 1], so the only
    # behaviour that changes is the case that produced no curve at
    # all. A continuous column must be untouched.
    _cont = pd.Series(_rng2.normal(120, 18, _n))
    _gc, _kc = _grid_for(_cont, N_GRID)
    check("...while a CONTINUOUS column still gets its quantile grid "
          "({} points, not 2) - the fix must not turn every numeric "
          "curve into two points, which would flatten every shape "
          "this module exists to measure".format(len(_gc)),
          _kc == "numeric" and len(_gc) == N_GRID)

    # A THREE-VALUE column is not binary and keeps the quantile path,
    # so the branch cannot be read as "few distinct values".
    _three = pd.Series(np.repeat([0.0, 1.0, 2.0], _n // 3))
    _g3, _ = _grid_for(_three, N_GRID)
    check("...and a THREE-value column is not binary: it keeps the "
          "quantile path, so the branch is about a column having two "
          "values and not about having few",
          len(_g3) == 3)

    # THE CONSEQUENCE, end to end through the real curve function: a
    # sparse binary parent now HAS a curve, and it is not flat.
    _x = (_rng2.random(_n) < 0.008).astype(float)
    _z = _rng2.normal(0, 1, _n)
    _y = 3.0 + 2.5 * _x + 0.1 * _z + _rng2.normal(0, 0.35, _n)
    _df2 = pd.DataFrame({"person_id": ["P%04d" % (i // 4)
                                       for i in range(_n)],
                         "tok": _x, "z": np.round(_z, 4),
                         "y": np.round(_y, 4)})
    _cat2 = discover(_df2, group_by="person_id", targets=["y"])
    _cl = [c for c in _cat2["claims"] if c["child"] == "y"]
    _tp = None
    if _cl:
        _tp = next((p for p in _cl[0]["predictors"]
                    if p["column"] == "tok"), None)
    _rng_resp = 0.0
    if _tp and _tp.get("effect"):
        _r = _tp["effect"].get("response") or []
        _rng_resp = (max(_r) - min(_r)) if _r else 0.0
    check("...so a sparse binary driver now carries a PUBLISHED CURVE "
          "through the real search: response range {:+.2f} against a "
          "planted lift of 2.50. Without the grid fix this predictor "
          "is kept with no `effect` key at all, which is a parent "
          "generation cannot apply".format(_rng_resp),
          _tp is not None and _tp.get("effect") is not None
          and _rng_resp > 1.0)

    print()
    _collapsed_grid_checks()

    print()
    if FAIL:
        print("{} FAILED".format(FAIL))
        sys.exit(1)
    print("All {} checks passed.".format(PASS))


def _collapsed_grid_checks():
    """An EXTREME POINT MASS collapses the grid the same way a
    binary column does, and the two-value fallback above does not
    catch it.

    FOUND ON THE REAL EXTRACT, not by any check. `span_days` is
    98.38% ZERO across 41 distinct values, so every quantile from
    the 2nd to the 98th percentile is zero and `np.unique`
    collapsed the grid to ONE point. `effect_curve` returned None,
    `discover` skipped the curve with a bare `continue`, and the
    blueprint named `span_days` as the TOP parent of
    `procedure_quantity` at importance 0.491 - SEVENTEEN TIMES the
    next - with no evidence published for it. Generation had
    nothing to apply and the gate read source +0.459 against a
    generated -0.003: the worst researcher-facing close miss on
    the run. The same missing curve hits
    `procedure_count <- span_days`.

    A column with 41 distinct values is not binary, so
    `two_valued` correctly declines and the collapse stands.
    """
    from synthkit.shapes import _grid_for, N_GRID    # noqa: E402

    rng = np.random.default_rng(0)
    n = 24000
    v = np.zeros(n)
    k = int(n * 0.0162)
    v[:k] = rng.integers(1, 42, k).astype(float)
    rng.shuffle(v)
    s = pd.Series(v)
    check("the fixture has the extract's own shape - over 98%% one "
          "value AND many distinct values, so `two_valued` cannot "
          "catch it (zero share %.4f, distinct %d)"
          % ((s == 0).mean(), s.nunique()),
          (s == 0).mean() > 0.98 and s.nunique() > 10)
    g, _k = _grid_for(s, N_GRID)
    check("and it gets a USABLE grid rather than the single point "
          "the quantile sweep produces (%d points)" % len(g),
          len(g) >= 2)
    check("the grid holds only values the column actually TAKES, "
          "because a model query at a value the data never reaches "
          "is extrapolation and quantiles exist to avoid it",
          all(float(x) in set(v.tolist()) for x in g))
    check("and it is thinned to the grid size rather than spending "
          "a point per distinct value", len(g) <= N_GRID)

    # INERT WHERE THE GRID ALREADY WORKED, which is what makes a
    # change inside every effect curve in the project safe.
    for tag, col, want in (
            ("a normal column", rng.normal(0, 1, 9000), N_GRID),
            ("a skewed column", rng.gamma(2, 2, 9000), N_GRID),
            ("a binary column",
             (rng.random(9000) < 0.3).astype(float), 2)):
        gg, _ = _grid_for(pd.Series(col), N_GRID)
        check("%s is untouched (%d points)" % (tag, len(gg)),
              len(gg) == want)
    gc, _ = _grid_for(pd.Series(np.ones(5000)), N_GRID)
    check("and a genuinely CONSTANT column still returns one "
          "point, so `effect_curve` still refuses it - there is no "
          "curve to publish over a column that does not vary",
          len(gc) == 1)

    # AND THE CURVE REACHES THE CATALOGUE, because a grid nobody
    # publishes a curve from fixes nothing.
    n_pat, n_vis = 400, 12
    m = n_pat * n_vis
    sp = np.zeros(m)
    kk = int(m * 0.0158)
    sp[:kk] = rng.integers(1, 42, kk).astype(float)
    rng.shuffle(sp)
    oth = rng.normal(0, 1, m)
    df = pd.DataFrame({
        "person_id": np.repeat(np.arange(n_pat), n_vis),
        "span_days": sp,
        "other": oth,
        "qty": 2.5 * sp + 0.2 * oth + 0.6 * rng.normal(0, 1, m)})
    cat = discover(df, group_by="person_id", targets=["qty"])
    cl = [c for c in cat["claims"] if c.get("child") == "qty"]
    check("the fixture produces a claim at all", bool(cl))
    if cl:
        P = cl[0]["predictors"]
        top = P[0]
        check("span_days is the DOMINANT predictor (%s at %.2f) - "
              "without that this arm is not exercising the fault"
              % (top["column"], top.get("importance", 0.0)),
              top["column"] == "span_days")
        check("and the dominant parent carries a PUBLISHED CURVE "
              "rather than being named with no evidence, which is "
              "what left the extract's worst researcher-facing "
              "pair with nothing to apply",
              "effect" in top)




if __name__ == "__main__":
    main()
