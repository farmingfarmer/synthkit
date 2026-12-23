"""A patient's visits come in episodes, not at an even spacing.

WHY THIS EXISTS. `dynamics tracked` read 34 of 92 and was taken as
"the engine models no patient trajectory". Measured with the
own-column split it is 15 of 20, and THREE of the five remaining
misses are one mechanism: the two date columns and `age_at_visit`,
which an identity binds to them. Measured against the source:

    quantity          source   generated
    patient span       2,478       2,313
    mean gap            34.6        31.4
    SAME-DAY gaps      13.0%        3.5%

The span and the mean land; the SPACING does not. A patient holds
a random sample of the global date pool, so the twelve rows
sharing a date land on twelve different people and nobody gets a
same-day encounter.

THE FIX IS A REALLOCATION, which is the only form worth building:
which patient holds which DRAWN date changes, so the multiset -
and therefore the published marginal - cannot move.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PASS = FAIL = 0


def check(label, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("ok  {:2d}  {}".format(PASS + FAIL, label))
    else:
        FAIL += 1
        print("FAIL: {}".format(label))


def episodic(seed=11, n_pat=160):
    """An episodic cohort with TWO date columns.

    The second one is not decoration. The reallocation carries
    every other date column along at this row's own offset, and
    that loop body runs only from the SECOND date column - so a
    one-date fixture cannot reach it at all. With one date column
    the pass shipped a `pd.to_datetime` in that branch and the real
    extract refused it on the first run: `ufunc 'subtract' cannot
    use operands with types dtype('<M8[ns]') and dtype('float64')`.
    A fixture must contain the thing the check is about, and "a
    date column" was not specific enough.
    """
    rng = np.random.RandomState(seed)
    rows = []
    for p in range(n_pat):
        t = rng.randint(0, 2000)
        for _ in range(rng.randint(4, 9)):
            t += int(rng.exponential(160))
            for _ in range(rng.randint(1, 5)):
                los = int(rng.randint(0, 6))
                rows.append({
                    "person_id": "P%03d" % p,
                    "visit_start_date":
                        (pd.Timestamp("2016-01-01")
                         + pd.Timedelta(days=t)).strftime("%Y-%m-%d"),
                    "visit_end_date":
                        (pd.Timestamp("2016-01-01")
                         + pd.Timedelta(days=t + los)).strftime(
                             "%Y-%m-%d"),
                    "sev": float(rng.normal(10 + 0.01 * t, 2)),
                    "n_proc": int(rng.poisson(2))})
    return pd.DataFrame(rows)


def spans_of(frame, col="visit_start_date"):
    """Every patient's own span, in days, indexed by patient.

    The pass claims each patient's earliest and latest date cannot
    move, so this has to be compared PER PATIENT: a mean is the
    one statistic two different span distributions can share.
    """
    d = pd.to_datetime(frame[col], errors="coerce")
    s = pd.DataFrame({"g": frame["person_id"].astype(str), "d": d})
    out = {}
    for g, grp in s.groupby("g", sort=False):
        v = np.sort(grp["d"].dropna().to_numpy())
        if len(v):
            out[g] = float((v[-1] - v[0]).astype(
                "timedelta64[D]").astype(float))
    return out


def rhythm_of(frame, col="visit_start_date"):
    d = pd.to_datetime(frame[col], errors="coerce")
    s = pd.DataFrame({"g": frame["person_id"].astype(str),
                      "d": d}).sort_values(["g", "d"])
    gaps, spans = [], []
    for _, grp in s.groupby("g", sort=False):
        v = grp["d"].to_numpy()
        if len(v) > 1:
            gaps.extend((v[1:] - v[:-1]).astype(
                "timedelta64[D]").astype(float).tolist())
            spans.append(float((v[-1] - v[0]).astype(
                "timedelta64[D]").astype(float)))
    g = np.asarray(gaps, dtype=float)
    return (float((g == 0).mean()) if len(g) else 0.0,
            float(np.mean(spans)) if spans else 0.0)


def main():
    from synthkit import blueprint as B, discover as D, generate as G

    df = episodic()
    cat = D.discover(df, group_by="person_id")
    bp = B.build(df, cat, group_by="person_id",
                 time_col="visit_start_date", k=10)
    vr = (bp.get("patients") or {}).get("visit_rhythm")

    check("the blueprint publishes a visit RHYTHM - the span and "
          "the count were already there and the SPACING was not, "
          "and the spacing is the part that is wrong",
          bool(vr) and "same_day_share" in vr)
    check("...and it is counted in PATIENTS, never rows of visits "
          "- one person seen two hundred times would otherwise "
          "supply the whole distribution alone",
          vr.get("counted_in", "").startswith("patients"))
    check("...and it publishes a SHAPE rather than anybody's "
          "dates: a share and quantiles, no date values",
          set(vr) >= {"same_day_share", "gap_quantiles"}
          and not any("date" in str(k).lower() for k in vr))

    src_same, src_span = rhythm_of(df)
    check("the fixture is genuinely episodic, so the check is "
          "about the thing it names: same-day share {:.3f}"
          .format(src_same), src_same > 0.3)

    off_bp = copy.deepcopy(bp)
    off_bp["patients"]["visit_rhythm"] = None
    rep_off, rep_on = {}, {}
    out_off = G.generate(off_bp, seed=5, report=rep_off)
    # THE FLAGGED ARM IS WRAPPED, because a RAISE here kills the
    # suite before any `FAIL:` line and the net judges on exactly
    # that marker - a crash and a check that never ran look
    # identical. The first cut of this pass raised on the real
    # extract (`ufunc 'subtract' cannot use operands with types
    # dtype('<M8[ns]') and dtype('float64')`) and the mutation
    # reproducing it took the whole suite down rather than turning
    # one check red.
    out_on, raised = None, None
    try:
        out_on = G.generate(copy.deepcopy(bp), seed=5,
                            report=rep_on, visit_rhythm=True)
    except Exception as exc:  # noqa: BLE001
        raised = type(exc).__name__
    check("the flagged arm GENERATES at all - a pass that raises "
          "is a pass nobody can measure{}".format(
              "" if raised is None else ": RAISED " + raised),
          out_on is not None)
    if out_on is None:
        print()
        print("{} FAILED".format(FAIL))
        sys.exit(1)
    off_same, off_span = rhythm_of(out_off)
    on_same, on_span = rhythm_of(out_on)

    check("WITHOUT the pass a patient almost never gets a same-day "
          "encounter - {:.3f} against a source {:.3f}"
          .format(off_same, src_same), off_same < 0.1)
    check("WITH it the same-day share rises sharply toward the "
          "source: {:.3f} -> {:.3f} (source {:.3f})"
          .format(off_same, on_same, src_same),
          on_same > off_same * 4)

    # THE CLAIM THE WHOLE PASS RESTS ON.
    vrp = rep_on.get("visit_rhythm") or {}
    # ASSERTED FROM THE FRAMES, NOT FROM THE REPORT. Reading
    # `multiset_preserved` back is checking what the pass SAYS: a
    # mutation hardcoding it True broke no check. The property is
    # that the two arms - same seed, one flag apart - hold the
    # SAME dates in a different arrangement.
    a = np.sort(pd.to_datetime(out_off["visit_start_date"],
                               errors="coerce").dropna()
                .astype("int64").to_numpy())
    b = np.sort(pd.to_datetime(out_on["visit_start_date"],
                               errors="coerce").dropna()
                .astype("int64").to_numpy())
    check("the column's MULTISET is preserved exactly - the two "
          "arms hold the SAME dates, measured on the frames "
          "rather than read back from the report",
          len(a) == len(b) and bool((a == b).all()))
    check("...and the ARRANGEMENT genuinely differs, so this is a "
          "reallocation rather than a pass that did nothing",
          not np.array_equal(
              pd.to_datetime(out_off["visit_start_date"],
                             errors="coerce").to_numpy(),
              pd.to_datetime(out_on["visit_start_date"],
                             errors="coerce").to_numpy()))
    check("...and the pass still REPORTS the claim, so a reader "
          "of the run sees it too",
          vrp.get("multiset_preserved") is True)

    # THE SECOND DATE COLUMN TRAVELS WITH THE FIRST, which is the
    # branch a one-date fixture cannot reach at all. The real
    # extract declares `visit_start_date <-> visit_end_date` at
    # skill 0.9999, so a reallocation that moved one and not the
    # other would destroy a near-identity - and the first cut
    # crashed outright on this branch rather than getting it
    # subtly wrong, which is the lucky version.
    def _gap(fr):
        a = pd.to_datetime(fr["visit_start_date"], errors="coerce")
        b = pd.to_datetime(fr["visit_end_date"], errors="coerce")
        return (b - a).dt.days.to_numpy(dtype=float)

    g_off, g_on = _gap(out_off), _gap(out_on)
    check("the second date column travels with the first, so each "
          "row keeps its OWN offset - the end-minus-start multiset "
          "is identical across the two arms",
          np.array_equal(np.sort(g_off[np.isfinite(g_off)]),
                         np.sort(g_on[np.isfinite(g_on)])))
    # AND THE NEIGHBOURING PROPERTY IS ASSERTED IN THE SAME
    # MEASUREMENT, which is where the first version of this check
    # went wrong. It demanded the offset never be NEGATIVE and went
    # red against correct code: on this fixture generation puts
    # 27.9% of rows with the end BEFORE the start - in the CONTROL
    # arm too, identically, because this call does not enforce
    # constraints and the source's own offsets run 0 to 5 days.
    # That is a pre-existing property `--enforce-constraints`
    # exists for, and demanding it here would have blamed the
    # reallocation for something it did not do.
    ok_off = g_off[np.isfinite(g_off)]
    ok_on = g_on[np.isfinite(g_on)]
    check("...and the share of rows whose end precedes their start "
          "is UNCHANGED by the reallocation - {:.4f} off against "
          "{:.4f} on, so the pass neither causes nor repairs it"
          .format(float((ok_off < 0).mean()),
                  float((ok_on < 0).mean())),
          abs(float((ok_off < 0).mean())
              - float((ok_on < 0).mean())) < 1e-12)

    # THE REAL EXTRACT REFUTED THIS PASS, and the number that
    # refuted it is the one this fixture reads in the OPPOSITE
    # direction - so the fixture reading is pinned WITH that fact
    # beside it, rather than standing as evidence the flag works.
    #
    #   rows per distinct date   asked   got
    #   this fixture, about 2.5  0.655  0.315   UNDERshoot
    #   the extract, about 12.3  0.130  0.590   OVERshoot
    #
    # On the extract the flag cost four direction pairs, three
    # close pairs, two shapes and one surface, halved the patient
    # span (2,267 days to 1,188 against a source 2,422) and moved
    # `dynamics tracked` by nothing at all.
    check("the fixture UNDERSHOOTS its asked share, which is the "
          "opposite of what the real extract does - so a reading "
          "here is not evidence the pass lands: asked {:.3f} got "
          "{:.3f}".format(src_same, on_same),
          on_same < src_same)

    # AND THE COST IS REPORTED RATHER THAN DISCOVERED LATER.
    check("the run REPORTS the span it produced, so a rhythm "
          "bought by spending the patient's range is visible: "
          "asked {:.3f} got {}".format(
              vrp.get("same_day_asked", 0), vrp.get("same_day_got")),
          vrp.get("patient_span_mean") is not None
          and vrp.get("same_day_got") is not None)

    # ---- THE SPAN IS PRESERVED EXACTLY, PER PATIENT, AND THAT
    # IS THE CASUALTY THE MECHANISM THIS REPLACED PAID FOR. The
    # recorded reading of the position-dealing pass on the real
    # extract is a patient span of 1,188 days against a control
    # 2,267 and a source 2,422 - a rhythm bought by spending half
    # the patient's range. A swap cannot do that: the date a
    # patient gives up is INTERIOR to them, and the date they
    # receive sits inside the range they already cover, so
    # neither end can move on EITHER side of the exchange.
    sp_off, sp_on = spans_of(out_off), spans_of(out_on)
    moved = [g for g in sp_off
             if abs(sp_off[g] - sp_on.get(g, -1.0)) > 1e-9]
    check("every patient's span is preserved EXACTLY - the pass "
          "this replaced halved it on the real extract ({} of {} "
          "patient(s) moved)".format(len(moved), len(sp_off)),
          len(sp_off) > 50 and not moved)
    check("...and the fixture could SEE a span move if one "
          "happened, so that is not a check passing on an empty "
          "comparison (spans range {:.0f} to {:.0f} days)".format(
              min(sp_off.values()), max(sp_off.values())),
          max(sp_off.values()) - min(sp_off.values()) > 30.0)

    # ---- AND THE PASS RUNS BEFORE THE WITHIN-PATIENT REORDER,
    # which is what turns a swapped duplicate into a same-day GAP
    # rather than two equal dates sitting apart in the row layout.
    # The order is load-bearing and nothing asserted it: run the
    # reallocation AFTER the sort and a patient's dates come back
    # out of order, which is a property this project measured from
    # 0.2% of patients to 100% and should not lose to a rhythm.
    def _in_order(frame):
        d = pd.to_datetime(frame["visit_start_date"], errors="coerce")
        t = pd.DataFrame({"g": frame["person_id"].astype(str), "d": d})
        good = 0
        tot = 0
        for _, grp in t.groupby("g", sort=False):
            v = grp["d"].to_numpy()
            tot += 1
            if len(v) < 2 or bool((v[1:] >= v[:-1]).all()):
                good += 1
        return good, tot

    g_on, t_on = _in_order(out_on)
    check("a patient's dates still come back IN ROW ORDER with "
          "the pass on - the reallocation runs BEFORE the "
          "within-patient reorder, and after it the swap would "
          "leave the layout unsorted ({} of {} patients)".format(
              g_on, t_on),
          t_on > 50 and g_on == t_on)

    # ---- AND THE RUN'S OWN SPACING MEASURE SEES IT, ON A
    # SECOND AXIS. The headline share is one number; the GAP
    # DISTRIBUTION is the shape, and it moves toward the source
    # at both ends - the lower quantiles collapse to zero where
    # the source has zeros, and the tail lengthens, which is what
    # an episode IS.
    import synthkit.pipeline as _P
    f_off = _P.compare(df, out_off, bp, "person_id",
                       "visit_start_date")
    f_on = _P.compare(df, out_on, bp, "person_id",
                      "visit_start_date")
    vs0 = (f_off.get("summary") or {}).get("visit_spacing") or {}
    vs1 = (f_on.get("summary") or {}).get("visit_spacing") or {}
    check("the run's own spacing measure reads the gain - the "
          "same-day drift against the source falls by about half "
          "({:.4f} -> {:.4f})".format(
              vs0.get("same_day_drift", 9.0),
              vs1.get("same_day_drift", 9.0)),
          vs1["same_day_drift"] < vs0["same_day_drift"] * 0.7)
    q0 = (vs0.get("generated") or {}).get("gap_quantiles") or []
    q1 = (vs1.get("generated") or {}).get("gap_quantiles") or []
    qs = (vs1.get("source") or {}).get("gap_quantiles") or []
    check("...and the LOW gap quantiles collapse to zero where "
          "the source has zeros, so the shape moves and not just "
          "the headline (p10/p25 {} -> {}, source {})".format(
              q0[:2], q1[:2], qs[:2]),
          len(q1) > 2 and q0[0] > 0.0 and q1[0] == 0.0
          and qs[0] == 0.0)

    # ---- AND THE MEAN GAP CANNOT MOVE AT ALL, WHICH IS WHY
    # `gap_mean_drift` IS THE WRONG THING TO WATCH HERE. A
    # patient's within-patient gaps TELESCOPE to their span, so
    # the mean gap is the span divided by one less than the visit
    # count - and this pass holds BOTH of those exactly. The pass
    # redistributes the gaps (more zeros, a longer tail) around a
    # mean it is structurally unable to change, and a reader told
    # only that the drift did not move would read that as the
    # pass doing nothing.
    check("the MEAN gap is invariant by construction - gaps "
          "telescope to the span and the span is fixed, so only "
          "the SHAPE moves ({} both arms)".format(
              (vs1.get("generated") or {}).get("gap_mean")),
          abs(float((vs0.get("generated") or {}).get("gap_mean"))
              - float((vs1.get("generated") or {}).get("gap_mean")))
          < 1e-9)

    # ---- AND THE GATE'S OWN BLOCK CARRIES IT, because that is
    # what the sign-off page and the dashboard metrics read. The
    # measure reached `fidelity.json` and stopped there, so every
    # reader of the VERDICT was blind to it - a capability wired
    # to nothing, in the block built to carry reported numbers.
    import synthkit.gate as _GT
    _v = _GT.assess(f_on)
    check("the gate's returned block carries the spacing, so the "
          "sign-off page and the metrics can see a measurement "
          "that otherwise stopped at fidelity.json",
          isinstance(_v.get("visit_spacing"), dict)
          and _v["visit_spacing"].get("same_day_drift") is not None)
    check("...and the KEYS are the measure's own, asserted "
          "against a LIVE compare() rather than a list in the "
          "gate - a picked list is a second place for the truth "
          "to drift",
          set(_v.get("visit_spacing") or {})
          == set((f_on.get("summary") or {}).get("visit_spacing")
                 or {}))
    check("...and it is REPORTED rather than gated - no criterion "
          "grades spacing, which a paired real arm proved by "
          "moving the drift to zero and leaving all nine "
          "identical",
          not any("spac" in str(c.get("name", "")).lower()
                  for c in (_v.get("criteria") or [])))

    # ---- TWO SHAPES A REAL EXTRACT HAS, asserted on the swap
    # itself with planted input rather than waiting for a cohort
    # that happens to carry them: patients with a SINGLE VISIT
    # (who have no gap to make same-day) and MISSING dates on the
    # axis. A patient with one visit must never be swapped - as a
    # giver they have no interior date and as a donor losing their
    # only date would move their whole span.
    from synthkit.generate import _rhythm_swap as _swap
    _r = np.random.RandomState(3)
    _g, _v = [], []
    for _p in range(90):
        _k = 1 if _p % 3 == 0 else int(_r.randint(3, 7))
        for _ in range(_k):
            _g.append("P%02d" % _p)
            _v.append(float(_r.randint(0, 40)))
    for _ in range(7):
        _g.append("PNA")
        _v.append(float("nan"))
    _ga = np.asarray(_g)
    _vs = pd.Series(_v, dtype=float)
    _rep = {}
    _out = _swap(_vs, _ga, 0.30, 11, _rep)
    _sw = _rep.get("visit_rhythm_swaps") or {}
    check("the swap reaches its target on a cohort carrying "
          "single-visit patients and missing dates, rather than "
          "refusing or crashing on either ({} of {} pairs)".format(
              _sw.get("pairs_after"), _sw.get("pairs_wanted")),
          _sw.get("pairs_after") == _sw.get("pairs_wanted"))
    check("...and the fixture CONTAINS both shapes, so that is "
          "not a check passing on a cohort without them "
          "({} single-visit patient(s), {} missing date(s))"
          .format(sum(1 for x in set(_ga)
                      if list(_ga).count(x) == 1),
                  int(_vs.isna().sum())),
          sum(1 for x in set(_ga) if list(_ga).count(x) == 1) > 20
          and int(_vs.isna().sum()) == 7)
    check("...the MISSING dates come back missing - a swap that "
          "filled one would invent a visit date",
          int(np.isnan(_out).sum()) == int(_vs.isna().sum()))
    check("...and the multiset is preserved on the finite values, "
          "which is the whole claim the pass rests on",
          bool(np.array_equal(
              np.sort(_vs.dropna().to_numpy()),
              np.sort(_out[np.isfinite(_out)]))))

    # ---- AND THE PASS'S OWN READING AGREES WITH THE GATE'S,
    # which is two independent measurements of one quantity. The
    # pass computes its achieved share inside `_visit_rhythm_pass`
    # on the reallocated values, BEFORE the date reorder and
    # before the dates are rendered; the spacing measure computes
    # it afterwards on the frame a reader receives, through the
    # same function the blueprint publishes the source figure
    # with. They have no reason to agree except being right - and
    # if they ever part, one of them is wrong and no arm can be
    # read from either.
    _got = (rep_on.get("visit_rhythm") or {}).get("same_day_got")
    _seen = (vs1.get("generated") or {}).get("same_day_share")
    check("the pass's own achieved share equals what the spacing "
          "measure reads off the written frame ({} against {}) - "
          "two measurements of one thing, taken on different "
          "sides of the date reorder".format(_got, _seen),
          _got is not None and _seen is not None
          and abs(float(_got) - float(_seen)) < 1e-4)

    # ---- ON BY DEFAULT NOW, AND THE OFF SWITCH WORKS. This
    # check pinned the opposite for as long as the pass was a
    # TRADE - the position-dealing mechanism halved the patient
    # span - and it went red the moment the swap earned the
    # default on three paired seeds of the real extract. That is
    # the cycle a characterization test exists to complete:
    # whoever removes the limit has to come back and rewrite the
    # record. Both halves are asserted through generate, because
    # a default nobody can turn off cannot be measured against,
    # which is the `--raw-knots` lesson.
    rep_d = {}
    G.generate(copy.deepcopy(bp), seed=5, report=rep_d)
    check("the pass is ON by default, earned on three paired "
          "seeds of the real extract where it landed the published "
          "figure exactly and moved none of 2,400 patient spans",
          "visit_rhythm" in rep_d)
    rep_x = {}
    G.generate(copy.deepcopy(bp), seed=5, report=rep_x,
               visit_rhythm=False)
    check("...and it can be turned OFF, so the arm that measures "
          "against the default is still runnable",
          "visit_rhythm" not in rep_x)

    # ---- AND THE OFF SWITCH REACHES THE ENGINE THROUGH THE
    # REAL CLI, asserted on the OUTCOME rather than on a message.
    # A flag that is parsed and not threaded is this project's
    # oldest recorded fault, and a run that printed "turning it
    # off" while leaving it on would read identically.
    import subprocess as _sp
    import tempfile as _tf
    with _tf.TemporaryDirectory() as _d:
        _dp = Path(_d)
        df.to_csv(_dp / "src.csv", index=False)
        _ran = {}
        for _nm, _fl in (("default", []), ("off", ["--no-visit-rhythm"])):
            _p = _sp.run(
                [sys.executable, str(Path(__file__).parent
                                     / "run_discovery.py"),
                 "--src", str(_dp / "src.csv"),
                 "--out", str(_dp / _nm),
                 "--group-by", "person_id",
                 "--time-col", "visit_start_date", "--generate"] + _fl,
                capture_output=True, text=True, timeout=900)
            _fp = _dp / _nm / "fidelity.json"
            _ran[_nm] = (json.loads(_fp.read_text(encoding="utf-8"))
                         if _fp.is_file() else {})
        _gd = (_ran["default"].get("generation") or {})
        _go = (_ran["off"].get("generation") or {})
        check("through the real CLI the DEFAULT run applies the "
              "pass - the flag is threaded, not merely parsed",
              "visit_rhythm" in _gd)
        check("...and --no-visit-rhythm genuinely stops it, "
              "asserted on what the run DID rather than on what "
              "it said",
              "visit_rhythm" not in _go)
        _dd = ((_ran["default"].get("summary") or {})
               .get("visit_spacing") or {}).get("same_day_drift")
        _do = ((_ran["off"].get("summary") or {})
               .get("visit_spacing") or {}).get("same_day_drift")
        check("...and the two runs READ differently on the spacing "
              "measure, so the flag changed the output and not "
              "just a report ({} against {})".format(_dd, _do),
              _dd is not None and _do is not None and _dd < _do)

    # A BLUEPRINT WITHOUT THE RECORD MUST STILL GENERATE.
    old = copy.deepcopy(bp)
    old["patients"].pop("visit_rhythm", None)
    rep_o = {}
    G.generate(old, seed=5, report=rep_o, visit_rhythm=True)
    check("a blueprint written before the rhythm existed still "
          "generates with the flag ON - absent is not empty, and "
          "an older artifact must still load",
          "visit_rhythm" not in rep_o)

    # ---- THE PASS HAS NO CONTROL AUTHORITY, PINNED ------------
    # Measured 2026-12-06 with a paired arm on one input: the
    # achieved same-day share is FLAT IN THE ASK and tracks the
    # pool's own adjacency q. Three targets spanning a factor of
    # five give one answer. That single relationship explains
    # both recorded numbers - the extract (q 0.92) came out 0.59
    # against an asked 0.13, the fixture (q 0.50) came out 0.32
    # against an asked 0.655 - so the two "opposite symptoms" are
    # one mechanism and neither is a response to the target.
    #
    # PINNED SO THAT FIXING IT GOES RED. If a future change gives
    # the pass real authority, this check fails and whoever made
    # it must come back and rewrite the record - which is the
    # point. A limitation nobody pinned is one that gets quietly
    # re-litigated.
    from synthkit.generate import _visit_rhythm_pass as _vrp

    def _trial(rows_per_date, want, gap_mean=3.0,
               npat=300, nvis=6, seed=5):
        n = npat * nvis
        nd = max(2, n // rows_per_date)
        r = np.random.default_rng(seed)
        pool = np.repeat(np.arange(nd, dtype=float),
                         rows_per_date)[:n]
        r.shuffle(pool)
        d = pd.DataFrame({"pid": np.repeat(np.arange(npat), nvis),
                          "d": pool})
        rep = {}
        _vrp(d, "pid", ["d"], "d",
             {"same_day_share": want, "gap_mean": gap_mean},
             seed, report=rep)
        return rep.get("visit_rhythm") or {}

    dense = [_trial(12, w) for w in (0.13, 0.30, 0.655)]
    sparse = [_trial(2, w) for w in (0.13, 0.30, 0.655)]
    dg = [r.get("same_day_got") for r in dense]
    sg = [r.get("same_day_got") for r in sparse]

    # ---- IT RESPONDS TO ITS OWN TARGET, WHICH IS THE WHOLE
    # POINT AND IS WHAT THE PREVIOUS MECHANISM COULD NOT DO.
    # These four checks replace characterization tests that pinned
    # the FAILURE of the position-dealing allocator, and the
    # numbers they pinned are worth keeping because they are what
    # the swap has to beat:
    #     dense  (q 0.92) asked .13/.30/.655 got .692/.685/.697
    #     sparse (q 0.50) asked .13/.30/.655 got .355/.346/.326
    # One answer for three asks, twice - the achieved share
    # tracked the pool's adjacency rather than the target. The
    # swap lands .130 and .300 EXACTLY on both pools.
    check("the pass RESPONDS to its target on a dense pool - the "
          "mechanism it replaced answered .692/.685/.697 to these "
          "three asks: {}".format([round(x, 3) for x in dg]),
          max(dg) - min(dg) > 0.2)
    check("...and on a sparse pool, so this is the mechanism and "
          "not one pool's luck: {}".format(
              [round(x, 3) for x in sg]),
          max(sg) - min(sg) > 0.2)
    check("...and the two pools AGREE at a reachable ask, where "
          "the old pass gave .692 against .355 - the achieved "
          "share no longer tracks the pool's adjacency q "
          "(dense q {:.2f} got {:.3f}, sparse q {:.2f} got {:.3f})"
          .format(dense[0]["same_day_ceiling"], dg[0],
                  sparse[0]["same_day_ceiling"], sg[0]),
          abs(dg[0] - sg[0]) < 0.02)
    check("...and it LANDS a reachable ask rather than coming "
          "near it: asked 0.130 and 0.300, got {} / {}".format(
              round(dg[0], 3), round(dg[1], 3)),
          abs(dg[0] - 0.13) < 0.02 and abs(dg[1] - 0.30) < 0.02)
    check("A HIGH ASK SATURATES AND THE RUN SAYS SO, so a share "
          "the swap could not reach is a REPORTED limit rather "
          "than a silent miss (asked 0.655, got {:.3f})".format(
              dg[2]),
          dense[2].get("swaps_exhausted") is True
          and dense[0].get("swaps_exhausted") is False)
    check("the run REPORTS the ceiling, so a missed target is "
          "not read as a sampler fault tuning could fix",
          all("same_day_ceiling" in r for r in dense + sparse))
    check("...and flags an ask that is ABOVE the ceiling as "
          "impossible rather than merely missed",
          sparse[2]["ask_outside_band"] is True
          and dense[0]["ask_outside_band"] is False)

    # ---- AND THE OUTPUT IS GRADED AGAINST IT ON EVERY RUN.
    # The blueprint has published the SOURCE's spacing all along,
    # so the pass has something to aim at - but nothing measured
    # the OUTPUT the same way, so a run could lose the rhythm
    # entirely and say nothing. `fidelity.summary.visit_spacing`
    # now carries both sides, through THIS SAME function rather
    # than a second copy of it: a first cut of that block was a
    # duplicate measure and was deleted rather than shipped.
    from synthkit import pipeline as PL

    # THE PASS IS OFF FOR THIS READING, because the point is that
    # the MEASURE can see a spacing loss - and with the pass on
    # there is no loss left to see. Reading it with the default
    # would test the pass, not the instrument.
    g_cmp = G.generate(bp, n_patients=None, seed=11,
                       visit_rhythm=False)
    fid = PL.compare(df, g_cmp, bp, "person_id",
                     (bp.get("patients") or {}).get("time_column"))
    vs = (fid.get("summary") or {}).get("visit_spacing") or {}
    check("the run REPORTS the output's visit spacing, not just "
          "the source's - a gap nobody measures is a gap nobody "
          "sees ({})".format(vs.get("why")),
          bool(vs.get("source")) and bool(vs.get("generated")))
    check("...and it is the SAME function the blueprint publishes "
          "the source figure with - two halves measuring one "
          "thing is how they come to disagree",
          (vs.get("source") or {}).get("same_day_share")
          == (vr or {}).get("same_day_share"))
    check("the loss this fixture plants is VISIBLE in the report "
          "- same-day {} against {}, drift {}".format(
              (vs.get("source") or {}).get("same_day_share"),
              (vs.get("generated") or {}).get("same_day_share"),
              vs.get("same_day_drift")),
          (vs.get("same_day_drift") or 0) > 0.5)
    check("the SPAN rides beside it, because a pass can buy the "
          "rhythm by spending the range",
          vs.get("median_span_source") is not None
          and vs.get("median_span_generated") is not None)

    # BOTH SIDES ON THE SAME DATE COLUMN. With no axis this run
    # can measure on both tables, it must report NOT READABLE -
    # not a plausible number. A first cut used the ORDERING axis
    # for the generated side, which falls back to `visit_number`,
    # so it compared the source's spacing in DAYS against the
    # output's spacing in VISIT NUMBER and produced a perfectly
    # believable same-day share of 0.0 beside a source of None.
    bp_no = copy.deepcopy(bp)
    bp_no["patients"]["time_column"] = None
    fid_no = PL.compare(df, g_cmp, bp_no, "person_id", None)
    vs_no = (fid_no.get("summary") or {}).get("visit_spacing") or {}
    check("with no usable date axis it REFUSES rather than "
          "returning a plausible number - absent is not clean",
          vs_no.get("generated") is None
          and vs_no.get("source") is None
          and bool(vs_no.get("why")))

    print()
    if FAIL:
        print("{} FAILED".format(FAIL))
        sys.exit(1)
    print("All {} checks passed.".format(PASS))


if __name__ == "__main__":
    main()
