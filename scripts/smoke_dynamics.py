"""Smoke: missingness clusters and values persist, and fixing that
breaks nothing next to it.

THE FIXTURE REPRODUCES THE FAULT FIRST. Both properties are planted at
values derived from the real extract's measured statistics, and the
suite asserts the OLD behavior fails on them before asserting the new
behavior passes. A guard verified only against a shape invented here
passes while failing on the shape that exists.

  clustered missingness   a 44%-covered vital, planted with excess
                          clustering 0.55 - the real extract's
                          44%-covered columns retained 40-47% of their
                          source steadiness against 74-93% for
                          complete ones, and coverage was the whole
                          difference
  a persistent value      icc 0.5 with within-patient drift, the
                          split the pooled autocorrelation cannot see

AND THE NEIGHBORING PROPERTY IS CHECKED IN THE SAME TEST. Steadiness
and missingness were fixed and broken in one commit once, because only
one of them was measured afterwards. Every dynamics check here is
paired with the marginal, the coverage and the relationship it could
have damaged.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from synthkit import blueprint as B                    # noqa: E402
from synthkit.discover import discover, prepare        # noqa: E402
from synthkit.dynamics import (icc1, measure,          # noqa: E402
                               missing_clustering, pooled_lag1,
                               within_from)
from synthkit.generate import generate                 # noqa: E402

PASS = FAIL = 0


def check(label, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("ok  {:2d}  {}".format(PASS + FAIL, label))
    else:
        FAIL += 1
        print("FAIL: {}".format(label))


COVERAGE, EXCESS, ICC = 0.44, 0.55, 0.50


def source(n_pat=320, n_vis=10, seed=17):
    r = np.random.RandomState(seed)
    rows = []
    # the two-state chain the generator must invert
    a = COVERAGE + (1 - COVERAGE) * EXCESS
    b = COVERAGE * (1 - EXCESS)
    for p in range(n_pat):
        level = r.normal(0, np.sqrt(ICC))       # the patient's own
        prev_seen = r.random_sample() < COVERAGE
        w = r.normal(0, 1)
        for v in range(n_vis):
            w = 0.7 * w + np.sqrt(1 - 0.49) * r.normal(0, 1)
            val = 100.0 + 10.0 * (level + np.sqrt(1 - ICC) * w)
            thr = a if prev_seen else b
            prev_seen = r.random_sample() < thr
            x = r.uniform(0, 10)
            rows.append({
                "person_id": "P{:04d}".format(p),
                "visit_no": v + 1,
                "vital": round(val, 3) if prev_seen else "",
                # a plain relationship that must survive untouched
                "x": round(x, 4),
                "y": round(3.0 * x + r.normal(0, 1.0), 4),
            })
    return pd.DataFrame(rows)


def stats(df, col, time_col="visit_no", group="person_id"):
    # NOT a rename of the generated frame: `visit_no` is itself a
    # modeled column, so renaming visit_number onto it makes two
    # columns share a name and every later lookup returns a frame.
    X, _, _, _, _ = prepare(df, group)
    d = measure(df, X, group, time_col)
    return d[col]


def main():
    df = source()

    # ---- the fixture really does carry the faults ----------------
    src = stats(df, "vital")
    check("the fixture's missingness genuinely CLUSTERS, derived from "
          "the real extract's 44%-covered columns rather than "
          "invented - without this the guard is tested against a "
          "shape that does not exist",
          src["missing_clustering"] > 0.35)
    check("...and its value genuinely PERSISTS, with BOTH sources "
          "present - a patient level, and drift on top of it. The "
          "pooled lag-1 must exceed the icc, or there is nothing for "
          "a transition mechanism to add and the split is untested",
          src["icc"] > 0.3 and src["lag1_total"] > src["icc"] + 0.1
          and src["within_lag1"] > 0.3)

    cat = discover(df, group_by="person_id", seed=6)
    bp = B.build(df, cat, group_by="person_id", time_col="visit_no")
    dyn = bp["columns"]["vital"]["dynamics"]
    check("the blueprint MEASURES clustering back to what the chain "
          "was planted with, so the number is the statistic and not a "
          "label - and this is what caught a lexicographic sort that "
          "put visit 10 before visit 2 and read 0.55 as 0.44",
          abs(dyn["missing_clustering"] - EXCESS) < 0.10)
    check("...and separates the patient level from the drift, which "
          "one pooled figure cannot do",
          dyn["icc"] > 0.3 and dyn["within_lag1"] > 0.3
          and dyn["lag1_total"] > dyn["icc"])

    # ---- OLD behavior must FAIL these ---------------------------
    # Dialling both to zero is exactly what the first generator did.
    off = json.loads(json.dumps(bp))
    off["columns"]["vital"]["dials"]["missing_clustering"] = 0.0
    off["columns"]["vital"]["dials"]["persistence"] = 0.0
    g_off = generate(off, n_patients=320, seed=3)
    s_off = stats(g_off, "vital", "visit_number")
    check("WITHOUT the fix the generated missingness does NOT cluster "
          "- the fault is reproduced, so the check below can fail",
          s_off["missing_clustering"] < 0.15)
    check("...and WITHOUT it the value does not persist either",
          s_off["icc"] < 0.15 and s_off["lag1_total"] < 0.15)

    # ---- WITH the modeling --------------------------------------
    g = generate(bp, n_patients=320, seed=3)
    gs = stats(g, "vital", "visit_number")
    check("generated missingness now CLUSTERS like the source - runs "
          "of unmeasured visits, not a scatter with the right total",
          abs(gs["missing_clustering"] - src["missing_clustering"])
          < 0.18)
    check("the patient's own LEVEL is reproduced - and it is the "
          "SOLVED anchor weight that gets this, not the measured icc "
          "used directly, which overshot to 0.807 against a source of "
          "0.689 because the drift adds between-patient variance of "
          "its own",
          abs(gs["icc"] - src["icc"]) < 0.12)
    check("and so is the total persistence, which is what "
          "visit-to-visit steadiness actually means",
          abs(gs["lag1_total"] - src["lag1_total"]) < 0.10)

    # ---- the neighboring properties, in the same test -----------
    sv = pd.to_numeric(df["vital"], errors="coerce")
    gv = pd.to_numeric(g["vital"], errors="coerce")
    check("COVERAGE is untouched by the clustering - the chain's "
          "stationary share is the coverage, so the two are separate "
          "dials rather than one confounded one",
          abs(gv.notna().mean() - sv.notna().mean()) < 0.06)
    check("the MARGINAL is untouched by the persistence - steadiness "
          "enters as correlation between uniforms, so the values that "
          "come out are distributed as before",
          abs(gv.mean() - sv.mean()) < 2.0
          and abs(gv.std() - sv.std()) < 2.0)

    def corr(d, a, b):
        s = pd.DataFrame({"a": pd.to_numeric(d[a], errors="coerce"),
                          "b": pd.to_numeric(d[b], errors="coerce")}
                         ).dropna()
        return float(s.a.corr(s.b))
    check("the RELATIONSHIP between other columns still survives - "
          "steadiness and missingness were fixed and broken in one "
          "commit once, because only one was measured afterwards",
          corr(g, "x", "y") > 0.6 * corr(df, "x", "y"))

    # ---- the dials must move these too ---------------------------
    up = json.loads(json.dumps(bp))
    up["columns"]["vital"]["dials"]["missing_clustering"] = 0.9
    gu = generate(up, n_patients=320, seed=3)
    su = stats(gu, "vital", "visit_number")
    check("a clustering dial makes missingness lumpier when asked",
          su["missing_clustering"] > gs["missing_clustering"] + 0.15)
    guv = pd.to_numeric(gu["vital"], errors="coerce")
    check("...without moving coverage, which is the point of "
          "measuring EXCESS over independence rather than a raw match "
          "rate confounded by how often the column is present",
          abs(guv.notna().mean() - sv.notna().mean()) < 0.06)

    # ---- the statistics themselves are not vacuous ---------------
    r = np.random.RandomState(1)
    n = 4000
    grp = np.repeat(np.arange(400), 10)
    check("independent presence measures ZERO excess clustering, so "
          "the statistic is not just reporting coverage back",
          missing_clustering(r.random_sample(n) < 0.44,
                             np.arange(n - 1)[grp[:-1] == grp[1:]],
                             np.arange(1, n)[grp[:-1] == grp[1:]])
          < 0.08)
    check("a column with no between-patient structure measures ICC "
          "near zero", icc1(r.normal(0, 1, n), grp) < 0.1)
    idx = np.arange(n - 1)[grp[:-1] == grp[1:]]
    check("...and white noise carries no lag-1 correlation either",
          abs(pooled_lag1(r.normal(0, 1, n), idx, idx + 1)) < 0.1)
    check("the within-AR is DERIVED from the pooled lag-1 against the "
          "icc, and inverts exactly - measuring it by centering on "
          "each patient's own mean is attenuated, and feeding that "
          "back attenuates it a second time until the property "
          "vanishes from the output",
          abs(within_from(0.5 + 0.5 * 0.7, 0.5) - 0.7) < 1e-9)

    # ---- BEING MEASURED IS ITSELF A SIGNAL ------------------------
    # Presence was drawn from a coverage share and a clustering dial
    # and nothing else, so whether a lab existed on a row was
    # independent of everything on that row. In an extract the test
    # was ordered BECAUSE the patient was unwell. Its own fixture,
    # because adding a column to a shared one has already cost three
    # unrelated checks this week.
    rp = np.random.RandomState(11)
    NPM, NVM = 400, 25
    gm = np.repeat(np.arange(NPM), NVM)
    nm = len(gm)
    sev = np.round(60 + 25 * rp.normal(0, 1, nm), 1)
    pr = 1.0 / (1.0 + np.exp(-(sev - 75) / 8.0))
    lact = np.where(rp.random_sample(nm) < pr,
                    np.round(rp.lognormal(0.3, 0.5, nm), 2), np.nan)
    dfm = pd.DataFrame({"person_id": ["P{:04d}".format(x) for x in gm],
                        "severity": sev, "lactate": lact,
                        "noise": np.round(rp.normal(0, 1, nm), 3)})
    bpm = B.build(dfm, {"claims": [], "unexplained": [], "skipped": []},
                  group_by="person_id")
    pm = bpm["columns"]["lactate"].get("presence")
    check("what makes a column get MEASURED is discovered - {} drives "
          "whether lactate exists at all".format(
              None if not pm else pm["parent"]),
          pm is not None and pm["parent"] == "severity")
    check("...and every published bin is backed by k PATIENTS, like "
          "every other number that leaves this machine",
          pm is not None and pm.get("bins_are_k_anonymous") == 10)
    check("a column whose presence depends on NOTHING gets no model, "
          "or the mechanism would be invented everywhere",
          bpm["columns"]["noise"].get("presence") is None)

    bp_off = dict(bpm)
    cols_off = dict((k2, dict(v)) for k2, v in bpm["columns"].items())
    cols_off["lactate"].pop("presence", None)
    bp_off["columns"] = cols_off
    g_on = generate(bpm, n_patients=NPM, seed=5)
    g_off = generate(bp_off, n_patients=NPM, seed=5)

    def sev_gap(fr):
        a = pd.to_numeric(fr["lactate"], errors="coerce")
        s = pd.to_numeric(fr["severity"], errors="coerce")
        pres = a.notna()
        return float(s[pres].mean() - s[~pres].mean())

    def cov_of(fr):
        return float(pd.to_numeric(fr["lactate"],
                                   errors="coerce").notna().mean())
    gs, go, gn = sev_gap(dfm), sev_gap(g_off), sev_gap(g_on)
    check("THE FIXTURE REPRODUCES THE FAULT: without a presence model "
          "the measured and unmeasured rows differ by {:+.2f} in "
          "severity where the source differs by {:+.2f} - the signal "
          "is simply gone".format(go, gs), abs(go) < 0.15 * abs(gs))
    check("...and with one it comes back at {:+.2f}".format(gn),
          abs(gn - gs) < 0.35 * abs(gs))
    check("COVERAGE IS NOT MOVED BY IT - informative missingness "
          "changes WHICH rows are present, not how many: {:.3f} "
          "against {:.3f}".format(cov_of(g_on), cov_of(dfm)),
          abs(cov_of(g_on) - cov_of(dfm)) <= 0.05)

    # ---- THE PUBLISHED PERSISTENCE IS A TARGET, NOT A SETTING ----
    #
    # `persistent_uniform` delivers the published lag-1 in the DRAW,
    # and `_apply_numeric` then mixes that draw with a systematic
    # parent term: mean + strength*curve + sqrt(1-skill)*(draw-mean).
    # The parent term carries whatever persistence the PARENTS have -
    # none at all when they are set-derived - so the column's own
    # steadiness is diluted in proportion to how well it is explained.
    #
    # On the 800-patient extract that was ten columns short of their
    # source steadiness and NOT ONE over. A consistent direction
    # across ten columns is a bias, not a draw.
    import numpy as _np
    from synthkit.generate import generate as _gen

    def _kid_bp(skill, parent_within, target=0.70):
        """One child, THREE parents, so the child is really a child.

        A one-parent graph is symmetric and the sampler may draw the
        child from its marginal, which would measure a path that
        generation does not use."""
        col = {"kind": "numeric", "level": "visit", "coverage": 1.0,
               "marginal": {"type": "quantiles", "mean": 0.0,
                            "integral": False,
                            "q": [0.0, 0.25, 0.5, 0.75, 1.0],
                            "v": [-2.6, -0.68, 0.0, 0.68, 2.6]},
               "dials": {}}
        grid = [-2.5, -1.0, 0.0, 1.0, 2.5]
        cols = {}
        for c in ("p1", "p2", "p3", "kid"):
            spec = dict(col)
            spec["marginal"] = dict(col["marginal"])
            spec["dials"] = {}
            spec["dynamics"] = {
                "icc": 0.0,
                "within_lag1": target if c == "kid" else parent_within}
            cols[c] = spec
        eff = {"shape": "increasing", "grid": list(grid),
               "response": [0.55 * g for g in grid]}
        return {"columns": cols,
                "relationships": [{
                    "child": "kid", "parents": ["p1", "p2", "p3"],
                    "dials": {"strength": None},
                    "evidence": {
                        "skill_out_of_sample": skill,
                        "importance": {"p1": 1.0, "p2": 1.0,
                                       "p3": 1.0},
                        "effect": {"p1": eff, "p2": eff, "p3": eff}}}],
                "patients": {"count": 300,
                             "visits": {"q": [0.0, 0.5, 1.0],
                                        "v": [4.0, 6.0, 8.0],
                                        "mean": 6.0},
                             "dials": {}}}

    def _lag1(fr, c):
        x = pd.to_numeric(fr[c], errors="coerce").to_numpy(dtype=float)
        who = fr["person_id"].to_numpy()
        pr = _np.asarray([(x[i - 1], x[i]) for i in range(1, len(x))
                          if who[i] == who[i - 1]])
        return float(_np.corrcoef(pr[:, 0], pr[:, 1])[0, 1])

    # ASSERT THE CHILD IS A CHILD, or everything below measures a path
    # generation does not take.
    rep_k = {}
    _gen(_kid_bp(0.30, 0.0), n_patients=400, seed=0, report=rep_k)
    check("the fixture's child really is generated THROUGH the "
          "relationship - a graph the sampler drew from the marginal "
          "instead would measure nothing",
          rep_k.get("relationships_applied") == 1)

    got = [_lag1(_gen(_kid_bp(0.30, 0.0), n_patients=400, seed=s),
                 "kid") for s in range(4)]
    mean_got = float(_np.mean(got))
    check("a child whose parents carry NO persistence still reaches "
          "for its published steadiness: {:.3f} against 0.70 asked, "
          "where injecting the published value verbatim gives 0.297"
          .format(mean_got), mean_got > 0.37)

    # THE CAP IS REPORTED. The noise term is the only thing that can
    # carry the column's own persistence, so its share of the variance
    # is a hard ceiling - and a ceiling that is hit silently is the
    # dial-that-does-nothing failure again.
    rep_c = {}
    _gen(_kid_bp(0.85, 0.0), n_patients=400, seed=0, report=rep_c)
    solved = rep_c.get("persistence_solved") or []
    check("...and when even the ceiling cannot reach it, the run SAYS "
          "so rather than reporting the number it asked for",
          len(solved) == 1 and solved[0]["capped"] is True
          and solved[0]["achieved_lag1"] < solved[0]["requested_lag1"])
    check("...naming the column, what was requested, what was "
          "injected and what arrived",
          len(solved) == 1
          and set(solved[0]) >= {"column", "requested_lag1",
                                 "injected_within", "achieved_lag1"}
          and solved[0]["column"] == "kid")

    # INERT WHERE NOTHING WAS WRONG. When the parents carry the
    # persistence themselves the systematic term already does, the
    # published value needs no boost, and this must not touch it -
    # otherwise it is a sampler rewrite wearing a bug fix's clothes.
    rep_i = {}
    d_i = _gen(_kid_bp(0.60, 0.70), n_patients=400, seed=0,
               report=rep_i)
    solved_i = rep_i.get("persistence_solved") or []
    check("with parents that ARE persistent the solve barely moves - "
          "the systematic term already carries the steadiness, so the "
          "injection stays near the published value and nowhere near "
          "the ceiling the other case runs to",
          not solved_i or (solved_i[0]["injected_within"] < 0.80
                           and solved_i[0]["capped"] is False))
    check("...and it does arrive: {:.3f} against 0.70"
          .format(_lag1(d_i, "kid")),
          abs(_lag1(d_i, "kid") - 0.70) < 0.06)

    # AND THE NEIGHBORING PROPERTIES. The noise is independent of the
    # parents whichever way it is arranged, so rearranging it must not
    # move the marginal or how much the parents explain.
    ms, ss = [], []
    for s in range(4):
        y = pd.to_numeric(_gen(_kid_bp(0.30, 0.0), n_patients=400,
                               seed=s)["kid"]).to_numpy()
        ms.append(float(y.mean())); ss.append(float(y.std()))
    check("the center is untouched by the rearrangement ({:+.3f}, "
          "against -0.041 before it)".format(float(_np.mean(ms))),
          abs(float(_np.mean(ms))) < 0.10)
    # THE BASELINE HAS MOVED TWICE AND EACH MOVE IS A FIX ARRIVING:
    # 1.593 before the bound pin (curve excess counted as spread),
    # 1.452 under the pin, and 1.252 now that every acyclic child is
    # re-ranked onto its own marginal draw - the spread IS the
    # marginal's, by construction. The property guarded is unchanged:
    # the solve's rearrangement moves the spread by ~0.03.
    check("...and so is the spread ({:.3f}, against 1.252 with the "
          "solve off)".format(float(_np.mean(ss))),
          abs(float(_np.mean(ss)) - 1.252) < 0.10)

    # ---- A FACT ABOUT THE PERSON DOES NOT CHANGE BETWEEN VISITS ---
    #
    # Found by a CONTRADICTION in a real extract's own report:
    # `year_of_birth: icc_source 0.0` beside `lag1_source 0.98`. A
    # column with 0.98 persistence cannot have zero between-patient
    # share, so one of the two was wrong - and both were, for
    # different reasons.
    from synthkit.dynamics import icc1 as _icc1

    _g = np.repeat(np.arange(200), 6)
    # INTEGER-VALUED, and that is the whole point. Repeated FLOATS
    # leave a floating-point residue in the within-group sum, so
    # `msw` is never exactly zero and the old code returned the right
    # answer by accident. A year repeats exactly - 1960.0 six times
    # sums and divides with no residue - so `msw` is exactly 0 and the
    # guard fires. The first version of this check used floats,
    # PASSED against the unfixed code, and was decoration.
    _const = np.repeat(
        1940 + np.random.RandomState(0).randint(0, 60, 200), 6
    ).astype(float)
    check("a column that never changes within a patient reports "
          "PERFECT clustering ({:.2f}), not none - `msw <= 0` used to "
          "return 0.0, which is the minimum, for every constant "
          "demographic in the table".format(_icc1(_const, _g)),
          _icc1(_const, _g) > 0.9)
    check("...while a column with no patient structure still reports "
          "none ({:.2f}), or the fix would just be a different "
          "constant".format(
              _icc1(np.random.RandomState(1).normal(0, 1, len(_g)), _g)),
          _icc1(np.random.RandomState(1).normal(0, 1, len(_g)),
                _g) < 0.1)
    check("...and a column that is constant EVERYWHERE reports none "
          "too - it has no between-patient variance either, and "
          "calling that perfect clustering would be the same error "
          "with the sign flipped",
          _icc1(np.ones(len(_g)), _g) == 0.0)

    # THE DEFECT THAT CONTRADICTION WAS HIDING. A patient-level column
    # is drawn once per patient, expanded to rows, and THEN had its
    # relationship applied - and every parent varies by visit, so the
    # column stopped being a fact about the person. On the extract
    # that is year_of_birth, a child at 100%.
    def _plbp(with_parents):
        cols = {}
        for c in ("age", "t", "yob"):
            sp = {"kind": "numeric",
                  "level": "patient" if c == "yob" else "visit",
                  "coverage": 1.0, "dials": {},
                  "marginal": {"type": "quantiles", "mean": 0.0,
                               "integral": False,
                               "q": [0.0, 0.25, 0.5, 0.75, 1.0],
                               "v": [-2.6, -0.68, 0.0, 0.68, 2.6]}}
            cols[c] = sp
        grid = [-2.5, -1.0, 0.0, 1.0, 2.5]
        eff = {"shape": "increasing", "grid": list(grid),
               "response": [0.55 * x for x in grid]}
        rels = [] if not with_parents else [{
            "child": "yob", "parents": ["age", "t"],
            "dials": {"strength": None},
            "evidence": {"skill_out_of_sample": 0.9,
                         "importance": {"age": 1.0, "t": 1.0},
                         "effect": {"age": eff, "t": eff}}}]
        return {"columns": cols, "relationships": rels,
                "patients": {"count": 300,
                             "visits": {"q": [0.0, 0.5, 1.0],
                                        "v": [4.0, 6.0, 8.0],
                                        "mean": 6.0}, "dials": {}}}

    def _const_share(fr, col):
        return float((fr.groupby("person_id")[col]
                      .nunique(dropna=True) <= 1).mean())

    _rep_pl = {}
    _g_free = _gen(_plbp(False), n_patients=400, seed=0)
    _g_kid = _gen(_plbp(True), n_patients=400, seed=0, report=_rep_pl)
    check("THE FIXTURE HAS THE THING: a patient-level column with no "
          "relationship is constant within the patient on {:.0%} of "
          "them".format(_const_share(_g_free, "yob")),
          _const_share(_g_free, "yob") > 0.99)
    check("...and one that is ALSO A CHILD stays constant too "
          "({:.0%}) - it was 0% of patients, so the file held people "
          "whose year of birth changed between their own visits"
          .format(_const_share(_g_kid, "yob")),
          _const_share(_g_kid, "yob") > 0.99)
    check("...and the run says which columns were collapsed, so a "
          "silent one is visible",
          "yob" in (_rep_pl.get("patient_level_collapsed") or []))

    # AND THE RELATIONSHIP MUST SURVIVE THE COLLAPSE, or this trades
    # one defect for a worse one - a column that is constant and
    # carries nothing.
    _pa = _g_kid.groupby("person_id")["age"].mean()
    _py = _g_kid.groupby("person_id")["yob"].first()
    _r = float(_pa.corr(_py))
    check("...while the relationship still comes through at the "
          "PATIENT level (r {:+.2f}) - collapsing to a constant that "
          "carries nothing would be a worse defect than the one "
          "being fixed".format(_r), _r > 0.3)
    _ms = abs(float(pd.to_numeric(_g_kid["yob"]).mean())
              - float(pd.to_numeric(_g_free["yob"]).mean()))
    check("...and the marginal does not drift ({:.3f} off the "
          "un-collapsed draw): the values are the ones already drawn, "
          "only their assignment to patients changed".format(_ms),
          _ms < 0.20)

    # ---- A MISSING MEASUREMENT IS NOT AN ABSENT FACT -------------
    #
    # The presence mask used to be applied inside the column loop, so
    # a child read NaN for any parent not measured on that row.
    # `_curve_delta` coerces a parent to numeric, NaN falls back to
    # the curve's own center, and the relationship contributed exactly
    # nothing - silently, which is the shape of every other no-op this
    # repo has been bitten by.
    #
    # A patient HAS a blood pressure whether or not anybody wrote it
    # down. Splitting the generated rows by whether the parent was
    # measured is what exposes it: the source keeps its correlation on
    # both halves, and the generated data did not.
    def _pbp(cov):
        """kid <- p1, and p1 is only measured on some rows."""
        cols = {}
        for c in ("p1", "kid"):
            cols[c] = {
                "kind": "numeric", "level": "visit",
                "coverage": cov if c == "p1" else 1.0, "dials": {},
                "marginal": {"type": "quantiles", "mean": 0.0,
                             "integral": False,
                             "q": [0.0, 0.25, 0.5, 0.75, 1.0],
                             "v": [-2.6, -0.68, 0.0, 0.68, 2.6]}}
        grid = [-2.5, -1.0, 0.0, 1.0, 2.5]
        eff = {"shape": "increasing", "grid": list(grid),
               "response": [1.1 * x for x in grid]}
        return {"columns": cols,
                "relationships": [{
                    "child": "kid", "parents": ["p1"],
                    "dials": {"strength": None},
                    "evidence": {"skill_out_of_sample": 0.8,
                                 "importance": {"p1": 1.0},
                                 "effect": {"p1": eff}}}],
                "patients": {"count": 300,
                             "visits": {"q": [0.0, 0.5, 1.0],
                                        "v": [4.0, 6.0, 8.0],
                                        "mean": 6.0}, "dials": {}}}

    # A SECOND child of the same parent, so there is a pair to measure
    # on rows where the parent itself is not published.
    def _pbp2(cov):
        b = _pbp(cov)
        b["columns"]["kid2"] = dict(b["columns"]["kid"])
        b["columns"]["kid2"]["marginal"] = dict(
            b["columns"]["kid"]["marginal"])
        r2 = dict(b["relationships"][0])
        r2["child"] = "kid2"
        b["relationships"] = [b["relationships"][0], r2]
        return b

    _rep_m = {}
    _gm = _gen(_pbp2(0.45), n_patients=500, seed=0, report=_rep_m)
    _p1 = pd.to_numeric(_gm["p1"], errors="coerce")
    _k1 = pd.to_numeric(_gm["kid"], errors="coerce")
    _k2 = pd.to_numeric(_gm["kid2"], errors="coerce")
    _on, _off = _p1.notna(), _p1.isna()
    _r_on = float(_k1[_on].corr(_k2[_on], method="spearman"))
    _r_off = float(_k1[_off].corr(_k2[_off], method="spearman"))
    check("two children of a partly-measured parent stay related on "
          "the rows where that parent was NOT recorded: {:+.2f} "
          "against {:+.2f} where it was. It used to be ~0.00 there - "
          "the relationship was deleted along with the value"
          .format(_r_off, _r_on),
          _r_off > 0.25)
    check("...and the two halves agree, so nothing about being "
          "measured changes the relationship itself (gap {:.2f})"
          .format(abs(_r_on - _r_off)),
          abs(_r_on - _r_off) < 0.25)
    check("...while the parent's COVERAGE is still what was asked "
          "({:.2f} against 0.45) - the values are held back, not "
          "kept".format(float(_p1.notna().mean())),
          abs(float(_p1.notna().mean()) - 0.45) < 0.05)
    check("...and the run says the mask was applied after the "
          "relationships, so the ordering is visible rather than "
          "inferred from behavior",
          _rep_m.get("masked_after_relationships") == 1)

    # THE GATE NOW GRADES DYNAMICS, and a run that KEEPS a
    # patient's course scores where a run that SHUFFLES it does
    # not. Before this, "no within-patient dynamics" was prose on
    # the sign-off page; per-row fidelity cannot see a file whose
    # every marginal matches but whose visits are in the wrong
    # order. A planted-persistence source, graded through the
    # pipeline's own compare(): the faithful copy tracks, the
    # within-patient shuffle (same marginals, order destroyed)
    # does NOT - and the criterion stays SILENT on cross-
    # sectional data, which has no course to lose.
    from synthkit import pipeline as _P
    # reuse the suite's PROVEN planted-persistence source (it
    # already asserts within_lag1 > 0.3 above); a hand-rolled AR
    # fixture read within_lag1 0.0 because the pooled lag and the
    # patient level had not been separated - which is the exact
    # thing this module exists to get right.
    _dfd = source()
    _catd = discover(_dfd, group_by="person_id", seed=6)
    _bpd = B.build(_dfd, _catd, group_by="person_id",
                   time_col="visit_no")
    # faithful: generate preserves within-patient structure
    _gen_ok = generate(_bpd, len(_dfd), seed=1)
    _fid_ok = _P.compare(_dfd, _gen_ok, _bpd, "person_id",
                         "visit_no")
    _so = _fid_ok["summary"]
    check("the dynamics criterion FIRES on repeat-visit data - "
          "the source has a course to grade ({} properties "
          "compared)".format(_so.get("dynamics_compared")),
          _so.get("dynamics_compared", 0) >= 1)
    check("...and a faithful generation TRACKS the within-"
          "patient course ({}/{} within tolerance)".format(
              _so.get("dynamics_ok"),
              _so.get("dynamics_compared")),
          _so.get("dynamics_ok", 0) >= 1)
    # the mutation: shuffle each column WITHIN the file (marginals
    # identical, within-patient order destroyed) - dynamics must
    # drop while per-row fidelity is untouched
    _shuf = _gen_ok.copy()
    _vv = _shuf["vital"].to_numpy(copy=True)
    np.random.RandomState(9).shuffle(_vv)
    _shuf["vital"] = _vv
    _fid_bad = _P.compare(_dfd, _shuf, _bpd, "person_id",
                          "visit_no")
    _sb = _fid_bad["summary"]
    check("...while a within-patient SHUFFLE (same marginals, "
          "course destroyed) scores LOWER on dynamics ({}/{} "
          "vs {}/{}) - the criterion sees what per-row fidelity "
          "is blind to".format(
              _sb.get("dynamics_ok"), _sb.get("dynamics_compared"),
              _so.get("dynamics_ok"), _so.get("dynamics_compared")),
          _sb.get("dynamics_ok", 99) < _so.get("dynamics_ok", 0))
    # cross-sectional: one visit per patient, no course - the
    # criterion must STAY SILENT, not fail on absence
    _dfx = _dfd.groupby("person_id").first().reset_index()
    _catx = discover(_dfx, group_by="person_id", seed=5)
    _bpx = B.build(_dfx, _catx, group_by="person_id")
    _genx = generate(_bpx, len(_dfx), seed=1)
    _fidx = _P.compare(_dfx, _genx, _bpx, "person_id", None)
    check("...and on CROSS-SECTIONAL data (one visit each) the "
          "criterion stays silent ({} compared) - no course to "
          "lose is not a failure".format(
              _fidx["summary"].get("dynamics_compared")),
          _fidx["summary"].get("dynamics_compared", 0) == 0)
    # the gate turns the measured counts into a criterion - fed
    # a summary that carries dynamics_compared, the line appears;
    # fed one without, it stays absent (conditional, like shapes)
    from synthkit import gate as _G
    _base_sum = {"pairs": 2, "pairs_sign_ok": 2,
                 "pairs_close": 2, "pairs_inverted": 0}
    _mins = {"summary": dict(_base_sum,
                             dynamics_compared=_so.get(
                                 "dynamics_compared"),
                             dynamics_ok=_so.get("dynamics_ok"))}
    _names = [c["name"] for c in _G.assess(_mins)["criteria"]]
    check("...and the gate RENDERS the dynamics line when the "
          "run measured it - a patient's course is a verdict "
          "now, not a disclaimer",
          "dynamics tracked" in _names)
    _mins2 = {"summary": dict(_base_sum)}
    check("...and stays ABSENT when no dynamics were measured - "
          "conditional, never a fail on cross-sectional data",
          "dynamics tracked" not in
          [c["name"] for c in _G.assess(_mins2)["criteria"]])

    # ---- THE TRAJECTORY SWEEP'S OWN VERDICT AND FIXTURES
    #
    # `dyn_sweep.py` decides whether modelling a patient's
    # course moved the criterion, and its numbers are quoted in
    # CONVENTIONS and in the competitive ledger. A measurement
    # script whose numbers get quoted needs checks - `peek.py`
    # had none for months and that is recorded as a fault.
    #
    # The sweep itself is twenty minutes, so what is checked
    # here is the two things that can be checked cheaply and
    # that would silently invalidate every row: the VERDICT, and
    # whether the fixtures carry what the sweep claims they do.
    sys.path.insert(0, str(ROOT / "scripts"))
    import dyn_sweep as _DS

    _base = dict(dyn_ok=2, dyn_cmp=4, close=3, pairs=3, sign=3,
                 inv=0)
    check("the sweep's verdict is a PURE FUNCTION over the two "
          "readings, so it can be exercised on planted inputs - "
          "the inline version could only be reached by running "
          "the whole twenty-minute sweep, which is the same "
          "reason `dial_matrix` factored out `classify_move`",
          _DS.verdict(_base, dict(_base)) == []
          and _DS.verdict(_base, dict(_base, dyn_ok=4)) == [])
    check("...it catches a DYNAMICS regression ({}), a NEW "
          "INVERSION ({}) and a CRASH ({})"
          .format(_DS.verdict(_base, dict(_base, dyn_ok=1)),
                  _DS.verdict(_base, dict(_base, inv=1)),
                  _DS.verdict(_base, None)),
          _DS.verdict(_base, dict(_base, dyn_ok=1)) == ["dynamics"]
          and _DS.verdict(_base, dict(_base, inv=1)) == ["inverted"]
          and _DS.verdict(_base, None) == ["crash"])
    check("...and it catches a trajectory that buys its course "
          "by LOSING RELATIONSHIPS ({}) - the inline version "
          "checked dynamics and inverted only, so an arm that "
          "gained a graded column and dropped a pair would have "
          "passed"
          .format(_DS.verdict(_base, dict(_base, close=2))),
          _DS.verdict(_base, dict(_base, close=2)) == ["close"])
    check("...and a fixture with NOTHING TO GRADE is not worse "
          "at anything - the criterion is silent on "
          "cross-sectional data, and reading that silence as "
          "either a pass or a fail would be wrong",
          _DS.verdict(dict(_base, dyn_cmp=0, dyn_ok=0, pairs=0,
                           close=0),
                      dict(_base, dyn_cmp=0, dyn_ok=0, pairs=0,
                           close=0)) == [])

    _wide = _DS.fixture("wide", 0)
    from synthkit.dynamics import _consecutive as _cons
    _pi, _ci = _cons(_wide, "person_id")
    def _wn(f, c, pi, ci):
        v = pd.to_numeric(f[c], errors="coerce").to_numpy(
            dtype=float)
        return within_from(pooled_lag1(v, pi, ci),
                           icc1(v, f["person_id"].to_numpy()))
    _courses = [_wn(_wide, c, _pi, _ci)
                for c in ("systolic", "severity", "diastolic")]
    check("the sweep's longitudinal fixture really carries a "
          "within-patient COURSE - {} - because a fixture "
          "without one would show the mechanism gaining nothing "
          "and read as a refutation"
          .format(", ".join("{:.3f}".format(x) for x in _courses)),
          min(_courses) > 0.2)
    _corr = _wide[["systolic", "severity", "diastolic"]].corr()
    _off_diag = [abs(_corr.iloc[i, j]) for i in range(3)
                 for j in range(3) if i != j]
    check("...and its columns are RELATED (min |r| {:.3f} off "
          "the diagonal), which the first version was NOT: each "
          "column had its own independent course, so discovery "
          "found no relationships and `close` read 0/0 on every "
          "arm - the sweep could see what the trajectory gained "
          "and not what it cost"
          .format(min(_off_diag)), min(_off_diag) > 0.25)
    _flat = _DS.fixture("flat", 0)
    check("...and the CONTROL fixture is cross-sectional - {} "
          "rows for {} patients - so the criterion must grade "
          "zero columns there, which is what makes the "
          "never-worse claim mean something rather than being "
          "measured only where it helps"
          .format(len(_flat), _flat["person_id"].nunique()),
          len(_flat) == _flat["person_id"].nunique()
          and "visit_number" not in _flat.columns)

    # ---- THE DENOMINATOR'S OWN STORY ----
    # `dynamics tracked 40/92` was read as a trajectory problem in
    # the operator's data. Every listed miss on the real extract is
    # a set-token indicator dropped before the file is written, and
    # the criterion said nothing about that - unlike `direction
    # kept` and `close`, which have carried their own-column split
    # since the pair surface was found to be four-fifths
    # scaffolding.
    from synthkit import gate as _g
    _fid = {"summary": {
        "pairs": 10, "sign_kept": 9, "close": 8, "inverted": 0,
        "own_inverted": 0, "dynamics_ok": 40, "dynamics_compared": 92,
        "dynamics_own_ok": 12, "dynamics_own_compared": 12,
        "dynamics_misses": 52, "dynamics_detail_shown": 40}}
    _d = [c for c in _g.assess(_fid)["criteria"]
          if c["name"] == "dynamics tracked"][0]["detail"]
    check("the dynamics line reports the OWN-COLUMN split, so a "
          "reader is not sent after a trajectory problem in "
          "columns they never receive",
          "12/12 are on YOUR OWN columns" in _d)
    check("...and says the miss list is CAPPED - 40 of 52 were "
          "listed and nothing named the gap, so a reader counting "
          "the list concluded there were forty",
          "40 of the 52 misses are listed" in _d)
    # A RUN WITH NO SPLIT RECORDED MUST NOT GROW A FALSE ONE.
    # Absent is not zero, and an older run cannot be judged on a
    # field that did not exist when it was written.
    _old = {"summary": {"pairs": 10, "sign_kept": 9, "close": 8,
                        "inverted": 0, "own_inverted": 0,
                        "dynamics_ok": 40, "dynamics_compared": 92}}
    _od = [c for c in _g.assess(_old)["criteria"]
           if c["name"] == "dynamics tracked"][0]["detail"]
    check("a run written before the split existed reports NO "
          "split rather than inventing one - absent is not zero",
          "YOUR OWN columns" not in _od and "40/92" in _od)
    check("...and no cap note either, when nothing says the list "
          "was bounded",
          "misses are listed" not in _od)

    # THE CAP MUST NOT HIDE THE OPERATOR'S OWN MISSES. Sorting
    # the list purely by size put scaffolding at the top - its
    # deltas are the largest - and on the real extract the cap
    # then hid every own-column miss. The capped list read clean
    # while the counts said 15 of 20.
    rows = ([{"column": "has__x%d" % i, "ok": False,
              "scaffolding": True, "delta": -0.9,
              "measure": "within_lag1"} for i in range(60)]
            + [{"column": "real_col", "ok": False,
                "scaffolding": False, "delta": -0.2,
                "measure": "within_lag1"}])
    sel = (sorted([r for r in rows
                   if not r["ok"] and not r["scaffolding"]],
                  key=lambda r: -abs(r["delta"]))
           + sorted([r for r in rows
                     if not r["ok"] and r["scaffolding"]],
                    key=lambda r: -abs(r["delta"])))[:40]
    check("a small own-column miss SURVIVES the 40-row cap even "
          "when sixty larger scaffolding misses compete for the "
          "space - size-only sorting hid exactly this on the real "
          "extract",
          any(r["column"] == "real_col" for r in sel))
    old = sorted([r for r in rows if not r["ok"]],
                 key=lambda r: -abs(r["delta"]))[:40]
    check("...and the previous size-only rule DID hide it, so "
          "this check is about a real change rather than a "
          "restatement",
          not any(r["column"] == "real_col" for r in old))

    print()
    # ---- WHETHER A PATIENT-COURSE PAIR CAN BE GRADED AT ALL.
    #      The denominator of the worst gate criterion is this
    #      decision, and it was three separate tests at the call
    #      site, each of which a NaN defeats.
    from synthkit.pipeline import dyn_gradeable as _dg
    from synthkit.dynamics import within_from as _wf
    _nan = float("nan")
    check("an ordinary pair is gradeable",
          _dg(0.5, 0.4, 0.10) is True)
    check("a source below the floor is NOT graded - the "
          "criterion cannot read a course the source does not "
          "have",
          _dg(0.05, 0.04, 0.10) is False)
    check("an ABSENT statistic is not graded",
          _dg(None, 0.4, 0.10) is False
          and _dg(0.5, None, 0.10) is False)
    check("a NON-FINITE statistic is not graded - absent and "
          "unmeasurable are both not-gradeable, and the floor "
          "cannot refuse a NaN because `abs(nan) < x` is False",
          _dg(_nan, 0.4, 0.10) is False
          and _dg(0.5, _nan, 0.10) is False
          and _dg(float("inf"), 0.4, 0.10) is False)

    # AND THE SHAPE THAT PRODUCED IT, because a guard tested
    # only on a planted NaN does not show the NaN can arise.
    # `within_lag1` is derived from lag1 AND icc, and the old
    # call site tested `lag1_total is not None` - one of the two.
    _w = _wf(0.5, _nan)
    check("a MEASURED lag1 beside a DECLINED icc really does "
          "yield a non-finite within_lag1 - so the guard is "
          "about a shape that exists, not a hypothetical",
          not math.isfinite(_w))
    check("...and that value would have been graded under the "
          "old one-input test, which is the defect: it is not "
          "None, so `sv is None` does not catch it",
          _w is not None and _dg(_w, 0.4, 0.10) is False)
    # THE DIRECTION LABEL IS WHY IT MATTERS. `abs(gv) < abs(sv)`
    # is False for a NaN, so the row was called `overstated` -
    # structure the engine invented - about a column nobody
    # could measure.
    check("the direction label a NaN would have received is "
          "`overstated`, an invented-finding accusation, which "
          "this project treats as worse than a missing one",
          ("flattened" if abs(0.4) < abs(_w) else "overstated")
          == "overstated")

    if FAIL:
        print("{} FAILED".format(FAIL))
        sys.exit(1)
    print("All {} checks passed.".format(PASS))


if __name__ == "__main__":
    main()
