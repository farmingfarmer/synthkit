"""Smoke: several tables, keys from the values, integrity kept.

WHY THIS EXISTS. The fitted path has always been single-table,
so an operator with patients, visits and labs had to join them
by hand first - and a hand join is where row counts and
missingness quietly change before this tool ever sees them.
M3's gate is three multi-table fixtures, keys auto-detected,
referential integrity preserved.

THE NEGATIVE CONTROLS ARE THE POINT. A key detector that finds
a key in everything also finds one in nothing, so the suite
plants columns that MUST NOT be keys beside the ones that must:
a continuous measurement (unique on every row, and the first
version of this module made one a primary key and would have
linked tables on it), a two-value flag, and a table unrelated
to the others.

AND THE HEADERS LIE ON PURPOSE. One fixture names its key
`subj` and puts lab values in a column called `patient_id`,
because this project's rule for PHI is that values decide and
headers only assist, and a key detector has no business
following a different rule.
"""
import hashlib
import json
import subprocess
import io
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from synthkit import multitable as MT                 # noqa: E402
from synthkit.multitable import (                     # noqa: E402
    assign_keys, check_integrity, cross_couplings, detect,
    integrity, render)

# NO RECORDED DIGEST HERE ANY MORE. There was one - a sha of a
# single-coupling link's output, pinned to prove the whitening
# changes nothing where one target gives it nothing to change -
# and the DATA MACHINE failed it on identical libraries (pandas
# 3.0.5, numpy 2.5.2, scikit-learn 1.9.0) with only Python 3.14.6
# against 3.14.8. A digest of a CSV of floats is not portable
# across a patch release. The claim is made with two arms on the
# same machine instead; see the check itself.

PASS = FAIL = 0


def _chain_frames(n_tables, per_parent, roots, seed, plant=0.90):
    """person -> visit -> order -> result, one coupling per link.

    A CHAIN IS THE SHAPE THAT BUILDS COLINEAR PARENT COLUMNS.
    `with_inherited` puts a parent's own numeric and the same
    numeric from one and two links further up on ONE frame, and
    those are correlated with each other by construction - which
    is exactly the structure a target-direction weighting cannot
    tell apart. Every fixture above this one couples INDEPENDENT
    columns, so none of them could reach it.
    """
    names = ("person", "visit", "order", "result")
    rng = np.random.default_rng(seed)
    frames, keys, prev = {}, {}, None
    for i in range(n_tables):
        name = names[i]
        if prev is None:
            ids = ["P{:05d}".format(j) for j in range(roots)]
            v = rng.normal(0, 1, roots)
            frames[name] = pd.DataFrame({"person_id": ids,
                                         "q0": v})
            keys[name] = ("person_id", ids, v)
            prev = name
            continue
        pk, pids, pv = keys[prev]
        n = len(pids) * per_parent
        q = (plant * np.repeat(pv, per_parent)
             + np.sqrt(1 - plant ** 2) * rng.normal(0, 1, n))
        own = "{}_id".format(name)
        ids = ["{}{:06d}".format(name[0].upper(), j)
               for j in range(n)]
        frames[name] = pd.DataFrame(
            {own: ids, pk: np.repeat(pids, per_parent),
             "q{}".format(i): q})
        keys[name] = (own, ids, q)
        prev = name
    return frames


def _twin_chain(seed=0, n=500, per=4, rho=0.9995):
    """A chain whose PARENT FRAME carries two NEAR-TWIN numerics.

    THIS FIXTURE WAS BUILT TO JUSTIFY A RIDGE AND IT REFUTED
    ONE. A ridge was written into `_whiten` by analogy with the
    within-table conditional tier, and on the WEIGHTS ALONE it
    looks necessary - at a parent correlation of 0.9995 with
    targets 0.90 / 0.88 the unridged direction gives a parent
    score correlating 0.823 / 0.805 with its own parents where
    the ridged one gives 0.977 / 0.969, because `R^-1 q` points
    along the near-null direction, which is the DIFFERENCE of
    two twins. The ordinary chain's 0.89 cannot reach that, so
    removing the ridge broke no check and this shape was built
    to make it fail.

    IT STILL DID NOT FAIL, and that settled it: end to end the
    two arms agree to FOUR DECIMALS at every colinearity up to
    and including exact, because the solve searches ten noise
    scales and a weaker direction is re-absorbed by choosing
    less noise. The ridge is gone, with the sweep recorded in
    `multitable._whiten` so nobody re-adds it on the
    weights-level reasoning.

    What the fixture is kept FOR is the surviving property: a
    coupling must still land when the parents are near-twins,
    which is the shape the whole weights question lives on.
    """
    rng = np.random.default_rng(seed)
    pid = ["P{:05d}".format(i) for i in range(n)]
    q0 = rng.normal(0, 1, n)
    person = pd.DataFrame({"person_id": pid, "q0": q0})
    vid = ["V{:05d}".format(i) for i in range(n)]
    q1 = (rho * q0
          + np.sqrt(1 - rho ** 2) * rng.normal(0, 1, n))
    visit = pd.DataFrame({"visit_id": vid, "person_id": pid,
                          "q1": q1})
    fk = np.repeat(vid, per)
    pv = np.repeat(q1, per)
    q2 = 0.9 * pv + np.sqrt(0.19) * rng.normal(0, 1, len(fk))
    order = pd.DataFrame(
        {"order_id": ["O{:06d}".format(i)
                      for i in range(len(fk))],
         "visit_id": fk, "q2": q2})
    return {"person": person, "visit": visit, "order": order}


def _ch_copy(frames):
    return {k: v.copy() for k, v in frames.items()}



def check(label, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("ok  {:3d}  {}".format(PASS, label))
    else:
        FAIL += 1
        print("FAIL: {}".format(label))


def star(seed=3):
    """One parent, two children, with planted orphans.

    The orphans are deliberate: a real extract has visits whose
    patient was filtered out by somebody's cohort query, and a
    generator that emits 100% integrity where the source had
    97.8% has invented a cleanliness the data never had.
    """
    rng = np.random.default_rng(seed)
    n = 200
    pat = pd.DataFrame({
        "mrn": ["P{:05d}".format(i) for i in range(n)],
        "sex": rng.choice(["F", "M"], n),
        "yob": rng.integers(1940, 2005, n)})
    vn = 900
    vis = pd.DataFrame({
        "visit_id": ["V{:06d}".format(i) for i in range(vn)],
        "mrn": (list(rng.choice(pat["mrn"], vn - 20))
                + ["P99999"] * 20),
        "los": rng.integers(1, 14, vn)})
    rx = pd.DataFrame({
        "rx_id": ["R{:06d}".format(i) for i in range(400)],
        "mrn": rng.choice(pat["mrn"], 400),
        "dose": np.round(rng.normal(10, 3, 400), 2)})
    return {"patients": pat, "visits": vis, "meds": rx}


def chain(seed=5):
    """patients -> visits -> labs, each a child of the last."""
    rng = np.random.default_rng(seed)
    n = 150
    pat = pd.DataFrame({
        "mrn": ["Q{:05d}".format(i) for i in range(n)],
        "site": rng.choice(["a", "b", "c"], n)})
    vis = pd.DataFrame({
        "visit_id": ["W{:06d}".format(i) for i in range(600)],
        "mrn": rng.choice(pat["mrn"], 600)})
    lab = pd.DataFrame({
        "lab_id": ["L{:07d}".format(i) for i in range(2000)],
        "visit_id": rng.choice(vis["visit_id"], 2000),
        # A MEASUREMENT, unique on nearly every row - the
        # column the first version of this module made a key.
        "value": np.round(rng.normal(5, 1, 2000), 4)})
    return {"patients": pat, "visits": vis, "labs": lab}


def lying_headers(seed=7):
    """The key is `subj`; `patient_id` holds lab values.

    Integer keys too, because a patient number is usually an
    integer and a detector that refuses those rejects the most
    common key there is.
    """
    rng = np.random.default_rng(seed)
    n = 180
    pat = pd.DataFrame({
        "subj": list(range(90000, 90000 + n)),
        "patient_id": np.round(rng.normal(5, 1, n), 3),
        "flag": rng.choice(["y", "n"], n)})
    enc = pd.DataFrame({
        "enc": ["E{:06d}".format(i) for i in range(700)],
        "subj": rng.choice(pat["subj"], 700),
        "admitting": rng.choice(pat["subj"], 700)})
    return {"people": pat, "encounters": enc}


def main():
    # ---- FIXTURE ONE: A STAR
    fr = star()
    found = detect(fr)
    keys = {n: t.primary_key for n, t in found["tables"].items()}
    check("a star schema's three keys are found from the "
          "values: {}".format(keys),
          keys == {"patients": "mrn", "visits": "visit_id",
                   "meds": "rx_id"})
    pairs = {(lk.child, lk.parent) for lk in found["links"]}
    check("...and both children are linked to the parent, by "
          "value overlap rather than by column name: {}"
          .format(sorted(pairs)),
          ("visits", "patients") in pairs
          and ("meds", "patients") in pairs)
    src_int = integrity(fr, found["links"])
    vis_row = [r for r in src_int if r["child"] == "visits"][0]
    check("...and the 20 planted ORPHANS are measured in the "
          "SOURCE - {} of {} visits have a parent ({:.1%}). A "
          "generator reporting 100% without this line is "
          "taking credit for somebody else's cleaning"
          .format(vis_row["with_parent"], vis_row["rows"],
                  vis_row["share"]),
          vis_row["orphans"] == 20)

    gen = assign_keys(fr, found, seed=1)
    gen_int = check_integrity(gen, found)
    check("the generated tables keep referential integrity BY "
          "CONSTRUCTION - every child key is drawn from keys "
          "that already exist, so there is no step where a "
          "child can point at a parent that is not there",
          all(r["share"] >= 0.97 for r in gen_int))
    gvis = [r for r in gen_int if r["child"] == "visits"][0]
    check("...and the orphan SHARE is reproduced rather than "
          "cleaned away: source {:.1%}, generated {:.1%}"
          .format(vis_row["share"], gvis["share"]),
          abs(gvis["share"] - vis_row["share"]) < 0.02)
    check("...and NOT ONE real key is republished - an MRN is "
          "a direct identifier, and a generated file carrying "
          "one has republished it however synthetic everything "
          "around it is",
          not (set(gen["patients"]["mrn"].astype(str))
               & set(fr["patients"]["mrn"].astype(str))))
    check("...and the orphans point at keys that belong to "
          "NOBODY, so an orphan is an orphan rather than a "
          "real identifier that happens not to match",
          any(str(v).startswith("ORPHAN")
              for v in gen["visits"]["mrn"]))

    # ---- FIXTURE TWO: A CHAIN, AND A MEASUREMENT THAT IS NOT A KEY
    fr2 = chain()
    f2 = detect(fr2)
    k2 = {n: t.primary_key for n, t in f2["tables"].items()}
    check("a chain's keys are found at every level: {}"
          .format(k2),
          k2 == {"patients": "mrn", "visits": "visit_id",
                 "labs": "lab_id"})
    check("...and a CONTINUOUS MEASUREMENT is not a key, even "
          "though it is unique on every row and present on "
          "every row - the first version of this module made a "
          "lab value a primary key, and that key would then "
          "have been used to LINK TABLES",
          "value" not in f2["tables"]["labs"].pk_candidates)
    p2 = {(lk.child, lk.parent) for lk in f2["links"]}
    check("...and the chain is linked end to end: {}"
          .format(sorted(p2)),
          ("visits", "patients") in p2
          and ("labs", "visits") in p2)
    g2 = assign_keys(fr2, f2, seed=2)
    check("...and the generated chain holds integrity at every "
          "level",
          all(r["share"] >= 0.999
              for r in check_integrity(g2, f2)))

    # ---- FIXTURE THREE: HEADERS THAT LIE
    fr3 = lying_headers()
    f3 = detect(fr3)
    check("the key is found as `subj` even though another "
          "column is NAMED patient_id - values decide and "
          "headers only assist, which is the rule `scrub` "
          "already uses for PHI",
          f3["tables"]["people"].primary_key == "subj")
    check("...and the column NAMED patient_id, which holds lab "
          "values, is not a key candidate at all",
          "patient_id"
          not in f3["tables"]["people"].pk_candidates)
    check("...and an INTEGER key works, because a patient "
          "number usually is one and a detector that refuses "
          "those rejects the most common key there is",
          f3["tables"]["people"].primary_key == "subj"
          and str(fr3["people"]["subj"].iloc[0]).isdigit())
    check("...and TWO columns pointing at the same parent is "
          "reported as something to CHECK - it can be real "
          "(admitting and discharging clinician) and it is "
          "also what a mis-detection looks like",
          any("mis-detection" in w for w in f3["warnings"]))

    # ---- NEGATIVE CONTROLS
    rng = np.random.default_rng(11)
    unrelated = pd.DataFrame({
        "code": ["X{:04d}".format(i) for i in range(120)],
        "w": rng.normal(0, 1, 120)})
    f4 = detect({"patients": fr["patients"],
                 "codes": unrelated})
    check("two UNRELATED tables produce NO links - a detector "
          "that finds a key in everything also finds one in "
          "nothing",
          not f4["links"])
    check("...and the report SAYS so rather than printing an "
          "empty section, naming the likely cause",
          "NO LINKS FOUND" in render(f4, []))
    twoval = pd.DataFrame({"flag": rng.choice(["y", "n"], 300),
                           "n": rng.normal(0, 1, 300)})
    f5 = detect({"patients": fr["patients"], "flags": twoval})
    check("a two-value column is not a key - it matches any "
          "other two-value column by accident, which is the "
          "commensurability rule the constraint finder already "
          "applies",
          f5["tables"]["flags"].primary_key is None)

    # ---- AND IT REACHES THE CLI
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for name, f in fr.items():
            f.to_csv(d / (name + ".csv"), index=False)
        out = d / "schema.json"
        r = subprocess.run(
            [sys.executable, "-m", "synthkit.cli", "schema",
             str(d / "patients.csv"), str(d / "visits.csv"),
             str(d / "meds.csv"), "--json-out", str(out)],
            capture_output=True, text=True, cwd=str(ROOT),
            timeout=900)
        check("`synthkit schema` reads the tables and reports "
              "the schema - a capability wired to nothing is "
              "this repo's named silent-failure class",
              r.returncode == 0
              and "SCHEMA FOUND FROM THE VALUES" in r.stdout
              and "REFERENTIAL INTEGRITY IN THE SOURCE"
              in r.stdout)
        got = json.loads(out.read_text(encoding="utf-8"))
        check("...and the JSON carries the keys, the links "
              "with their match SHARE, and the integrity - a "
              "link holding on 94% of rows must read as 94% "
              "rather than as a yes",
              got["tables"]["patients"]["primary_key"] == "mrn"
              and any(0.0 < lk["match"] < 1.0
                      for lk in got["links"])
              and got["integrity"])
        r2 = subprocess.run(
            [sys.executable, "-m", "synthkit.cli", "schema",
             str(d / "patients.csv")],
            capture_output=True, text=True, cwd=str(ROOT),
            timeout=900)
        check("...and ONE table is refused with the reason and "
              "the command that does fit - with one table "
              "there is nothing to link",
              r2.returncode != 0
              and "at least two tables" in (r2.stdout + r2.stderr)
              and "synthkit types" in (r2.stdout + r2.stderr))

    # ---- WHAT MULTI-TABLE DOES NOT YET DO, AS A NUMBER
    #
    # Detection is done: keys from the values, links by overlap,
    # integrity reproduced. But each table still goes through
    # the single-table pipeline ALONE, so a child column that
    # depends on its PARENT's column has no path to learn it.
    # That was stated as a limitation and never measured, and a
    # limitation without a number is one nobody can tell they
    # have fixed.
    #
    # Measured here: a lab value planted at 2.0x its visit's
    # length of stay. This is a CHARACTERIZATION test - it pins
    # the gap as it stands so the net stays green for the team
    # while the gap is open, and the day joint fitting lands it
    # goes RED and says so. Arming it is raising the bound.
    import numpy as _np
    import pandas as _pd
    from synthkit import blueprint as _Bx
    from synthkit.discover import discover as _dx
    from synthkit.generate import generate as _gx

    _rg = _np.random.default_rng(7)
    _NP, _NV = 200, 4
    _vid = ["V{:05d}".format(i) for i in range(_NP * _NV)]
    _los = _np.round(_rg.lognormal(1.0, 0.6, _NP * _NV), 2)
    _vis = _pd.DataFrame({
        "visit_id": _vid,
        "person_id": _np.repeat(
            ["P{:04d}".format(i) for i in range(_NP)], _NV),
        "length_of_stay": _los,
        "age": _np.round(_rg.normal(60, 12, _NP * _NV), 0)})
    _rows = []
    for _i, _v in enumerate(_vid):
        for _ in range(int(_rg.integers(1, 4))):
            _rows.append((_v, round(float(
                2.0 * _los[_i] + _rg.normal(0, 1.2)), 3)))
    _labs = _pd.DataFrame(_rows,
                          columns=["visit_id", "lab_value"])

    def _xcorr(lab_df, vis_df):
        _m = lab_df.merge(
            vis_df[["visit_id", "length_of_stay"]],
            on="visit_id", how="inner")
        _a = _pd.to_numeric(_m["lab_value"], errors="coerce")
        _b = _pd.to_numeric(_m["length_of_stay"],
                            errors="coerce")
        _k = _a.notna() & _b.notna()
        if int(_k.sum()) < 30:
            return None
        return float(_a[_k].corr(_b[_k], method="spearman"))

    _src_x = _xcorr(_labs, _vis)
    check("the fixture really carries a CROSS-TABLE "
          "relationship - a lab value against its visit's "
          "length of stay, source {:+.3f} - because a fixture "
          "that does not cannot show the gap"
          .format(_src_x or 0.0),
          _src_x is not None and _src_x > 0.8)

    _gen = {}
    for _nm, _fr, _gb in (("visits", _vis, "person_id"),
                          ("labs", _labs, "visit_id")):
        _bpx = _Bx.build(_fr, _dx(_fr, group_by=_gb, seed=1),
                         group_by=_gb)
        _gen[_nm] = _gx(_bpx,
                        n_patients=_fr[_gb].nunique(), seed=3)
    _gv, _gl = _gen["visits"], _gen["labs"]
    _keys = sorted(set(str(x) for x in _gv.get("visit_id", [])))
    check("...and the parent's KEY survives generation, so the "
          "join can be made at all - without it the "
          "relationship could not even be asked about",
          bool(_keys))
    _gl = _gl.copy()
    _gl["visit_id"] = _np.random.default_rng(11).choice(
        _keys, size=len(_gl))
    _gen_x = _xcorr(_gl, _gv)
    check("fitting each table alone DOES destroy it - source "
          "{:+.3f} against generated {:+.3f} with no coupling, "
          "which is why the assignment cannot be left uniform"
          .format(_src_x or 0.0, _gen_x or 0.0),
          _gen_x is not None and abs(_gen_x) < 0.25)

    # ---- MT-1: THE COUPLING IS MEASURED AND ENFORCED
    #
    # Each table is still fitted alone - that part is
    # unchanged. What changed is WHICH PARENT a child row
    # points at. The child's values and the parent's values
    # are already drawn and carry their marginals; the
    # assignment is the only free variable, and it is enough
    # to set the correlation across the link.
    #
    # It is a REARRANGEMENT, the instrument the repair and the
    # dials already use: no marginal can move and referential
    # integrity is untouched, because the pool assigned from is
    # the parent keys that exist.
    _found = detect({"visits": _vis, "labs": _labs})
    _cps = cross_couplings({"visits": _vis, "labs": _labs},
                              _found)
    check("the cross-table coupling is FOUND in the source - "
          "numeric pairs over the join, rank correlation, "
          "screened for rows and for the gate's own floor so "
          "noise is not chased across a key",
          any(c["child_column"] == "lab_value"
              and c["parent_column"] == "length_of_stay"
              and abs(c["rho"]) > 0.8 for c in _cps))

    # ---- A COLLIDING COLUMN NAME MUST READ THE PARENT'S
    #
    # With pandas' default merge suffixes only the colliding
    # name gets suffixed and the bare one refers to the CHILD,
    # so a parent column whose name also exists in the child
    # was read from the child - and a within-child correlation
    # came back labelled cross-table. `provider_id` collides in
    # real OMOP, which is where this was found; this fixture
    # had no colliding non-key column and could not reach it.
    #
    # The planted collision is unambiguous: `site` is CONSTANT
    # in the parent and random in the child, so reading the
    # wrong side gives a different answer every time.
    _vis2 = _vis.copy()
    _labs2 = _labs.copy()
    _vis2["site"] = 1.0
    _labs2["site"] = np.random.default_rng(3).normal(
        0, 1, len(_labs2))
    _f2 = detect({"visits": _vis2, "labs": _labs2})
    _c2 = cross_couplings({"visits": _vis2, "labs": _labs2},
                          _f2)
    check("a parent column whose NAME collides with a child "
          "column is read from the PARENT - the parent's `site` "
          "is constant, so any coupling reported for it would "
          "be the child's column wearing the parent's name",
          not any(c["parent_column"] == "site" for c in _c2))
    check("...while the genuine coupling still comes through "
          "alongside the collision, so the fix did not simply "
          "stop looking",
          any(c["child_column"] == "lab_value"
              and c["parent_column"] == "length_of_stay"
              for c in _c2))

    # ---- AN IDENTIFIER IS NOT A QUANTITY
    #
    # The first real read came back led by
    # `measurement_id ~ provider_id` and
    # `value_as_concept_id ~ care_site_id`. Enforcing one of
    # those would attach a child to a parent by ID SIMILARITY,
    # which is worse than not enforcing at all. The fixture
    # carried only genuine quantities, so nothing here could
    # show it.
    _vis3 = _vis.copy()
    _labs3 = _labs.copy()
    # THE PLANTED `_id` MUST ACTUALLY BE OFFERABLE, or the
    # name test is not load-bearing and its mutation finds
    # nothing - which is what happened first time, because a
    # modular counter correlates with nothing. This one is a
    # rounded copy of the length of stay, so it carries the
    # SAME strong signal as the genuine coupling and only its
    # NAME keeps it out.
    _vis3["provider_id"] = _vis3["length_of_stay"].round(0)
    _labs3["measurement_id"] = np.arange(len(_labs3))
    _f3 = detect({"visits": _vis3, "labs": _labs3})
    _c3 = cross_couplings({"visits": _vis3, "labs": _labs3},
                          _f3)
    check("an `_id` column is never offered as a coupling, on "
          "either side - a rank correlation between two keys "
          "means nothing, and enforcing it would attach a "
          "child to a parent by ID similarity",
          not any(c["child_column"].endswith("_id")
                  or c["parent_column"].endswith("_id")
                  for c in _c3))
    check("...and a near-unique numeric column is refused "
          "whatever it is called, because a renamed counter is "
          "still a counter",
          not MT._is_quantity(
              pd.Series(np.arange(500), name="serial")))
    check("...while an ordinary measured amount passes that "
          "same test, so the screen is narrow and not a "
          "blanket",
          MT._is_quantity(_labs3["lab_value"].rename(
              "lab_value")))

    _before = _gen["labs"]["lab_value"].copy()
    _par_before = _gen["visits"]["length_of_stay"].copy()
    _out = assign_keys(_gen, _found, seed=5,
                          couplings=_cps)
    _rec = _xcorr(_out["labs"], _out["visits"])
    check("and ENFORCING it recovers the relationship: "
          "{:+.3f} against a source {:+.3f}, where the uniform "
          "assignment gave {:+.3f}"
          .format(_rec or 0.0, _src_x or 0.0, _gen_x or 0.0),
          _rec is not None and abs(_rec - _src_x) < 0.15)
    check("...and NO VALUE MOVED - the child's column and the "
          "parent's are byte-identical, because only the "
          "assignment was permuted",
          _out["labs"]["lab_value"].equals(_before)
          and _out["visits"]["length_of_stay"].equals(
              _par_before))
    check("...and referential integrity is untouched: every "
          "child still points at a parent that exists, because "
          "the pool assigned from IS the parents that exist",
          _out["labs"]["visit_id"].isin(
              set(_out["visits"]["visit_id"])).all())
    _uncoupled = assign_keys(_gen, _found, seed=5,
                                couplings=None)
    check("...and the coupling is what did it - the same seed "
          "with no couplings passed still reads {:+.3f}, so "
          "the recovery is not the seed"
          .format(_xcorr(_uncoupled["labs"],
                         _uncoupled["visits"]) or 0.0),
          abs(_xcorr(_uncoupled["labs"],
                     _uncoupled["visits"]) or 0.0) < 0.25)

    # ------------------------------------------------ MT-2
    # ONE FOREIGN KEY IS ONE CHOICE PER ROW, so the
    # correlations a link can carry have RANK ONE. Two child
    # columns riding the SAME parent are rank one and both
    # land; two riding DIFFERENT parents are not, and the
    # honest move is to refuse rather than land one and lose
    # the other - which is measured below as the thing the
    # single-coupling version actually did.
    def _two(shared, seed=7):
        rng = np.random.default_rng(seed)
        npat, nv = 250, 4
        vid = ["V{:05d}".format(i) for i in range(npat * nv)]
        pid = np.repeat(["P{:04d}".format(i) for i in range(npat)],
                        nv)
        los = np.round(rng.lognormal(1.0, 0.6, npat * nv), 2)
        sev = np.round(rng.normal(5, 1.5, npat * nv), 2)
        vis = pd.DataFrame({"visit_id": vid, "person_id": pid,
                            "length_of_stay": los,
                            "severity": sev})
        rows = []
        for i, v in enumerate(vid):
            for _ in range(int(rng.integers(1, 4))):
                drv = los[i] if shared else sev[i]
                rows.append((
                    v,
                    round(float(2.0 * los[i] + rng.normal(0, 1.2)), 3),
                    round(float(1.5 * drv + rng.normal(0, 1.0)), 3)))
        lab = pd.DataFrame(rows, columns=["visit_id", "lab_value",
                                          "lab_b"])
        return vis, lab

    def _xc2(lab, vis, c, pcol):
        m = lab.merge(vis[["visit_id", pcol]], on="visit_id",
                      how="inner")
        a = pd.to_numeric(m[c], errors="coerce")
        b = pd.to_numeric(m[pcol], errors="coerce")
        k = a.notna() & b.notna()
        if k.sum() < 30:
            return None
        return float(a[k].corr(b[k], method="spearman"))

    def _fit2(vis, lab):
        frames = {"visits": vis, "labs": lab}
        found = detect(frames)
        cps = cross_couplings(frames, found)
        gen = {}
        for nm, fr, gb in (("visits", vis, "person_id"),
                           ("labs", lab, "visit_id")):
            bp = _Bx.build(fr, _dx(fr, group_by=gb, seed=1),
                           group_by=gb)
            gen[nm] = _gx(bp, n_patients=fr[gb].nunique(),
                          seed=3)
        return found, cps, gen

    _v1, _l1 = _two(True)
    _found1, _cps1, _gen1 = _fit2(_v1, _l1)
    # A BLOCK ABOUT TWO COUPLINGS NEEDS TWO, or every check
    # under it passes on a shape it was not written for.
    check("the rank-one fixture genuinely offers TWO couplings "
          "on one link, so the joint solve has something to be "
          "joint about ({} found)".format(len(_cps1)),
          len(_cps1) >= 2)
    _rep1 = []
    _o1 = assign_keys(_gen1, _found1, seed=5, couplings=_cps1,
                      report_into=_rep1)
    check("...and both children ride the SAME parent, so the "
          "target structure has rank one and `carried` says so "
          "at {:.2f}".format(_rep1[0]["carried"]),
          _rep1[0]["carried"] >= MT.JOINT_MIN_CARRIED)
    _a1 = _xc2(_o1["labs"], _o1["visits"], "lab_value",
               "length_of_stay")
    _b1 = _xc2(_o1["labs"], _o1["visits"], "lab_b",
               "length_of_stay")
    _sa = _xc2(_l1, _v1, "lab_value", "length_of_stay")
    _sb = _xc2(_l1, _v1, "lab_b", "length_of_stay")
    check("...and BOTH land: lab_value {:+.3f} against a source "
          "{:+.3f}, lab_b {:+.3f} against {:+.3f} - one "
          "assignment carrying two couplings, which is the "
          "whole of MT-2".format(_a1, _sa, _b1, _sb),
          abs(_a1 - _sa) < 0.15 and abs(_b1 - _sb) < 0.15)

    # THE PAIRED CONTROL ARM. Same fixture, same seed, only the
    # coupling set differs - which is the comparison shape two
    # reverted fidelity tiers lacked.
    _best1 = max(_cps1, key=lambda c: abs(c["rho"]))
    _o1b = assign_keys(_gen1, _found1, seed=5,
                       couplings=[_best1])
    _a1b = _xc2(_o1b["labs"], _o1b["visits"], "lab_value",
                "length_of_stay")
    _b1b = _xc2(_o1b["labs"], _o1b["visits"], "lab_b",
                "length_of_stay")
    _err_joint = abs(_a1 - _sa) + abs(_b1 - _sb)
    _err_one = abs(_a1b - _sa) + abs(_b1b - _sb)
    check("...and the joint solve BEATS the strongest-only arm "
          "it replaces, paired at one seed: total error {:.3f} "
          "against {:.3f}, because enforcing one coupling "
          "leaves the second at {:+.3f} where its source is "
          "{:+.3f}".format(_err_joint, _err_one, _b1b, _sb),
          _err_joint < _err_one / 2.0)
    check("...and no per-table number can degrade, because the "
          "assignment is a PERMUTATION of keys: every child "
          "column holds the identical multiset it was "
          "generated with",
          all(sorted(_o1["labs"][c].astype(str).tolist())
              == sorted(_gen1["labs"][c].astype(str).tolist())
              for c in ("lab_value", "lab_b")))

    _v2, _l2 = _two(False)
    _found2, _cps2, _gen2 = _fit2(_v2, _l2)
    _rep2 = []
    _o2 = assign_keys(_gen2, _found2, seed=5, couplings=_cps2,
                      report_into=_rep2)
    _sa2 = _xc2(_l2, _v2, "lab_value", "length_of_stay")
    _sb2 = _xc2(_l2, _v2, "lab_b", "severity")
    check("two couplings on DIFFERENT parents are not jointly "
          "reachable at all - `carried` reads {:.2f} against a "
          "bar of {:.2f}, and the solve REFUSES the joint path "
          "rather than spending its one degree of freedom and "
          "calling it done"
          .format(_rep2[0]["carried"], MT.JOINT_MIN_CARRIED),
          _rep2[0]["carried"] < MT.JOINT_MIN_CARRIED
          and _rep2[0].get("joint") is False)
    _b2 = _xc2(_o2["labs"], _o2["visits"], "lab_b", "severity")
    check("...and it enforces the STRONGEST, which lands: {} at "
          "{:+.3f} against a source {:+.3f}"
          .format(_rep2[0].get("enforced", "(none)"), _b2, _sb2),
          abs(_b2 - _sb2) < 0.15)
    check("...and it NAMES what cannot come with it, rather "
          "than reporting a count a reader cannot act on: {}"
          .format(_rep2[0].get("not_reachable", "(none)")),
          "lab_value ~ length_of_stay"
          in _rep2[0].get("not_reachable", []))
    check("...and it says WHY in the record, naming the one "
          "foreign key as the reason rather than leaving a "
          "refusal to be read as a bug",
          "rank" in _rep2[0].get("why", "")
          and "one foreign key"
          in _rep2[0].get("why", ""))
    # A MAGIC KEY IN THE RETURNED DICT would hand a list to
    # anything iterating those values as tables, and fail
    # somewhere else entirely - `check_integrity` does exactly
    # that. The report has its own channel.
    check("...and the report travels by its own parameter, so "
          "every value in the returned mapping is still a "
          "table",
          all(isinstance(v, pd.DataFrame) for v in _o2.values()))

    # ------------------------------- `synthkit relate`
    # THE CAPABILITY EXISTED AND NOTHING CALLED IT. `detect`,
    # `cross_couplings` and `assign_keys` were reachable only
    # from Python and invoked by nothing but this suite - so
    # every cross-table number measured above had no operator
    # path at all, and `synthkit schema` reported a schema it
    # could not act on. These checks go through the COMMAND and
    # read the WRITTEN FILES, because the reader and the writer
    # are part of the suspect path and an in-memory fixture
    # cannot reach them.
    _rt = str(Path(__file__).resolve().parent.parent)

    def _relate(indir, outdir, *extra):
        r = subprocess.run(
            [sys.executable, "-m", "synthkit.cli", "relate",
             str(Path(indir) / "visits.csv"),
             str(Path(indir) / "labs.csv"),
             "--out", str(outdir), "--seed", "3"] + list(extra),
            cwd=_rt, capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    def _written_xc(outdir):
        lab = pd.read_csv(str(Path(outdir) / "labs.csv"))
        vis = pd.read_csv(str(Path(outdir) / "visits.csv"))
        m = lab.merge(vis[["visit_id", "length_of_stay"]],
                      on="visit_id", how="inner")
        return (float(m["lab_value"].corr(m["length_of_stay"],
                                          method="spearman")),
                float(m["lab_b"].corr(m["length_of_stay"],
                                      method="spearman")))

    with tempfile.TemporaryDirectory() as _td:
        _in = Path(_td) / "in"
        _in.mkdir()
        _rng = np.random.default_rng(7)
        _npat, _nv = 80, 3
        _vid = ["V{:05d}".format(i) for i in range(_npat * _nv)]
        _pid = np.repeat(
            ["P{:04d}".format(i) for i in range(_npat)], _nv)
        _los = np.round(_rng.lognormal(1.0, 0.6, _npat * _nv), 2)
        pd.DataFrame({
            "visit_id": _vid, "person_id": _pid,
            "length_of_stay": _los,
            "severity": np.round(
                _rng.normal(5, 1.5, _npat * _nv), 2),
        }).to_csv(str(_in / "visits.csv"), index=False)
        _rows = []
        for _i, _v in enumerate(_vid):
            for _ in range(int(_rng.integers(1, 4))):
                _rows.append((
                    _v,
                    round(float(2.0 * _los[_i]
                                + _rng.normal(0, 1.2)), 3),
                    round(float(1.5 * _los[_i]
                                + _rng.normal(0, 1.0)), 3)))
        _lab = pd.DataFrame(
            _rows, columns=["visit_id", "lab_value", "lab_b"])
        _lab.to_csv(str(_in / "labs.csv"), index=False)
        _msrc = _lab.merge(
            pd.read_csv(str(_in / "visits.csv"))[
                ["visit_id", "length_of_stay"]],
            on="visit_id", how="inner")
        _sx = (float(_msrc["lab_value"].corr(
                   _msrc["length_of_stay"], method="spearman")),
               float(_msrc["lab_b"].corr(
                   _msrc["length_of_stay"], method="spearman")))
        check("the relate fixture really carries a cross-table "
              "coupling on BOTH child columns ({:+.3f}, {:+.3f})"
              " - a command about enforcing couplings cannot be "
              "tested on tables that have none"
              .format(*_sx),
              min(abs(_sx[0]), abs(_sx[1])) > 0.5)

        _o1 = Path(_td) / "on"
        _rc, _out1 = _relate(_in, _o1)
        check("`synthkit relate` runs end to end and exits 0 - "
              "the operator path that did not exist for any of "
              "the cross-table work above",
              _rc == 0)
        check("...and it writes one CSV per table plus a "
              "machine-readable record",
              (_o1 / "visits.csv").exists()
              and (_o1 / "labs.csv").exists()
              and (_o1 / "relate.json").exists())
        check("...and WHICH COLUMN GROUPS EACH TABLE is printed "
              "with its reason, for every table - a silently "
              "chosen grouping column is the read-but-not-used "
              "fault waiting to happen, because every "
              "per-entity statistic is measured against it",
              "visits: grouped by" in _out1
              and "labs: grouped by" in _out1
              and "a child's entity is its parent" in _out1)
        _gx = _written_xc(_o1)
        check("and the couplings LAND IN THE WRITTEN FILES: "
              "lab_value {:+.3f} against a source {:+.3f}, "
              "lab_b {:+.3f} against {:+.3f} - measured off "
              "disk, not in memory"
              .format(_gx[0], _sx[0], _gx[1], _sx[1]),
              abs(_gx[0] - _sx[0]) < 0.15
              and abs(_gx[1] - _sx[1]) < 0.15)

        # THE CONTROL ARM IS THE WHOLE EVIDENCE. Same seed,
        # same files, one flag - which is the comparison shape
        # two reverted fidelity tiers lacked.
        _o2 = Path(_td) / "off"
        _rc2, _out2 = _relate(_in, _o2, "--no-couple")
        _nx = _written_xc(_o2)
        check("...and WITHOUT the enforcement the cross-table "
              "structure is DESTROYED, not weakened: "
              "{:+.3f} and {:+.3f} against sources {:+.3f} and "
              "{:+.3f}, same seed and same files, one flag "
              "apart".format(_nx[0], _nx[1], _sx[0], _sx[1]),
              _rc2 == 0 and abs(_nx[0]) < 0.2
              and abs(_nx[1]) < 0.2)
        check("...and the control arm reports ZERO couplings "
              "rather than silently skipping enforcement, so "
              "the two runs are distinguishable from their own "
              "output",
              "0 cross-table coupling(s)" in _out2)

        _rec = json.loads((_o1 / "relate.json").read_text(encoding="utf-8"))
        check("the record carries BOTH integrity readings, "
              "because reporting the generated share without "
              "the source's is flattering the generator with "
              "somebody else's data cleaning",
              _rec["integrity_source"]
              and _rec["integrity_generated"]
              and all("share" in d
                      for d in _rec["integrity_generated"]))
        check("...and referential integrity holds in the "
              "OUTPUT, read back off disk: every child points "
              "at a parent that exists",
              all(d["share"] >= 0.999
                  for d in _rec["integrity_generated"]))
        check("...and the coupling report rides in the record, "
              "with the rank-one share that says how much of "
              "the target one assignment could carry",
              _rec["coupling_report"]
              and "carried" in _rec["coupling_report"][0])
        check("...and the honest limit is STATED by the "
              "command: what crosses a link is the KEY "
              "ASSIGNMENT, a child's values are never re-drawn "
              "from its parent, and one foreign key is one "
              "choice per row",
              "KEY ASSIGNMENT" in _out1
              and "rank one" in _out1)

        # ---- REFUSALS
        _r = subprocess.run(
            [sys.executable, "-m", "synthkit.cli", "relate",
             str(_in / "visits.csv"), "--out", str(Path(_td) / "x")],
            cwd=_rt, capture_output=True, text=True)
        check("ONE table is refused by name - with one there is "
              "nothing to link, and it names `synthkit fit` as "
              "the thing to use instead",
              _r.returncode == 2
              and "nothing to link" in _r.stdout + _r.stderr)
        _bad = [("visits", "--group-by", "nocolon"),
                ("unknown table", "--group-by", "nope=x"),
                ("unknown column", "--group-by",
                 "visits=not_a_column")]
        for _label, _flag, _spec in _bad:
            _r = subprocess.run(
                [sys.executable, "-m", "synthkit.cli", "relate",
                 str(_in / "visits.csv"), str(_in / "labs.csv"),
                 "--out", str(Path(_td) / "y"), _flag, _spec],
                cwd=_rt, capture_output=True, text=True)
            check("a --group-by override that cannot be honored "
                  "is REFUSED rather than ignored ({}): a flag "
                  "read and not used is worse than no flag"
                  .format(_label),
                  _r.returncode == 2)

    # -------------------------------- TWO HOPS (MT-3)
    # A COLUMN ONE HOP FURTHER UP IS STILL A COLUMN THE CHILD
    # TRACKS, AND NOTHING WAS LOOKING FOR IT. `cross_couplings`
    # iterated the links, so it only ever compared a child
    # against its DIRECT parent - a lab value riding the
    # PERSON's age spans two links and was not weakened but
    # never searched for. The run said "0 cross-table
    # coupling(s)", which reads as "none there".
    with tempfile.TemporaryDirectory() as _td3:
        _i3 = Path(_td3) / "in"
        _i3.mkdir()
        _r3 = np.random.default_rng(11)
        _np3 = 220
        _pids = ["P{:04d}".format(i) for i in range(_np3)]
        _age = np.round(_r3.uniform(20, 90, _np3), 1)
        pd.DataFrame({"person_id": _pids, "age": _age,
                      "sex": _r3.choice(["F", "M"], _np3)}
                     ).to_csv(str(_i3 / "people.csv"),
                              index=False)
        _vr = []
        for _p in _pids:
            for _ in range(int(_r3.integers(2, 5))):
                _vr.append(("V{:05d}".format(len(_vr)), _p,
                            round(float(_r3.lognormal(1.0, 0.5)),
                                  2)))
        _vis = pd.DataFrame(_vr, columns=["visit_id",
                                          "person_id",
                                          "length_of_stay"])
        _vis.to_csv(str(_i3 / "visits.csv"), index=False)
        _amap = dict(zip(_pids, _age))
        _lr = []
        for _, _row in _vis.iterrows():
            for _ in range(int(_r3.integers(1, 4))):
                _lr.append((_row["visit_id"],
                            round(float(
                                0.9 * _amap[_row["person_id"]]
                                + _r3.normal(0, 4.0)), 3)))
        _labs = pd.DataFrame(_lr, columns=["visit_id",
                                           "creatinine"])
        _labs.to_csv(str(_i3 / "labs.csv"), index=False)

        def _hop2(d):
            _pe = pd.read_csv(str(Path(d) / "people.csv"))
            _vi = pd.read_csv(str(Path(d) / "visits.csv"))
            _la = pd.read_csv(str(Path(d) / "labs.csv"))
            _m = _la.merge(_vi[["visit_id", "person_id"]],
                           on="visit_id", how="inner")
            _m = _m.merge(_pe[["person_id", "age"]],
                          on="person_id", how="inner")
            return float(_m["creatinine"].corr(_m["age"],
                                               method="spearman"))

        # The source reading uses the SAME helper the generated
        # one does, so the two cannot differ by how they joined.
        _s3 = _hop2(str(_i3))
        check("the chain fixture carries a TWO-HOP coupling: a "
              "lab value rides the PERSON's age, two links from "
              "the lab table ({:+.3f}) - with only a one-hop "
              "relationship the gap cannot be reached"
              .format(_s3), _s3 > 0.8)

        def _rel3(outdir, *extra):
            r = subprocess.run(
                [sys.executable, "-m", "synthkit.cli", "relate",
                 str(_i3 / "people.csv"), str(_i3 / "visits.csv"),
                 str(_i3 / "labs.csv"), "--out", str(outdir),
                 "--seed", "3"] + list(extra),
                cwd=_rt, capture_output=True, text=True)
            return r.returncode, r.stdout + r.stderr

        _o3 = Path(_td3) / "on"
        _rc3, _out3 = _rel3(_o3)
        check("...and it is FOUND - the parent side carries what "
              "it inherited, so a two-hop coupling is an ordinary "
              "coupling on a `__via__` column and needs no second "
              "solver",
              _rc3 == 0
              and "__via__person_id__age" in _out3)
        _g3 = _hop2(_o3)
        check("...and it LANDS across two links: {:+.3f} against "
              "a source {:+.3f}, measured off disk. Before this "
              "the same fixture read -0.000 - destroyed, because "
              "it was never searched for"
              .format(_g3, _s3), abs(_g3 - _s3) < 0.15)
        _o3b = Path(_td3) / "off"
        _rc3b, _ = _rel3(_o3b, "--no-couple")
        _n3 = _hop2(_o3b)
        check("...and the control arm still destroys it "
              "({:+.3f}), so the two-hop landing is the "
              "enforcement and not the chain happening to "
              "preserve it".format(_n3),
              _rc3b == 0 and abs(_n3) < 0.2)
        _leak = []
        for _f in ("people.csv", "visits.csv", "labs.csv"):
            _leak += [c for c in
                      pd.read_csv(str(_o3 / _f), nrows=1).columns
                      if c.startswith(MT.VIA)]
        check("...and NO `__via__` column reaches a written "
              "file - it is scaffolding for the assignment, and "
              "this project does not put a column in somebody's "
              "file that they did not give you",
              not _leak)
        check("...and the link order is TOPOLOGICAL, so a parent "
              "has its own foreign key before a child is scored "
              "against a column it inherited - in detection "
              "order the inherited column is simply not there "
              "yet",
              [lk.child for lk in
               MT.link_order(MT.detect({
                   "people": pd.read_csv(str(_i3 / "people.csv")),
                   "visits": pd.read_csv(str(_i3 / "visits.csv")),
                   "labs": pd.read_csv(str(_i3 / "labs.csv"))}))]
              == ["visits", "labs"])

    # ------------------------------ THREE HOPS (MT-4)
    # `with_inherited` climbed exactly ONE level, so on a
    # person -> visit -> order -> result chain a result riding
    # the PERSON's age could not be seen at all: source +0.976,
    # output +0.010, and the run reporting "0 cross-table
    # coupling(s)" - unreachable, not weakened. Making the
    # inheritance RECURSIVE carries a grandparent's column onto
    # the parent as a `__via__` column and then one level
    # further down, so the existing rank-one assignment works
    # unchanged on a column whose name records a longer path.
    with tempfile.TemporaryDirectory() as _td4:
        _i4 = Path(_td4) / "in"
        _i4.mkdir()
        _r4 = np.random.default_rng(13)
        _n4 = 200
        _p4 = ["P{:04d}".format(i) for i in range(_n4)]
        _age4 = np.round(_r4.uniform(20, 90, _n4), 1)
        pd.DataFrame({
            "person_id": _p4, "age": _age4,
            "weight": np.round(_r4.normal(80, 15, _n4), 1),
        }).to_csv(str(_i4 / "people.csv"), index=False)
        _vr4 = []
        for _p in _p4:
            for _ in range(int(_r4.integers(2, 4))):
                _vr4.append(("V{:05d}".format(len(_vr4)), _p,
                             round(float(_r4.lognormal(1.0, 0.5)),
                                   2)))
        _v4 = pd.DataFrame(_vr4, columns=["visit_id",
                                          "person_id",
                                          "length_of_stay"])
        _v4.to_csv(str(_i4 / "visits.csv"), index=False)
        _or4 = []
        for _vid in _v4["visit_id"]:
            for _ in range(int(_r4.integers(1, 3))):
                _or4.append(("O{:06d}".format(len(_or4)), _vid,
                             round(float(_r4.normal(3, 1)), 2)))
        _o4 = pd.DataFrame(_or4, columns=["order_id", "visit_id",
                                          "priority"])
        _o4.to_csv(str(_i4 / "orders.csv"), index=False)
        _am = dict(zip(_p4, _age4))
        _pv = dict(zip(_v4["visit_id"], _v4["person_id"]))
        _rr4 = []
        for _oid, _vid in zip(_o4["order_id"], _o4["visit_id"]):
            for _ in range(int(_r4.integers(1, 3))):
                _rr4.append((_oid, round(float(
                    0.9 * _am[_pv[_vid]] + _r4.normal(0, 4.0)),
                    3)))
        _res4 = pd.DataFrame(_rr4, columns=["order_id",
                                            "creatinine"])
        _res4.to_csv(str(_i4 / "results.csv"), index=False)

        def _hop3(d):
            _pe = pd.read_csv(str(Path(d) / "people.csv"))
            _vi = pd.read_csv(str(Path(d) / "visits.csv"))
            _oo = pd.read_csv(str(Path(d) / "orders.csv"))
            _rs = pd.read_csv(str(Path(d) / "results.csv"))
            _m = _rs.merge(_oo[["order_id", "visit_id"]],
                           on="order_id", how="inner")
            _m = _m.merge(_vi[["visit_id", "person_id"]],
                          on="visit_id", how="inner")
            _m = _m.merge(_pe[["person_id", "age"]],
                          on="person_id", how="inner")
            return float(_m["creatinine"].corr(_m["age"],
                                               method="spearman"))

        _s4 = _hop3(str(_i4))
        check("the four-table fixture carries a THREE-HOP "
              "coupling - a result riding the PERSON's age, "
              "three links up ({:+.3f}) - which a chain of two "
              "cannot reach".format(_s4), _s4 > 0.8)
        _frames4 = dict(
            (n, pd.read_csv(str(_i4 / (n + ".csv"))))
            for n in ("people", "visits", "orders", "results"))
        _f4 = detect(_frames4)
        check("...and the chain really is three links deep, so "
              "the recursion has somewhere to go",
              len(_f4["links"]) == 3)
        _one = MT.with_inherited(_frames4, _f4, "orders", hops=1)
        _deep = MT.with_inherited(_frames4, _f4, "orders",
                                  hops=MT.VIA_HOPS)
        check("ONE hop puts the parent's columns on `orders` and "
              "NOT the grandparent's - which is why the three-hop "
              "coupling was unreachable rather than weakened",
              any(c.startswith(MT.VIA) for c in _one.columns)
              and not any(">" in c for c in _one.columns))
        check("...while the recursive call carries the "
              "grandparent's column down, named by its PATH so "
              "the run's own report can be read aloud: {}"
              .format([c for c in _deep.columns
                       if ">" in c][:1]),
              any(c.startswith(MT.VIA) and ">" in c
                  for c in _deep.columns))
        _o4a = Path(_td4) / "on"
        _rc4 = subprocess.run(
            [sys.executable, "-m", "synthkit.cli", "relate",
             str(_i4 / "people.csv"), str(_i4 / "visits.csv"),
             str(_i4 / "orders.csv"), str(_i4 / "results.csv"),
             "--out", str(_o4a), "--seed", "3"],
            cwd=_rt, capture_output=True, text=True)
        _out4 = _rc4.stdout + _rc4.stderr
        check("`relate` runs on a four-table chain and FINDS the "
              "three-hop coupling, naming the path it came "
              "through", _rc4.returncode == 0
              and "person_id__age" in _out4)
        _g4 = _hop3(str(_o4a))
        check("...and it LANDS across three links: {:+.3f} "
              "against a source {:+.3f}, measured off disk, "
              "where one-level inheritance gave +0.010"
              .format(_g4, _s4), abs(_g4 - _s4) < 0.15)
        _o4b = Path(_td4) / "off"
        subprocess.run(
            [sys.executable, "-m", "synthkit.cli", "relate",
             str(_i4 / "people.csv"), str(_i4 / "visits.csv"),
             str(_i4 / "orders.csv"), str(_i4 / "results.csv"),
             "--out", str(_o4b), "--seed", "3", "--no-couple"],
            cwd=_rt, capture_output=True, text=True)
        _n4b = _hop3(str(_o4b))
        check("...and the control arm destroys it ({:+.3f}), so "
              "three hops landing is the enforcement and not the "
              "chain preserving it by accident".format(_n4b),
              abs(_n4b) < 0.2)
        _leak4 = []
        for _f in ("people.csv", "visits.csv", "orders.csv",
                   "results.csv"):
            _leak4 += [c for c in
                       pd.read_csv(str(_o4a / _f),
                                   nrows=1).columns
                       if c.startswith(MT.VIA)]
        check("...and no `__via__` column reaches a written file "
              "at any depth", not _leak4)
        # A CYCLE MUST BE REFUSED, not merely truncated by the
        # depth bound - the `_seen` guard is what does that, and
        # a bound alone would walk a loop until it ran out.
        class _L(object):
            def __init__(self, c, col, p, pk):
                self.child, self.column = c, col
                self.parent, self.parent_key = p, pk
                self.match, self.orphans = 1.0, 0
        _cyc = {"links": [_L("a", "bkey", "b", "bkey"),
                          _L("b", "akey", "a", "akey")],
                "tables": {}}
        _fa = pd.DataFrame({"akey": ["1", "2", "3"],
                            "bkey": ["1", "2", "3"],
                            "v": [1.0, 2.0, 3.0]})
        _cf = {"a": _fa.copy(), "b": _fa.copy()}
        check("a CYCLE in the link graph terminates rather than "
              "looping - the depth bound would truncate it, and "
              "the visited-set guard refuses it",
              MT.with_inherited(_cf, _cyc, "a",
                                hops=MT.VIA_HOPS) is not None)

    print()
    # ---- THE SET IS GRADED, NOT JUST GENERATED
    #
    # `relate` reported referential integrity and the
    # cross-table couplings and called NO gate at all - so an
    # operator got linked tables with no answer to "is each
    # table faithful?", while `gate.assess` sat there able to
    # answer it from a fidelity record this command never wrote.
    # Every single-table path produces one. The
    # capability-wired-to-nothing fault at the verdict level.
    _rg = np.random.default_rng(3)
    _npat = 220
    _per = pd.DataFrame({
        "person_id": ["P{:03d}".format(i)
                      for i in range(_npat)],
        "age": _rg.normal(55, 13, _npat).round(1)})
    # EACH TABLE NEEDS A WITHIN-TABLE PAIR or the gate refuses
    # it, and rightly: the first fixture here had columns
    # correlated only through the PARENT's age, which is not in
    # the child at all, so every pair came out near 0.17 and
    # the blueprint carried no relationships. A fixture must
    # contain the thing the check is about.
    _per["bmi"] = (22 + 0.09 * (_per["age"] - 55)
                   + _rg.normal(0, 1.1, _npat)).round(1)
    _vrows = []
    for _, _r in _per.iterrows():
        for _v in range(int(_rg.integers(2, 6))):
            _sv = float(_rg.normal(
                120 + 0.4 * (_r["age"] - 55), 9))
            _vrows.append({
                "visit_id": "V{:05d}".format(len(_vrows)),
                "person_id": _r["person_id"],
                "sys": round(_sv, 1),
                "dia": round(0.62 * _sv
                             + _rg.normal(0, 3.2), 1),
                "los": round(max(1.0, _rg.normal(4, 1.2)), 1)})
    _vis = pd.DataFrame(_vrows)
    with tempfile.TemporaryDirectory() as _gtd:
        _pp = os.path.join(_gtd, "person.csv")
        _vv = os.path.join(_gtd, "visit.csv")
        _outd = os.path.join(_gtd, "set")
        _per.to_csv(_pp, index=False)
        _vis.to_csv(_vv, index=False)
        _rr = subprocess.run(
            [sys.executable, "-m", "synthkit.cli", "relate",
             _pp, _vv, "--out", _outd],
            capture_output=True, text=True, cwd=str(ROOT))
        _files = sorted(os.listdir(_outd)) \
            if os.path.isdir(_outd) else []
        _doc = json.load(io.open(os.path.join(
            _outd, "relate.json"))) \
            if "relate.json" in _files else {}
        # ...and a set where every GRADED table PASSES while
        # one is ungraded. That pairing is what makes the next
        # check able to fail: with a graded table that also
        # fails, excluding the ungraded one changes nothing and
        # the mutation is invisible. `visit` is the table that
        # reads MET above, so it is the parent here, and the
        # child is two columns with nothing between them -
        # which reaches "this run related no pairs, so the gate
        # cannot be read - that is a finding in itself, not a
        # pass".
        _thin = pd.DataFrame({
            "thing_id": ["T{:04d}".format(i)
                         for i in range(240)],
            "visit_id": [_vis["visit_id"].iloc[i % len(_vis)]
                         for i in range(240)],
            "label": ["a", "b"] * 120})
        _tt = os.path.join(_gtd, "thing.csv")
        _outd2 = os.path.join(_gtd, "set2")
        _thin.to_csv(_tt, index=False)
        _rr2 = subprocess.run(
            [sys.executable, "-m", "synthkit.cli", "relate",
             _vv, _tt, "--out", _outd2],
            capture_output=True, text=True, cwd=str(ROOT))
        _doc2 = json.load(io.open(os.path.join(
            _outd2, "relate.json"))) \
            if os.path.exists(os.path.join(
                _outd2, "relate.json")) else {}

    check("`relate` GRADES each table now, writing a fidelity "
          "record per table ({}) and printing a per-table "
          "verdict - it reported referential integrity and "
          "couplings and called NO gate at all, so an operator "
          "got linked tables with no answer to whether any of "
          "them was faithful"
          .format(", ".join(f for f in _files
                            if f.endswith("_fidelity.json"))),
          _rr.returncode == 0
          and "person_fidelity.json" in _files
          and "visit_fidelity.json" in _files
          and "per-table fidelity" in _rr.stdout)
    check("...and the SET's verdict is the WORST of its tables "
          "({}), because a linked release is read as one thing "
          "and a set whose weakest table fails is not a set "
          "that passed"
          .format(_doc.get("set_verdict_met")),
          _doc.get("set_verdict_met") is not None
          and "WORST OF ITS TABLES" in _rr.stdout
          and len(_doc.get("per_table_verdict") or {}) == 2)
    check("...and each per-table verdict carries its criteria, "
          "so a reader sees WHICH one failed rather than a bare "
          "MET or NOT MET",
          all(len(v.get("criteria") or []) >= 4
              for v in (_doc.get("per_table_verdict")
                        or {}).values()))

    check("a table the gate REFUSES is reported as NOT GRADED "
          "with the refusal's own words, rather than crashing "
          "the command - 'that is a finding in itself, not a "
          "pass' is the gate being right about a narrow table",
          _rr2.returncode == 0
          and "NOT GRADED" in _rr2.stdout
          and "finding in itself" in _rr2.stdout
          and "Traceback" not in _rr2.stderr)
    # AND THE RULE IS EXERCISED ON PLANTED INPUTS, because
    # reaching it through the CLI needs a set where every
    # GRADED table passes while one is ungraded - and which
    # column groups each table decides its verdict, so
    # engineering that fixture turned out to be luck. A
    # mutation dropping the ungraded half was invisible until
    # the rule became a function.
    from synthkit.multitable import set_verdict as _sv
    _ok = {"criteria": [{"ok": True}, {"ok": True}]}
    _bad = {"criteria": [{"ok": True}, {"ok": False}]}
    check("the SET verdict is a PURE FUNCTION over the graded "
          "and ungraded maps, exercised on planted inputs: "
          "all-met with none ungraded is {}, all-met with ONE "
          "ungraded is {}, one failing is {}, and nothing to "
          "judge is {} - because absent is not the same fact as "
          "failed"
          .format(_sv({"a": _ok, "b": _ok}, {}),
                  _sv({"a": _ok}, {"b": "no pairs"}),
                  _sv({"a": _ok, "b": _bad}, {}),
                  _sv({}, {})),
          _sv({"a": _ok, "b": _ok}, {}) is True
          and _sv({"a": _ok}, {"b": "no pairs"}) is False
          and _sv({"a": _ok, "b": _bad}, {}) is False
          and _sv({}, {}) is None
          and _sv({}, {"b": "no pairs"}) is False)
    check("...and ONE rule in ONE place serves both the printed "
          "verdict and the written one - computing it twice is "
          "how a privacy threshold came to be applied with one "
          "tail bound and reported with another",
          io.open(str(ROOT / "synthkit" / "cli.py"),
                  encoding="utf-8").read().count(
                      "_set_verdict(verdicts, ungraded)") == 2)

    check("...and an UNGRADED table cannot let the set read MET "
          "({} ungraded, set {}): taking the minimum over only "
          "the graded tables would let a table nobody measured "
          "pass by being absent from the list, which is the "
          "worst kind of clean"
          .format(sorted(_doc2.get("tables_not_graded") or {}),
                  _doc2.get("set_verdict_met")),
          bool(_doc2.get("tables_not_graded"))
          and _doc2.get("set_verdict_met") is False
          and "worst kind of clean" in _rr2.stdout)

    # ---- COLINEAR TARGETS ON ONE LINK --------------------------
    #
    # A CHAIN BUILDS COLINEAR PARENT COLUMNS BY CONSTRUCTION, and
    # that is what exposed the weights. On person -> visit ->
    # order -> result the order frame carries `q2`, plus `q1`
    # inherited one link up and `q0` two - correlated 0.89 and
    # 0.79 with each other - so one link's target vector is three
    # different numbers against three near-twins.
    #
    # The SVD's right singular vector is the TARGET direction,
    # not the SCORE WEIGHTS that reach it: achieved ~= lambda a b'
    # with `b = R v / sqrt(v' R v)`, so `v = R^-1 q` and setting
    # `v = q` is correct only when the columns are uncorrelated.
    # A plain weighted sum over near-twins correlates nearly
    # EQUALLY with all of them, so the achieved values collapsed
    # onto one number while `carried` read 1.00 - correctly,
    # because the direction IS reachable. The metric was right
    # and the weights were wrong.
    _ch = _chain_frames(4, 4, 300, 0)
    _cf = MT.detect(_ch)
    _cc = MT.cross_couplings(_ch, _cf)
    _rep3 = []
    _g3 = {k: v.copy() for k, v in _ch.items()}
    _o3 = MT.assign_keys(_ch_copy(_g3), _cf, seed=0,
                         couplings=_cc, report_into=_rep3)
    _multi = [r for r in _rep3 if len(r.get("pairs") or []) > 1]
    check("the chain fixture genuinely puts SEVERAL colinear "
          "targets on one link ({} such link(s)), which is the "
          "shape the weights are about - a fixture of "
          "independent couplings cannot reach it"
          .format(len(_multi)),
          len(_multi) >= 2)

    def _spread(key):
        out = []
        for r in _multi:
            v = [p[key] for p in r["pairs"]]
            out.append(max(v) - min(v))
        return out

    _ts, _as = _spread("target"), _spread("achieved")
    check("the ACHIEVED spread tracks the TARGET spread on every "
          "such link (targets {} against achieved {}): the "
          "defect was not a small miss, it was three different "
          "targets delivered as one number"
          .format(["{:.3f}".format(x) for x in _ts],
                  ["{:.3f}".format(x) for x in _as]),
          all(a >= 0.5 * t for t, a in zip(_ts, _as)))

    _worst = max(abs(p["target"] - p["achieved"])
                 for r in _multi for p in r["pairs"])
    check("...and no single pair on those links misses by more "
          "than {:.2f} (worst {:.4f}), where weighting by the "
          "target direction alone missed by 0.13"
          .format(0.06, _worst),
          _worst <= 0.06)

    _dir = [p for r in _multi for p in r["pairs"]
            if MT.VIA not in p["parent_column"]]
    _derr = max(abs(p["target"] - p["achieved"]) for p in _dir)
    check("the DIRECT coupling - the adjacency the schema itself "
          "declares, rather than one derived through it - lands "
          "within {:.2f} (worst {:.4f})".format(0.06, _derr),
          _derr <= 0.06)

    # AND IT ACTS ONLY WHERE ITS MECHANISM LIVES. With one
    # column there is no correlation matrix to whiten through,
    # so a single-coupling link must come out BIT-IDENTICAL -
    # otherwise this is a sampler change wearing a fix.
    _one = _chain_frames(2, 4, 300, 0)
    _of = MT.detect(_one)
    _oc = MT.cross_couplings(_one, _of)
    check("a link with ONE coupling has no colinearity to solve "
          "through, so the fixture offers exactly one there ({})"
          .format(len(_oc)),
          len(_oc) == 1)
    # TWO ARMS ON THE SAME MACHINE, NOT A RECORDED DIGEST.
    #
    # This was a pinned sha of the link's output, and the DATA
    # MACHINE failed it while running pandas 3.0.5, numpy 2.5.2
    # and scikit-learn 1.9.0 - the SAME libraries as here. The
    # only difference was Python 3.14.6 against 3.14.8. A digest
    # of a CSV of floats is not portable across a PATCH release,
    # let alone across stacks, and this project had already
    # recorded that lesson hours earlier for a digest in
    # `smoke_discover` - diagnosed as a class and then fixed in
    # only the one place it had bitten.
    #
    # The property is that `_whiten` is a NO-OP where there is one
    # column, so the honest test runs the SAME seed twice with the
    # whitening replaced by the identity and requires the two
    # outputs to be byte-identical. Both arms run here, now, with
    # whatever libraries are installed.
    _od = MT.assign_keys(_ch_copy(_one), _of, seed=0,
                         couplings=_oc)["visit"].to_csv(index=False)
    _real_whiten = MT._whiten
    try:
        MT._whiten = lambda cols_z, w: w
        _ob = MT.assign_keys(_ch_copy(_one), _of, seed=0,
                             couplings=_oc)["visit"].to_csv(
                                 index=False)
    finally:
        MT._whiten = _real_whiten
    check("...and its output is BYTE-IDENTICAL to the same seed "
          "with the whitening replaced by the identity, so the "
          "weights changed nothing where a single target gives "
          "them nothing to change",
          _od == _ob and len(_od) > 100)
    check("...and the whitening really is restored afterwards, so "
          "one check cannot leave a patched module behind for the "
          "next",
          MT._whiten is _real_whiten)
    # AND THE SAME SUBSTITUTION MUST MATTER WHERE IT HAS SOMETHING
    # TO DO - otherwise the identity above would pass on a
    # `_whiten` that did nothing anywhere.
    _mc = MT.cross_couplings(_ch, _cf)
    _wa = MT.assign_keys(_ch_copy(_ch), _cf, seed=0,
                         couplings=_mc)["result"].to_csv(index=False)
    try:
        MT._whiten = lambda cols_z, w: w
        _wb = MT.assign_keys(_ch_copy(_ch), _cf, seed=0,
                             couplings=_mc)["result"].to_csv(
                                 index=False)
    finally:
        MT._whiten = _real_whiten
    check("...while on a link with SEVERAL colinear targets the "
          "same substitution DOES change the output - so the "
          "identity above is a statement about that link and not "
          "about a function that does nothing",
          _wa != _wb)

    # ---- THE RIDGE, ON A SHAPE THAT REACHES IT -----------------
    _tw = _twin_chain()
    _tf = MT.detect(_tw)
    _tpar = MT.with_inherited(_tw, _tf, "visit", hops=3)
    _tn = [c for c in _tpar.columns
           if c == "q1" or c.startswith(MT.VIA)]
    _tcorr = (abs(float(np.corrcoef(
        _tpar[_tn[0]].astype(float),
        _tpar[_tn[1]].astype(float))[0, 1]))
        if len(_tn) == 2 else 0.0)
    check("the twin fixture genuinely puts NEAR-TWIN parents on "
          "one link ({} columns at |r| {:.4f}), which the "
          "ordinary chain's 0.89 cannot reach"
          .format(len(_tn), _tcorr),
          len(_tn) == 2 and _tcorr >= 0.99)

    _trep = []
    _tcc = MT.cross_couplings(_tw, _tf)
    MT.assign_keys(_ch_copy(_tw), _tf, seed=0, couplings=_tcc,
                   report_into=_trep)
    _tp = [p for r in _trep if len(r.get("pairs") or []) > 1
           for p in r["pairs"]]
    check("...and the coupling still LANDS there ({} pair(s), "
          "worst miss {:.4f}), which is the property that "
          "survived: a ridge was added for this shape and the "
          "sweep found it inert to four decimals at every "
          "colinearity up to exact, so it was removed"
          .format(len(_tp),
                  max((abs(p["target"] - p["achieved"])
                       for p in _tp), default=9.0)),
          bool(_tp)
          and max(abs(p["target"] - p["achieved"])
                  for p in _tp) <= 0.08)

    # ---- THE REACH BOUND IS A SETTING ---------------------------
    #
    # It was `hops: int = VIA_HOPS` in the signature, and a
    # default argument is evaluated ONCE at import - so the
    # module's own comment called the depth "a setting, not a
    # default" while reassigning `multitable.VIA_HOPS` changed
    # nothing, and the two call sites that omit the argument were
    # frozen at three forever. A measurement script printed
    # "detection ran at VIA_HOPS = 4" over a run that used three.
    # Asserted by OUTCOME - how many couplings detection finds -
    # not by reading the constant back, because reading it back
    # is what looked fine while nothing used it.
    _ch5 = _chain_frames(4, 3, 300, 0)
    _f5 = MT.detect(_ch5)
    _saved_hops = MT.VIA_HOPS
    try:
        _counts = []
        for _h in (0, 1, 2):
            MT.VIA_HOPS = _h
            _counts.append(len(MT.cross_couplings(_ch5, _f5)))
    finally:
        MT.VIA_HOPS = _saved_hops
    check("the reach bound REACHES the detection pass: couplings "
          "found at VIA_HOPS 0/1/2 are {} - strictly increasing, "
          "where a bound frozen in a default argument gives the "
          "same number three times".format(_counts),
          _counts[0] < _counts[1] < _counts[2])

    check("...and the bound is RESTORED, so one suite cannot "
          "leave a global that changes another's numbers",
          MT.VIA_HOPS == _saved_hops)

    # ---- depth <= hops + 1, WITH THE NO-COMPOSITION SHAPE ----
    # MT-5 measured four hops on a chain at 93% of source with
    # NOTHING detecting it, because each link's own enforcement
    # composes - so the deep detection looked free to leave
    # bounded. It is load-bearing on the other shape: an
    # intermediate table carrying no numeric to compose THROUGH.
    # `with_inherited` is called PARENT-side, so a bound of N
    # reaches N+1 links, and depth N+2 is LOST rather than
    # weakened. That LAW is pinned here rather than the bound's
    # current value, so raising the default cannot turn a check
    # red for being an improvement.
    _nm = ("p0", "p1", "p2", "p3", "p4", "p5")

    def _nocomp(depth, roots=260, per=2, plant=0.90, seed=0):
        """Only the ROOT and the LEAF carry a numeric."""
        _r = np.random.default_rng(seed)
        _fr, _keys, _prev = {}, {}, None
        for _i in range(depth + 1):
            _n2 = _nm[_i]
            _own = "{}_id".format(_n2)
            if _prev is None:
                _ids = ["R{:05d}".format(_j) for _j in range(roots)]
                _v = _r.normal(0, 1, roots)
                _fr[_n2] = pd.DataFrame({_own: _ids, "driver": _v})
                _keys[_n2] = (_own, _ids, _v)
                _prev = _n2
                continue
            _pk, _pids, _pv = _keys[_prev]
            _k = len(_pids) * per
            _cols = {_own: ["{}{:06d}".format(_n2, _j)
                            for _j in range(_k)],
                     _pk: np.repeat(_pids, per)}
            _carried = np.repeat(_pv, per)
            if _i == depth:
                _cols["value"] = (
                    plant * _carried
                    + np.sqrt(1 - plant ** 2) * _r.normal(0, 1, _k))
            _fr[_n2] = pd.DataFrame(_cols)
            _keys[_n2] = (_own, _cols[_own], _carried)
            _prev = _n2
        return _fr

    def _deep_rho(_fr, depth):
        _cur = _fr[_nm[depth]].copy()
        for _lvl in range(depth, 0, -1):
            _cur = _cur.merge(_fr[_nm[_lvl - 1]],
                              on="{}_id".format(_nm[_lvl - 1]),
                              suffixes=("", "_p{}".format(_lvl)))
        return float(pd.Series(_cur["value"]).rank().corr(
            pd.Series(_cur["driver"]).rank()))

    def _destroy(_fr, depth, seed=1):
        """Each table fitted ALONE: the marginal kept exactly and
        the cross-table structure gone, which is what independent
        per-table fitting produces. A within-table shuffle moves
        no marginal."""
        _r = np.random.default_rng(seed)
        _g = {_k2: _v.copy() for _k2, _v in _fr.items()}
        _leaf = _nm[depth]
        _g[_leaf]["value"] = _g[_leaf]["value"].to_numpy()[
            _r.permutation(len(_g[_leaf]))]
        return _g

    def _arm(depth, hops):
        _fr = _nocomp(depth)
        _found = detect(_fr)
        _n_links = len(_found.get("links") or [])
        _src = _deep_rho(_fr, depth)
        _gen = _destroy(_fr, depth)
        _ctl = _deep_rho(_gen, depth)
        MT.VIA_HOPS = hops
        _cps = cross_couplings(_fr, _found)
        _out = assign_keys(_gen, _found, seed=5, couplings=_cps)
        return (_n_links, _src, _ctl, len(_cps) if _cps else 0,
                _deep_rho(_out, depth))

    _l4, _s4, _c4, _n4, _g4 = _arm(4, 3)
    check("the no-composition chain is fully detected: {} of 4 "
          "link(s)".format(_l4), _l4 == 4)
    check("...and its coupling is DESTROYED by fitting each table "
          "alone (source {:+.4f} -> {:+.4f}), so a carried reading "
          "is the enforcement and not the draw".format(_s4, _c4),
          abs(_c4) < 0.05 and _s4 > 0.80)
    check("depth 4 at the shipped bound 3 is CARRIED ({} coupling"
          "(s), {:+.4f}), because with_inherited is called "
          "parent-side so a bound of 3 reaches 4 links"
          .format(_n4, _g4), _n4 >= 1 and _g4 > 0.80)

    _l5, _s5, _c5, _n5, _g5 = _arm(5, 3)
    check("the depth-5 chain is fully detected: {} of 5 link(s)"
          .format(_l5), _l5 == 5)
    check("depth 5 at bound 3 is LOST rather than weakened: {} "
          "coupling(s) and {:+.4f}, against a destroyed arm at "
          "{:+.4f}".format(_n5, _g5, _c5),
          _n5 == 0 and abs(_g5) < 0.10)

    _l5b, _s5b, _c5b, _n5b, _g5b = _arm(5, 4)
    check("...and ONE deeper bound CARRIES it ({} coupling(s), "
          "{:+.4f}), so the five-hop gap is a SETTING rather than "
          "a limit".format(_n5b, _g5b), _n5b >= 1 and _g5b > 0.80)
    check("...at a strength near the source's own ({:+.4f} "
          "against {:+.4f})".format(_g5b, _s5b),
          abs(_g5b - _s5b) < 0.15)

    # and a deeper bound is INERT where the schema is shallow -
    # measured on a star that HAS a real one-hop coupling, since
    # zero couplings at both bounds would be two arms agreeing
    # about nothing
    _r3 = np.random.default_rng(2)
    _par = pd.DataFrame({
        "person_id": ["P{:04d}".format(_i) for _i in range(380)],
        "age": _r3.normal(60, 12, 380)})
    _amap = dict(zip(_par["person_id"], _par["age"]))
    _star = {"person": _par}
    for _nmk in ("visits", "labs"):
        _pick = _r3.choice(_par["person_id"], 1100)
        _car = np.array([_amap[_q] for _q in _pick])
        _star[_nmk] = pd.DataFrame({
            "{}_id".format(_nmk): ["{}{:05d}".format(_nmk[0], _i)
                                   for _i in range(1100)],
            "person_id": _pick,
            "v": (0.9 * (_car - 60) / 12
                  + np.sqrt(1 - 0.81) * _r3.normal(0, 1, 1100))})
    _fs = detect(_star)

    def _keyset(hops):
        MT.VIA_HOPS = hops
        return sorted(
            (str(_c.get("child")), str(_c.get("parent")))
            for _c in (cross_couplings(_star, _fs) or []))

    _ks3, _ks4 = _keyset(3), _keyset(4)
    check("a shallow schema HAS {} coupling(s) to be identical "
          "about - zero at both bounds would be two arms agreeing "
          "about nothing".format(len(_ks3)), len(_ks3) >= 2)
    check("...and a deeper bound finds exactly the same ones, so "
          "raising it is inert where the mechanism is absent",
          _ks3 == _ks4)
    MT.VIA_HOPS = _saved_hops

    # ---- A WEAK COUPLING MUST NOT BE OVERSHOT
    # The assignment jitters the child's ranks and takes the
    # scale whose achieved correlation is closest to the target,
    # so the REACHABLE set of correlations is exactly what the
    # search can produce. The old grid stopped at a scale of 4.0,
    # which cannot reach a correlation below about +0.40 at all -
    # so every weaker target was overshot and the search reported
    # the closest it could get as if it had landed. Measured on a
    # visit/measurement shape, source against assigned:
    #     +0.1155 -> +0.4055      +0.2327 -> +0.4053
    #     +0.1426 -> +0.4055      +0.3678 -> +0.4046
    # about +0.405 WHATEVER the source was, against a
    # destroyed-coupling arm at +0.0137. An OVERSHOOT is the half
    # this project calls worse than a fade, because an invented
    # correlation reads as a finding - and the real OMOP read on
    # this project's own record puts that extract's surviving
    # cross-table pairs near the 0.1 floor, exactly the band the
    # grid could not reach.
    print()
    _rngw = np.random.default_rng(5)
    _nv = 2000
    _vis = pd.DataFrame({
        "visit_id": ["V%06d" % i for i in range(_nv)],
        "los_days": _rngw.gamma(2.0, 2.0, _nv).round(1)})
    _m = _nv * 4
    _pk = _rngw.integers(0, _nv, _m)
    _los = _vis["los_days"].to_numpy()[_pk]
    _lz = (_los - _los.mean()) / _los.std()
    for _want in (0.12, 0.25):
        _meas = pd.DataFrame({
            "measurement_id": ["M%07d" % i for i in range(_m)],
            "visit_id_fk": _vis["visit_id"].to_numpy()[_pk],
            "value_as_number": (
                _want * _lz + np.sqrt(1 - _want ** 2)
                * _rngw.normal(0, 1, _m)).round(3)})
        _sw = {"visit": _vis, "measurement": _meas}
        _fw = MT.detect(_sw)
        _cw = MT.cross_couplings(_sw, _fw)

        def _rho(fr):
            j = fr["measurement"].merge(
                fr["visit"], left_on="visit_id_fk",
                right_on="visit_id", suffixes=("", "_p"))
            return float(pd.Series(j["value_as_number"]).rank().corr(
                pd.Series(j["los_days"]).rank()))

        _rr = np.random.default_rng(99)
        _gw = {}
        for _nm, _f in _sw.items():
            _g = _f.copy()
            for _c in _g.columns:
                if _c.endswith("_id") or _c.endswith("_fk"):
                    continue
                _g[_c] = _g[_c].to_numpy()[_rr.permutation(len(_g))]
            _gw[_nm] = _g
        check("a weak coupling of about %.2f is DETECTED at all - "
              "without that this arm cannot fail" % _want,
              bool(_cw))
        _aw = MT.assign_keys({k: v.copy() for k, v in _gw.items()},
                             _fw, seed=5, couplings=_cw or None)
        _src_r, _got_r = _rho(_sw), _rho(_aw)
        check("and the assignment LANDS it rather than overshooting "
              "to the floor of its own search (%+.4f against a "
              "source %+.4f; the old grid read about +0.405 "
              "whatever the source was)" % (_got_r, _src_r),
              abs(_got_r - _src_r) < 0.06)
    # AND THE CONTROL: with no coupling in the source, the
    # assignment must not manufacture one. Without this arm a
    # pass that simply weakened everything would read as a fix.
    _meas0 = pd.DataFrame({
        "measurement_id": ["M%07d" % i for i in range(_m)],
        "visit_id_fk": _vis["visit_id"].to_numpy()[_pk],
        "value_as_number": _rngw.normal(0, 1, _m).round(3)})
    _s0 = {"visit": _vis, "measurement": _meas0}
    _f0 = MT.detect(_s0)
    _c0 = MT.cross_couplings(_s0, _f0)
    _r0 = np.random.default_rng(99)
    _g0 = {}
    for _nm, _f in _s0.items():
        _g = _f.copy()
        for _c in _g.columns:
            if _c.endswith("_id") or _c.endswith("_fk"):
                continue
            _g[_c] = _g[_c].to_numpy()[_r0.permutation(len(_g))]
        _g0[_nm] = _g
    _a0 = MT.assign_keys({k: v.copy() for k, v in _g0.items()},
                         _f0, seed=5, couplings=_c0 or None)
    _j0 = _a0["measurement"].merge(_a0["visit"],
                                   left_on="visit_id_fk",
                                   right_on="visit_id",
                                   suffixes=("", "_p"))
    _got0 = float(pd.Series(_j0["value_as_number"]).rank().corr(
        pd.Series(_j0["los_days"]).rank()))
    check("and with NO coupling in the source it manufactures "
          "none (%+.4f) - the control, without which a pass that "
          "weakened everything would read as a fix" % _got0,
          abs(_got0) < 0.05)
    check("the search's top scale reaches far enough to express a "
          "weak correlation at all - a grid whose floor is above "
          "the target cannot land it however many points it has "
          "(max %.0f)" % MT.ASSIGN_SCALE_MAX,
          MT.ASSIGN_SCALE_MAX >= 40.0)

    print()
    if FAIL:
        print("{} FAILED".format(FAIL))
        sys.exit(1)
    print("All {} checks passed.".format(PASS))


if __name__ == "__main__":
    main()
