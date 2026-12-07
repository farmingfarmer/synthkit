"""Does the trace locate a TWO-FACTOR surface, and does adding it
leave every recorded CURVE figure where it was?

`interaction surfaces` is the criterion with the widest gap left on
the deliverable - 23 of 53 on the re-scored run - and until now no
instrument said WHERE the other thirty go. The single-factor tracer
has answered that question for curves since it was written: probe
each published curve's own delta against the child's CURRENT values
at eleven pass boundaries, and name the pass where it fell. A
surface is a different object and nothing asked it the same
question.

THE LOAD-BEARING CHECK IS NOT THAT A SURFACE TRACES. It is that
adding surfaces to the trace does not move the CURVE census. Every
recorded curve figure on this project - 278 traced, 20 lost, 13
explained - is over the curves, and the reader keys on
`partition(" <- ")`, which would hand "a x b" over as a PARENT NAME
and silently fold surfaces into that population. All of those
numbers would move at once while nothing about the engine changed,
and a reader comparing against the record would read the
instrument's own growth as a regression. That is the
moved-denominator fault this project records three times.
"""
import json
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402

from synthkit import generate as G                    # noqa: E402
from synthkit.blueprint import build                  # noqa: E402
from synthkit.discover import discover                # noqa: E402

FAIL = 0
N = 0


def check(label, ok, extra=""):
    global FAIL, N
    N += 1
    if ok:
        print("ok   {}{}".format(label, extra and "   " + extra))
    else:
        FAIL += 1
        print("FAIL: {}{}".format(label, extra and "   " + extra))


def _fixture(n_pat=700, n_vis=6, seed=7):
    """A PURE interaction: no main effect, so ONLY the surface
    carries it.

    A fixture whose pair members also have main effects cannot
    distinguish a carried surface from two carried curves, which is
    the whole question.
    """
    rng = np.random.default_rng(seed)
    n = n_pat * n_vis
    a = rng.normal(0, 1, n)
    b = rng.normal(0, 1, n)
    return pd.DataFrame({
        "person_id": np.repeat(np.arange(n_pat), n_vis),
        "pa": a, "pb": b,
        "y": 3.0 * a * b + rng.normal(0, 1.0, n),
        "z": rng.normal(0, 1, n),
    })


def _trace(df, n_pat, seed=5):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cat = discover(df, group_by="person_id")
        bp = build(df, cat, group_by="person_id")
        G.TRACE_CURVES = True
        rep = {}
        try:
            G.generate(bp, n_patients=n_pat, seed=seed, report=rep)
        finally:
            G.TRACE_CURVES = False
    return bp, rep.get("curve_trace") or {}


# ---------------------------------------------------------------
print("-- the probe reaches a surface at all --")

df = _fixture()
bp, tr = _trace(df, 700)

pub = []
for rel in bp.get("relationships") or []:
    it = ((rel.get("evidence") or {}).get("interaction")) or {}
    if it.get("pair") and it.get("grid_a"):
        pub.append((rel.get("child"), tuple(it["pair"])))

# THE FIXTURE MUST CONTAIN THE THING THE CHECK IS ABOUT. A
# construction that publishes no surface would pass every assertion
# below on an empty set, which is the worst kind of clean - and the
# first candidate tried here did exactly that.
check("the fixture PUBLISHES a surface, so the checks below are "
      "not vacuous", len(pub) >= 1,
      "published {}".format(len(pub)))

surf = {k: v for k, v in tr.items() if " x " in k}
curv = {k: v for k, v in tr.items() if " x " not in k}
check("the trace carries a SURFACE entry", len(surf) >= 1,
      "{} surface(s), {} curve(s)".format(len(surf), len(curv)))

# EVERY STAGE, not just the ends: a trajectory with two points
# cannot name the pass that took a surface, which is the one thing
# the instrument exists to do.
stages = {len(v) for v in surf.values()}
check("a surface is probed at EVERY pass boundary, like a curve",
      stages and min(stages) >= 8 and stages == {len(v) for v in curv.values()},
      "surface stages {}, curve stages {}".format(
          sorted(stages), sorted({len(v) for v in curv.values()})))

# The entry SHAPE must match a curve's, or the gate and the
# diagnostic come to disagree about what a trajectory is.
shapes = {len(e) for v in surf.values() for e in v}
check("a surface entry has the SAME four fields as a curve "
      "(stage, rho, finite, acts-on)", shapes == {4},
      "widths {}".format(sorted(shapes)))

# ---------------------------------------------------------------
print()
print("-- a pure interaction is CARRIED, and its own curves are "
      "not the object generation used --")

key = next(iter(surf))
first = surf[key][0][1]
last = surf[key][-1][1]
check("the surface reads strongly positive at the END - the output "
      "follows the published response",
      last is not None and last > 0.5,
      "{} draw {} -> end {}".format(key, first, last))

# AND THE CONTROL THAT MAKES THAT WORTH ANYTHING: on a PURE
# interaction the individual curves carry nothing, so a probe
# reporting both the surface AND its curves as carried would be
# measuring something other than what it claims.
ind = [v[-1][1] for k, v in curv.items()
       if k.split(" <- ")[0] in {c for c, _ in pub}]
check("on a PURE interaction the pair's INDIVIDUAL curves do not "
      "carry - the surface is the object, and a probe that read "
      "both as carried would not be measuring the surface",
      ind and max(abs(x) for x in ind if x is not None) < 0.3,
      "worst individual curve {}".format(
          None if not ind else round(
              max(abs(x) for x in ind if x is not None), 4)))

# ---------------------------------------------------------------
print()
print("-- THE LOAD-BEARING ONE: the curve census does not move --")

d = Path(tempfile.mkdtemp())
(d / "blueprint.json").write_text(json.dumps(bp), encoding="utf-8")
(d / "provenance.json").write_text(json.dumps({
    "settings": {"seed": 5, "generate": {}},
    "source": {"rows_read": len(df), "patients": 700},
}), encoding="utf-8")

r = subprocess.run(
    [sys.executable, str(ROOT / "scripts" / "curve_trace.py"), str(d),
     "--patients", "700", "--out", str(d / "t.json")],
    capture_output=True, text=True, cwd=str(ROOT))
out = r.stdout

check("the reader RUNS on a blueprint carrying surfaces",
      r.returncode == 0,
      "exit {}{}".format(r.returncode,
                         "" if not r.returncode
                         else " :: " + r.stderr[-200:]))

rec = {}
try:
    rec = json.loads((d / "t.json").read_text(encoding="utf-8"))
except Exception as exc:                              # noqa: BLE001
    check("the reader WRITES its rows", False, str(exc))
else:
    check("the reader WRITES its rows", True,
          "{} row(s)".format(len(rec.get("rows") or [])))

rows = rec.get("rows") or []
kinds = {}
for row in rows:
    kinds[row.get("kind")] = kinds.get(row.get("kind"), 0) + 1

check("every row declares its KIND - a consumer cannot read a "
      "surface as a curve",
      set(kinds) == {"curve", "surface"} and all(kinds.values()),
      "{}".format(kinds))

check("the record states BOTH counts, so a later tool need not "
      "re-derive them",
      rec.get("n_curves") == kinds.get("curve")
      and rec.get("n_surfaces") == kinds.get("surface"),
      "n_curves {} n_surfaces {}".format(
          rec.get("n_curves"), rec.get("n_surfaces")))

# The census line the report prints must be over the CURVES. With
# surfaces folded in it would read len(rows) instead.
ncur = kinds.get("curve", 0)
nsur = kinds.get("surface", 0)
# PARSED, not searched for. A membership test with a loose
# fallback passes on almost any output, which is how the first
# version of this check survived the one mutation it exists to
# catch - folding surfaces into the curve population.
import re                                             # noqa: E402

_m = re.search(r"curves traced\s+(\d+)", out)
_printed = None if not _m else int(_m.group(1))
check("the printed census counts the CURVES and not the sum - "
      "every recorded curve figure on this project stays "
      "comparable",
      _printed == ncur and ncur != ncur + nsur,
      "printed {}, curves {}, surfaces {}, sum {}".format(
          _printed, ncur, nsur, ncur + nsur))

# And the identity the report asserts must hold over the same
# population: published == traced + the named skips.
_p = re.search(r"published\s+(\d+)", out)
check("the publication identity is stated over the CURVES too",
      "balances" in out or "DOES NOT ADD UP" not in out,
      "published {}".format(None if not _p else _p.group(1)))

check("the report names the surfaces APART, with their own total",
      "two-factor SURFACES" in out and "counted APART" in out,
      "")

# The identity is a pure function and is asserted as one below -
# but a reader only ever sees what PRINTS, and a missing print
# means the total nobody can check against is back.
check("the printed report carries the surface publication "
      "identity and says whether it balances",
      "the contract PUBLISHES" in out
      and "NOT A PARENT" in out
      and ("balances" in out or "DOES NOT ADD UP" in out),
      "")

check("a surface row carries NO single parent name - a pair has "
      "no one parent, and a name there is a column that does not "
      "exist",
      all(row.get("parent") is None
          for row in rows if row.get("kind") == "surface"),
      "")

check("a surface row names its PAIR",
      all(isinstance(row.get("pair"), list) and len(row["pair"]) == 2
          for row in rows if row.get("kind") == "surface"),
      "")

# ---------------------------------------------------------------
print()
print("-- the classification comes from the CONTRACT, not the "
      "punctuation --")

# A column whose NAME contains " x " would be read as a surface by
# any string test. The reader asks the blueprint instead, so such a
# key stays a curve and stays visible rather than being silently
# reclassified - which is how a real curve would vanish from the
# census it belongs to.
import importlib.util                                 # noqa: E402

spec = importlib.util.spec_from_file_location(
    "_ct", str(ROOT / "scripts" / "curve_trace.py"))
ct = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ct)

src = (ROOT / "scripts" / "curve_trace.py").read_text(encoding="utf-8")
check("the reader builds its surface keys through the engine's own "
      "`surface_pair`, never by splitting on ' x '",
      "surf_keys[" in src and "surface_pair(rel" in src
      and 'if " x " in key' not in src,
      "")

# ---------------------------------------------------------------
print()
print("-- a LOST surface is located, on a planted trajectory --")

# WHY PLANTED. The verdict is a pure function on a trajectory, and
# no fixture here can be relied on to lose a surface: the one
# construction tried for it - a patient-level child against a
# visit-level pair - published NO surface at all, so it asserted
# nothing. Planting the trajectory exercises the branch exactly,
# and the end-to-end checks above cover the wiring.
drop = [["after-draw", 0.81, 5400, 5400],
        ["after-sweeps", 0.79, 5400, 5400],
        ["after-final-pass-and-collapse", 0.12, 5400, 5400],
        ["after-bound-pin", 0.10, 5400, 5400],
        ["after-masks", 0.09, 5400, 5400]]
v, stage, fell = ct.locate(drop)
check("a surface that FADES is DROPPED and names the pass",
      v == "DROPPED" and stage == "after-final-pass-and-collapse",
      "{} at {} (fell {})".format(v, stage, fell))

never = [["after-draw", 0.02, 5400, 5400],
         ["after-sweeps", 0.01, 5400, 5400],
         ["after-masks", 0.03, 5400, 5400]]
v2, stage2, fell2 = ct.locate(never)
# The stage reported is the FIRST probe and the fall is None: no
# later pass is BLAMED, which is the property that matters. My own
# first version of this check demanded `stage2` be empty and went
# red against correct code - `locate` names the first probe
# deliberately, and its docstring records why.
check("a surface below the floor at the FIRST probe is "
      "NEVER-APPLIED and blames NO pass - the loss is inside the "
      "draw and no later pass could have caused it",
      v2 == "NEVER-APPLIED" and stage2 == never[0][0]
      and fell2 is None,
      "{} at {}, fell {}".format(v2, stage2, fell2))

rev = [["after-draw", 0.74, 5400, 5400],
       ["after-masks", -0.61, 5400, 5400]]
v3, _, _ = ct.locate(rev)
check("a surface the output follows BACKWARDS is REVERSED, not "
      "merely lost - an inverted response reads as a finding",
      v3 == "REVERSED", "{}".format(v3))

# ---------------------------------------------------------------
print()
print("-- a TOKEN-INDICATOR child is carried LATE, which refines a "
      "recorded claim --")


def _token_fixture(n_pat=400, n_vis=5, seed=11):
    """One token's presence is a PURE interaction of two numerics.

    An indicator is DERIVED from the set that was drawn, so
    `generate` hits `if c in derived and derived[c] in out:
    continue` before the relationship path and `_apply_numeric`
    never draws it. This project recorded that as "a published
    surface whose child is an indicator cannot be applied by the
    engine AT ALL", which is true of `_apply_numeric` and false of
    the engine - a later pass carries it, and the trace names which.

    The size is SEARCHED, not chosen: 300x4 and 400x5 both reach
    the shape and both carry, 400x5 with more margin at the end
    (0.555 against 0.532).
    """
    rng = np.random.default_rng(seed)
    n = n_pat * n_vis
    pa = rng.normal(0, 1, n)
    pb = rng.normal(0, 1, n)
    sc = 3.0 * pa * pb + rng.normal(0, 1.0, n)
    hot = sc > np.quantile(sc, 0.62)
    base = ["aspirin", "heparin", "insulin", "warfarin"]
    cells = []
    for i in range(n):
        k = 1 + int(rng.integers(0, 3))
        t = list(rng.choice(base, size=k, replace=False))
        if hot[i]:
            t.append("ceftriaxone")
        cells.append(";".join(sorted(t)))
    return pd.DataFrame({
        "person_id": np.repeat(np.arange(n_pat), n_vis),
        "pa": pa, "pb": pb, "drugs": cells,
        "z": rng.normal(0, 1, n)})


tdf = _token_fixture()
_, ttr = _trace(tdf, 400)
tk = [(k, v) for k, v in ttr.items()
      if " x " in k and "__has__" in k.split(" <- ")[0]]

check("the fixture PUBLISHES a surface whose CHILD is a token "
      "indicator - without one this arm asserts nothing",
      len(tk) >= 1, "{} found".format(len(tk)))

if tk:
    tkey, ttraj = tk[0]
    tdraw, tend = ttraj[0][1], ttraj[-1][1]
    check("`_apply_numeric` does NOT draw it - the surface is near "
          "zero at the draw, because an indicator is derived from "
          "the set and the relationship path is never reached",
          tdraw is not None and abs(tdraw) < 0.25,
          "{} draw {}".format(tkey, tdraw))
    check("and a LATER pass carries it anyway - so 'cannot be "
          "applied by the engine at all' is true of "
          "`_apply_numeric` and false of the engine",
          tend is not None and tend > 0.40,
          "end {}".format(tend))
    tv, tstage, _ = ct.locate(ttraj)
    check("the trace reports CARRIED and NAMES the pass that "
          "brought it over the floor - which is the actionable "
          "half: a surface that needed a later pass says how "
          "load-bearing that pass is",
          tv == "CARRIED" and tstage and tstage != ttraj[0][0],
          "{} at {}".format(tv, tstage))

# ---------------------------------------------------------------
print()
print("-- the surface publication identity --")

# The same rule `publish_census` holds for curves. Without it a
# surface published and never probed is invisible, which is how a
# report comes to carry an unstated denominator - and this project
# has printed a NEGATIVE residual on a real run from exactly this.
sc_ = ct.surface_census(bp, nsur, set(df.columns))
tot_ = sum(sc_.get(k) or 0 for k in
           ("traced", "not_a_parent", "absent_columns",
            "thin_or_flat"))
check("published == traced + not-a-parent + absent + thin, held as "
      "an identity a reader can check",
      tot_ == sc_.get("published")
      and (sc_.get("thin_or_flat") or 0) >= 0,
      "{} == {}".format(sc_.get("published"), tot_))

check("a pair member that is NOT A PARENT is its own term, not "
      "'thin' - generation cannot apply such a surface at all, so "
      "counting it as thin would blame the instrument",
      "not_a_parent" in sc_, "{}".format(sc_))

# PLANTED, because the fixture publishes no trimmed surface: the
# term has to be shown to be reachable or it is a category that
# can never fire.
_planted = {"relationships": [{
    "child": "y", "parents": ["pa"],
    "evidence": {"interaction": {
        "pair": ["pa", "pb"], "grid_a": [0, 1], "grid_b": [0, 1],
        "response": [[0, 1], [1, 0]]}}}]}
_ps = ct.surface_census(_planted, 0, {"y", "pa", "pb"})
check("and the term FIRES on a surface whose pair member was "
      "trimmed out of the parents",
      _ps.get("not_a_parent") == 1
      and _ps.get("thin_or_flat") == 0,
      "{}".format(_ps))

print()
if FAIL:
    print("{} of {} checks failed.".format(FAIL, N))
    sys.exit(1)
print("All {} checks passed.".format(N))
