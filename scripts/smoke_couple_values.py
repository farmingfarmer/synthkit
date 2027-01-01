"""The cross-table value coupling, and the ceiling it breaks.

GOAL 1 / M3 NAMED THIS GAP IN AS MANY WORDS: "a child's VALUES are
never re-drawn from its parent - only which parent it points at."
Beside it the record names the rank-one ceiling as arithmetic
rather than a gap to close: attaching a child row to a parent is
ONE choice per row, so every correlation across that link flows
through one decision and the reachable structure has rank one.

BOTH ARE TRUE AND THEY ARE ABOUT DIFFERENT THINGS. Rank one is a
property of the ASSIGNMENT. Once a child is attached its parent's
column is ON its row, so each child COLUMN can be permuted
against it independently - k columns give k degrees of freedom.

THE FIXTURE IS THE DIAGONAL SHAPE, which is the one the module
already REFUSES: two child columns riding DIFFERENT parent
columns is a rank-two target, so the joint assignment enforces one
pair and names the other unreachable. A fixture whose couplings
share a parent would be rank one, the assignment would land it,
and this suite would pass without exercising anything.

WHAT WOULD MAKE THIS WORTHLESS, and is checked rather than
assumed: landing the couplings at +1.000 instead of at their
source value, which manufactures a relationship this project
treats as worse than a missing one; and buying them by destroying
a WITHIN-child correlation, which is a trade rather than a gain.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402

from synthkit import multitable as MT                 # noqa: E402
from synthkit import rearrange as RA                  # noqa: E402

FAIL = 0
OK = 0


def check(label, cond):
    global FAIL, OK
    if cond:
        OK += 1
        print("ok   " + label)
    else:
        FAIL += 1
        print("FAIL: " + label)


def sp(a, b):
    return float(pd.Series(np.asarray(a)).rank().corr(
        pd.Series(np.asarray(b)).rank()))


def diagonal(n_par=500, seed=0, within=0.0, two=True, sign=1.0):
    """Two child columns riding DIFFERENT parent columns.

    `within` plants a correlation BETWEEN the child's own columns,
    so the suite can tell a pass that holds it from one that
    spends it.
    """
    rng = np.random.default_rng(seed)
    par = pd.DataFrame({
        "p_id": ["P%04d" % i for i in range(n_par)],
        "pa": rng.normal(0, 1, n_par),
    })
    if two:
        par["pb"] = rng.normal(0, 1, n_par)
    m = n_par * 3
    pick = rng.integers(0, n_par, m)
    shared = rng.normal(0, 1, m)
    kid = pd.DataFrame({
        "c_id": ["C%05d" % i for i in range(m)],
        "p_id_fk": par["p_id"].to_numpy()[pick],
        "va": sign * par["pa"].to_numpy()[pick] * 2.0
        + rng.normal(0, 0.35, m) + within * shared,
    })
    if two:
        kid["vb"] = (par["pb"].to_numpy()[pick] * 2.0
                     + rng.normal(0, 0.35, m) + within * shared)
    kid["spare"] = rng.normal(0, 1, m)
    return {"par": par, "kid": kid}


def shuffled(src, seed=99):
    """The generated arm: every column permuted WITHIN its table,
    so each table keeps its own marginals exactly and every
    cross-table structure is destroyed. Only the assignment or
    the value coupling can put it back."""
    rng = np.random.default_rng(seed)
    gen = {}
    for nm, f in src.items():
        g = f.copy()
        for c in g.columns:
            if c in ("p_id", "c_id", "p_id_fk"):
                continue
            g[c] = g[c].to_numpy()[rng.permutation(len(g))]
        gen[nm] = g
    return gen


def joined(fr):
    return fr["kid"].merge(fr["par"], left_on="p_id_fk",
                           right_on="p_id", suffixes=("", "_p"))


def digest(fr):
    h = hashlib.md5()
    for nm in sorted(fr):
        h.update(fr[nm].to_csv(index=False).encode())
    return h.hexdigest()[:16]


def arms(src, seed=5):
    found = MT.detect(src)
    cps = MT.cross_couplings(src, found)
    rep = []
    asg = MT.assign_keys({k: v.copy() for k, v in
                          shuffled(src).items()},
                         found, seed=seed, couplings=cps or None,
                         report_into=rep)
    vrep = []
    cv = MT.couple_values(src, {k: v.copy() for k, v in asg.items()},
                          found, cps, seed=seed, report_into=vrep)
    return found, cps, rep, asg, vrep, cv


# ---- the shared solve, which is the whole reason this is safe
print("-- one joint rearrangement, shared --")
rng = np.random.default_rng(0)
base = rng.normal(0, 1, 400)
part = rng.normal(0, 1, 400)
got = RA.arrange(base, [part], [0.65], np.random.default_rng(1))
check("arrange returns values and an arrangement",
      got is not None and len(got) == 2)
newv, taken = got
check("the column keeps its exact multiset - a permutation, so "
      "no published marginal can move",
      np.array_equal(np.sort(newv), np.sort(base)))
check("taken_from is a permutation of the rows",
      sorted(np.asarray(taken).tolist()) == list(range(400)))
check("taken_from UNDOES the rearrangement exactly, so the "
      "change is invertible from the record rather than in "
      "principle",
      np.allclose(base, newv[np.argsort(taken)]))
land = sp(newv, part)
check("it lands the ASKED correlation (%.4f against 0.65) rather "
      "than sorting to +1.000, which would manufacture a "
      "relationship" % land, 0.45 <= land <= 0.85)
check("a composed arrangement records the ROUND TRIP, not only "
      "the last step",
      RA.arrange(newv, [part], [0.2], np.random.default_rng(2),
                 prev=taken)[1] is not None)
check("the solve REFUSES rather than raising where it cannot be "
      "made - a column scrambled from a failed solve is worse "
      "than one left alone",
      RA.arrange(base[:5], [part[:5]], [0.5],
                 np.random.default_rng(3)) is None)

# ---- A COARSE PARTNER CAPS AN ASK THE JOINT BUDGET WAVES THROUGH
#
# `solve_weights` guards `b'Rb <= 1` - the asks needing more
# variance than one arrangement has. That bounds the SCORE, which
# is continuous. The CHILD is then sorted onto it, and its
# achieved correlation is bounded by the two columns' own TIE
# structures however well the score is weighted.
#
# MEASURED AT THE EXTRACT'S COORDINATES: `span_days` is 98.38%
# zero, so on a flat 19% mask about 1.7% of the copied column's
# present rows have a span that varies. Asked for the published
# +0.459 against it, the shipped solve reported reachable=True,
# scaled_by=1.0, no `why`, and delivered +0.2052 to +0.2241 on
# three seeds - within 0.001 of the ceiling every time. It was
# not failing; it was returning the maximum any arrangement can
# and calling it a landing.
print("-- a coarse partner caps the ask, and the solve says so --")
_N, _SZ = 10497, 0.9838


def _coarse(seed):
    r = np.random.default_rng(seed)
    sp = np.zeros(_N)
    nz = r.random(_N) > _SZ
    sp[nz] = r.integers(1, 41, nz.sum())
    return sp, np.round(r.gamma(2.0, 3.0, _N)).astype(float)


# THE CONTROL FIRST, because a band that is narrow on everything
# measures nothing. Ties must be the mechanism.
_cr = np.random.default_rng(3)
_clo, _chi = RA.partner_band(_cr.normal(0, 1, 2000),
                             _cr.normal(0, 1, 2000))
check("a CONTINUOUS partner bands at about [-1, +1] - ties bind "
      "nothing there, so the narrow band below is the tie "
      "structure and not the measure (%.3f to %.3f)"
      % (_clo, _chi), _clo <= -0.98 and _chi >= 0.98)

_sp, _ch = _coarse(11)
_blo, _bhi = RA.partner_band(_ch, _sp)
check("a partner that is %.2f%% one value bands far narrower "
      "(%.4f to %.4f)" % (100 * _SZ, _blo, _bhi),
      -0.35 < _blo < -0.10 and 0.10 < _bhi < 0.35)
check("and BOTH ends are computed - a tie structure does not "
      "bound the two directions equally, and the record has an "
      "asymmetric band elsewhere where only the floor was checked",
      abs(abs(_blo) - abs(_bhi)) > 1e-6)

_rep = {}
_nv, _ = RA.arrange(_ch, [_sp], [0.459],
                    np.random.default_rng(11), report=_rep)
_ach = sp(_nv, _sp)
check("the ask +0.459 is NAMED as outside the partner's own "
      "band rather than reported as landed",
      len(_rep.get("asks_outside_partner_band", [])) == 1)
check("and the achieved value sits at the BAND EDGE (%.4f against "
      "a band top of %.4f), so the solve was returning the "
      "maximum and mislabelling it" % (_ach, _bhi),
      abs(_ach - _bhi) < 0.01)
check("the band carries its own sentence, so a reader is not left "
      "to infer the cause from a number",
      "tie structures" in _rep.get("band_why", ""))
check("the JOINT budget keeps its old meaning - two different "
      "impossibilities with two different fixes, so the per-"
      "partner band does not overload `reachable`",
      _rep.get("reachable") is True and _rep.get("scaled_by") == 1.0)

# REPORTED EITHER WAY. A field written only on failure cannot be
# told from one nobody wrote.
_rep2 = {}
RA.arrange(_ch, [_sp], [0.15], np.random.default_rng(11),
           report=_rep2)
check("an ask INSIDE the band reports an EMPTY list rather than "
      "omitting the field - and the band itself is still stated",
      _rep2.get("asks_outside_partner_band") == []
      and len(_rep2.get("partner_bands", [])) == 1)
check("so the field does not fire on everything, which would make "
      "it say nothing",
      "band_why" not in _rep2)

# AN ASK BELOW THE FLOOR, which a hi-only band would miss.
_rep3 = {}
RA.arrange(_ch, [_sp], [-0.459], np.random.default_rng(11),
           report=_rep3)
check("an ask below the band FLOOR is caught too",
      len(_rep3.get("asks_outside_partner_band", [])) == 1)

# ---- AND THE BAND WAS COMPUTED IN THREE PLACES
#
# The pattern dials, the neural engine's poison dial and the
# shared solve each carried the same arithmetic - sort both for
# the ceiling, oppose them for the floor - written where the band
# was independently rediscovered. They AGREED exactly on four
# shapes including both asymmetric cases, which is how three
# copies stay invisible until somebody edits one. Extraction
# verified behaviour-preserving to the sixth decimal against the
# values the copies produced.
print("-- one band, three callers --")
sys.path.insert(0, str(ROOT / "scripts"))
import pattern_dials as _PD                           # noqa: E402

_bn = np.random.default_rng(9)
_bpar = np.zeros(4000)
_bnz = _bn.random(4000) > 0.95
_bpar[_bnz] = _bn.integers(1, 4, _bnz.sum())
_bch = np.round(_bn.gamma(2.0, 3.0, 4000)).astype(float)
_bfr = pd.DataFrame({"p": _bpar, "c": _bch})
_bbefore = _PD.reachable_band(_bfr, "c", "p")
check("the dials still band a coarse pair far inside [-1, +1] "
      "(%.4f to %.4f)" % _bbefore,
      _bbefore is not None and -0.9 < _bbefore[0] < 0
      and 0 < _bbefore[1] < 0.9)

# A TEXT CHECK CANNOT SEE A DEAD PATH. Swap the shared function
# and the caller must change its answer; a copy carrying its own
# arithmetic would be unaffected.
_real_band = RA.partner_band
RA.partner_band = lambda held, p: (-0.111, 0.222)
try:
    _brouted = _PD.reachable_band(_bfr, "c", "p")
finally:
    RA.partner_band = _real_band
check("the dials ROUTE through the shared band rather than "
      "carrying a copy - stubbing it changes their answer",
      _brouted == (-0.111, 0.222))
check("and restoring it restores the real reading",
      _PD.reachable_band(_bfr, "c", "p") == _bbefore)

_pd_txt = (ROOT / "scripts" / "pattern_dials.py").read_text(encoding="utf-8")
check("and the dials do not still hold the old inline expression",
      'pd.Series(bv[::-1])' not in _pd_txt)
_lc_txt = (ROOT / "scripts" / "latent_challenger.py").read_text(encoding="utf-8")
check("the poison dial calls the same one",
      "_RA.partner_band(" in _lc_txt)
check("and it does not still hold its own inline copy",
      "np.sort(_cv)[::-1]" not in _lc_txt)
src_txt = (ROOT / "scripts" / "repair_inversions.py").read_text(encoding="utf-8")
check("the inversion repair CALLS the shared solve rather than "
      "carrying its own copy - two halves that each decide what "
      "landing a set of rank correlations means is how they come "
      "to disagree",
      "_RA.arrange(" in src_txt)
check("and it does not still hold the old inline solve",
      "np.linalg.solve(R + 1e-3" not in src_txt)
mt_txt = (ROOT / "synthkit" / "multitable.py").read_text(encoding="utf-8")
check("the cross-table pass calls the same one",
      "_RA.arrange(" in mt_txt)

# A TEXT CHECK CANNOT SEE A DEAD PATH, which this project records
# repeatedly - so the sharing is also asserted by ROUTING: swap
# the shared function and BOTH callers must change their answer.
# A copy carrying its own arithmetic would be unaffected.
sys.path.insert(0, str(ROOT / "scripts"))
import repair_inversions as _RI                       # noqa: E402

_rng = np.random.default_rng(5)
_n = 400
_drv = _rng.normal(0, 1, _n)
_rsrc = pd.DataFrame({"drv": _drv,
                      "kid": _drv * 1.5 + _rng.normal(0, 0.4, _n)})
_rgen = _rsrc.copy()
_rgen["kid"] = _rgen["kid"].to_numpy()[_rng.permutation(_n)]
_before, _ = _RI.repair(_rsrc, _rgen, [("kid", "drv")], seed=3)
_real = RA.arrange


def _stub(child, partners, rhos, rng, **kw):
    got = _real(child, partners, rhos, rng, **kw)
    if got is None:
        return None
    vals, taken = got
    return vals[::-1].copy(), taken


RA.arrange = _stub
try:
    _after, _ = _RI.repair(_rsrc, _rgen, [("kid", "drv")], seed=3)
    _mt_src = diagonal(within=1.2)
    _f = MT.detect(_mt_src)
    _c = MT.cross_couplings(_mt_src, _f)
    _a = MT.assign_keys({k: v.copy() for k, v in
                         shuffled(_mt_src).items()},
                        _f, seed=5, couplings=_c or None)
    _stubbed = MT.couple_values(
        _mt_src, {k: v.copy() for k, v in _a.items()}, _f, _c,
        seed=5)
finally:
    RA.arrange = _real
check("swapping the shared solve CHANGES the repair's output, so "
      "it genuinely routes through it rather than merely naming "
      "it",
      not _before["kid"].equals(_after["kid"]))
_honest = MT.couple_values(
    _mt_src, {k: v.copy() for k, v in _a.items()}, _f, _c, seed=5)
check("and changes the cross-table pass's output too - one "
      "function, both callers, asserted by routing rather than "
      "by a text match",
      not _stubbed["kid"]["va"].equals(_honest["kid"]["va"]))

# ---- the ceiling, reproduced
print("")
print("-- the rank-one ceiling the assignment cannot pass --")
src = diagonal(within=1.2)
found, cps, rep, asg, vrep, cv = arms(src)
js, ja, jc = joined(src), joined(asg), joined(cv)
check("the fixture publishes TWO couplings on one link, so the "
      "target is rank two", len(cps) == 2)
refused = [r for r in rep if r.get("joint") is False]
check("the assignment REFUSES it and names the unreachable pair - "
      "without this the fixture is not exercising the ceiling at "
      "all", len(refused) == 1 and refused[0].get("not_reachable"))
s_va, s_vb = sp(js["va"], js["pa"]), sp(js["vb"], js["pb"])
a_va, a_vb = sp(ja["va"], ja["pa"]), sp(ja["vb"], ja["pb"])
c_va, c_vb = sp(jc["va"], jc["pa"]), sp(jc["vb"], jc["pb"])
check("source relates both pairs (%+.3f, %+.3f)" % (s_va, s_vb),
      abs(s_va) > 0.5 and abs(s_vb) > 0.5)
check("the assignment lands ONE and loses the other "
      "(%+.4f, %+.4f)" % (a_va, a_vb),
      min(abs(a_va), abs(a_vb)) < 0.2
      and max(abs(a_va), abs(a_vb)) > 0.5)
check("the value coupling lands BOTH (%+.4f, %+.4f)"
      % (c_va, c_vb), abs(c_va) > 0.5 and abs(c_vb) > 0.5)
check("and lands them NEAR SOURCE rather than at +1.000 - an "
      "overshoot manufactures a relationship, which this project "
      "calls worse than a missing one",
      abs(c_va - s_va) < 0.12 and abs(c_vb - s_vb) < 0.12)
check("every report says what it asked and what it landed, so a "
      "pass that stops landing is visible from the run",
      all(("target" in r and "after" in r) for r in vrep
          if r.get("acted")))

# ---- the defect that nearly shipped
print("")
print("-- a column's couplings share ONE solve --")
# A 400-parent fixture throws up a THIRD coupling - a spurious
# `va ~ pb` at rho just over the 0.1 floor - and that is the shape
# that exposed it: grouping per (child, PARENT COLUMN) re-ranks
# `va` once per coupling and each pass throws away the last, so
# `va ~ pa` landed +0.983 and came out +0.005 in the written file.
# The fixture is pinned at 400 because the 500-parent one does not
# produce the third coupling and cannot exercise this at all.
multi = diagonal(n_par=400, within=0.0)
fm = MT.detect(multi)
cpm = MT.cross_couplings(multi, fm)
per_col = {}
for c in cpm:
    per_col.setdefault(c["child_column"], []).append(c)
check("the fixture gives one child column SEVERAL couplings "
      "(%s) - without that this arm cannot fail"
      % {k: len(v) for k, v in per_col.items()},
      max(len(v) for v in per_col.values()) >= 2)
asgm = MT.assign_keys({k: v.copy() for k, v in
                       shuffled(multi).items()},
                      fm, seed=5, couplings=cpm)
vm = []
cvm = MT.couple_values(multi, {k: v.copy() for k, v in asgm.items()},
                       fm, cpm, seed=5, report_into=vm)
jm = joined(cvm)
gaps = [(abs(sp(jm[c["child_column"]], jm[c["parent_column"]])
             - float(c["rho"])), "%s~%s" % (c["child_column"],
                                            c["parent_column"]))
        for c in cpm]
gaps.sort(reverse=True)
check("EVERY coupling lands, not just the last one re-ranked "
      "(worst gap %.4f on %s)" % (gaps[0][0], gaps[0][1]),
      gaps[0][0] < 0.12)
check("and the report NAMES the couplings solved together, so a "
      "reader can see why they do not overwrite one another",
      any(r.get("with") for r in vm if r.get("acted")))

# ---- parents before children
print("")
print("-- a chain is walked parent-first --")
# `assign_keys` had to become topological and the record says
# why. The same applies here for a different reason: re-ranking a
# MIDDLE table's values changes what its own child INHERITS, so a
# leaf coupled before its parent was re-ranked is coupled against
# values that no longer exist. The fixture names the tables so
# ALPHABETICAL is the wrong order - the leaf sorts before its
# parent - which is the only arrangement where the fault shows.


def chain(n=400, seed=0):
    r = np.random.default_rng(seed)
    root = pd.DataFrame({"root_id": ["R%04d" % i for i in range(n)],
                         "rv": r.normal(0, 1, n)})
    m = n * 3
    pk = r.integers(0, n, m)
    mid = pd.DataFrame({
        "zzz_mid_id": ["M%05d" % i for i in range(m)],
        "root_id_fk": root["root_id"].to_numpy()[pk],
        "mv": root["rv"].to_numpy()[pk] * 2.0 + r.normal(0, 0.3, m)})
    k = m * 2
    pk2 = r.integers(0, m, k)
    leaf = pd.DataFrame({
        "aaa_leaf_id": ["L%06d" % i for i in range(k)],
        "zzz_mid_id_fk": mid["zzz_mid_id"].to_numpy()[pk2],
        "lv": mid["mv"].to_numpy()[pk2] * 1.5 + r.normal(0, 0.3, k)})
    return {"root": root, "zzz_mid": mid, "aaa_leaf": leaf}


def leafmid(fr):
    j = fr["aaa_leaf"].merge(fr["zzz_mid"], left_on="zzz_mid_id_fk",
                             right_on="zzz_mid_id",
                             suffixes=("", "_p"))
    return sp(j["lv"], j["mv"])


_ch = chain()
_cf = MT.detect(_ch)
_cc2 = MT.cross_couplings(_ch, _cf)
check("the chain's leaf table sorts BEFORE its parent, so "
      "alphabetical order is the wrong one here - without that "
      "this arm cannot fail",
      sorted({c["child"] for c in _cc2})[0] == "aaa_leaf")
check("and the chain publishes a coupling on BOTH levels",
      len({c["child"] for c in _cc2}) >= 2)
_cg = {}
_r9 = np.random.default_rng(99)
for _nm, _f in _ch.items():
    _g = _f.copy()
    for _c in _g.columns:
        if _c.endswith("_id") or _c.endswith("_fk"):
            continue
        _g[_c] = _g[_c].to_numpy()[_r9.permutation(len(_g))]
    _cg[_nm] = _g
_ca = MT.assign_keys({k: v.copy() for k, v in _cg.items()}, _cf,
                     seed=5, couplings=_cc2 or None)
_crep = []
_cv2 = MT.couple_values(_ch, {k: v.copy() for k, v in _ca.items()},
                        _cf, _cc2, seed=5, report_into=_crep)
_src_lm = leafmid(_ch)
_fin_lm = leafmid(_cv2)
check("the leaf's coupling lands near source on the FINISHED set "
      "(%+.4f against %+.4f) - walked child-first it reads "
      "+0.9688, worse than the assignment's own +0.9963"
      % (_fin_lm, _src_lm), abs(_fin_lm - _src_lm) < 0.02)
# THE BAR IS 0.02 BECAUSE A LOOSER ONE CANNOT SEPARATE THE
# MECHANISM FROM ITS ABSENCE. Walked parent-first the gap is
# 0.0008; walked child-first it is 0.0258, and at 0.05 both pass -
# which would make this row decoration for the fault it is named
# after. This fixture's couplings are strong enough that the
# damage is small in absolute terms, so the bar has to be tight
# enough to see it.
_lrep = [r for r in _crep if r.get("acted")
         and r["child"] == "aaa_leaf"
         and r["parent_column"] == "mv"]
check("and its REPORTED landing agrees with what the finished "
      "set holds - a report taken before the parent moved is "
      "stale as well as wrong",
      bool(_lrep) and abs(_lrep[0]["after"] - _fin_lm) < 0.02)
_order = [(r["child"], r["child_column"]) for r in _crep]
check("the parent table is acted on BEFORE the child",
      _order and _order[0][0] == "zzz_mid")

# ---- the ridge, which the docstring claims is immaterial
print("")
print("-- the ridge is immaterial except on near-twins --")
# A COMMENT ASSERTING A BEHAVIOUR NOBODY CHECKED IS WORSE THAN NO
# COMMENT, because it retires the question. The module's docstring
# carries the record's ridge finding, which was measured for a
# DIFFERENT call site, so it is measured here for this function.
# Achieved against the first of two partners, 6 seeds a cell,
# asking +0.70/+0.30:
#       partner |r|   ridge 0   ridge 1e-3   ridge 1e-1
#          0.00        0.7073     0.7066       0.6403
#          0.60        0.7077     0.7069       0.6360
#          0.95        0.5854     0.5903       0.5507
#          0.999       0.1035     0.1701       0.4741
#          0.99999     0.0834     0.5002       0.4718
#          1.00000        nan     0.4965       0.4718
# So 1e-3 is immaterial to within 0.001 where the partners are
# not twins, LOAD-BEARING at 0.99999 where the unridged solve
# collapses to 0.08, and the only one that works at all on an
# exact duplicate. And 1e-1 costs real accuracy at the ordinary
# end, so the value is a measured choice rather than a round
# number.


def _two(rho, ridge, sd):
    r = np.random.default_rng(20 + sd)
    n = 3000
    p1 = r.normal(0, 1, n)
    p2 = (p1.copy() if rho >= 1.0 else
          rho * p1 + np.sqrt(max(1 - rho ** 2, 0)) * r.normal(0, 1, n))
    col = r.normal(0, 1, n)
    out = RA.arrange(col, [p1, p2], [0.7, 0.3],
                     np.random.default_rng(80 + sd), ridge=ridge)
    return sp(out[0], p1) if out else float("nan")


_ord0 = float(np.mean([_two(0.6, 0.0, i) for i in range(4)]))
_ord3 = float(np.mean([_two(0.6, 1e-3, i) for i in range(4)]))
check("at an ordinary partner correlation the ridge changes "
      "nothing (%.4f against %.4f) - so it is not quietly doing "
      "the work everywhere" % (_ord0, _ord3),
      abs(_ord0 - _ord3) < 0.01)
_tw0 = [_two(0.99999, 0.0, i) for i in range(4)]
_tw3 = [_two(0.99999, 1e-3, i) for i in range(4)]
_m0 = float(np.nanmean(_tw0))
_m3 = float(np.nanmean(_tw3))
check("on near-twins it is LOAD-BEARING - unridged %.4f against "
      "ridged %.4f, so removing it would collapse the one case "
      "it exists for" % (_m0, _m3), _m3 - _m0 > 0.2)
_dup3 = [_two(1.0, 1e-3, i) for i in range(3)]
check("and on an EXACT duplicate the ridged solve still returns "
      "an arrangement rather than refusing",
      all(v == v for v in _dup3))
_hi = float(np.mean([_two(0.6, 1e-1, i) for i in range(4)]))
check("a far larger ridge COSTS accuracy at the ordinary end "
      "(%.4f against %.4f), so 1e-3 is a measured choice rather "
      "than a round number" % (_hi, _ord3), _ord3 - _hi > 0.03)

# ---- an impossible ask is not a shortfall
print("")
print("-- an unreachable ask is NAMED, not quietly scaled --")
# Two opposed targets against partners that are themselves
# correlated can need MORE THAN ONE UNIT OF VARIANCE, and one
# arrangement has one. The solve takes the closest reachable
# direction and scales EVERY target by the same factor, which
# reads as a uniform shortfall rather than as an impossible ask.
# Measured: two partners correlated at 0.6, asking +0.70 and
# -0.40, needs 1.48 units and lands +0.585/-0.287. This project
# already names an ask outside the reachable band for the pattern
# dials and for a set token; the shared solve was the one place
# that scaled back in silence.
_r = np.random.default_rng(7)
_n = 4000
_p1 = _r.normal(0, 1, _n)
_p2 = 0.6 * _p1 + np.sqrt(0.64) * _r.normal(0, 1, _n)
_col = _r.normal(0, 1, _n)
_ok, _bad = {}, {}
RA.arrange(_col, [_p1, _p2], [0.8, 0.2],
           np.random.default_rng(1), report=_ok)
RA.arrange(_col, [_p1, _p2], [0.7, -0.4],
           np.random.default_rng(1), report=_bad)
check("a reachable ask reports REACHABLE and is not scaled "
      "(needs %.3f units)" % _ok["variance_asked"],
      _ok["reachable"] is True and _ok["scaled_by"] == 1.0)
check("an impossible one reports NOT reachable with the variance "
      "it asked for (%.2f units) and the factor every target is "
      "scaled by (%.3f)"
      % (_bad["variance_asked"], _bad["scaled_by"]),
      _bad["reachable"] is False
      and _bad["variance_asked"] > 1.0
      and 0.0 < _bad["scaled_by"] < 1.0)
check("and it says WHY in words, because a reader handed a "
      "shortfall with no reason looks for it in the sampler",
      "not jointly reachable" in (_bad.get("why") or ""))
check("the reported factor PREDICTS the landing - %.3f against "
      "an asked +0.700"
      % (0.7 * _bad["scaled_by"]),
      abs(sp(RA.arrange(_col, [_p1, _p2], [0.7, -0.4],
                        np.random.default_rng(1))[0], _p1)
          - 0.7 * _bad["scaled_by"]) < 0.05)
check("reachability is reported either way, so a field that "
      "appears only on failure cannot be mistaken for one "
      "nobody wrote",
      "reachable" in _ok and "reachable" in _bad)
_rtxt = (ROOT / "scripts" / "repair_inversions.py").read_text(encoding="utf-8")
check("and the inversion repair surfaces it too - the recorded "
      "dial that asked -0.40 and landed -0.176 was not a "
      "shortfall, it needed 3.31 units of variance",
      "not jointly reachable" in _rtxt)

# ---- the trade that would make it not worth having
print("")
print("-- the within-child structure is held, not spent --")
w_src = sp(src["kid"]["va"], src["kid"]["vb"])
w_asg = sp(asg["kid"]["va"], asg["kid"]["vb"])
w_cv = sp(cv["kid"]["va"], cv["kid"]["vb"])
check("the fixture plants a within-child correlation (%+.4f) - "
      "without one this arm cannot fail" % w_src, abs(w_src) > 0.1)
check("some column joins the solve as a HELD partner, so the "
      "cross-table coupling is not bought by spending a "
      "within-table one",
      any(r.get("held") for r in vrep))
check("and the within-child correlation comes out no further "
      "from source than the assignment left it "
      "(src %+.4f, assignment %+.4f, coupled %+.4f)"
      % (w_src, w_asg, w_cv),
      abs(w_cv - w_src) <= abs(w_asg - w_src) + 0.02)

# ---- what must not move
print("")
print("-- what the pass must not touch --")
for col in ("va", "vb"):
    check("%s keeps the exact multiset generation produced" % col,
          np.array_equal(np.sort(asg["kid"][col].to_numpy()),
                         np.sort(cv["kid"][col].to_numpy())))
check("a column with no coupling is untouched - the pass acts "
      "only where its mechanism lives",
      asg["kid"]["spare"].equals(cv["kid"]["spare"]))
check("the KEYS are not touched at all, so the referential "
      "integrity the assignment built cannot move",
      asg["kid"]["p_id_fk"].equals(cv["kid"]["p_id_fk"]))
check("the parent table is untouched",
      asg["par"].equals(cv["par"]))

# ---- the ordinary case, which is the arm that decides
print("")
print("-- one coupling per link: rank one, already landed --")
one = diagonal(two=True)
f1 = MT.detect(one)
cps1 = [c for c in MT.cross_couplings(one, f1)
        if c["child_column"] == "va"]
check("exactly one coupling in this arm", len(cps1) == 1)
rep1 = []
asg1 = MT.assign_keys({k: v.copy() for k, v in shuffled(one).items()},
                      f1, seed=5, couplings=cps1, report_into=rep1)
cv1 = MT.couple_values(one, {k: v.copy() for k, v in asg1.items()},
                       f1, cps1, seed=5)
s1 = sp(joined(one)["va"], joined(one)["pa"])
a1 = sp(joined(asg1)["va"], joined(asg1)["pa"])
c1 = sp(joined(cv1)["va"], joined(cv1)["pa"])
check("the assignment already lands it (%+.4f against a source "
      "%+.4f)" % (a1, s1), abs(a1 - s1) < 0.1)
check("and the pass does not COST anything there (%+.4f) - a fix "
      "that helps the hard case and degrades the ordinary one is "
      "a trade, and the ordinary shape is what most schemas are"
      % c1, abs(c1 - s1) <= abs(a1 - s1) + 0.03)

# ---- the sign
print("")
print("-- a negative coupling keeps its sign --")
neg = diagonal(two=False, sign=-1.0)
fn = MT.detect(neg)
cpn = MT.cross_couplings(neg, fn)
asgn = MT.assign_keys({k: v.copy() for k, v in shuffled(neg).items()},
                      fn, seed=5, couplings=cpn)
cvn = MT.couple_values(neg, {k: v.copy() for k, v in asgn.items()},
                       fn, cpn, seed=5)
sn = sp(joined(neg)["va"], joined(neg)["pa"])
cn = sp(joined(cvn)["va"], joined(cvn)["pa"])
check("the source coupling is negative (%+.4f)" % sn, sn < -0.5)
check("and the output keeps that sign (%+.4f) - a generated "
      "relationship with the opposite sign to its source is the "
      "one verdict this project calls an absolute stop" % cn,
      cn < -0.5)

# ---- inertness
print("")
print("-- inert where there is nothing to couple --")
flat = diagonal(two=False)
ff = MT.detect(flat)
asgf = MT.assign_keys({k: v.copy() for k, v in shuffled(flat).items()},
                      ff, seed=5, couplings=[])
d0 = digest(asgf)
cvf = MT.couple_values(flat, {k: v.copy() for k, v in asgf.items()},
                       ff, [], seed=5)
check("with no coupling detected the set is BYTE-IDENTICAL "
      "(%s) - the change acts only where its mechanism lives, "
      "asserted as a digest rather than argued" % d0,
      d0 == digest(cvf))

# ---- the operator path
print("")
print("-- through the real CLI, on files on disk --")
import subprocess                                     # noqa: E402
import tempfile                                       # noqa: E402

with tempfile.TemporaryDirectory() as td:
    tdp = Path(td)
    s2 = diagonal(n_par=400, within=0.0)
    s2["par"].to_csv(tdp / "par.csv", index=False)
    s2["kid"].to_csv(tdp / "kid.csv", index=False)
    code = ("import sys; sys.argv=['synthkit','relate',%r,%r,"
            "'--out',%r,'--seed','11','--couple-values']; "
            "from synthkit.cli import main; sys.exit(main())"
            % (str(tdp / "par.csv"), str(tdp / "kid.csv"),
               str(tdp / "out")))
    r = subprocess.run([sys.executable, "-c", code],
                       capture_output=True, text=True, cwd=str(ROOT),
                       timeout=900)
    txt = r.stdout + r.stderr
    check("the run completes (exit %d)" % r.returncode,
          r.returncode == 0)
    check("the flag is reachable from the CLI and the pass "
          "reports what it did", "values coupled" in txt)
    check("it states asked beside landed, so a reader is not "
          "handed a bare number", "asked" in txt and "landed" in txt)
    check("it says the marginals are untouched, because a pass "
          "that moves values has to say what it did not move",
          "marginals are untouched" in txt)
    kw = tdp / "out" / "kid.csv"
    check("the child table is written", kw.exists())
    if kw.exists():
        w = pd.read_csv(kw)
        p = pd.read_csv(tdp / "out" / "par.csv")
        jw = w.merge(p, left_on="p_id_fk", right_on="p_id",
                     suffixes=("", "_p"))
        g_va, g_vb = sp(jw["va"], jw["pa"]), sp(jw["vb"], jw["pb"])
        check("BOTH couplings are in the WRITTEN file (%+.4f, "
              "%+.4f) - measured through the reader and the "
              "writer, which are in the suspect path"
              % (g_va, g_vb), abs(g_va) > 0.5 and abs(g_vb) > 0.5)
        check("and no orphan was created",
              bool(w["p_id_fk"].isin(p["p_id"]).all()))
        # THE INHERITED COLUMN IS SCAFFOLDING FOR THE SOLVE AND
        # MUST NOT TRAVEL. `with_inherited` materialises a
        # `__via__` column onto the child's rows so the parent's
        # value is there to re-rank against; this project does
        # not put a column in somebody's file that they did not
        # give you, which it records for the `__has__` indicators
        # and for an invented `visit_number`. Asserted on the
        # WRITTEN file because this is a new path to it.
        _leak = [c for c in w.columns if "__via__" in c] + \
                [c for c in p.columns if "__via__" in c]
        check("no inherited scaffolding column reaches the "
              "written files (%s)"
              % (", ".join(_leak) if _leak else "none"),
              not _leak)
    rj = tdp / "out" / "relate.json"
    check("relate.json is written", rj.exists())
    if rj.exists():
        import json as _json
        rec = _json.loads(rj.read_text(encoding="utf-8"))
        check("the value coupling TRAVELS with the set rather "
              "than only printing to a terminal - a diagnostic "
              "nobody can read off the artifact is not readable "
              "at all",
              rec.get("values_coupled") is True
              and bool(rec.get("value_coupling_report")))
        check("and each recorded entry carries asked, before, "
              "after and whether the ask was reachable",
              all(set(("target", "before", "after", "reachable"))
                  <= set(e) for e in rec["value_coupling_report"]
                  if e.get("acted")))

# ---- absent is not inert
print("")
print("-- asking for the pass with nothing to couple SAYS SO --")
with tempfile.TemporaryDirectory() as td:
    tdp = Path(td)
    rng2 = np.random.default_rng(3)
    # two tables with a link and NO numeric the child could
    # couple to, so the pass has no target at all
    pa = pd.DataFrame({"p_id": ["P%03d" % i for i in range(300)],
                       "tag": rng2.choice(list("abcdef"), 300)})
    kd = pd.DataFrame({
        "c_id": ["C%04d" % i for i in range(900)],
        "p_id_fk": pa["p_id"].to_numpy()[rng2.integers(0, 300, 900)],
        "note": rng2.choice(list("xyz"), 900)})
    pa.to_csv(tdp / "par.csv", index=False)
    kd.to_csv(tdp / "kid.csv", index=False)
    code = ("import sys; sys.argv=['synthkit','relate',%r,%r,"
            "'--out',%r,'--seed','3','--couple-values']; "
            "from synthkit.cli import main; sys.exit(main())"
            % (str(tdp / "par.csv"), str(tdp / "kid.csv"),
               str(tdp / "out")))
    r2 = subprocess.run([sys.executable, "-c", code],
                        capture_output=True, text=True,
                        cwd=str(ROOT), timeout=900)
    t2 = r2.stdout + r2.stderr
    check("it prints NOTHING TO COUPLE rather than silently "
          "showing no section - a reader cannot tell a schema "
          "with no couplings from a pass that failed to run",
          "NOTHING TO COUPLE" in t2)

print("")
if FAIL:
    print("%d of %d checks failed." % (FAIL, OK + FAIL))
    sys.exit(1)
print("All %d checks passed." % OK)
