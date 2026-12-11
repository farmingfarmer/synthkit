"""A copied column spends its arrangement on its own pairs.

WHY THIS EXISTS. `--revalue-copied` draws a copied column's
VALUES from its own published grid and places them at the ranks
the copy produced - so the multiset becomes right and the
ARRANGEMENT is still inherited from the column it was copied
from. The copy's pairs are therefore the SOURCE column's pairs,
restricted to the copy's rows.

On the real extract that costs the worst researcher-facing miss
on the file. Measured on gf_s11's own written file:

    pq ~ span_days              +0.1279 -> +0.3531
    pq ~ active_drug_count      +0.0383 -> +0.0647
    identity tightness pq ~ pc   0.4410 ->  0.0043
    multiset                              identical

+0.3531 is EXACTLY the ceiling those rows permit, so the drift
against a published +0.459 falls from 0.331 to 0.106 and the pair
crosses a 0.2 bar from a MISS to CLOSE.

THE RECORD PREVIOUSLY SAID THIS GAINS NOTHING, and that was
measured on a fixture using the SOURCE's own present rows - where
the copy's order is already right and the shipped revalue already
lands the published correlation. The fixture could not reach the
condition. This one plants the extract's shape instead: the
source's present rows ENRICHED in the parent, the generated mask
flat.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402

from synthkit import blueprint as B                   # noqa: E402
from synthkit import discover as D                    # noqa: E402
from synthkit import generate as G                    # noqa: E402

FAIL = 0
RAN = 0


def check(label, cond):
    global FAIL, RAN
    RAN += 1
    print(("ok   " if cond else "FAIL: ") + label)
    if not cond:
        FAIL += 1


def rho(a, b):
    a = pd.to_numeric(pd.Series(a), errors="coerce")
    b = pd.to_numeric(pd.Series(b), errors="coerce")
    m = a.notna() & b.notna()
    if int(m.sum()) < 20:
        return float("nan")
    return float(a[m].corr(b[m], method="spearman"))


def fixture():
    """The extract's two mask properties, planted.

    A COARSE parent - mostly one value, like `span_days` at
    98.38% zero - because that is what makes the reachable band
    narrow, and presence that rides it, because that is what
    makes the source's correlation on the present rows stronger
    than on all rows.

    Measured on this fixture against the extract it imitates:

        source enrichment      4.75x   extract 4.58x
        generated enrichment   0.99x   extract 1.01x

    WHAT IT DOES NOT REPRODUCE, named rather than implied. On the
    extract the inherited order lands only 36% of the ceiling its
    own rows permit; here it lands about 88%. The missing 52
    points there are the DENSE column's own relationship
    degrading in generation - the record measures it retaining
    71% - and nothing in this fixture forces that. So this suite
    exercises the MECHANISM and understates the GAIN, and the
    extract's own written file is where the size of it was
    measured.
    """
    r = np.random.RandomState(11)
    npat, vis = 600, 10
    n = npat * vis
    drv = np.zeros(n)
    nz = r.rand(n) > 0.95
    drv[nz] = r.randint(1, 30, nz.sum())
    dense = np.clip(
        np.round(0.8 * drv + r.poisson(2.0, n)).astype(int), 0, None)
    pk = np.where(drv > 0, 6.0, 1.0)
    keep = r.rand(n) < np.clip(0.22 * pk / pk.mean(), 0, 1)
    return pd.DataFrame({
        "person_id": np.repeat(np.arange(npat), vis).astype(str),
        "driver": drv,
        "dense": dense,
        "sparse": ["" if not k else str(int(v))
                   for k, v in zip(keep, dense)]})


def build(df):
    return B.build(df, D.discover(df, group_by="person_id"),
                   group_by="person_id")


def main():
    df = fixture()
    bp = build(df)

    cp = G._copy_partners(bp)
    check("the engine DETECTS the copy on this fixture - without "
          "it nothing below tests the pass ({})".format(cp),
          cp.get("sparse") == "dense")

    # THE FIXTURE MUST CONTAIN THE THING THE CHECKS ARE ABOUT.
    # A copy whose present rows are not enriched in the parent
    # gives the pass nothing to recover, and the suite would be
    # green while testing an absence.
    _nz = pd.to_numeric(df["driver"], errors="coerce") > 0
    _pr = pd.to_numeric(df["sparse"], errors="coerce").notna()
    _enr = float(_nz[_pr].mean() / max(float(_nz.mean()), 1e-9))
    check("the SOURCE's present rows are enriched in the parent "
          "(%.2fx, against 4.58x measured on the extract)" % _enr,
          _enr > 3.0)

    corr = {frozenset([o["a"], o["b"]]): o["spearman"]
            for o in (bp.get("correlations") or [])}
    tgt = corr.get(frozenset(["sparse", "driver"]))
    check("the blueprint PUBLISHES sparse ~ driver, which is what "
          "the pass aims at ({})".format(tgt), tgt is not None)

    kw = dict(seed=5, revalue_copied=True)
    off = G.generate(bp, len(df), **kw)
    rep_on = {}
    on = G.generate(bp, len(df), rearrange_copied=True,
                    report=rep_on, **kw)

    r_off = rho(off["sparse"], off["driver"])
    r_on = rho(on["sparse"], on["driver"])
    check("the pass moves the published pair toward its target "
          "(off %+.4f, on %+.4f, published %+.4f)"
          % (r_off, r_on, tgt or 0.0),
          abs((tgt or 0) - r_on) < abs((tgt or 0) - r_off))

    # A PERMUTATION CANNOT MOVE A MARGINAL. Asserted on the
    # written values rather than argued, because that is the
    # whole reason this pass is safe to offer at all.
    a = pd.to_numeric(off["sparse"], errors="coerce").dropna()
    b = pd.to_numeric(on["sparse"], errors="coerce").dropna()
    check("the column keeps its EXACT multiset, so no published "
          "marginal can move",
          np.array_equal(np.sort(a.to_numpy()), np.sort(b.to_numpy())))
    check("and its coverage is untouched - only rows it is "
          "already present on are rearranged",
          int(a.shape[0]) == int(b.shape[0]))

    # THE COST IS ASSERTED, not hidden. A flag whose price is not
    # measured by its own suite is a flag nobody can decide on.
    t_off = abs(rho(off["sparse"], off["dense"]))
    t_on = abs(rho(on["sparse"], on["dense"]))
    check("the identity to the column it was copied from is GIVEN "
          "UP, which is the trade (%.4f -> %.4f)" % (t_off, t_on),
          t_on < t_off - 0.2)

    ra = rep_on.get("rearranged_copied")
    check("the run RECORDS what it did, naming the column and the "
          "column it gave up", bool(ra) and ra[0]["column"] == "sparse"
          and ra[0]["identity_given_up"] == "dense")
    check("it states ASKED beside ACHIEVED, so a shortfall is not "
          "a bare number",
          bool(ra) and len(ra[0]["asked"]) == len(ra[0]["achieved"]))
    check("and it carries the per-partner band, so an ask that was "
          "never reachable reads as one",
          bool(ra) and ra[0].get("partner_bands") is not None)
    # THE BAND EARNS ITS PLACE HERE RATHER THAN ON PLANTED
    # INPUT. A coarse parent caps what any arrangement can reach,
    # so the published ask genuinely sits outside it on this
    # fixture and the pass lands the band edge - which without
    # the band would read as a sampler shortfall.
    _band = (ra[0].get("partner_bands") or [[None, None]])[0]
    _out = ra[0].get("asks_outside_partner_band")
    check("a coarse parent caps the ask, and the run SAYS so "
          "rather than reporting the shortfall as a miss "
          "(band %s, asked %s)" % (_band, ra[0]["asked"]),
          bool(_out) and _band[1] is not None
          and ra[0]["asked"][0] > _band[1])
    check("and the achieved value sits at that band edge, so the "
          "pass delivered the maximum those rows permit",
          abs(ra[0]["achieved"][0] - _band[1]) < 0.05)

    # THE TARGETS COME FROM THE PUBLISHED LIST, which is what
    # actually keeps the copy source out of them: `correlations`
    # is built from RELATIONSHIP parents and the copy is a
    # CONSTRAINT, so the pair is never published. The guard in
    # the engine is belt-and-braces and a mutation removing it
    # breaks nothing - measured, and said rather than implied.
    check("the copy pair is NOT published, which is why the pass "
          "never aims at it - the engine's own exclusion is "
          "belt-and-braces and cannot be exercised here",
          not any({o["a"], o["b"]} == {"sparse", "dense"}
                  for o in (bp.get("correlations") or [])))
    check("and every target the pass used IS a published pair",
          bool(ra) and all(
              any({o["a"], o["b"]} == {"sparse", par}
                  for o in (bp.get("correlations") or []))
              for par in ra[0]["partners"]))

    # OFF BY DEFAULT, asserted as a digest rather than argued.
    plain = G.generate(bp, len(df), **kw)
    check("with the flag absent the output is BYTE-IDENTICAL - the "
          "pass acts only where it is asked for",
          plain.to_csv(index=False) == off.to_csv(index=False))
    check("and the default is OFF", G.REARRANGE_COPIED is False)

    rep_off = {}
    G.generate(bp, len(df), report=rep_off, **kw)
    check("a run without it records NOTHING rather than an empty "
          "list - absent is not the same fact as did-nothing",
          "rearranged_copied" not in rep_off)

    print()
    if FAIL:
        print("%d of the checks failed." % FAIL)
        return 1
    print("All %d checks passed." % RAN)
    return 0


if __name__ == "__main__":
    if any(x in ("-h", "--help") for x in sys.argv[1:]):
        print(__doc__)
        sys.exit(0)
    sys.exit(main())
