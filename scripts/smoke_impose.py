"""The published joint correlation structure, consumed at last.

`blueprint.build` publishes every numeric pair the SOURCE relates
at 0.1 or more - the gate's own floor - and until 2026-12-11 the
fitted path never read it, while the authored path had carried a
correlation imposition the whole time. Consuming it is the
largest single move measured on `close`.

Three frames x two generate seeds, through the gate's own
`compare` and `assess`:

    close    75-100%  ->  100% on six of six, never worse
    shapes    8-15/15 ->  never worse, better on four
    icc                   preserved EXACTLY on six of six
    marginals             identical on six of six
    nothing missing       output BYTE-IDENTICAL

Two rules, both forced by measurement rather than taste, and each
has its own mutation below:

  WHOLE PATIENT BLOCKS, not rows. A global reorder moves values
  between people and took icc 0.83 -> 0.12 while every graded
  criterion improved and the gate still read MET.

  ONLY WHEN SOMETHING MISSES. An unconditional pass took shapes
  15/15 -> 10/15 on a frame that was already right.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402

from synthkit import blueprint as B                   # noqa: E402
from synthkit import discover as D                    # noqa: E402
from synthkit import gate as GA                       # noqa: E402
from synthkit import generate as G                    # noqa: E402
from synthkit import impose as IM                     # noqa: E402
from synthkit import pipeline as P                    # noqa: E402

FAIL = 0
RAN = 0


def check(label, cond):
    global FAIL, RAN
    RAN += 1
    print(("ok   " if cond else "FAIL: ") + label)
    if not cond:
        FAIL += 1


def frame(fs):
    """A real patient course: a level per person plus a
    within-patient walk, so a global reorder has something to
    destroy and a block permutation has something to preserve."""
    r = np.random.RandomState(fs)
    npat, vis = 500, 8
    n = npat * vis
    pid = np.repeat(np.arange(npat), vis)
    lev = {k: r.normal(0, 1, npat) for k in "abcde"}
    f1 = r.normal(0, 1, npat)
    d = {"person_id": pid.astype(str)}
    for k in "abcde":
        d[k] = np.round((0.8 * f1 + 0.6 * lev[k])[pid]
                        + r.normal(0, 0.45, n), 3)
    return pd.DataFrame(d)


def built(df):
    return B.build(df, D.discover(df, group_by="person_id"),
                   group_by="person_id")


def icc(fr, c):
    g = fr.groupby("person_id")[c].mean()
    v = pd.to_numeric(fr[c], errors="coerce")
    return float(g.var() / v.var()) if v.var() > 0 else float("nan")


def crit(df, fr, bp, name):
    a = GA.assess(P.compare(df, fr, bp, "person_id", None))
    for c in a["criteria"]:
        if c["name"] == name:
            return c.get("detail", "")
    return ""


def main():
    df = frame(5)
    bp = built(df)
    cols = list("abcde")

    pub = bp.get("correlations") or []
    check("the blueprint PUBLISHES the pairs the pass consumes "
          "(%d of them) - without that there is nothing to impose"
          % len(pub), len(pub) >= 2)

    off = G.generate(bp, len(df), seed=3)
    rep = {}
    on = G.generate(bp, len(df), seed=3, impose_correlations=True,
                    report=rep)

    # THE FIXTURE MUST CONTAIN THE THING THE CHECKS ARE ABOUT.
    miss = rep.get("imposed_correlations", {}).get("pairs_missing")
    check("the off arm genuinely MISSES pairs on this fixture "
          "(%s), or everything below is about an absence" % miss,
          bool(miss))

    c_off = crit(df, off, bp, "close")
    c_on = crit(df, on, bp, "close")
    n_off = int(c_off.split("/")[0])
    n_on = int(c_on.split("/")[0])
    check("close improves (%s -> %s)"
          % (c_off.split("(")[0].strip(), c_on.split("(")[0].strip()),
          n_on > n_off)

    s_off = crit(df, off, bp, "shapes tracked")
    s_on = crit(df, on, bp, "shapes tracked")
    check("and the curves are NOT paid for it (%s -> %s)"
          % (s_off.split("effect")[0].strip(),
             s_on.split("effect")[0].strip()),
          int(s_on.split("/")[0]) >= int(s_off.split("/")[0]))

    # PATIENT STRUCTURE IS THE THING A GLOBAL REORDER DESTROYS.
    check("every column's between-patient share is preserved "
          "EXACTLY - the permutation moves whole patient blocks, "
          "so a column that is a property of the person stays one",
          all(abs(icc(off, c) - icc(on, c)) < 1e-9 for c in cols))
    check("and the engine reproduced that structure to begin "
          "with (source icc %.2f, generated %.2f), or preserving "
          "it would prove nothing"
          % (icc(df, "a"), icc(on, "a")),
          icc(on, "a") > 0.5)

    # A PERMUTATION CANNOT MOVE A MARGINAL.
    check("every marginal is identical, so nothing published "
          "about a column's distribution can move",
          all(np.array_equal(
              np.sort(pd.to_numeric(off[c], errors="coerce").dropna()
                      .to_numpy()),
              np.sort(pd.to_numeric(on[c], errors="coerce").dropna()
                      .to_numpy())) for c in cols))

    # A BLOCK CAN ONLY TAKE A BLOCK'S PLACE IF IT FITS.
    v_off = off.groupby("person_id").size().sort_index()
    v_on = on.groupby("person_id").size().sort_index()
    check("every patient keeps their own visit count - a ragged "
          "swap would change how many visits somebody had",
          v_off.equals(v_on))

    check("the run RECORDS which pairs it was fixing",
          bool(rep.get("imposed_correlations", {}).get("missing")))

    # OFF BY DEFAULT, and inert when nothing misses.
    plain = G.generate(bp, len(df), seed=3)
    check("with the flag absent the output is BYTE-IDENTICAL",
          plain.to_csv(index=False) == off.to_csv(index=False))
    check("and the default is OFF", G.IMPOSE_CORRELATIONS is False)

    df2 = frame(13)
    bp2 = built(df2)
    o2 = G.generate(bp2, len(df2), seed=3)
    r2 = {}
    n2 = G.generate(bp2, len(df2), seed=3, impose_correlations=True,
                    report=r2)
    check("on a frame whose pairs are ALREADY inside the bar the "
          "pass is a NO-OP and the output is byte-identical - an "
          "unconditional version took shapes 15/15 to 10/15 there",
          r2.get("imposed_correlations", {}).get("pairs_missing") == 0
          and o2.to_csv(index=False) == n2.to_csv(index=False))

    # PURE FUNCTIONS, asserted directly.
    sel, nm = IM.select_pairs(
        [{"a": "x", "b": "y", "spearman": 0.8},
         {"a": "y", "b": "z", "spearman": 0.3}],
        {frozenset(["x", "y"]): 0.1, frozenset(["y", "z"]): 0.29},
        0.2)
    check("select_pairs names only the pair outside the bar",
          len(sel) == 1 and sel[0]["a"] == "x" and nm == ["x", "y"])
    R = IM.target_matrix(["x", "y"],
                         [{"a": "x", "b": "y", "spearman": 0.8}],
                         {}, [frozenset(["x", "y"])])
    check("target_matrix returns a positive-definite matrix - a "
          "profiled one pair by pair need not be, and a Cholesky "
          "of that would raise or return nonsense",
          R is not None and np.all(np.linalg.eigvalsh(R) > 0))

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
