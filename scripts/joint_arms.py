"""Paired arms on one fixture: the shipped default against
`--joint-residual`.

WHY A SEPARATE DRIVER. Both flags act only inside the refinement
sweep, so a generate-time flag cannot change the fit - which means
one discovery per seed serves every arm and the arms differ by ONE
FLAG BY CONSTRUCTION rather than by seed. `pair_fidelity_sweep`
arms on a git revision and cannot reach a flag; `smoke_joint` holds
the properties and does not measure the criteria.

WHAT EACH ARM IS.

    off        `_apply_numeric` orders a cyclic column by
               mean + systematic + shrink*noise, and `noise` is
               that column's own INDEPENDENT marginal draw - so a
               trimmed edge's dependence is DISCARDED, not weakened.
    residual   permutes that residual to follow a joint draw of the
               pairs `correlations` publishes. The curve still
               orders the column.

A THIRD ARM WAS MEASURED AND DELETED. `--joint-draw` replaced a
cyclic column's ordering OUTRIGHT with a draw from the published
joint, conditioned on the columns already drawn. Measured here,
two seeds, denominators unmoved, with the mechanism REACHING - 25
to 26 cyclic columns and 14 conditioning anchors, so this is not
an arm that failed to reach what it tested:

    seed  arm        shapes    surfaces    close
    11    off         33/42     18/19      27/32
    11    residual    32/42     16/19      29/32
    11    DRAW        15/42     14/19      14/32
    37    off         30/41     17/17      29/33
    37    residual    30/41     15/17      28/33
    37    DRAW        13/41     11/17      12/33

Less than half the curves and less than half the close pairs, on
both seeds. A rank correlation cannot BEND, so replacing the
ordering discards the published CURVE and `shapes tracked` grades
exactly that curve. The code is gone; the arm is not rebuilt
without new evidence.

THE GAIN IS SCALE-DEPENDENT, which is why the patient count is a
flag and not a constant. At 800 patients `--joint-residual` was
recorded moving shapes 44 -> 54, 45 -> 56 and 44 -> 56 across three
seeds. At 120 patients it reads 33 -> 32 and 30 -> 30 - flat, with
two surfaces lost on each seed and close +2 then -1. Same flag,
same fixture family, opposite reading: a result from this driver
carries its `--patients` or it carries nothing.

WHY `shapes` IS THE HEADLINE AND `close` THE PRICE. The curve
criterion is the one the engine fails worst on the real extract
and the one a restored cyclic dependence should move; `close` is
what a rearrangement inside a cycle can take away. Both are
printed with their DENOMINATOR, because a criterion whose
denominator moves is not a comparison - this project has drawn a
wrong conclusion from a moved denominator three times.

INVERTED is printed because it is the one criterion treated as an
absolute stop, and a fidelity gain that manufactures one is not a
gain at any size.
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

ARMS = (("off", {}),
        ("residual", {"joint_residual": True}))


def measure(df, bp, group_by, time_col, seed, kw):
    """One generation and one comparison, through the engine's own
    `generate` and the gate's own `compare`. Nothing is recomputed
    here: a second implementation is how a driver and a release
    verdict come to disagree."""
    import numpy as np
    from run_discovery import compare
    from synthkit.generate import generate

    rep = {}
    g = generate(bp, seed=seed, report=rep, **kw)
    fid = compare(df, g, bp, group_by, time_col)
    s = fid["summary"]
    # THE MARGINAL IS SAFE OR THE ARM IS NOT COMPARABLE. Both
    # passes are permutations of the pool the sweep places, so
    # every cyclic column must hold the identical multiset it
    # holds with the flag off. Asserted on the frame rather than
    # argued from the mechanism.
    return {
        "frame": g,
        "fired": bool(rep.get("joint_residual")),
        "permuted": list((rep.get("joint_residual")
                          or {}).get("columns") or []),
        "shapes_ok": s.get("shapes_ok"),
        "shapes_n": s.get("shapes_compared"),
        "surf_ok": s.get("surfaces_ok"),
        "surf_n": s.get("surfaces_compared"),
        "close": s.get("pairs_close"),
        "pairs": s.get("pairs"),
        "inverted": s.get("pairs_inverted"),
        "own_inv": s.get("pairs_own_inverted"),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", default="11,37,20260731")
    ap.add_argument("--patients", type=int, default=800)
    ap.add_argument("--tangled", type=int, default=8,
                    help="mutually-predicting columns in a ring, so "
                         "the discovered graph HAS cycles and edges "
                         "must be dropped to sample it - without "
                         "this neither flag has anything to act on "
                         "and all three arms are one arm")
    ap.add_argument("--max-visits", type=int, default=0)
    ap.add_argument("--group-by", default="person_id")
    a = ap.parse_args(argv)

    seeds = [int(x) for x in str(a.seeds).split(",") if x.strip()]
    if len(seeds) < 2:
        sys.exit("at least two seeds: a single seed cannot "
                 "distinguish a change from the draw, and this "
                 "project has recorded that error four times")

    import numpy as np
    import pandas as pd
    from synthkit import blueprint as B
    from synthkit.discover import discover
    from synthkit.temporal import detect_time_column

    rows = []
    with tempfile.TemporaryDirectory() as td:
        for seed in seeds:
            d = Path(td) / "s{}".format(seed)
            subprocess.run(
                [sys.executable, str(ROOT / "scripts" /
                                     "make_tidy_fixture.py"),
                 "-o", str(d), "--patients", str(a.patients),
                 "--tangled", str(a.tangled),
                 "--max-visits", str(a.max_visits),
                 "--seed", str(seed)],
                capture_output=True, cwd=str(ROOT))
            tidy = d / "tidy_visits_labeled.csv"
            if not tidy.exists():
                sys.exit("fixture generation failed for seed "
                         "{}".format(seed))
            df = pd.read_csv(tidy, encoding="utf-8-sig",
                             low_memory=False)
            tc, _tk, _ev = detect_time_column(
                df.to_dict("records"), a.group_by)
            # ONE DISCOVERY PER SEED. Both flags act only in the
            # refinement sweep, so the fit cannot differ and every
            # arm measures the SAME blueprint.
            cat = discover(df, group_by=a.group_by, seed=seed)
            bp = B.build(df, cat, group_by=a.group_by, time_col=tc)
            n_corr = len(bp.get("correlations") or [])
            print("seed {}  rows {}  cols {}  published pairs {}".format(
                seed, len(df), len(df.columns), n_corr))
            if n_corr < 2:
                sys.exit("this fixture publishes {} correlation "
                         "pair(s); the field is assembled FROM them, "
                         "so every arm would draw an identity field "
                         "and the run would be green about a "
                         "condition the fixture does not "
                         "contain".format(n_corr))
            got = {}
            for name, kw in ARMS:
                m = measure(df, bp, a.group_by, tc, seed, kw)
                got[name] = m
                print("  {:<9} shapes {:>3}/{:<3} surfaces {:>3}/{:<3} "
                      "close {:>3}/{:<3} INVERTED {:>2} own {:>2}"
                      "{}".format(
                          name, m["shapes_ok"], m["shapes_n"],
                          m["surf_ok"], m["surf_n"],
                          m["close"], m["pairs"],
                          m["inverted"], m["own_inv"],
                          "" if name == "off" or m["fired"]
                          else "   FLAG DID NOT FIRE"))
                sys.stdout.flush()
            # EVERY ARM MUST HOLD THE SAME MULTISET, column by
            # column. Both passes are permutations, so a moved
            # marginal means the arm is measuring something else.
            base = got["off"]["frame"]
            for name, _ in ARMS[1:]:
                g = got[name]["frame"]
                moved = [c for c in base.columns
                         if c in g.columns
                         and pd.api.types.is_numeric_dtype(base[c])
                         and not np.array_equal(
                             np.sort(np.asarray(base[c], dtype=float)),
                             np.sort(np.asarray(g[c], dtype=float)),
                             equal_nan=True)]
                perm = set(got[name]["permuted"])
                leak = [c for c in moved if c in perm]
                prop = [c for c in moved if c not in perm]
                print("  {:<9} multiset moved on a PERMUTED column: "
                      "{}   (propagated to {} child column(s): {})"
                      .format(name, leak if leak else "none",
                              len(prop), prop if prop else "none"))
            rows.append((seed, got))

    print()
    print("DENOMINATORS, which must not move between arms of one seed:")
    for seed, got in rows:
        ns = set((got[n]["shapes_n"], got[n]["surf_n"], got[n]["pairs"])
                 for n, _ in ARMS)
        print("  seed {:<9} {}".format(
            seed, "unmoved" if len(ns) == 1 else "MOVED {}".format(ns)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
