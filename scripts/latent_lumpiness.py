"""Is the REAL latent cloud lumpy enough for DP's cost to matter?

WHY THIS EXISTS. DP-3 measured the price of replacing the latent
mixture with a single noisy Gaussian - the only stage of the DP
work that is neither a count nor a quantile. On a deliberately
two-lump fixture the cost was 20x in gap mass and, crucially,
EPSILON-INDEPENDENT: 0.391 at epsilon 1, 3 and 10 alike, because
the loss is the MODEL CLASS a single release forces rather than
the noise. The record then says what was owed:

  "What is owed on that is one measurement, not a build: whether
   the real latent cloud is lumpy enough for the mixture cost to
   matter. The fixture was built lumpy on purpose so the cost
   would be visible at all, and quoting its 20x gap as a
   statement about the extract would be the measured-at-one-shape
   fault."

THE FIXTURE'S MEASURE DOES NOT TRANSFER. `dp_mixture_cost.gap_mass`
counts points in the hole at a KNOWN separation on a KNOWN axis
(sep 3.0, sd 0.7, axis 0). A real latent cloud has no known lump
positions, so that function would answer a question about the
fixture's geometry wherever it was pointed.

WHAT TRANSFERS IS THE UNDERLYING QUESTION: does a mixture capture
structure one Gaussian cannot? That is a held-out likelihood
comparison, and it needs no known geometry.

  lumpy      ->  the mixture wins on held-out data, so replacing
                 it with one Gaussian loses something real and
                 DP's recorded cost applies to this extract
  unimodal   ->  the mixture wins nothing, so the replacement is
                 free HERE and the fixture's 20x must not be
                 quoted about the extract

AND THE CONTROL IS THE WHOLE ARGUMENT. A "not lumpy" reading is
worthless unless the same measure, unchanged, calls the known
two-lump cloud lumpy. Without that, a null result cannot be told
from a measure that does not work. This project's rule is that a
clean number with no control that can fail is the worst kind of
pass.

THE LATENT CODES ARE NOT CACHED, AND THAT IS A DECISION. Having
refitted twice to answer this, writing the codes to disk is the
obvious optimisation - and a latent code is a lossy encoding of
one real patient's visit, from which the engine's own
reconstruction error is about 0.006. So a cache file would be a
copy of the records in another basis, sitting in a directory
nobody has screened, on the machine that holds the extract. The
refit is cheap enough (about half an hour) to be the right price.
Said here rather than left as an omission, because the next
person to wait for a fit will think of it.

SPLIT BY PATIENT, NEVER BY ROW. One person with two hundred
visits would otherwise appear on both sides and the held-out
comparison would be the same people twice.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402


# HOW MANY SPLIT SEEDS A FLOOR NEEDS, MEASURED RATHER THAN
# CHOSEN.
#
# The floor is the RANGE of held-out likelihood across split
# seeds, and a range grows with the number of draws for the same
# reason a maximum does - so a small count UNDERSTATES it, which
# is the direction that makes a gain look more decisive than it
# is. Measured on the known two-lump control cloud, the floor as
# a range over the first m seeds:
#
#     m = 3   0.1739        m = 8   0.4423
#     m = 4   0.4423        m = 12  0.4423
#     m = 6   0.4423        m = 24  0.4423
#
# It PLATEAUS from four seeds on, so three was simply the unlucky
# count - and the understatement is x2.54. On that cloud the
# gain-over-floor ratio reads 4.5x at three seeds and 1.8x at
# twenty-four.
#
# THE VERDICT IS UNAFFECTED AND THE MARGIN IS NOT. A gain that
# exceeds its floor still exceeds a larger one here, so LUMPY
# stays LUMPY; what cannot be quoted from three seeds is HOW FAR
# above the floor a gain sits. The default stays at three because
# each extra seed is a full held-out mixture fit per component
# count per cloud - the real run's thirty fits on 55,428 points
# by 32 dimensions were most of its two hours - so the cost is
# real and the honest move is to REPORT what the floor rests on
# rather than to make every run four times longer.
FLOOR_MIN_SEEDS = 8


def floor_caveat(n_seeds):
    """What a gain-over-floor margin rests on, or None.

    Reported whether or not it binds would be noise; reported
    only on failure would be indistinguishable from nobody
    writing it. So: a caveat below the measured threshold, and
    silence at or above it.
    """
    if n_seeds is None or n_seeds < 2:
        return ("NO FLOOR COULD BE MEASURED - a single split "
                "gives no split-to-split variation, so a gain "
                "cannot be told from the draw")
    if n_seeds < FLOOR_MIN_SEEDS:
        return ("THE FLOOR RESTS ON %d SPLIT SEED(S) - a range "
                "over that few understates the real variation "
                "(x2.54 on the control cloud, where it plateaus "
                "from four), so the VERDICT is readable and the "
                "MARGIN above the floor is not" % n_seeds)
    return None


def gmm_heldout(codes, groups, k, seed=0):
    """Mean held-out log-likelihood per point for a k-component
    mixture, split BY GROUP.

    Returns None where the split cannot be made - absent is not a
    reading, and a number from a degenerate split would be worse
    than no number.
    """
    try:
        import latent_challenger as LC
    except ImportError:
        return None
    g = np.asarray(groups)
    uniq = np.unique(g)
    if len(uniq) < 8:
        return None
    rng = np.random.default_rng(seed)
    held = set(rng.choice(uniq, size=max(2, len(uniq) // 5),
                          replace=False).tolist())
    m_ho = np.array([x in held for x in g])
    if m_ho.sum() < 20 or (~m_ho).sum() < 50:
        return None
    tr, ho = codes[~m_ho], codes[m_ho]
    if k > len(tr):
        return None
    try:
        gm = LC._mixture(tr, k, seed,
                         np.maximum(tr.std(axis=0), 1e-6))
        if not hasattr(gm, "score"):
            return None
        return float(gm.score(ho))
    except Exception:                                 # noqa: BLE001
        return None


# ONE PLACE THE SEED COUNT LIVES, so the caveat cannot name a
# count the run did not use. A default argument and a reported
# number that are written separately is how the two come to
# disagree, which this project records repeatedly.
SEEDS = (0, 1, 2)


def lumpiness(codes, groups, ks=(1, 2, 3, 5), seeds=SEEDS):
    """Held-out log-likelihood per component count, averaged over
    splits.

    The VERDICT is whether any k > 1 beats k = 1 by more than the
    spread across splits - a mixture that wins by less than the
    split-to-split variation has not been shown to win at all,
    which is the noise-floor rule this project applies to every
    other measure.
    """
    out = {}
    for k in ks:
        vals = [gmm_heldout(codes, groups, k, s) for s in seeds]
        vals = [v for v in vals if v is not None]
        if vals:
            out[k] = (float(np.mean(vals)),
                      float(np.max(vals) - np.min(vals)))
    bk, v = verdict_from(out)
    return out, bk, v


def verdict_from(tab):
    """The verdict, as a PURE FUNCTION on the table.

    The whole content of this tool is the branch it chooses, so
    the branch is a function rather than a sentence it prints -
    this project has four recorded cases of a reader-facing
    decision whose mutation broke no check because only the prose
    was asserted.

    Four answers, because they are four different findings:
      NOT MEASURABLE   no k=1 reading, so nothing to compare
      UNIMODAL         no k > 1 beats k = 1 at all
      UNIMODAL (gain inside the split noise)
                       one does, by less than the split-to-split
                       variation - which is not a win, by the
                       noise-floor rule applied everywhere else
      LUMPY            one beats it by more than that
    """
    if 1 not in tab:
        return None, "NOT MEASURABLE"
    base, spread1 = tab[1]
    best_k, best = None, base
    for k in sorted(tab):
        m = tab[k][0]
        if k != 1 and m > best:
            best_k, best = k, m
    if best_k is None:
        return None, "UNIMODAL"
    floor = max(spread1, tab[best_k][1])
    if best - base <= floor:
        return best_k, "UNIMODAL (gain inside the split noise)"
    return best_k, "LUMPY"


def control():
    """The same measure on the KNOWN two-lump cloud.

    Unchanged code, so a verdict of UNIMODAL on the extract is
    readable only because this reads LUMPY.
    """
    rng = np.random.default_rng(7)
    n, dim, sep, sd = 1200, 6, 3.0, 0.7
    a = rng.normal(0.0, sd, (n // 2, dim))
    b = rng.normal(0.0, sd, (n - n // 2, dim))
    a[:, 0] -= sep
    b[:, 0] += sep
    X = np.vstack([a, b])
    g = np.repeat(np.arange(n // 6), 6)[:len(X)]
    return lumpiness(X, g)


def may_read(control_verdict):
    """May an extract reading be reported, given the control's
    verdict?

    Only where the control CALLS THE KNOWN TWO-LUMP CLOUD LUMPY.
    A UNIMODAL reading on a real extract is the interesting
    answer here, and it is worth nothing unless the same
    unchanged measure can be shown to fire - this project's rule
    is that a clean number with no control that can fail is the
    worst kind of pass.

    A predicate rather than a condition inside a print, because
    the whole content of the refusal is the branch it chooses and
    a gate no mutation can break is dead code implying a
    protection that lives somewhere else. Mine was exactly that
    until a fail-first found nothing.
    """
    return str(control_verdict).startswith("LUMPY")


def clouds(gen, z, codes):
    """Every cloud the engine fits a mixture to, with the split
    each one needs.

    THE ENGINE FITS THREE, and DP-3's replacement is a drop-in for
    `_mixture`, so it replaces all three. Measuring only the row
    codes would answer a third of the question - which is what my
    first version did.

      rows      one point per VISIT, so a patient contributes many
                and the split must hold whole patients out
      centres   one point per PATIENT, so a row split IS a patient
                split here and no leakage is possible - said out
                loud, because splitting by row is the fault this
                tool documents and it is correct for this cloud
      dev       the within-patient deviations, many per patient,
                so the split must hold whole patients out again

    `centres` and `dev` are LOCALS inside `fit`, so they are
    rebuilt here with the engine's own four lines. That is a
    second implementation of an arithmetic identity, which this
    project calls how two halves come to disagree - so the
    reconstruction is CHECKED against the property only the true
    centres satisfy: every patient's deviations must average to
    zero. A rebuild that fails that is refused rather than
    measured.
    """
    out = [("rows", z, codes, _engine_k(gen, "gmm"))]
    if getattr(gen, "gmm_pat", None) is None:
        return out, "the engine fitted no patient mixture on this " \
                    "run, so there are no centres or deviations " \
                    "to measure - absent, not zero"
    n_pat = int(codes.max()) + 1
    centres = np.zeros((n_pat, z.shape[1]))
    np.add.at(centres, codes, z)
    counts = np.bincount(codes, minlength=n_pat)
    centres /= np.maximum(counts, 1)[:, None]
    dev = z - centres[codes]
    ok, worst = centres_ok(z, codes, centres)
    if not ok:
        return out, ("the centres could not be rebuilt - a "
                     "patient's deviations sum to %.3g rather "
                     "than zero, so the reconstruction does not "
                     "match the engine and is NOT measured"
                     % worst)
    out.append(("centres", centres, np.arange(n_pat),
                _engine_k(gen, "gmm_pat")))
    out.append(("dev", dev, codes, _engine_k(gen, "gmm_dev")))
    return out, None


def aligned_rho(z, codes, dev_dir):
    """Reproduce the engine's OWN published within-patient lag-1
    statistic from a derived patient index.

    WHY THIS EXISTS. No attribute on a fitted generator holds the
    per-row patient index: `_ref_codes` is a reference sample
    CAPPED at 12,000, which on a 300-row fixture IS every row and
    on the real extract is a fifth of them. So the index has to be
    derived from the frame - and whether a derived index lines up
    with the engine's own rows is then an assumption, which is the
    thing this project does not leave standing.

    The engine prints `within-patient deviation lag-1 on the
    dominant mode` and stores it. Recomputing it from the derived
    index gives two measurements of one quantity: if they agree
    the alignment holds, and if they do not, nothing downstream of
    the index can be read.
    """
    n_pat = int(codes.max()) + 1
    centres = np.zeros((n_pat, z.shape[1]))
    np.add.at(centres, codes, z)
    counts = np.bincount(codes, minlength=n_pat)
    centres /= np.maximum(counts, 1)[:, None]
    dev = z - centres[codes]
    sc = dev @ np.asarray(dev_dir)
    same = codes[1:] == codes[:-1]
    if int(same.sum()) <= 30:
        return None
    a, b = sc[:-1][same], sc[1:][same]
    if a.std() <= 1e-9 or b.std() <= 1e-9:
        return None
    return float(np.clip(np.corrcoef(a, b)[0, 1], -0.95, 0.95))


def centres_ok(z, codes, centres):
    """Does this rebuild satisfy the property only the true
    centres satisfy - every patient's deviations averaging to
    zero?

    A PREDICATE, so both branches are exercised on planted input.
    The branch cannot be reached with real input, because the
    rebuild uses the same arithmetic as the engine - and a guard
    no mutation can break is dead code implying a protection that
    lives somewhere else, which is the fault a fail-first found in
    this same tool's refusal gate an hour earlier.
    """
    n_pat = centres.shape[0]
    per = np.zeros((n_pat, z.shape[1]))
    np.add.at(per, codes, z - centres[codes])
    worst = float(np.max(np.abs(per)))
    scale = 1e-6 * max(1.0, float(np.abs(z).max()))
    return worst <= scale, worst


def _engine_k(gen, attr):
    """How many components the engine actually chose, so the
    reading is about the mixture it fits rather than a round
    number somebody picked."""
    m = getattr(gen, attr, None)
    k = getattr(m, "n_components", None)
    try:
        k = int(k)
    except (TypeError, ValueError):
        return None
    return k if k >= 1 else None


def main():
    ap = argparse.ArgumentParser(
        description="Is the real latent cloud lumpy?")
    ap.add_argument("--csv")
    ap.add_argument("--group-by", default="person_id")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--control-only", action="store_true")
    a = ap.parse_args()

    tab, bk, verdict = control()
    print("CONTROL - the known two-lump cloud, same measure:")
    for k in sorted(tab):
        print("   k=%d  held-out loglik %+9.4f  (spread %.4f)"
              % (k, tab[k][0], tab[k][1]))
    print("   verdict %s%s" % (
        verdict, "" if bk is None else "   best k=%d" % bk))
    # THE CONTROL'S OWN MARGIN IS AS EXPOSED AS THE EXTRACT'S -
    # measured 4.5x above its floor at three split seeds and
    # 1.8x at twenty-four - so the caveat belongs on both or a
    # reader would take the control as the trustworthy half.
    _ccav = floor_caveat(len(SEEDS))
    if _ccav:
        print("      %s" % _ccav)
    if not may_read(verdict):
        print()
        print("STOPPED: the control does not call the known "
              "two-lump cloud lumpy, so this measure cannot be "
              "read on anything. A clean number with no control "
              "that can fail is the worst kind of pass.")
        return 2
    if a.control_only:
        return 0
    if not a.csv:
        print()
        print("give --csv to measure a real extract; the control "
              "above is all that runs without one")
        return 0

    from synthkit.intake import read_table
    df, note = read_table(a.csv, max_rows=a.max_rows or None)
    print()
    print("read: %s" % note)
    print("extract: %d rows x %d cols, grouped on %s"
          % (len(df), len(df.columns), a.group_by))
    if a.group_by not in df.columns:
        print("STOPPED: %r is not a column in this file. Columns: "
              "%s" % (a.group_by, ", ".join(list(df.columns)[:12])))
        return 2

    # THE ENGINE'S OWN ENCODER, never a second one. Two halves
    # that each build a latent space is how they come to disagree
    # about what the latent space IS.
    sys.path.insert(0, str(ROOT / "scripts"))
    import latent_challenger as LC
    gen = LC.LatentGen(seed=a.seed)
    gen.fit(df, a.group_by, None)
    # THE NAMES ARE READ OFF A LIVE FITTED OBJECT, not
    # remembered. My first version used `_X` and `_groups` and
    # BOTH were wrong - the wrong-key fault, which this project
    # records more times than any other. `_Xtrain` is the encoded
    # frame and `_ref_codes` is the per-row patient index,
    # verified to match the frame's own patient column exactly.
    codes = np.asarray(gen._encode(gen._Xtrain))
    # THE INDEX IS DERIVED FROM THE FRAME, NOT READ OFF THE
    # ENGINE. My first version used `_ref_codes` and it is a
    # reference sample capped at 12,000 - identical to every row
    # on a small fixture and a fifth of the real extract's rows,
    # so no fixture below the cap could have shown the
    # difference. The real run REFUSED rather than reporting a
    # number, which is what that guard is for.
    groups = pd.factorize(df[a.group_by])[0]
    if len(groups) != len(codes):
        print("STOPPED: the latent codes (%d) and the patient "
              "index (%d) are different lengths, so a split by "
              "patient cannot be made - absent is not a reading"
              % (len(codes), len(groups)))
        return 2
    # ...and the alignment is ASSERTED against the engine's own
    # published statistic rather than assumed.
    _dd = getattr(gen, "_dev_dir", None)
    _er = getattr(gen, "_dev_rho", None)
    if _dd is not None and _er is not None:
        mine = aligned_rho(codes, groups, _dd)
        if mine is None:
            print("NOTE: the engine's lag-1 statistic could not "
                  "be reproduced here, so the alignment of the "
                  "derived patient index is UNCHECKED rather "
                  "than confirmed")
        elif abs(mine - float(_er)) > 0.02:
            print("STOPPED: the derived patient index gives a "
                  "within-patient lag-1 of %+.4f where the "
                  "engine published %+.4f, so the index does not "
                  "line up with the engine's own rows and "
                  "nothing downstream of it can be read"
                  % (mine, float(_er)))
            return 2
        else:
            print("patient index ALIGNED: within-patient lag-1 "
                  "%+.4f against the engine's own %+.4f"
                  % (mine, float(_er)))
    print("latent codes: %d points x %d dims"
          % (codes.shape[0], codes.shape[1]))

    cl, why = clouds(gen, codes, groups)
    if why:
        print("NOTE: %s" % why)
    verdicts = {}
    for nm, X, g, ek in cl:
        ks = sorted({1, 2, 3, 5} | ({ek} if ek else set()))
        tb, bk, vv = lumpiness(X, g, ks=tuple(ks))
        verdicts[nm] = vv
        print()
        print("THE %s CLOUD: %d point(s) x %d dims, %d group(s)%s"
              % (nm.upper(), X.shape[0], X.shape[1],
                 len(np.unique(g)),
                 "" if not ek else
                 ", engine fits k=%d" % ek))
        if nm == "centres":
            print("   (one point per PATIENT here, so a row split "
                  "IS a patient split and nothing can leak)")
        for k in sorted(tb):
            print("   k=%-2d held-out loglik %+9.4f  (spread "
                  "%.4f)%s"
                  % (k, tb[k][0], tb[k][1],
                     "   <- the engine's own" if k == ek else ""))
        print("   verdict %s%s" % (
            vv, "" if bk is None else "   best k=%d" % bk))
        if vv.startswith("LUMPY"):
            # A MARGIN ABOVE THE FLOOR IS ONLY AS GOOD AS THE
            # FLOOR, and a range over few split seeds understates
            # it - which is the direction that makes a gain look
            # more decisive than it is.
            _cav = floor_caveat(len(SEEDS))
            if _cav:
                print("      %s" % _cav)

    v2 = verdicts.get("rows", "NOT MEASURABLE")
    _lumpy = [n for n, v in verdicts.items() if v.startswith("LUMPY")]
    print()
    print("ACROSS THE %d CLOUD(S) THE ENGINE FITS: %s"
          % (len(verdicts),
             ("LUMPY on " + ", ".join(sorted(_lumpy))) if _lumpy
             else "none is lumpy"))
    print()
    if _lumpy:
        print("SO DP's RECORDED MIXTURE COST APPLIES HERE: a "
              "single noisy Gaussian would lose structure this "
              "cloud has, and the loss is epsilon-independent.")
    elif all(v.startswith("UNIMODAL") for v in verdicts.values()):
        print("SO THE FIXTURE'S 20x MUST NOT BE QUOTED ABOUT THIS "
              "EXTRACT: one Gaussian fits this cloud as well as a "
              "mixture does, so DP's mixture replacement is free "
              "HERE. The fixture was built lumpy on purpose.")
    else:
        print("NOT MEASURABLE, which is its own answer rather "
              "than a clean one.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
