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


def gmm_heldout(codes, groups, k, seed=0):
    """Mean held-out log-likelihood per point for a k-component
    mixture, split BY GROUP.

    Returns None where the split cannot be made - absent is not a
    reading, and a number from a degenerate split would be worse
    than no number.
    """
    try:
        from sklearn.mixture import GaussianMixture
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
        gm = GaussianMixture(n_components=k, covariance_type="full",
                             reg_covar=1e-4, random_state=seed)
        gm.fit(tr)
        return float(gm.score(ho))
    except Exception:                                 # noqa: BLE001
        return None


def lumpiness(codes, groups, ks=(1, 2, 3, 5), seeds=(0, 1, 2)):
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
    groups = np.asarray(gen._ref_codes)
    if len(groups) != len(codes):
        print("STOPPED: the latent codes (%d) and the patient "
              "index (%d) are different lengths, so a split by "
              "patient cannot be made - absent is not a reading"
              % (len(codes), len(groups)))
        return 2
    print("latent codes: %d points x %d dims"
          % (codes.shape[0], codes.shape[1]))

    tab2, bk2, v2 = lumpiness(codes, groups)
    print()
    print("THE REAL LATENT CLOUD:")
    for k in sorted(tab2):
        print("   k=%d  held-out loglik %+9.4f  (spread %.4f)"
              % (k, tab2[k][0], tab2[k][1]))
    print("   verdict %s%s" % (
        v2, "" if bk2 is None else "   best k=%d" % bk2))
    print()
    if v2.startswith("LUMPY"):
        print("SO DP's RECORDED MIXTURE COST APPLIES HERE: a "
              "single noisy Gaussian would lose structure this "
              "cloud has, and the loss is epsilon-independent.")
    elif v2.startswith("UNIMODAL"):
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
