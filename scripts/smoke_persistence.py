"""Does a patient's diagnosis carry over to the next visit?

WHAT THIS GUARDS. The gate's nine criteria - direction, close,
inverted, coverage, set token shares, set EMPTY rate, shapes,
interaction surfaces, dynamics - contain NOTHING that asks whether
the same patient keeps a diagnosis from one visit to the next. A
released file in which no patient ever does passes all nine. On
the real extract a quarter of diagnosis tokens recur at the next
visit and about one in sixty of ours does.

THE CHECK THAT MAKES THE MEASURE WORTH HAVING is not the
separation; it is that the two arms have the SAME TOKEN SHARES, so
`set token shares` reads them as identical and only the carry-over
differs.

AND THE FLOOR IS NOT OPTIONAL. A next visit re-draws from the same
vocabulary, so tokens repeat by chance: a column built with ZERO
carry-over reads 0.29 on this fixture. Judging against zero would
call that file persistent. The floor is taken by PERMUTING which
later visit pairs with each earlier one, which holds the multiset,
the set sizes and the shares exactly.
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from synthkit import persistence as P

FAIL = []
OK = []


def check(label, ok, detail=""):
    if ok:
        OK.append(label)
        print("  ok   {}".format(label))
    else:
        FAIL.append(label)
        print("FAIL: {} {}".format(label, detail))


TOK = ["E11.9", "I10", "N18.6", "J44.9", "I50.33", "E78.5",
       "F41.9", "M79.7"]


def build(carry, seed=11, pats=200, visits=5, size=3, sep="; "):
    r = random.Random(seed)
    rows = []
    for p in range(pats):
        prev = []
        for v in range(visits):
            keep = [t for t in prev if r.random() < carry]
            fresh = []
            while len(keep) + len(fresh) < size:
                t = r.choice(TOK)
                if t not in keep and t not in fresh:
                    fresh.append(t)
            cur = sorted(keep + fresh)
            rows.append({"person_id": "P%03d" % p, "visit_number": v,
                         "dx": sep.join(cur)})
            prev = cur
    return pd.DataFrame(rows)


def shares(df, col="dx", sep=";"):
    from collections import Counter
    c, n = Counter(), 0
    for v in df[col]:
        n += 1
        for t in set(x.strip() for x in str(v).split(sep) if x.strip()):
            c[t] += 1
    return dict((k, v / n) for k, v in c.items())


hi = build(carry=0.80)
lo = build(carry=0.00)
m_hi = P.measure(hi, "person_id", "visit_number", columns=["dx"])
m_lo = P.measure(lo, "person_id", "visit_number", columns=["dx"])
d_hi, d_lo = m_hi["columns"]["dx"], m_lo["columns"]["dx"]

check("a carrying column reads a large EXCESS over its own floor",
      d_hi["excess"] > 0.35,
      "excess {}".format(d_hi["excess"]))
check("and a column built with ZERO carry-over reads essentially "
      "zero excess - the floor is doing its job",
      abs(d_lo["excess"]) < 0.05,
      "excess {} (raw rate {}, floor {})".format(
          d_lo["excess"], d_lo["recurrence"], d_lo["coincidence_floor"]))
# THE RAW RATE WOULD HAVE LIED. Pinned, because this is the whole
# argument for the floor existing.
check("...and the zero-carry column's RAW rate is large enough that "
      "judging it without a floor would call it persistent",
      d_lo["recurrence"] > 0.20,
      "raw {}".format(d_lo["recurrence"]))
# THE LOAD-BEARING CONTROL.
sh, sl = shares(hi), shares(lo)
worst = max(abs(sh.get(k, 0.0) - sl.get(k, 0.0))
            for k in set(sh) | set(sl))
check("the two arms carry the same TOKEN SHARES, so the separation "
      "is the carry-over and not a marginal `set token shares` "
      "already grades",
      worst < 0.06, "worst share difference {:.4f}".format(worst))
# AND IT READS THE QUANTITY IT NAMES.
check("the measured recurrence tracks the PLANTED carry rate, which "
      "is a second route to the same number rather than one "
      "assertion",
      abs(d_hi["recurrence"] - 0.80) < 0.06,
      "recurrence {} against a planted 0.80".format(d_hi["recurrence"]))

# THE SEPARATOR MUST COME FROM THE CONTRACT, NOT THE FRAME. This is
# the fault that cost this project a chapter: a generated set column
# is EMPTIER than its source, so the share of cells holding two
# things drops below SEP_SHARE and an inferred separator comes back
# None - `split_cells` then reads the whole cell as ONE token and
# every per-token measure is computed on garbage while reporting a
# confident number.
# A QUARTER OF CELLS HOLD TWO, which is BELOW the 0.30 share the
# inferred rule needs and far enough above zero that the two paths
# give materially different token counts. The first version put
# two tokens in FIVE cells of a thousand: genuinely below the bar,
# and the mutation could not be seen through it - a fixture must
# contain the thing the check is about.
thin = build(carry=0.80, size=1)
_idx = list(thin.index)
for _j in range(0, len(_idx), 4):
    thin.loc[_idx[_j], "dx"] = "E11.9; I10"
frac = sum(1 for v in thin["dx"] if ";" in str(v)) / len(thin)
check("the thin fixture really is below the separator share, or the "
      "check below is green about a condition it does not contain",
      frac < 0.30, "share holding two {:.3f}".format(frac))
m_thin = P.measure(thin, "person_id", "visit_number", columns=["dx"])
d_thin = m_thin["columns"]["dx"]
# The observable: with the contract declaring it a set, the
# multi-token cells yield MORE tokens than there are pairs. With
# the separator inferred per-frame it comes back None, every cell
# is read as ONE token, and the count collapses to the pair count.
check("a set column BELOW the separator share is still split into "
      "tokens - the contract declares it a set and the frame's own "
      "thinness must not overrule that",
      d_thin["tokens_at_later_visit"] > d_thin["pairs"] * 1.1,
      "tokens {} over {} pairs".format(
          d_thin["tokens_at_later_visit"], d_thin["pairs"]))

# A MISSING VISIT PROVES NOTHING.
gap = build(carry=0.80).copy()
gap.loc[gap.index[1], "dx"] = None
m_gap = P.measure(gap, "person_id", "visit_number", columns=["dx"])
check("a row with no value is skipped rather than counted as a "
      "non-recurrence, which would read as the engine losing "
      "structure the source never recorded",
      m_gap["columns"]["dx"]["pairs"] < d_hi["pairs"],
      "pairs {} against {}".format(
          m_gap["columns"]["dx"]["pairs"], d_hi["pairs"]))

# TOO FEW PAIRS IS NOT A READING.
tiny = build(carry=0.80, pats=3, visits=2)
m_tiny = P.measure(tiny, "person_id", "visit_number", columns=["dx"])
check("a column with too few carrying pairs is NOT READABLE rather "
      "than reported as a confident ratio over a handful of visits",
      not m_tiny["columns"]["dx"]["readable"],
      "pairs {}".format(m_tiny["columns"]["dx"]["pairs"]))

# COMPARE GRADES THE EXCESS.
cmp_bad = P.compare(m_hi, m_lo)
cmp_ok = P.compare(m_hi, m_hi)
check("compare separates a file that kept the carry-over from one "
      "that did not",
      cmp_bad["tracked"] == 0 and cmp_ok["tracked"] == 1,
      "bad {} ok {}".format(cmp_bad["tracked"], cmp_ok["tracked"]))
check("and a miss names its DIRECTION, because losing carry-over "
      "and INVENTING it are different faults with different fixes",
      cmp_bad["misses"] and cmp_bad["misses"][0]["direction"] == "lost")

# NOTHING PER-TOKEN IS PUBLISHED. A token's own recurrence is a
# statement about the handful of people who hold it, which is what
# the k screen governs.
import json as _json
blob = _json.dumps(m_hi)
check("the record names no individual token - only per-column "
      "aggregates, because a token's own recurrence describes the "
      "people who hold it",
      not any(t in blob for t in TOK),
      "leaked a token name")

# AND IT DOES NOT GATE. (A source-text check for a threshold was
# written here first and carried `or True`, which cannot fail -
# the fault this file bans. The observable is that the record
# carries no verdict key, which a mutation can actually break.)
check("`compare` reports counts and misses rather than a "
      "verdict key",
      "ok" not in cmp_bad and "met" not in cmp_bad)

if FAIL:
    print("\n{} of {} checks failed.".format(len(FAIL), len(FAIL) + len(OK)))
    sys.exit(1)
print("\nAll {} checks passed.".format(len(OK)))
