"""The answer key against the row it sits on.

WHAT THIS GUARDS. The Prente pilot scores most of its capabilities
as agreement with the data set, so the release carries the
answers. A grouper DERIVES the DRG from the codes, so a label and
the codes it comes from drawn INDEPENDENTLY leave the recipient's
tool disagreeing with the key on most rows - and that
disagreement is OUR artifact, which reads as their failure.

THE CHECK THAT MAKES THE MEASURE WORTH HAVING is not the
separation; it is that the two arms have the SAME MARGINALS. Both
fixtures draw the label uniformly from the same five values and
the code uniformly from the same ten, so every per-column measure
in this package reads them as identical and only the PAIRING
differs. A measure that merely restated a marginal would be
redundant with six others.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from synthkit import coherence as C

FAIL = []
OK = []


def check(label, ok, detail=""):
    if ok:
        OK.append(label)
        print("  ok   {}".format(label))
    else:
        FAIL.append(label)
        print("FAIL: {} {}".format(label, detail))


import random

DRG = ["470", "871", "291", "193", "683"]
CODE = {"470": ["M16.11", "M17.11"], "871": ["A41.9", "J18.9"],
        "291": ["I50.33", "I50.43"], "193": ["J18.9", "J15.9"],
        "683": ["N17.9", "N18.6"]}
ALLC = [c for v in CODE.values() for c in v]


def frames(seed=11, n=600):
    r = random.Random(seed)
    src = {"drg": [], "dx": []}
    for _ in range(n):
        d = r.choice(DRG)
        src["drg"].append(d)
        src["dx"].append(r.choice(CODE[d]))
    ok = {"drg": [], "dx": []}
    for _ in range(n):
        d = r.choice(DRG)
        ok["drg"].append(d)
        ok["dx"].append(r.choice(CODE[d]))
    bad = {"drg": [r.choice(DRG) for _ in range(n)],
           "dx": [r.choice(ALLC) for _ in range(n)]}
    return src, ok, bad


src, g_ok, g_bad = frames()
r_ok = C.measure(src, g_ok, ["drg=dx"])["pairs"][0]
r_bad = C.measure(src, g_bad, ["drg=dx"])["pairs"][0]

check("a coherent release is pairs-supported on essentially every row",
      r_ok["share_supported"] > 0.99,
      "share {}".format(r_ok["share_supported"]))
check("and an INDEPENDENTLY drawn label and code is not - the fault "
      "this measure exists for",
      r_bad["share_supported"] < 0.35,
      "share {}".format(r_bad["share_supported"]))
# THE LOAD-BEARING ONE. If the two arms differed in their marginals
# the separation above would be restating a per-column measure, and
# six others already do that.
def _counts(f, c):
    out = {}
    for v in f[c]:
        out[v] = out.get(v, 0) + 1
    return out


both_same = all(
    sorted(_counts(g_ok, c).keys()) == sorted(_counts(g_bad, c).keys())
    for c in ("drg", "dx"))
check("the two arms carry the SAME VALUE SET in both columns, so the "
      "separation is about the PAIRING and not about a marginal any "
      "other measure already reads",
      both_same)
# and the arithmetic agrees with the mechanism: each label pairs with
# 2 of the 10 codes, so an independent draw is supported about a
# fifth of the time. A measure landing far from that would be
# reading something other than what it claims.
check("...and the incoherent share lands near the 0.20 an independent "
      "draw predicts, so the measure reads the pairing it names",
      0.12 < r_bad["share_supported"] < 0.32,
      "share {}".format(r_bad["share_supported"]))

# THE DENOMINATOR IS STATED AND ITS TERMS ARE SEPARATE. A row with no
# label carries no answer key; a row with a label and no code has an
# answer nothing can check. Different findings, different fixes.
n_lab = {"drg": ["470", "", None], "dx": ["M16.11", "M16.11", "M16.11"]}
r_part = C.measure(src, n_lab, ["drg=dx"])["pairs"][0]
check("a row with no label is counted apart from an incoherent one",
      r_part["rows_no_label"] == 2 and r_part["rows_judged"] == 1,
      "no_label {} judged {}".format(
          r_part["rows_no_label"], r_part["rows_judged"]))
n_code = {"drg": ["470", "470"], "dx": ["M16.11", ""]}
r_pc = C.measure(src, n_code, ["drg=dx"])["pairs"][0]
check("and a row with a label and no code is counted apart again",
      r_pc["rows_no_code"] == 1 and r_pc["rows_judged"] == 1,
      "no_code {} judged {}".format(
          r_pc["rows_no_code"], r_pc["rows_judged"]))

# NOTHING JUDGED IS ITS OWN ANSWER, never a clean 100%.
empty = {"drg": ["", ""], "dx": ["", ""]}
r_empty = C.measure(src, empty, ["drg=dx"])
p_empty = r_empty["pairs"][0]
check("a release where no row carries both columns reports NOT JUDGED "
      "rather than a clean share - reporting 100% over zero rows is "
      "the worst kind of pass",
      p_empty["share_supported"] is None
      and not r_empty["judged_any"]
      and "could not be judged" in (p_empty.get("skipped") or ""),
      "pair {}".format(p_empty))
# AND A COLUMN THE FILE DOES NOT CARRY IS NOT A FAILURE.
r_abs = C.measure(src, g_ok, ["drg=nosuchcolumn"])["pairs"][0]
check("a column absent from the file is NOT JUDGED and names itself, "
      "rather than being reported as incoherent",
      r_abs.get("judged") is None
      and "nosuchcolumn" in (r_abs.get("skipped") or ""),
      "pair {}".format(r_abs))

# THE PRIVACY PROPERTY. An UNSUPPORTED pairing is by definition one
# the source does not contain, so naming it discloses nothing. A
# SUPPORTED pairing held by few patients is exactly what the k screen
# governs, so it is counted and never listed.
named = {(u["label"], u["code"]) for u in r_bad["unsupported_named"]}
known = set(zip(src["drg"], src["dx"]))
check("no pairing the SOURCE contains is ever named in the report - "
      "only pairings it does not, which disclose nothing",
      not (named & known),
      "leaked {}".format(sorted(named & known)[:3]))
check("and the unsupported list carries its own TOTAL beside it, so a "
      "truncated list cannot read as the whole of them",
      r_bad["unsupported_total"] >= len(r_bad["unsupported_named"])
      and r_bad["unsupported_total"] == r_bad["distinct_unsupported"],
      "total {} shown {}".format(r_bad["unsupported_total"],
                                 len(r_bad["unsupported_named"])))
check("...and it is actually truncated on this fixture, or the check "
      "above is green about a list that never needed cutting",
      r_bad["unsupported_total"] > len(r_bad["unsupported_named"]),
      "total {} shown {}".format(r_bad["unsupported_total"],
                                 len(r_bad["unsupported_named"])))

# THE DECLARATION IS REFUSED RATHER THAN GUESSED.
for bad_spec, why in (("drg", "no equals sign"),
                      ("=dx", "empty label"),
                      ("drg=", "empty code"),
                      ("drg=drg", "a column against itself")):
    try:
        C.parse_pair(bad_spec)
        got = False
    except ValueError:
        got = True
    check("a pair spec with {} is REFUSED by name".format(why), got)

# AND IT DOES NOT GATE. A bar here would move a release verdict on a
# threshold nobody has measured a basis for.
import io as _io
_src = _io.open(os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "synthkit", "coherence.py"),
    encoding="utf-8").read()
_code_only = "\n".join(l for l in _src.splitlines()
                       if not l.strip().startswith("#"))
check("the measure declares no threshold of its own - comments "
      "stripped, so an explanation cannot satisfy this",
      not any(w in _code_only for w in ("MIN_SHARE", "COHERENCE_BAR",
                                       "_BAR =", "ok = share")),
      "found a bar in the code")

if FAIL:
    print("\n{} of {} checks failed.".format(len(FAIL), len(FAIL) + len(OK)))
    sys.exit(1)
print("\nAll {} checks passed.".format(len(OK)))
