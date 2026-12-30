"""A declared CODE publishes real codes and nothing else.

WHY THIS SUITE EXISTS. The nairy release handed a recipient 441
diagnosis codes of which 40 were real, and 352 DRG identifiers that
were neither a real code nor an obvious placeholder - values like
`859.0`, produced because an MS-DRG was read as a QUANTITY and
generation interpolated between codes. 28.4% of released rows carried
a diagnosis code that does not exist in ICD-10, on a file whose
recipient had asked for DRG work.

Both faults were invisible to every existing check. `pkgverify`
asserts no PHI and no real identifier; the gate grades distributions.
Neither asks whether a released code IS a code.

THE THREE PROPERTIES PINNED HERE, each watched red against the old
behaviour before it was believed:
  a declared code is modelled as LEVELS, never as quantiles
  a declared code is never replaced by an INVENTED label
  a derived code AGREES with the column that determines it
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402

from synthkit import blueprint as B                   # noqa: E402
from synthkit import codepair as CP                   # noqa: E402
from synthkit import generate as G                    # noqa: E402
from synthkit.discover import prepare, OTHER          # noqa: E402

OK = 0
FAIL = 0


def check(name, cond, detail=""):
    global OK, FAIL
    if cond:
        OK += 1
        print("ok   {}".format(name))
    else:
        FAIL += 1
        print("FAIL: {} {}".format(name, detail))


CAT = {"claims": [], "unexplained": [], "skipped": []}


def numeric_code_frame(seed=7, npat=500, nv=9):
    """A code that LOOKS like a number - the MS-DRG shape."""
    r = np.random.default_rng(seed)
    pid = np.repeat(np.arange(npat), nv)
    n = len(pid)
    common = ["%03d" % c for c in (291, 871, 392, 368, 480, 280)]
    rare = ["%03d" % c for c in range(100, 700, 3)]
    pick = [(r.choice(common) if r.random() < 0.55 else r.choice(rare))
            for _ in range(n)]
    return pd.DataFrame({
        "PERSON_ID": ["P%04d" % p for p in pid],
        "DRG": pick,
        "AGE": r.normal(65, 12, n).round(1),
    })


def text_code_frame(seed=11, npat=500, nv=9):
    """An alphanumeric code - the ICD-10 shape."""
    r = np.random.default_rng(seed)
    pid = np.repeat(np.arange(npat), nv)
    n = len(pid)
    common = ["E11.9", "I10", "N18.3", "J44.1", "I50.9", "Z01.818"]
    rare = ["C%02d.%d" % (a, b)
            for a in range(10, 90) for b in range(0, 8)]
    pick = [(r.choice(common) if r.random() < 0.55 else r.choice(rare))
            for _ in range(n)]
    return pd.DataFrame({
        "PERSON_ID": ["P%04d" % p for p in pid],
        "ICD": pick,
        "AGE": r.normal(65, 12, n).round(1),
    })


def marginal(df, col, coded):
    bp = B.build(df, CAT, group_by="PERSON_ID", coded=coded)
    return bp["columns"][col]["marginal"]


# ---------------------------------------------------------------
# THE FIXTURE MUST CONTAIN THE THING THE CHECKS ARE ABOUT. A code
# column whose every value clears k has no withheld tail, so the
# whole question evaporates and every assertion below passes on a
# condition the frame does not carry.
# ---------------------------------------------------------------
dnum = numeric_code_frame()
pat_n = dnum.groupby("DRG")["PERSON_ID"].nunique()
check("fixture: the numeric-looking code column has a sub-k tail",
      int((pat_n < 10).sum()) > 50 and int((pat_n >= 10).sum()) > 20,
      "clear={} sub-k={}".format(int((pat_n >= 10).sum()),
                                 int((pat_n < 10).sum())))

dtxt = text_code_frame()
pat_t = dtxt.groupby("ICD")["PERSON_ID"].nunique()
check("fixture: the alphanumeric code column has a sub-k tail",
      int((pat_t < 10).sum()) > 50 and int((pat_t >= 10).sum()) >= 5,
      "clear={} sub-k={}".format(int((pat_t >= 10).sum()),
                                 int((pat_t < 10).sum())))

# ---------------------------------------------------------------
# A DECLARED CODE IS A LEVEL, NOT A QUANTITY.
# ---------------------------------------------------------------
Xoff, *_ = prepare(dnum, "PERSON_ID")
Xon, *_ = prepare(dnum, "PERSON_ID", coded={"DRG"})
check("undeclared, a numeric-looking code is read as a NUMBER",
      str(Xoff["DRG"].dtype) == "float64",
      "dtype={}".format(Xoff["DRG"].dtype))
check("declared, it is read as a CATEGORY",
      str(Xon["DRG"].dtype) == "category",
      "dtype={}".format(Xon["DRG"].dtype))

m_off = marginal(dnum, "DRG", None)
m_on = marginal(dnum, "DRG", {"DRG"})
check("undeclared, the marginal is quantiles - the shipped defect",
      m_off.get("type") == "quantiles",
      "type={}".format(m_off.get("type")))
check("declared, the marginal is levels",
      m_on.get("type") == "levels",
      "type={}".format(m_on.get("type")))

# THE RENDERING IS THE SYMPTOM A RECIPIENT SEES. A code read as a
# float is written `859.0`, which no grouper accepts even when the
# number itself is a real DRG.
vals_on, _ = G.effective_levels(m_on)
check("a declared code carries no decimal tail",
      all("." not in str(v) for v in vals_on),
      "e.g. {}".format([v for v in vals_on if "." in str(v)][:3]))

# ---------------------------------------------------------------
# A DECLARED CODE IS NEVER INVENTED. This is the 28.4% fault.
# ---------------------------------------------------------------
m_txt_off = marginal(dtxt, "ICD", None)
m_txt_on = marginal(dtxt, "ICD", {"ICD"})
check("undeclared, labels ARE invented - the shipped defect",
      bool(m_txt_off.get("invented_labels")),
      "invented={}".format(bool(m_txt_off.get("invented_labels"))))
check("declared, no invented labels are published",
      m_txt_on.get("invented_labels") is None,
      "invented={}".format(m_txt_on.get("invented_labels")))

src_txt = set(dtxt["ICD"].astype(str))
v_off, p_off = G.effective_levels(m_txt_off)
v_on, p_on = G.effective_levels(m_txt_on)
fake_off = [v for v in v_off if str(v).startswith("synthetic_")]
fake_on = [v for v in v_on if str(v).startswith("synthetic_")]
check("undeclared, most drawable values are placeholders",
      len(fake_off) > 100,
      "placeholders={} of {}".format(len(fake_off), len(v_off)))
check("declared, NO drawable value is a placeholder",
      len(fake_on) == 0,
      "placeholders={}".format(len(fake_on)))
check("declared, EVERY drawable value is a real source code",
      all(str(v) in src_txt or str(v) == "" for v in v_on),
      "strangers={}".format([v for v in v_on
                             if str(v) not in src_txt
                             and str(v) != ""][:3]))

# THE MASS, NOT JUST THE COUNT. A handful of placeholders carrying
# half the draw is a different fault from a long inert tail, and a
# count cannot tell them apart.
mass_off = float(np.asarray(p_off)[
    [i for i, v in enumerate(v_off)
     if str(v).startswith("synthetic_")]].sum()) if v_off else 0.0
check("undeclared, a large share of the DRAW MASS is fake",
      mass_off > 0.2, "fake mass={:.4f}".format(mass_off))

# ---------------------------------------------------------------
# `__other__` IS NOT A CODE EITHER.
# ---------------------------------------------------------------
check("a declared code publishes no __other__ level",
      not any(str(l.get("value")) == OTHER
              for l in (m_txt_on.get("levels") or [])))
check("a declared code draws no __other__",
      not any(str(v) == OTHER for v in v_on))

# ---------------------------------------------------------------
# THE WITHHELD TAIL IS STATED, NOT FILLED IN.
# ---------------------------------------------------------------
wh = m_txt_on.get("withheld_codes") or {}
check("the withheld codes are reported with their count and share",
      bool(wh) and int(wh.get("distinct", 0)) > 0
      and float(wh.get("share", 0)) > 0,
      "record={}".format(wh))
check("the withheld record names the patient floor it used",
      int((wh or {}).get("min_patients", 0)) == 10)
check("the withheld note says the codes are REAL, not invented",
      "real" in str((wh or {}).get("note", "")).lower()
      and "invented" in str((wh or {}).get("note", "")).lower())

# ---------------------------------------------------------------
# THE CARDINALITY CAP MUST NOT CUT CODES THE k RULE CLEARED. The
# screen has already removed everything unpublishable; what the cap
# would cut is real codes that were cleared for release.
# ---------------------------------------------------------------
clear_n = int((pat_n >= 10).sum())
lv_on = m_on.get("levels") or []
check("a declared code publishes EVERY level the k rule permits",
      len(lv_on) >= clear_n,
      "published={} cleared k={}".format(len(lv_on), clear_n))
check("the fixture actually exercises the cap",
      clear_n > B.MAX_LEVELS_KEPT,
      "cleared={} cap={}".format(clear_n, B.MAX_LEVELS_KEPT))

# ---------------------------------------------------------------
# THE CHANGE IS SCOPED TO WHAT WAS DECLARED. An ordinary categorical
# must behave exactly as before, or this is an engine rewrite wearing
# a bug fix.
# ---------------------------------------------------------------
check("an UNDECLARED column keeps the invented-label behaviour",
      bool(m_txt_off.get("invented_labels"))
      and m_txt_off.get("withheld_codes") is None)

# ---------------------------------------------------------------
# A DECLARED CODE IS ONE VALUE, NOT A BAG OF TOKENS. `_separator`
# infers a separator from the cells, and a clinical description is
# full of commas: on the nairy source `PRIMARY_DIAGNOSIS_DESC` was
# split into `__has__Sepsis` and `__has__initial encounter`, so one
# phrase became a set of fragments and generation would reassemble
# descriptions that never existed. Same fault as reading a code as a
# quantity, one layer over - a structure the operator never declared.
# ---------------------------------------------------------------
r2 = np.random.default_rng(23)
phrases = ["Sepsis, unspecified organism",
           "Type 2 diabetes mellitus, without complications",
           "Acute kidney failure, unspecified",
           "Pneumonia, unspecified organism",
           "Atrial fibrillation, persistent"]
rareph = ["Fracture of %s, initial encounter" % w
          for w in ("radius", "ulna", "femur", "tibia", "clavicle",
                    "humerus", "fibula", "patella", "scapula",
                    "sternum", "rib", "pelvis")]
pick2 = [(r2.choice(phrases) if r2.random() < 0.6 else r2.choice(rareph))
         for _ in range(4000)]
ddesc = pd.DataFrame({
    "PERSON_ID": ["P%04d" % (i // 8) for i in range(4000)],
    "DESC": pick2,
    "AGE": r2.normal(65, 12, 4000).round(1),
})
check("fixture: the description cells carry commas",
      ddesc["DESC"].str.contains(",").mean() > 0.9)

_, _, _, _, sets_off = prepare(ddesc, "PERSON_ID")
_, _, _, _, sets_on = prepare(ddesc, "PERSON_ID", coded={"DESC"})
check("undeclared, a comma-rich phrase IS split into tokens",
      "DESC" in sets_off,
      "sets={}".format(list(sets_off)))
check("declared, it is NOT split into tokens",
      "DESC" not in sets_on,
      "sets={}".format(list(sets_on)))

m_d_on = marginal(ddesc, "DESC", {"DESC"})
check("declared, the marginal is levels rather than a token list",
      m_d_on.get("type") == "levels",
      "type={}".format(m_d_on.get("type")))
src_d = set(ddesc["DESC"].astype(str))
v_d, _ = G.effective_levels(m_d_on)
check("declared, every drawable phrase is one the source carries",
      all(str(v) in src_d or str(v) == "" for v in v_d),
      "strangers={}".format([v for v in v_d if str(v) not in src_d
                             and str(v) != ""][:2]))

# ---------------------------------------------------------------
# A DERIVED CODE AGREES WITH WHAT DETERMINES IT.
# ---------------------------------------------------------------
table = {"HEART FAILURE AND SHOCK WITH MCC": "291",
         "SEPTICEMIA WITH MV": "871",
         "ESOPHAGITIS WITH MCC": "392"}
table.update({"RARE CONDITION %d" % i: "%03d" % (200 + i)
              for i in range(60)})
r = np.random.default_rng(3)
keys = list(table)
pick = [(r.choice(keys[:3]) if r.random() < 0.7 else r.choice(keys[3:]))
        for _ in range(2400)]
dpair = pd.DataFrame({
    "PERSON_ID": ["P%04d" % (i // 6) for i in range(2400)],
    "STR": pick,
    "ID": [table[k] for k in pick],
})

spec = CP.learn(dpair, "ID", "STR")
check("the map is READ from the source, one child per parent",
      spec["pairs_known"] == len(table),
      "known={} table={}".format(spec["pairs_known"], len(table)))

# THE DIRECTION IS CHECKED, NOT ASSUMED. Deriving across a
# one-to-many edge would silently pick whichever value came first.
bad = dpair.copy()
bad.loc[bad.index[:50], "ID"] = "999"
refused = False
try:
    CP.learn(bad, "ID", "STR")
except ValueError as e:
    refused = "NOT a function" in str(e)
check("a parent carrying two children is REFUSED, not resolved",
      refused)

# A FIXTURE THAT IS ALREADY COHERENT CANNOT TEST THE DERIVATION.
shuffled = dpair.copy()
shuffled["ID"] = shuffled["ID"].sample(
    frac=1.0, random_state=1).to_numpy()
v_before = CP.verify(dpair, shuffled, "ID", "STR")
check("fixture: the broken frame IS incoherent before the fix",
      v_before["verdict"].startswith("INCOHERENT")
      and v_before["unsupported"] > 100,
      "verify={}".format(v_before))

did = CP.apply(shuffled, spec)
v_after = CP.verify(dpair, shuffled, "ID", "STR")
check("after derivation every pairing occurs in the source",
      v_after["verdict"] == "COHERENT"
      and v_after["unsupported"] == 0,
      "verify={}".format(v_after))
check("the derivation reports how many rows it changed",
      did.get("ran") and did.get("rows_changed", 0) > 100,
      "did={}".format(did))

# AN UNMAPPED PARENT LEAVES THE CHILD EMPTY RATHER THAN GUESSING.
stray = dpair.copy()
stray.loc[stray.index[:30], "STR"] = "A CONDITION THE SOURCE NEVER HAD"
did2 = CP.apply(stray, spec)
check("an unmapped parent leaves the child EMPTY, never invented",
      did2["rows_parent_unmapped_so_child_left_empty"] == 30,
      "did={}".format(did2))

# NOTHING JUDGED IS ITS OWN ANSWER - a clean 100% over no rows is
# the worst kind of pass.
empty = dpair.head(0).copy()
v_none = CP.verify(dpair, empty, "ID", "STR")
check("a frame with no rows reports NOT JUDGED, not 100%",
      v_none.get("judged") == 0
      and "NOT JUDGED" in v_none.get("verdict", ""))

# THE MAP IS SCREENED BY WHAT WAS RELEASED. A map built from the raw
# source carries codes the k rule withheld, and naming those says a
# patient in this cohort has that rare condition.
released = dpair[dpair["STR"].isin(keys[:3])]
spec_scr = CP.learn(dpair, "ID", "STR", released=released)
check("the map is screened to parents the release contains",
      spec_scr["pairs_known"] == 3
      and spec_scr["pairs_withheld_not_in_release"] == len(table) - 3,
      "spec={}".format({k: v for k, v in spec_scr.items()
                        if k != "map"}))

# ---------------------------------------------------------------
# THE QUESTION NOBODY WAS ASKING. `pkgverify` said PACKAGE CLEAN of a
# file carrying 401 invented diagnosis labels, truthfully, because it
# asserts no PHI and no real identifier and never asks whether a
# released code IS a code.
# ---------------------------------------------------------------
bp_off = B.build(dtxt, CAT, group_by="PERSON_ID", coded=None)
bp_on = B.build(dtxt, CAT, group_by="PERSON_ID", coded={"ICD"})
fake_gen = pd.DataFrame({
    "PERSON_ID": dtxt["PERSON_ID"],
    "ICD": ["synthetic_000001"] * 200 + list(dtxt["ICD"][200:]),
    "AGE": dtxt["AGE"],
})
a_bad = CP.audit_values(dtxt, fake_gen, bp_off)
check("the audit NAMES a column releasing values the source lacks",
      a_bad["columns_with_strangers"] == 1
      and a_bad["detail"][0]["column"] == "ICD"
      and a_bad["detail"][0]["rows_affected"] == 200,
      "audit={}".format(a_bad))
check("the audit counts how many strangers look like placeholders",
      a_bad["detail"][0]["look_like_placeholders"] == 1)
check("the audit does NOT print the stranger values themselves",
      "synthetic_000001" not in str(a_bad))
clean_gen = dtxt.copy()
a_ok = CP.audit_values(dtxt, clean_gen, bp_on)
check("a file whose every value occurs in the source audits clean",
      a_ok["columns_with_strangers"] == 0
      and "EVERY released value" in a_ok["verdict"],
      "audit={}".format(a_ok))

# A SET COLUMN'S CELL IS A COMBINATION AND IS NEAR-UNIQUE, so
# comparing cells reports every set column at zero real whatever its
# tokens are - a false alarm this file already paid for once.
set_src = pd.DataFrame({
    "PERSON_ID": ["P%03d" % (i // 4) for i in range(400)],
    "DRUGS": ["a;b" if i % 2 else "b;c" for i in range(400)],
})
set_gen = pd.DataFrame({
    "PERSON_ID": set_src["PERSON_ID"],
    "DRUGS": ["a;c"] * 400,
})
bp_set = {"columns": {"DRUGS": {"kind": "categorical",
                                "marginal": {"type": "list"}}}}
a_set = CP.audit_values(set_src, set_gen, bp_set)
check("a set column is not judged by its combination strings",
      a_set["columns_with_strangers"] == 0,
      "audit={}".format(a_set))

print("")
if FAIL:
    print("{} of {} checks failed.".format(FAIL, OK + FAIL))
    sys.exit(1)
print("All {} checks passed.".format(OK))
