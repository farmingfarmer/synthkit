"""Will this cohort support the release somebody asked for?

A DATA DROP ARRIVES AND THE QUESTION IS ALWAYS THE SAME, and it
has been answered by hand three times in this project's record.
It has three parts and they pull in different directions, so one
number cannot settle it:

  THE PRIVACY FLOOR COUNTS PATIENTS. A value is published only
  where at least k DISTINCT PATIENTS carry it, so this floor
  decides how many patients each LEVEL needs - not how many rows
  the file has. A person seen two hundred times counts once.

  THE STATISTICAL FLOOR COUNTS ROWS. This project's own marginal
  noise floor is 1.6/sqrt(rows) against a 0.05 bar, so below
  about 1,024 rows a FAITHFUL file is graded a failure by our own
  instruments: they cannot read their own output. At 200 rows the
  floor reads 0.113, more than twice the bar.

  THE ANSWER KEY IS A THIRD THING AGAIN. A pilot that scores
  "agreement with the data set" needs the release to CARRY the
  expected values, and the column that carries them is usually a
  high-cardinality categorical - a DRG has about 750 levels -
  which is exactly the shape the k screen destroys. Patients per
  level is what governs: about 23 per level publishes cleanly,
  about 10 starts gapping, about 2 destroys the column.

The two floors are satisfied by DIFFERENT PROPERTIES OF THE SAME
ASK, which is why the patient count alone never answers it.
Concentrating a cohort into a dozen levels clears the privacy
floor; asking for those patients' COMPLETE ENCOUNTER HISTORY
rather than their index encounter alone clears the statistical
one, and the patient count - the number a stakeholder budgets -
does not move at all.

REPORTED, NEVER GATED. Whether a shortfall is acceptable is a
decision for the people who own the engagement; this prints what
the file can and cannot support and names which floor binds.
"""
import argparse
import os
import sys
from typing import List

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# The privacy rule, counted in PATIENTS and never in rows.
K_FLOOR = 10
# A level sitting at exactly k drops under the floor the moment a
# holdout is carved, and this project's two halves screen on
# different populations - so a level needs one to spare.
K_RECOMMENDED = 15
# This project's own measured marginal noise floor, and the bar it
# is read against.
NOISE_C = 1.6
MARGINAL_BAR = 0.05
ROWS_READABLE = int(round((NOISE_C / MARGINAL_BAR) ** 2))
# What a high-cardinality answer-key column needs per level.
LEVEL_CLEAN = 23
LEVEL_GAPPING = 10

# The columns a DRG-shaped pilot scores itself on. Matched on the
# NAME because nothing in a value's shape distinguishes a DRG from
# any other code, and the finding SAYS the header decided it.
WANTED = {
    "drg": ("the answer key - the label the pilot is scored "
            "against", ("drg", "ms_drg", "msdrg", "drg_code")),
    "principal_diagnosis": (
        "which diagnosis the admission was FOR; a grouper needs "
        "it and a position in a sorted list does not survive "
        "this pipeline",
        ("principal_diagnosis", "principal_dx", "pdx",
         "primary_diagnosis")),
    "principal_procedure": (
        "the procedure the DRG turns on",
        ("principal_procedure", "principal_px", "ppx",
         "primary_procedure")),
    "poa": ("present on admission - what separates a comorbidity "
            "from a complication",
            ("poa", "present_on_admission", "poa_flag")),
    "length_of_stay": ("scored directly by the pilot",
                       ("length_of_stay", "los", "span_days",
                        "los_days")),
    "admission_type": ("emergency against elective changes the "
                       "tier", ("admission_type", "admit_type")),
}


def patients_per_level(df: pd.DataFrame, col: str,
                       gid: pd.Series) -> pd.Series:
    """Distinct PATIENTS carrying each level - never rows.

    A SET column is counted by TOKEN, not by its combination
    string: `t03; t09` and `t03; t14` share the thing that
    matters and share no level, so counting the strings reports a
    perfectly ordinary column as destroyed."""
    from synthkit import sets as _SETS
    raw = df[col]
    if _SETS.looks_like_set(raw):
        pc = _SETS.patient_counts(raw, gid.astype(str).to_numpy())
        if pc and pc.get("patients"):
            return pd.Series(pc["patients"], dtype=float
                             ).sort_values(ascending=False)
    d = pd.DataFrame({"v": raw.astype(str), "g": gid.astype(str)})
    d = d[d["v"].str.strip().ne("") & d["v"].ne("nan")]
    return d.groupby("v")["g"].nunique().sort_values(ascending=False)


def is_set(df: pd.DataFrame, col: str) -> bool:
    from synthkit import sets as _SETS
    return bool(_SETS.looks_like_set(df[col]))


def find(df: pd.DataFrame, names) -> List[str]:
    low = {c.lower().strip(): c for c in df.columns}
    out = []
    for n in names:
        if n in low:
            out.append(low[n])
    # a suffix match catches `ms_drg_code` without matching
    # `drg_weight`, which is a number rather than the key
    for c in df.columns:
        cl = c.lower().strip()
        if c not in out and any(
                cl == n or cl.endswith("_" + n) for n in names):
            out.append(c)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Will this cohort support the release "
                    "somebody asked for?")
    ap.add_argument("src")
    ap.add_argument("--group-by", default=None,
                    help="the PATIENT id column. Detected if "
                         "omitted, and the detection is PRINTED - "
                         "every per-patient number below is "
                         "measured against it, so a wrong guess "
                         "moves every figure without changing any "
                         "message.")
    ap.add_argument("--unit", default=None,
                    help="the ADMISSION id column, if the file "
                         "has one. For DRG work the unit of "
                         "analysis is the admission, not the "
                         "patient.")
    ap.add_argument("--k", type=int, default=K_FLOOR)
    ap.add_argument("--sheet", default=None)
    a = ap.parse_args(argv)

    from synthkit.intake import read_table
    df, note = read_table(a.src, sheet=a.sheet)
    print("READ {}".format(os.path.basename(a.src)))
    print("  {}".format(note))
    print("  rows {}   columns {}".format(len(df), df.shape[1]))

    # ---- the patient column ------------------------------------
    gcol = a.group_by
    if gcol is None:
        for cand in ("person_id", "patient_id", "patient",
                     "mrn", "subject_id", "pat_id"):
            hit = find(df, (cand,))
            if hit:
                gcol = hit[0]
                break
    if gcol is None or gcol not in df.columns:
        print("\nSTOPPED: no patient column found and none given. "
              "Every number below counts PATIENTS, so there is "
              "nothing to count - absent is not one patient per "
              "row, and guessing would move every figure here.")
        print("  columns: {}".format(", ".join(map(str, df.columns))))
        return 2
    gid = df[gcol]
    n_pat = int(gid.astype(str).nunique())
    print("  patient column: {} (detected)".format(gcol)
          if a.group_by is None else
          "  patient column: {} (given)".format(gcol))
    print("  patients {}   rows per patient {:.1f}".format(
        n_pat, len(df) / max(n_pat, 1)))
    if a.unit and a.unit in df.columns:
        print("  admissions {} (the unit of analysis for DRG work)"
              .format(int(df[a.unit].astype(str).nunique())))

    # ---- floor 1: can our own instruments read this file? -------
    floor = NOISE_C / np.sqrt(max(len(df), 1))
    print("\nSTATISTICAL FLOOR - counts ROWS")
    print("  marginal noise floor 1.6/sqrt({}) = {:.3f} "
          "against a {:.2f} bar".format(len(df), floor, MARGINAL_BAR))
    if floor > MARGINAL_BAR:
        print("  NOT READABLE: at this row count a FAITHFUL file "
              "is graded a failure by our own instruments. About "
              "{} rows are needed before a marginal can be judged "
              "at all; this file has {}, which is {:.1f}x short."
              .format(ROWS_READABLE, len(df),
                      ROWS_READABLE / max(len(df), 1)))
    else:
        print("  readable: a marginal can be judged on this file.")

    # ---- floor 2: what survives the k screen? -------------------
    print("\nPRIVACY FLOOR - counts PATIENTS, never rows "
          "(k = {})".format(a.k))
    def _categorical(col):
        v = df[col].astype(str)
        v = v[v.str.strip().ne("") & v.ne("nan")]
        if len(v) < 2 or v.nunique() < 2:
            return False
        num = pd.to_numeric(v, errors="coerce")
        # a column that is mostly numbers is a measurement, and
        # the k screen governs it through its BOUNDS rather than
        # through levels
        if float(num.notna().mean()) >= 0.9:
            return False
        from synthkit import dates as _DATES
        if _DATES.date_kind(v) is not None:
            return False
        return True

    cat = [c for c in df.columns if c != gcol and _categorical(c)]
    rows = []
    for c in cat:
        pp = patients_per_level(df, c, gid)
        if not len(pp):
            continue
        rows.append((c, len(pp), int((pp >= a.k).sum()),
                     int((pp >= K_RECOMMENDED).sum()),
                     float(pp.median())))
    rows.sort(key=lambda r: -r[1])
    print("  {:<34}{:>8}{:>10}{:>10}{:>12}".format(
        "column", "levels", "clear k", "clear 15", "median pts"))
    for c, nl, k_ok, k15, med in rows[:18]:
        print("  {:<34}{:>8}{:>10}{:>10}{:>12.1f}  {}".format(
            str(c)[:34], nl, k_ok, k15, med,
            "by token" if is_set(df, c) else ""))
    if len(rows) > 18:
        print("  ... and {} more categorical column(s)"
              .format(len(rows) - 18))

    # ---- the answer key ----------------------------------------
    print("\nTHE ANSWER KEY - what a 'agreement with the data "
          "set' pilot is scored on")
    missing = []
    for key, (why, names) in WANTED.items():
        hit = find(df, names)
        if not hit:
            missing.append((key, why))
            print("  ABSENT   {:<22} {}".format(key, why))
            continue
        c = hit[0]
        pp = patients_per_level(df, c, gid)
        nl, k_ok = len(pp), int((pp >= a.k).sum())
        med = float(pp.median()) if len(pp) else 0.0
        verdict = ("publishes cleanly" if med >= LEVEL_CLEAN else
                   "STARTS GAPPING" if med >= LEVEL_GAPPING else
                   "DESTROYED by the k screen")
        print("  present  {:<22} as `{}`: {} level(s), {} clear "
              "k, median {:.1f} patients/level -> {}"
              .format(key, c, nl, k_ok, med, verdict))

    # ---- the verdict, with WHICH floor binds -------------------
    print("\nWHAT BINDS")
    binds = []
    if floor > MARGINAL_BAR:
        binds.append(
            "ROWS. {} rows against about {} needed. This is fixed "
            "by asking for the same patients' COMPLETE ENCOUNTER "
            "HISTORY rather than their index encounter alone - it "
            "multiplies rows without moving the patient count a "
            "stakeholder budgets."
            .format(len(df), ROWS_READABLE))
    thin = [r for r in rows if r[4] < LEVEL_GAPPING]
    if thin:
        binds.append(
            "PATIENTS PER LEVEL on {} of {} categorical column(s), "
            "where the median level is carried by fewer than {} "
            "patients. This is fixed by CONCENTRATING the cohort - "
            "the same number of patients drawn from a dozen levels "
            "rather than spread over hundreds - not by adding "
            "fields."
            .format(len(thin), len(rows), LEVEL_GAPPING))
    if missing:
        binds.append(
            "FIELDS THAT ARE NOT THERE: {}. A named column survives "
            "this pipeline; a position in a sorted list does not, "
            "because both ends sort and de-duplicate set columns."
            .format(", ".join(k for k, _ in missing)))
    if not binds:
        print("  nothing measured here binds. The file supports "
              "the release as asked.")
    for i, b in enumerate(binds, 1):
        print("  {}. {}".format(i, b))
    print("\nNOT MEASURED HERE, and it decides the pilot: whether "
          "each row's (label, principal code) pairing occurs in "
          "the SOURCE at all. If a grouper-assigned label and the "
          "codes it is derived from are generated independently, "
          "the recipient's tool disagrees with the key on most "
          "rows and the disagreement is OUR artifact - the pilot "
          "then measures our synthesis rather than their tool.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
