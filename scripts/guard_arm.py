"""The paired real arm for the token-carry guard.

THREE ARMS, ONE FLAG APART EACH, on one slice at one seed:

    OFF    no --token-carry at all            (the baseline)
    RAW    --token-carry --no-carry-guard     (the carry, unguarded)
    GUARD  --token-carry                      (the carry, guarded)

WHY THREE AND NOT TWO. The recorded question is not "does the
carry help" - that is already measured - it is whether the GUARD
removes the inversion the carry manufactures. OFF against GUARD
alone cannot answer it: if GUARD looks clean, nobody can tell a
guard that worked from a carry that happened not to misbehave on
this slice. RAW is the arm that has to misbehave for GUARD to
mean anything, which is this project's own
a-clean-reading-needs-a-control-that-can-fail rule.

THE FLIP RULE IS THE GATE'S OWN, READ OFF pipeline.py RATHER THAN
RESTATED. A previous version of this arm counted pairs the source
relates at under 0.1 and so reported flips the gate does not
count - looser than the thing it claims to measure, which is the
predicate-does-not-match-the-thing fault. Here:

    related  abs(source) >= 0.1
    inverted source * generated < 0 and abs(generated) >= 0.1

THE SET COLUMNS ARE DECLARED TO THE CARRY MEASURE, never inferred.
A generated set column is emptier than its source, so the share of
cells holding two tokens falls below SEP_SHARE, an inferred
separator comes back None, every cell then reads as ONE token and
the measure returns a confident number computed on garbage. This
file records that costing a chapter on `procedures`.

EVERY NUMBER IS SPELLED. The digits channel off the data machine's
screen turns a zero into an at-sign and a six into an eight, so a
figure that decides something crosses as letters.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# EVERY SCRIPT THAT IMPORTS synthkit PUTS THE TREE ROOT ON
# THE PATH BEFORE THAT IMPORT. Without it, the import
# resolves only where the package happens to be installed -
# which is every development machine with an editable
# install, and nowhere else. caught by smoke_packaging.
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SPELL = str.maketrans("0123456789", "ZOWTFVXSEN")


def sp(x, nd=4):
    """A number as letters, with its sign kept readable."""
    if x is None:
        return "ABSENT"
    if isinstance(x, float):
        s = "{:+.{}f}".format(x, nd)
    else:
        s = str(x)
    return s.translate(SPELL)


def say(*bits):
    print(" ".join(str(b) for b in bits), flush=True)


def whole_patient_slice(src: Path, dst: Path, group_by: str,
                        want_rows: int) -> tuple:
    """Take WHOLE patients up to about `want_rows` rows.

    A patient cut in half has fewer carry pairs than they really
    have, and the carry is the thing being measured - so the
    boundary is a patient boundary, not a row count.
    """
    import pandas as pd
    df = pd.read_csv(src, dtype=str, keep_default_na=False,
                     low_memory=False)
    if group_by not in df.columns:
        say("STOPPED: no column", group_by, "in the source")
        raise SystemExit(2)
    keep, n = [], 0
    for pid, grp in df.groupby(group_by, sort=False):
        if n and n + len(grp) > want_rows:
            break
        keep.append(grp)
        n += len(grp)
    if not keep:
        say("STOPPED: the first patient alone exceeds the row ask")
        raise SystemExit(2)
    out = pd.concat(keep)
    out.to_csv(dst, index=False)
    return len(df), len(out), out[group_by].nunique()


ARMS = (
    ("off", []),
    ("raw", ["--token-carry", "--no-carry-guard"]),
    ("guard", ["--token-carry"]),
)


def run_arm(py, script, src, out, group_by, seed, extra):
    cmd = [py, "-u", script, "--src", str(src), "--out", str(out),
           "--group-by", group_by, "--seed", str(seed),
           "--generate"] + extra
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def read_fid(run_dir: Path):
    p = run_dir / "fidelity.json"
    if not p.exists():
        return None, "no fidelity.json - the arm did not generate"
    fid = json.loads(p.read_text(encoding="utf-8"))
    s = fid.get("summary") or {}
    rel = fid.get("relationships") or {}
    pairs = rel.get("pairs")
    if pairs is None:
        return None, ("relationships.pairs is ABSENT - this run "
                      "predates the full per-pair list, so no "
                      "per-pair question can be asked of it")
    # ASSERT THE CONTRACT AGAINST THE LIVE FILE. Reading a field
    # name that sounds right has cost this project eighteen wrong
    # readings; an absent key must stop the arm rather than come
    # back as an empty finding.
    need = ("child", "parent", "source", "generated")
    bad = [k for k in need if pairs and k not in pairs[0]]
    if bad:
        return None, "per-pair rows lack {}".format(bad)
    return {"summary": s, "pairs": pairs}, None


def flips(pairs):
    """The gate's own rule, not a near neighbour of it."""
    out = []
    for r in pairs:
        s, g = r.get("source"), r.get("generated")
        if s is None or g is None:
            continue
        try:
            s, g = float(s), float(g)
        except (TypeError, ValueError):
            continue
        if s != s or g != g:          # NaN: every comparison False
            continue
        if abs(s) < 0.1:              # not related; the gate's floor
            continue
        if s * g < 0 and abs(g) >= 0.1:
            out.append((r.get("child"), r.get("parent"), s, g))
    return out


def carry(path, group_by, time_col, setcols):
    import pandas as pd
    from synthkit import persistence
    df = pd.read_csv(path, dtype=str, keep_default_na=False,
                     low_memory=False)
    cols = [c for c in setcols if c in df.columns]
    if not cols:
        return {}, "none of the declared set columns are present"
    m = persistence.measure(df, group_by, time_col=time_col,
                            columns=cols)
    if not m.get("published"):
        return {}, m.get("why", "not published")
    return m["columns"], None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--group-by", default="person_id")
    ap.add_argument("--time-col", default=None)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--rows", type=int, default=3300)
    ap.add_argument("--sets", default="active_drugs,conditions,"
                                      "procedures,drug_routes")
    a = ap.parse_args()

    here = Path(__file__).resolve().parent
    script = str(here / "scripts" / "run_discovery.py")
    if not Path(script).exists():
        script = str(here.parent / "scripts" / "run_discovery.py")
    if not Path(script).exists():
        say("STOPPED: cannot find run_discovery.py next to this arm")
        raise SystemExit(2)

    base = Path(a.out)
    base.mkdir(parents=True, exist_ok=True)
    slice_csv = base / "slice.csv"
    total, got, pats = whole_patient_slice(
        Path(a.src), slice_csv, a.group_by, a.rows)
    say("ROWSREAD", sp(total), "SLICEROWS", sp(got),
        "PATS", sp(pats))

    setcols = [c.strip() for c in a.sets.split(",") if c.strip()]

    got_arms = {}
    for name, extra in ARMS:
        rd = base / name
        rc, log = run_arm(sys.executable, script, slice_csv, rd,
                          a.group_by, a.seed, extra)
        fid, why = read_fid(rd)
        if fid is None:
            say("ARM", name.upper(), "FAILED:", why)
            say("  last log lines:")
            for ln in log.strip().splitlines()[-6:]:
                say("   ", ln[:110])
            raise SystemExit(2)
        got_arms[name] = fid
        s = fid["summary"]
        say("ARM", name.upper(),
            "pairs", sp(s.get("pairs")),
            "close", sp(s.get("pairs_close")),
            "inv", sp(s.get("pairs_inverted")),
            "owninv", sp(s.get("pairs_own_inverted")))

    # THE DENOMINATOR MUST NOT MOVE, or this is three readings
    # rather than one comparison - the rule this file states more
    # often than any other.
    dens = {k: v["summary"].get("pairs") for k, v in got_arms.items()}
    if len(set(dens.values())) == 1:
        say("DENOMINATOR UNMOVED at", sp(list(dens.values())[0]),
            "- so these are comparisons")
    else:
        say("DENOMINATOR MOVED", {k: sp(v) for k, v in dens.items()},
            "- the COUNTS compare, the percentages do not")

    for name in ("off", "raw", "guard"):
        fl = flips(got_arms[name]["pairs"])
        say("FLIPS", name.upper(), sp(len(fl)))
        for child, parent, s, g in fl[:8]:
            say("   FLIP", child, "FROM", parent,
                "src", sp(s), "gen", sp(g))

    # The pair the guard was built for, across all three arms.
    def find(pairs, child_has, parent):
        for r in pairs:
            if (child_has in str(r.get("child"))
                    and str(r.get("parent")) == parent):
                return r
        return None

    for child_has, parent in (
            ("drug_routes__has__Oral", "active_drug_count"),
            ("drug_routes__has__Topical", "active_drug_count"),
            ("drug_routes__has__UBC", "active_drug_count")):
        row = {n: find(got_arms[n]["pairs"], child_has, parent)
               for n in ("off", "raw", "guard")}
        if not any(row.values()):
            say("PAIR", child_has, "FROM", parent, "NOT PUBLISHED "
                "on this slice - absent is not zero")
            continue
        any_row = next(r for r in row.values() if r)
        say("PAIR", child_has, "FROM", parent,
            "src", sp(any_row.get("source")),
            "off", sp(row["off"].get("generated") if row["off"] else None),
            "raw", sp(row["raw"].get("generated") if row["raw"] else None),
            "grd", sp(row["guard"].get("generated") if row["guard"] else None))

    # The carry itself, per set column, source against each arm.
    src_cols, why = carry(slice_csv, a.group_by, a.time_col, setcols)
    if why:
        say("CARRY NOT READABLE on the source:", why)
    else:
        gen = {}
        for name in ("off", "raw", "guard"):
            g, w = carry(base / name / "generated.csv", a.group_by,
                         a.time_col, setcols)
            gen[name] = g
            if w:
                say("CARRY NOT READABLE on", name.upper(), ":", w)
        for c in sorted(src_cols):
            say("CARRY", c,
                "src", sp(src_cols[c].get("excess")),
                "off", sp((gen["off"].get(c) or {}).get("excess")),
                "raw", sp((gen["raw"].get(c) or {}).get("excess")),
                "grd", sp((gen["guard"].get(c) or {}).get("excess")))

    say("ARMDONE")


if __name__ == "__main__":
    import atexit
    # A MARKER REGISTERED AT EXIT COVERS EVERY WAY A RUN CAN END.
    # The poller used to watch for a done-marker or a traceback,
    # and a `raise SystemExit` guard prints NEITHER - so an arm
    # that refused in two seconds read as running for half an
    # hour. Enumerating the exits is how one gets missed.
    atexit.register(lambda: print("ARMEXIT", flush=True))
    main()
