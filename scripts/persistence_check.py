"""Does a patient's diagnosis carry over to their next visit?

    python scripts/persistence_check.py SRC.csv RUNDIR --group-by person_id

Reads a source and a released file and reports cross-visit token
recurrence for each set column, with the COINCIDENCE FLOOR beside
it - the recurrence the column gets by chance, because a next
visit re-draws from the same vocabulary. The EXCESS over that
floor is the carry-over.

Needs no fit and no generate: it reads two files that already
exist, which is why it can be run on any past run directory.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from synthkit import persistence as P   # noqa: E402
from synthkit.intake import read_table  # noqa: E402

W = ["zero", "one", "two", "three", "four", "five", "six", "seven",
     "eight", "nine"]


def sp(x, places=4):
    """Spelled, because digits do not survive the bridge this is
    read over - zero has come back as 6, as 8 and as an at-sign."""
    if x is None:
        return "ABSENT"
    t = ("{:+." + str(places) + "f}").format(x) if isinstance(x, float) \
        else str(x)
    out = []
    for ch in t:
        out.append(W[int(ch)] if ch.isdigit()
                   else {"+": "PLUS", "-": "MINUS", ".": "POINT"}.get(ch, ch))
    return " ".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src")
    ap.add_argument("rundir")
    ap.add_argument("--group-by", default="person_id")
    ap.add_argument("--time-col", default=None)
    ap.add_argument("--columns", default=None,
                    help="comma-separated set columns; inferred when "
                         "omitted, but the CONTRACT is the better "
                         "source and the generated side is emptier "
                         "than the source")
    a = ap.parse_args(argv)

    gen_path = os.path.join(a.rundir, "generated.csv")
    if not os.path.exists(gen_path):
        print("STOPPED: no generated.csv in {}".format(a.rundir))
        return 2
    src, src_note = read_table(a.src)
    gen, gen_note = read_table(gen_path)
    cols = ([c.strip() for c in a.columns.split(",") if c.strip()]
            if a.columns else None)

    m_src = P.measure(src, a.group_by, a.time_col, columns=cols)
    m_gen = P.measure(gen, a.group_by, a.time_col, columns=cols)
    print("source   {}".format(src_note))
    print("released {}".format(gen_note))
    for tag, m in (("SOURCE", m_src), ("RELEASED", m_gen)):
        if not m.get("published"):
            print("{} NOT PUBLISHED: {}".format(tag, m.get("why")))
            return 2
    print()
    for c in sorted(set(m_src["columns"]) | set(m_gen["columns"])):
        s = m_src["columns"].get(c) or {}
        g = m_gen["columns"].get(c) or {}
        print("COLUMN {}".format(c))
        for tag, d in (("SRC", s), ("GEN", g)):
            if not d:
                print("  {} ABSENT".format(tag))
                continue
            print("  {} recurrence {}".format(tag, sp(d.get("recurrence"))))
            print("  {} floor      {}".format(tag,
                                              sp(d.get("coincidence_floor"))))
            print("  {} EXCESS     {}".format(tag, sp(d.get("excess"))))
            print("  {} readable   {}".format(
                tag, "KEPT" if d.get("readable") else "HAVEN"))
        print()
    cmp = P.compare(m_src, m_gen)
    print("COMPARED {}".format(sp(cmp["compared"])))
    print("TRACKED {}".format(sp(cmp["tracked"])))
    print("NOT-READABLE {}".format(sp(cmp["not_readable"])))
    for m in cmp["misses"]:
        print("MISS {} src {} gen {} {}".format(
            m["column"], sp(m["source"]), sp(m["generated"]),
            m["direction"].upper()))
    if cmp.get("why"):
        print("WHY {}".format(cmp["why"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
