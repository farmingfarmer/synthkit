"""Run the answer-key coherence check on a released file.

    python scripts/answer_key_check.py SRC.csv GEN.csv \
        --pair drg=principal_diagnosis

WHY THIS IS A SEPARATE COMMAND rather than a gate criterion. Which
column is the grouper's LABEL and which carries the code it was
derived from is a DECLARATION the operator makes - there is no
way to infer it, and inverting the two measures a different
question that would still return a plausible number. A criterion
that needs a declaration cannot be a default.

The share is REPORTED, never gated. A bar here would move a
release verdict on a threshold nobody has measured a basis for.

Reads with `synthkit.intake` so a .xlsx or .parquet export works
and so both files are read the way the pipeline reads them - a
wrong reader is the same class of fault as a wrong type, and this
project has paid for both.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from synthkit import coherence as C   # noqa: E402
from synthkit.intake import read_table  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", help="the real extract the key came from")
    ap.add_argument("gen", help="the released file carrying the key")
    ap.add_argument("--pair", action="append", default=[],
                    metavar="LABEL=CODE",
                    help="the answer-key column and the column it "
                         "is derived from, e.g. "
                         "drg=principal_diagnosis. Repeatable.")
    a = ap.parse_args(argv)
    if not a.pair:
        ap.error("at least one --pair LABEL=CODE: a run that "
                 "declared no pair has not been checked, which is "
                 "a different fact from one that passed")
    try:
        pairs = [C.parse_pair(p) for p in a.pair]
    except ValueError as e:
        ap.error(str(e))
    del pairs

    # `read_table` returns (frame, note) and the note says HOW it
    # was read. Printing it is not decoration: a reader that does
    # not say what it did is the silent-wrong-type fault waiting
    # to happen, and both files here go through it.
    src, src_note = read_table(a.src)
    gen, gen_note = read_table(a.gen)
    res = C.measure(src, gen, a.pair)

    print("answer-key coherence")
    print("  source   {} rows   {}".format(len(src), src_note))
    print("  released {} rows   {}".format(len(gen), gen_note))
    for p in res["pairs"]:
        print()
        print("  {} <- {}".format(p["label"], p["code"]))
        if p.get("skipped"):
            print("    NOT JUDGED: {}".format(p["skipped"]))
            continue
        print("    pairings the source contains      {}".format(
            p["source_pairings"]))
        print("    released rows judged              {}".format(
            p["rows_judged"]))
        print("      of those, the source pairs them {}  ({:.1%})".format(
            p["rows_supported"], p["share_supported"]))
        print("      the source never pairs them     {}".format(
            p["rows_unsupported"]))
        print("    rows with no label / no code      {} / {}".format(
            p["rows_no_label"], p["rows_no_code"]))
        if p["unsupported_total"]:
            shown = len(p["unsupported_named"])
            print("    {} distinct unsupported pairing(s); "
                  "showing {}".format(p["unsupported_total"], shown))
            for u in p["unsupported_named"]:
                print("      {} with {}   on {} row(s)".format(
                    u["label"], u["code"], u["rows"]))
    print()
    print("  REPORTED, NEVER GATED. A pairing the source contains can")
    print("  still be wrong for this row's OTHER codes - this is a")
    print("  floor on what a real grouper would say, not a substitute.")
    if not res["judged_any"]:
        print("  NOTHING WAS JUDGED, which is not a pass.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
