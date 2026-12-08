"""The goals scorecard must agree with itself.

WHY THIS EXISTS. `docs/goals_scorecard.md` is the document that
states how complete this product is, and nothing read it. Within
one session its per-goal HEADINGS said one thing and its summary
LIST said another, and the inconsistency was COMMITTED - because
an edit script asserted then wrote at the end, so a failing second
assertion silently discarded a first edit that had succeeded.
Two numbers on one page disagreeing is this project's own alarm,
and the page carrying its completeness claim had no alarm on it.

WHAT IS LOAD-BEARING HERE is arithmetic, not prose: the headings,
the summary list and the stated overall are three statements of the
same thing, so they can be checked against each other. A reader
given "~90% complete" and a list of eight numbers should be able to
add them up - this project's own rule about a report stating a total
the reader can check against.

It deliberately does NOT grade the percentages. They are judgments,
the page says so, and a check that tried to verify a judgment would
be asserting a feeling.
"""

import io
import os as _os
import re
import sys
from pathlib import Path

sys.path.insert(0, _os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))))

PASS = FAIL = 0
ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "goals_scorecard.md"


def check(label, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("ok  {:2d}  {}".format(PASS + FAIL, label))
    else:
        FAIL += 1
        print("FAIL: {}".format(label))


HEAD = re.compile(r"## Goal (\d) .*?\*\*~(\d+)%\*\*")
SUMMARY = re.compile(
    r"Equal-weighting the eight goals: \*\*~([\d.]+)% complete"
    r"\*\* as of\n[\d-]+ — ([\d, ]+)\.")


def headings(text):
    return dict((int(n), int(v)) for n, v in HEAD.findall(text))


def summary(text):
    m = SUMMARY.search(text)
    if not m:
        return None, None
    return (float(m.group(1)),
            [int(x) for x in m.group(2).split(",")])


def main():
    check("the scorecard exists where the suite looks for it - a "
          "check pointing at a path nobody writes passes "
          "trivially", DOC.exists())
    if not DOC.exists():
        print("{} FAILED".format(FAIL))
        sys.exit(1)
    text = io.open(str(DOC), encoding="utf-8").read()

    heads = headings(text)
    check("all EIGHT goals carry a heading with a percentage "
          "({} found) - a goal with no number is a goal nobody "
          "can be held to".format(len(heads)),
          sorted(heads) == [1, 2, 3, 4, 5, 6, 7, 8])
    check("...and every percentage is in range, so a typo cannot "
          "read as progress: {}"
          .format(", ".join(str(heads[i]) for i in sorted(heads))),
          all(0 <= v <= 100 for v in heads.values()))

    stated, listed = summary(text)
    check("the summary states an overall figure AND the per-goal "
          "list it came from, so a reader can add it up rather "
          "than taking it on trust",
          stated is not None and listed is not None
          and len(listed) == 8)
    if stated is None:
        print()
        print("{} FAILED".format(FAIL))
        sys.exit(1)

    want = [heads[i] for i in sorted(heads)]
    check("THE HEADINGS AND THE SUMMARY LIST AGREE: {} against "
          "{}. They disagreed once and the inconsistency was "
          "committed, because an edit script asserted then wrote "
          "at the end and threw away the edit that had worked"
          .format(want, listed), want == listed)
    computed = sum(want) / 8.0
    # EXACT AGAINST THE MEAN ROUNDED THE WAY THE PAGE PRINTS IT,
    # because no TOLERANCE can discriminate at the half.
    #
    # The eight goals average exactly 93.25, and a 0.05 bar
    # passes BOTH 93.2 and 93.3 - float arithmetic puts each of
    # them 0.0499999... away. The old bar was 0.1 and passed a
    # page stating 93.3 against a computed 93.2 while the
    # check's own message printed both numbers side by side:
    # two numbers disagreeing on one line, which is this
    # project's alarm even when something tolerates it.
    # Tightening it to 0.05 changed nothing, which is how the
    # real problem surfaced - the comparison had to stop being
    # a tolerance.
    rounded = round(computed, 1)
    check("...and the stated overall EQUALS the mean of those "
          "eight, rounded as the page rounds it: {:.1f} stated "
          "against {:.1f} - exact, not within a tolerance, "
          "because the mean is {:.2f} and no tolerance can tell "
          "93.2 from 93.3 at a half"
          .format(stated, rounded, computed),
          abs(stated - rounded) < 1e-9)

    # STRUCTURE, not judgment. A goal that is short of 100 owes a
    # reader the reason, and this page's whole value is that the
    # remaining work is NAMED rather than summed.
    sections = re.split(r"\n## Goal ", text)[1:]
    missing = []
    for sec in sections:
        num = int(sec[0])
        if heads.get(num, 0) >= 100:
            continue
        if "What remains" not in sec:
            missing.append(num)
    check("every goal under 100% carries a `What remains` "
          "section, because a percentage with no named gap is a "
          "feeling{}".format(
              "" if not missing
              else " - missing for {}".format(missing)),
          not missing)
    check("...and the page says in its own words that the "
          "percentages are JUDGMENTS while the numbers beside "
          "them are not, so a reader is not invited to treat a "
          "judgment as a measurement",
          "The percentages are judgments" in text)

    # A RETIRED ITEM MUST SAY WHAT RETIRED IT. The page carried
    # "What remains on dynamics is named and NOT yet measurable
    # here" for days after the real extract had measured it and
    # refuted it - a reader of a progress document acts on a line
    # like that, and it is the page's whole job not to be stale.
    #
    # The check is about SHAPE rather than about any one item: a
    # struck-through remaining-item (`~~...~~`) must carry a word
    # that says what settled it, because a crossed-out line with
    # no verdict beside it reads as abandoned rather than closed.
    _struck = [ln for ln in text.splitlines()
               if ln.strip().startswith("- ~~")]
    check("the page strikes through at least one remaining item, "
          "so the check below is not passing on an empty list "
          "({} struck)".format(len(_struck)),
          len(_struck) >= 3)
    # A DATE, NOT A WORD LIST. The first version of this check
    # kept a tuple of closing verbs - MET, DONE, EXISTS - and
    # went red on items that said LANDED, ANSWERED and PARTLY
    # ADDRESSED. A hand-kept vocabulary goes stale the day
    # somebody writes a different verb, which is the same
    # objection this project makes to a hand-kept dependency
    # list. Every genuine closure here cites WHEN it was settled,
    # so the date is the self-maintaining form.
    _lines = text.splitlines()
    _bare = []
    for _i, _ln in enumerate(_lines):
        if not _ln.strip().startswith("- ~~"):
            continue
        _blk = " ".join(_lines[_i:_i + 8])
        if not re.search(r"20\d\d-\d\d-\d\d", _blk):
            _bare.append(_ln.strip()[:60])
    check("...and every struck item cites WHEN it was settled, "
          "because a crossed-out line with no date beside it "
          "reads as abandoned rather than closed: {}".format(
              ", ".join(_bare) or "none bare"),
          not _bare)

    # ---- CLAIMS THE PAGE MAKES ABOUT THE CODE --------------------
    # WHY THIS EXISTS. Correcting a stale line once is worth an
    # hour; the line going stale again is worth the same hour
    # forever. A wrong status document is how the cloud team came
    # away believing this project needs a graph database and
    # serverless functions, so the deliverable was never the
    # correction - it is this table.
    #
    # Each entry pairs a phrase the page asserts with a predicate
    # that must STILL BE TRUE for the assertion to hold. When the
    # work gets done the predicate goes False and the suite goes
    # red NAMING the paragraph to rewrite. That is this project's
    # own rule - an outstanding item must name a measurement that
    # still fails today - mechanised rather than remembered.
    #
    # It deliberately covers only claims about CODE. A claim about
    # a person's judgment, or about another team's account, cannot
    # be pinned to a predicate and pretending otherwise would be a
    # check that asserts a feeling.
    sign_src = (ROOT / "scripts" / "signoff.py").read_text(
        encoding="utf-8")
    import synthkit.sets as _sets
    import synthkit.dp as _dp

    def _reads(src, name):
        return '"{}"'.format(name) in src or "'{}'".format(name) in src

    CLAIMS = [
        ("signoff-states-when-it-has-no-attack-numbers", "Goal 6",
         "the page says so when it carries no attack numbers, "
         "and shows each result beside its control when it does",
         "CARRIES NO MEASURED" in sign_src
         and "positive_control" in sign_src),
        ("signoff-rolls-up-gate-and-disobedience", "Goal 6",
         "it DOES roll up the gate and disobedience",
         _reads(sign_src, "fidelity.json")
         and "disobedience" in sign_src),
        ("expand-cap-is-24-and-not-a-flag", "Goal 3",
         "only 24 tokens per set column, and no flag reaches it",
         _sets.EXPAND_CAP == 24
         and "expand-cap" not in (ROOT / "synthkit" / "pipeline.py")
         .read_text(encoding="utf-8")),
        ("dp-covers-the-weights-not-the-output", "Goal 2",
         "the output is NOT differentially private - stages "
         "remain unaccounted",
         len(_dp.UNACCOUNTED_STAGES) > 0),
        ("determination-residual-needs-a-written-scope", "Goal 2",
         "the residual element needs a WRITTEN scope",
         "residual" in (ROOT / "synthkit" / "determination.py")
         .read_text(encoding="utf-8")),
    ]

    check("the claims table is not empty - a table that pins "
          "nothing passes trivially, which is the worst kind of "
          "clean", len(CLAIMS) >= 5)

    stale = [(g, c) for _i, g, c, ok in CLAIMS if not ok]
    check("every claim the page makes about the CODE still holds "
          "today{}".format(
              "" if not stale else " - STALE: " + "; ".join(
                  "[{}] {}".format(g, c) for g, c in stale)),
          not stale)

    # THE MARKER IS EXACT, because the first version of this check
    # matched the claim's distinctive WORDS anywhere on the page -
    # and those words live in several paragraphs, so deleting the
    # pinned one changed nothing and the check could not fail.
    # A check that cannot fail is the thing this suite exists to
    # prevent, and it had one.
    orphan = [i for i, _g, _c, _ok in CLAIMS
              if "<!-- claim: {} -->".format(i) not in text]
    check("...and every pinned claim still has its paragraph on "
          "the page, matched on an EXACT marker{}".format(
              "" if not orphan else " - ORPHANED: " + ", ".join(orphan)),
          not orphan)

    # ---- AN ITEM CALLED OPEN MUST NOT ALREADY BE CLOSED ----
    #
    # Found 2026-12-07 by re-measuring the carried list instead of
    # reading it: of five items the sprint board called "genuinely
    # open", THREE had already been closed by measurements
    # recorded in this project's own notebook. A board that lists
    # a finished item as open sends the next person at work that
    # is done, which costs exactly what a stale number costs - and
    # this file already records the lesson twice, about a
    # presence/count defect that did not reproduce and a pandas
    # warning intervening work had removed.
    #
    # EACH CLOSURE MUST BE BACKED BY THE RECORD, not by this list.
    # A hand-kept list of "things that are done" is the same debt
    # one layer up, so the phrase that closed each item has to be
    # findable in the notebook or the check fails.
    #
    # AND THE SCOPE IS CURRENT CLAIMS ONLY. Historical sections
    # legitimately say what was believed when they were written -
    # this project keeps a run's own fidelity.json untouched for
    # exactly that reason - so the rule applies to paragraphs that
    # frame something as open NOW.
    CLOSED = [
        ("the ring-adjacency ceiling",
         ["ring-adjacency", "ring ceiling"],
         "RING-ADJACENCY CEILING DOES NOT EXIST"),
        ("vehicle and device serial numbers",
         ["vehicle and device"],
         "A VIN IS NOT SHAPELESS"),
        # The phrase has to be the record's OWN. My first version
        # invented "reaches a great-grandparent", which is not in
        # the notebook, and the backing check caught it - which is
        # the whole reason that check exists.
        ("three-or-more-hop couplings",
         ["three-or-more-hop"],
         "THREE HOPS WAS UNREACHABLE"),
        # ADDED after the four-hop item went stale TWICE - once in
        # MT-4's own entry and once in a correction I wrote the
        # same morning. MT-5 measured it at 93% of source with
        # nothing detecting it, because each link's enforcement
        # composes along a chain.
        ("four-or-more-hop couplings",
         ["four or more hops are not measured",
          "four-hop is unmeasured",
          "four or more is still unmeasured"],
         "A four-hop coupling lands at 93%"),
        # ADDED 2026-12-07. The four-hop closure left FIVE hops on
        # the no-composition shape as the narrowed gap, and the
        # board carried "bound 4 carries depth 5" as an INFERENCE
        # from detection counts. Carriage is measured now, with a
        # destroyed arm beside it, so the phrase to hold is the
        # record's own.
        #
        # THIS ENTRY IS CARRIED BY THE BACKING CHECK ONLY, and
        # that is said rather than left implied. The stale-framing
        # check works at PARAGRAPH level, and this needle lives in
        # a table row that already acknowledges four other
        # closures - so its ACK is satisfied by its neighbours and
        # a mutation that reframes the five-hop item as open does
        # NOT turn it red. Measured, not assumed: stripping the
        # strike-through gave zero failures. The backing check
        # does bite - swapping the phrase for an invented "FIVE
        # HOPS CARRIES AT ANY BOUND" fails it by name, which is
        # the fault that check was written for after I invented
        # "reaches a great-grandparent".
        # ADDED 2026-12-07. DP-3 left this as "one measurement,
        # not a build" and it is measured: the extract's latent
        # cloud is lumpy on all three of the clouds the engine
        # fits a mixture to.
        #
        # CARRIED BY THE BACKING CHECK ALONE. I first wrote that
        # the stale-framing check could fire here too, and it
        # cannot: that check requires one of the OPEN_FRAMING
        # phrases and this bullet carries none, so stripping the
        # strike-through gives ZERO failures - measured twice
        # before reading the condition. The backing check does
        # bite: swapping the phrase for an invented "THE LATENT
        # CLOUD TURNED OUT UNIMODAL" fails it by name.
        ("whether the real latent cloud is lumpy",
         ["lumpy enough for the mixture\n  cost to matter."],
         "THE REAL LATENT CLOUD IS LUMPY ON ALL THREE"),
        ("five hops with no composition path",
         ["measured there is REACH, not how well a coupling lands",
          "five-hop is unmeasured",
          "five hops are not measured"],
         "FIVE HOPS IS A SETTING, NOT A LIMIT"),
    ]
    OPEN_FRAMING = ("genuinely open", "stay parked", "stays parked",
                    "carried, unchanged", "what remains",
                    "still open", "unattributed")
    ACK = ("refuted", "closed", "done", "~~", "re-measured",
           "landed", "already")

    # THE MARKERS ARE THE POINT, NOT AN ANNOYANCE. Both files are
    # on the team bundle's exclusion list, so NAMING them makes
    # the bundle's own self-scan refuse to finish - which it did,
    # and correctly: that scan has now caught three separate
    # suites referencing an excluded file. The exemption is by
    # LINE and not by file, so a genuine paste elsewhere in this
    # same suite is still caught.
    sp = ROOT / "docs" / "SPRINT.md"  # noqa: bundle-scan
    rec = ROOT / "CONVENTIONS.md"
    if not sp.exists() or not rec.exists():
        # A skipped check still emits a line, so the count stays
        # one number across both trees - and a silent skip reads
        # as a pass, which is the fault this suite exists to
        # catch.
        print("NOTE  the open-vs-closed check needs the sprint "  # noqa: bundle-scan
              "board and the lab notebook, which the team bundle "
              "excludes - SKIPPED, not passed")
    else:
        sp_t = sp.read_text(encoding="utf-8")
        rec_t = rec.read_text(encoding="utf-8")

        unbacked = [n for n, _, phrase in CLOSED
                    if phrase not in rec_t]
        check("every item this check calls CLOSED is backed by the "
              "measurement in the record, so the list is not a "
              "bare claim of its own: {}".format(
                  ", ".join(unbacked) or "all backed"),
              not unbacked)

        stale = []
        for para in re.split(r"\n\s*\n", sp_t):
            low = para.lower()
            if not any(f in low for f in OPEN_FRAMING):
                continue
            if any(a in low for a in ACK):
                continue
            for name, needles, _ in CLOSED:
                if any(nd.lower() in low for nd in needles):
                    stale.append(name)
        # A LIMITATION, STATED RATHER THAN LEFT TO BE FOUND. The
        # acknowledgement test is PARAGRAPH-level, so a paragraph
        # that acknowledges one closure can still carry a stale
        # claim about another - which is exactly what happened:
        # the carried-items table said three-hop was DONE and in
        # the same row said four-or-more was unmeasured, and the
        # ACK token from the first sentence skipped the second.
        # Tightening it to per-item would need the ACK adjacent to
        # the item, which is brittle on prose; the honest fix was
        # to correct the text and record that this check does not
        # catch that shape.
        check("no paragraph frames a CLOSED item as currently open "
              "without acknowledging the closure: {}".format(
                  ", ".join(sorted(set(stale))) or "none"),
              not stale)

    print()
    if FAIL:
        print("{} FAILED".format(FAIL))
        sys.exit(1)
    print("All {} checks passed.".format(PASS))


if __name__ == "__main__":
    main()
