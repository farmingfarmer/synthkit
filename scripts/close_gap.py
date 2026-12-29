"""Which pairs fail `close`, and by WHAT MECHANISM.

WHY THIS EXISTS. `close` is the M0 criterion with the smallest
margin, and two attempts to improve it have been built and
REVERTED - both because they were aimed at a mechanism nobody
had measured on the run that was failing. The record is
explicit about the cost: a tier that lands one coupling can
cost more elsewhere than it gains, and only a control arm at
the same seed can tell.

So before anything is built, this says WHICH pairs miss and
groups them by the mechanism that would have to be fixed. It
reads artifacts a run already wrote - `fidelity.json` and
`blueprint.json` - and generates nothing.

IT DOES RECOMPUTE THE HEADLINE, THOUGH, and this docstring
claimed otherwise for as long as it existed. The buckets are
derived from the per-pair rows, so the count CAN part from the
gate's - it did, by three, on the real extract, because close
was taken by subtracting the misses and three pairs the
output cannot correlate at all fell into it. So the headline
is crossed against the run's own `pairs_close` and the
mechanism table is WITHHELD if they differ.

THE GROUPS ARE THE CANDIDATE FIXES. A gap concentrated in
cross-set-token pairs is a draw problem; one concentrated in
pairs whose columns lose magnitude to the published bound is
the k rule doing its job and is NOT a defect to chase; one
spread evenly over ordinary numeric pairs is the sampler.
Telling them apart is the whole point, because the first two
have been confused for each other before.
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import synthkit.sets as S                             # noqa: E402
from synthkit import blueprint as _B

WORDS = {"0": "zero", "1": "one", "2": "two", "3": "three",
         "4": "four", "5": "five", "6": "six", "7": "seven",
         "8": "eight", "9": "nine", "-": "minus", ".": "point",
         "+": "plus", "%": "percent", "/": "of"}


def say(x, nd=3):
    """Digits with their spelling, for the OCR channel."""
    s = ("{:+." + str(nd) + "f}").format(float(x))
    return "{} [{}]".format(s, " ".join(
        WORDS.get(c, c) for c in s))


def sayn(n):
    s = str(int(n))
    return "{} [{}]".format(s, " ".join(WORDS.get(c, c)
                                        for c in s))


def classify(row, bound_cols):
    """Which mechanism would have to be fixed for this pair.

    The ORDER matters: a pair can be several of these, and the
    first match is the one worth acting on. A bound-explained
    pair is named first because it is NOT a defect - the k rule
    removed the magnitude deliberately, and this project has
    already lost a day to reading that as a sampler bug.
    """
    a, b = row.get("child"), row.get("parent")
    sa, sb = S.is_scaffolding(a), S.is_scaffolding(b)
    tok_a = S.HAS in (a or "")
    tok_b = S.HAS in (b or "")
    if a in bound_cols or b in bound_cols:
        return "bound-explained (the k rule removed the magnitude)"
    if tok_a and tok_b:
        same = (a or "").split(S.HAS)[0] == (b or "").split(S.HAS)[0]
        return ("within-set token pair" if same
                else "CROSS-set token pair")
    if tok_a or tok_b:
        return "token against a plain column"
    if sa or sb:
        return "other scaffolding"
    return "ordinary numeric pair"


def surface(run, src_path):
    """Why the gate counts more pairs than a re-measure does.

    THE TWO SURFACES ARE NOT THE SAME, and until this was
    measured the difference was a hypothesis. The gate's
    `fidelity.json` was written by a run that expanded set
    tokens into `__has__` indicators with whatever cap that
    run was given; any later `compare()` re-derives those
    indicators through `prepare()`, which applies the module
    constant `EXPAND_CAP`. A pair whose indicator cannot be
    re-derived is SKIPPED, so the re-measure relates fewer
    pairs - and comparing one percentage against the other is
    comparing two questions.

    This counts both, so the claim rests on numbers rather
    than on reading the code.
    """
    import pandas as pd
    import synthkit.sets as _S
    from synthkit.discover import prepare
    bp = json.loads((Path(run) / "blueprint.json")
                    .read_text(encoding="utf-8"))
    fid = json.loads((Path(run) / "fidelity.json")
                     .read_text(encoding="utf-8"))
    df = pd.read_csv(src_path, dtype=str, keep_default_na=False,
                     encoding="utf-8-sig", low_memory=False)
    # THE SOURCE MUST BE THE ONE THIS RUN WAS BUILT FROM.
    # Nothing checked it, and a whole night of measurement
    # went against a different extract - 23,092 rows passed
    # where the run had recorded 55,428 - producing numbers
    # that looked perfectly reasonable and meant nothing.
    # ONE IMPLEMENTATION, which prefers the content digest -
    # a basename cannot identify a file when six of that name
    # and that row count exist on the machine holding the data.
    from synthkit import provenance as _prov
    if not _prov.guard(run, src_path, len(df)):
        return 2
    gb = bp.get("id_column") or bp.get("group_by") or "person_id"
    X = prepare(df, gb, ordinals=bp.get("ordinals") or None)[0]
    made = {c for c in X.columns if _S.HAS in c}

    wanted = set()
    for rel in (bp.get("relationships") or []):
        ch = rel.get("child")
        if ch and _S.HAS in str(ch):
            wanted.add(str(ch))
        for par in (rel.get("parents") or []):
            if _S.HAS in str(par):
                wanted.add(str(par))

    pub = {}
    for c, v in (bp.get("columns") or {}).items():
        mg = v.get("marginal") or {}
        if (mg.get("type") or "") == "list":
            pub[c] = len(mg.get("tokens") or [])

    print("WHY THE TWO SURFACES DIFFER  {}".format(
        Path(run).name))
    print("  the run RECORDED {} related pairs".format(
        (fid.get("relationships") or {}).get("compared")))
    print("  a re-measure through prepare() rebuilds {} token "
          "indicator column(s)".format(sayn(len(made))))
    print("  the blueprint's relationships NAME {} token "
          "indicator column(s)".format(sayn(len(wanted))))
    missing = sorted(wanted - made)
    print("  of those, {} CANNOT be rebuilt, so every pair "
          "touching them is skipped".format(sayn(len(missing))))
    print("  EXPAND_CAP is {} per set column, and the "
          "blueprint published:".format(sayn(_S.EXPAND_CAP)))
    for c in sorted(pub):
        print("      {:<24} {} token(s) published".format(
            c, sayn(pub[c])))
    if missing:
        print("  examples that cannot be rebuilt:")
        for m in missing[:6]:
            print("      {}".format(m))
    # AND THE SECOND HALF: IS THE TOKEN IN THE OUTPUT AT ALL?
    #
    # Rebuilding the indicator from the SOURCE is only half
    # the job - a pair is measured on both tables, so a token
    # the generated file never emits gives an all-zero
    # indicator there and the pair is skipped whatever the
    # cap does. Raising the cap recovered 57 pairs to 69 on
    # the real extract, not to 137, so the cap was A cause
    # and not the main one. This counts the other half.
    gen_p = Path(run) / "generated.csv"
    if gen_p.exists():
        g = pd.read_csv(gen_p, dtype=str,
                        keep_default_na=False,
                        encoding="utf-8-sig", low_memory=False)
        print("")
        print("  AND WHETHER THE OUTPUT CARRIES THE TOKEN AT "
              "ALL - a pair is measured on BOTH tables, so a "
              "token the generated file never emits is "
              "unmeasurable however the source is expanded:")
        for c in sorted(pub):
            if c not in g.columns or c not in df.columns:
                continue
            sep = ";"
            def toks(fr):
                out = set()
                for v in fr[c].fillna("").astype(str):
                    for t in v.split(sep):
                        t = t.strip()
                        if t:
                            out.add(t)
                return out
            st, gt = toks(df), toks(g)
            # THE OUTPUT COUNT CROSSES IN WORDS. It is the
            # number that decides whether a cap is binding,
            # and the digits channel off that screen turns a
            # 0 into an @.
            print("      {:<22} published {:>5}   in source "
                  "{:>5}   in OUTPUT {}".format(
                      c, pub[c], len(st), sayn(len(gt))))

        # AND WHY A PUBLISHED TOKEN CAN BE ABSENT.
        #
        # The independent per-token draw places round(p * n)
        # rows per token, which makes the marginal shares
        # exact by construction - and ROUNDS ANY TOKEN WHOSE
        # EXPECTED COUNT IS UNDER A HALF TO ZERO ROWS. That
        # is not sampling luck, it is deterministic erasure:
        # the same tokens vanish on every seed. This counts
        # how many published tokens that rule removes, which
        # separates "too rare to appear" from "a draw that
        # cannot represent it".
        nrows = len(g)
        print("")
        print("  AND WHY: the per-token draw places "
              "round(p x n) rows, so any published token with "
              "an expected count under a HALF gets ZERO rows "
              "- deterministically, on every seed:")
        tot_lost = 0
        for c in sorted(pub):
            mg = ((bp.get("columns") or {}).get(c)
                  or {}).get("marginal") or {}
            ps = [float(t.get("p") or 0.0)
                  for t in (mg.get("tokens") or [])]
            lost = [q for q in ps if q * nrows < 0.5]
            tot_lost += len(lost)
            print("      {:<22} {:>5} of {:>5} published "
                  "round to zero rows".format(
                      c, len(lost), len(ps)))
        print("      {:<22} {:>5} in total"
              .format("", tot_lost))

    # THE CONCLUSION, STATED ONLY IF THE NUMBERS SUPPORT IT.
    if missing and len(made) <= _S.EXPAND_CAP * max(1, len(pub)):
        print("")
        print("  ESTABLISHED: the re-measure rebuilds at most "
              "{} indicators per set column because "
              "`prepare()` applies EXPAND_CAP, while the run "
              "that wrote the blueprint expanded more. The "
              "two percentages are over DIFFERENT pair sets "
              "and must not be compared.".format(
                  sayn(_S.EXPAND_CAP)))
    elif not missing:
        print("")
        print("  The blueprint names no indicator that cannot "
              "be rebuilt, so the cap is NOT the cause here - "
              "whatever the difference is, it is somewhere "
              "else.")
    return 0


def classify_pairs(pairs, named, has="__has__"):
    """Three buckets, because they are three different findings.

    A pair on an indicator the blueprint NAMES should be on
    both surfaces, so its absence from one is a defect. A pair
    on an indicator it does NOT name is a re-measure deriving
    columns the contract never published - a surface
    difference, not a fault. A pair on plain columns is
    neither and has to be read on its own.

    Returned rather than printed so a check can assert the
    DECISION instead of the sentence - a message survives a
    mutation that changes which bucket a pair lands in.
    """
    nm = [x for x in pairs if any(c in named for c in x)]
    un = [x for x in pairs
          if not any(c in named for c in x)
          and any(has in c for c in x)]
    pl = [x for x in pairs if not any(has in c for c in x)]
    return {"named": sorted(nm), "unnamed": sorted(un),
            "plain": sorted(pl)}


def surface_verdict(n_new, n_rec):
    """Which hypotheses the SIGN of the difference permits.

    The whole cap story died on this one line of arithmetic: a
    surface narrowed by a cap relates FEWER pairs, so a
    re-measure relating MORE rules it out without needing to
    look at a single column. Kept as a function so the
    reasoning is pinned by a check rather than living in a
    print.
    """
    if n_new > n_rec:
        return "more"
    if n_new < n_rec:
        return "fewer"
    return "same"


def strength_census(extra, strengths):
    """Split the extra pairs by what their source figure IS.

    THREE CASES, not one average. A pair with a weak source
    correlation is a candidate for the training-split
    explanation; a pair whose source is NOT A NUMBER is
    UNMEASURABLE, which is a different and much more likely
    reason a run skipped it; and a pair with no figure at all
    is a third thing again. The first version of this folded
    the unmeasurable ones into 0.0, which both hid them and
    stopped either summary branch from firing.

    The counts must add up to the pairs handed in - a total a
    reader can check against the categories beneath it, which
    is this project's standing rule for any report that lists
    categories.
    """
    nums, nan, absent = [], 0, 0
    for pr in extra:
        if pr not in strengths:
            absent += 1
            continue
        v = strengths[pr]
        try:
            f = abs(float(v))
        except (TypeError, ValueError):
            nan += 1
            continue
        if f != f:
            nan += 1
            continue
        nums.append(f)
    return {"numeric": sorted(nums), "nan": nan,
            "absent": absent}


def edge_index(bp):
    """Every DECLARED edge in the blueprint, and every column
    that takes part in one.

    Read from the contract rather than inferred from names,
    because the question below is exactly whether a pair is in
    the contract.
    """
    edges, named = set(), set()
    for rel in (bp.get("relationships") or []):
        ch = rel.get("child")
        if not ch:
            continue
        named.add(str(ch))
        for par in (rel.get("parents") or []):
            edges.add((str(ch), str(par)))
            named.add(str(par))
    return edges, named


def edge_status(pair, edges, named):
    """Is this pair in the contract, and if not, how far out?

    THE CANDIDATE THIS TESTS. A run writes its fidelity from
    the relationships its blueprint DECLARES; a later
    `compare()` relates any pair whose source correlation
    clears the floor. If that is the difference, then the extra
    pairs are not pairs the run LOST - they are pairs it never
    undertook to measure, and the two surfaces answer two
    different questions rather than one of them being wrong.

    Five outcomes, because collapsing them would hide the
    distinction the question turns on: a declared edge missing
    from the run IS a defect; a pair of two declared columns
    that is not an edge between them is a correlation the
    contract never claimed; and "neither column declared" would
    mean the re-measure is relating columns the blueprint knows
    nothing about.
    """
    a, b = str(pair[0]), str(pair[1])
    if (a, b) in edges:
        return "declared"
    if (b, a) in edges:
        return "declared-reversed"
    if a in named and b in named:
        return "both-named-no-edge"
    if a in named or b in named:
        return "one-named"
    return "neither-named"


def orientation_artifacts(rec, new):
    """How many 'extra' pairs are the same pair, reversed.

    The ordered diff keys on (child, parent), so a pair the run
    recorded the other way round reads as missing from it and
    present in the re-measure - inflating a difference with
    pairs that are in both sets. Two lines settle it, which is
    cheaper than carrying it as a candidate, and this gap has
    already buried two candidates that were argued rather than
    measured.
    """
    extra = set(new) - set(rec)
    u_extra = (set(frozenset(x) for x in new)
               - set(frozenset(x) for x in rec))
    return len(extra) - len(u_extra)


def published_order(bp):
    """Each set column's published tokens, in published order.

    A FUNCTION rather than four lines inline, because the four
    lines read the WRONG FIELD NAME and no check could catch
    it: `token_ranks` is asserted against a planted order map,
    so the step that BUILDS the map was the one piece with
    nothing on it - and that is precisely where the bug was.
    Reading `token` where a list marginal writes `value`
    returned None for every entry and reported 29 real
    published tokens as unpublished, which read as a blueprint
    declaring relationships on tokens it does not publish.
    What refuted it was the contradiction: the names were
    `metoclopramide` and `Oral`, whose published shares are on
    record, so "not published" could not be true.

    Fifth instance here of writing the field name that sounds
    right instead of reading the contract - so the suite
    asserts this against a LIVE built blueprint, and a rename
    breaks the checks rather than somebody's report.
    """
    order = {}
    for c, v in (bp.get("columns") or {}).items():
        mg = v.get("marginal") or {}
        if (mg.get("type") or "") == "list":
            order[c] = [str(t.get("value"))
                        for t in (mg.get("tokens") or [])]
    return order


def token_ranks(pairs, order, cap, has="__has__"):
    """Where each extra pair's token sits in published order.

    The test that decides whether the run's token vocabulary
    accounts for the difference. Every extra token beyond a
    capped expansion's reach means the vocabulary explains them
    all; one INSIDE the cap means it does not, for that pair.

    Returned rather than printed, because a candidate that gets
    carried for a week on a story is what this whole module is
    cleaning up after.
    """
    beyond, inside, unknown = [], [], 0
    for pair in pairs:
        for col in pair:
            if has not in col:
                continue
            base, _, tok = col.partition(has)
            lst = order.get(base) or []
            if tok in lst:
                rk = lst.index(tok)
                (beyond if rk >= cap else inside).append(
                    (rk, base, tok))
            else:
                unknown += 1
    return {"beyond": sorted(beyond), "inside": sorted(inside),
            "unknown": unknown}


def declared(run, src_path):
    """The declared-edge account, read off a live re-measure.

    WHY A MODE OF ITS OWN. The account is written by
    `_pair_fidelity` into whatever fidelity the run produced -
    so a run whose artifacts PREDATE it carries none, and the
    only way to see it for such a run is to measure again. Any
    run directory can therefore answer the question that cost a
    week: of the relationships this contract DECLARES, how many
    did the measurement actually reach, and what happened to
    the rest.

    Prints through the gate's own renderer, so this and the
    terminal and the bench cannot disagree about it.
    """
    import pandas as pd
    from synthkit.pipeline import compare
    from synthkit import gate as _gate
    bp = json.loads((Path(run) / "blueprint.json")
                    .read_text(encoding="utf-8"))
    gen_p = Path(run) / "generated.csv"
    if not gen_p.exists():
        print("STOP: no generated.csv in {}".format(run))
        return 1
    df = pd.read_csv(src_path, dtype=str, keep_default_na=False,
                     encoding="utf-8-sig", low_memory=False)

    # ONE IMPLEMENTATION, which prefers the content digest.
    from synthkit import provenance as _prov
    if not _prov.guard(run, src_path, len(df)):
        return 2

    g = pd.read_csv(gen_p, dtype=str, keep_default_na=False,
                    encoding="utf-8-sig", low_memory=False)
    gb = bp.get("id_column") or bp.get("group_by") or "person_id"
    fresh = compare(df, g, bp, gb, _B.time_column(bp),
                    ordinals=bp.get("ordinals") or None)
    acct = ((fresh.get("relationships") or {})
            .get("declared_edges") or {})
    if not acct:
        print("STOP: this build's compare() carries no "
              "declared-edge account, so there is nothing to "
              "read. Update the engine and measure again.")
        return 1
    print("DECLARED-EDGE ACCOUNT  {}".format(Path(run).name))
    for k in ("declared", "measured", "absent_source",
              "absent_generated", "thin_or_unmeasurable",
              "accounted"):
        print("  {:<24} {}".format(k, sayn(acct.get(k) or 0)))
    print("  {:<24} {}".format(
        "balances", "YES" if acct.get("balances") else "NO"))
    if not acct.get("balances"):
        print("  THE ACCOUNT DOES NOT BALANCE - an edge is "
              "being dropped by a path nothing counts. That is "
              "a defect in the measurement, not in the data.")
    for key, label in (
            ("absent_source", "absent from the source frame"),
            ("absent_generated",
             "absent from the generated frame"),
            ("thin_or_unmeasurable", "too thin or unmeasurable")):
        ex = (acct.get("examples") or {}).get(key) or []
        if ex:
            print("  {} - examples:".format(label))
            for pr in ex[:6]:
                print("      {} <- {}".format(
                    str(pr[0])[:40], str(pr[1])[:40]))
    # AND THE SAME LINES THE GATE PRINTS, from the gate's own
    # renderer, so no second rendering can drift from it.
    try:
        v = _gate.assess(fresh)
    except ValueError as exc:
        print("")
        print("  the gate cannot be read: {}".format(exc))
        return 0
    print("")
    for ln in _gate.report(v, run)[0]:
        print(ln)
    return 0


def pair_diff(run, src_path):
    """The two pair sets, diffed by NAME rather than by count.

    WHY A COUNT WAS NOT ENOUGH. Two surfaces were known to
    differ - the run RECORDED one number and a re-measure
    produced another - and every account of WHY was a story
    about the token cap told from the sizes alone. A count
    cannot say which pairs moved. This names them.

    AND THE FIRST THING IT KILLED WAS THE CAP STORY. Against
    the extract a run was actually built from, the re-measure
    relates MORE pairs than the run recorded, and a narrower
    surface cannot relate more. The cap was only ever
    plausible because the measurement had been pointed at the
    wrong source file.

    The classification is the useful part: an extra pair
    either touches a token indicator the blueprint NAMES - in
    which case both surfaces should hold it and its absence
    from one is a defect - or an indicator the blueprint does
    not name, which is this re-measure deriving its own
    columns and relating structure the contract never
    published. Those are different findings and a single
    number reports neither.
    """
    import pandas as pd
    import synthkit.sets as _S
    from synthkit.pipeline import compare
    bp = json.loads((Path(run) / "blueprint.json")
                    .read_text(encoding="utf-8"))
    fid = json.loads((Path(run) / "fidelity.json")
                     .read_text(encoding="utf-8"))
    gen_p = Path(run) / "generated.csv"
    if not gen_p.exists():
        print("STOP: no generated.csv in {}".format(run))
        return 1
    df = pd.read_csv(src_path, dtype=str, keep_default_na=False,
                     encoding="utf-8-sig", low_memory=False)

    # THE SAME PROVENANCE GUARD AS EVERY OTHER MODE. A diff
    # against a source that never produced this output names
    # pairs that mean nothing, and reads exactly like one that
    # does.
    # ONE IMPLEMENTATION, which prefers the content digest.
    from synthkit import provenance as _prov
    if not _prov.guard(run, src_path, len(df)):
        return 2

    g = pd.read_csv(gen_p, dtype=str, keep_default_na=False,
                    encoding="utf-8-sig", low_memory=False)
    gb = bp.get("id_column") or bp.get("group_by") or "person_id"
    tc = _B.time_column(bp)
    fresh = compare(df, g, bp, gb, tc,
                    ordinals=bp.get("ordinals") or None)

    def pset(d):
        out = set()
        for r in ((d.get("relationships") or {}).get("pairs")
                  or []):
            c, par = r.get("child"), r.get("parent")
            if c and par:
                out.add((str(c), str(par)))
        return out

    rec, new = pset(fid), pset(fresh)

    # EVERY INDICATOR THE BLUEPRINT NAMES. The distinction the
    # whole classification rests on, read from the contract
    # rather than guessed from the column names.
    named = set()
    for rel in (bp.get("relationships") or []):
        ch = rel.get("child")
        if ch and _S.HAS in str(ch):
            named.add(str(ch))
        for par in (rel.get("parents") or []):
            if _S.HAS in str(par):
                named.add(str(par))

    # AND THE SAME DIFF IGNORING DIRECTION.
    #
    # The ordered diff keys on (child, parent), so a pair the
    # run recorded the other way round would read as missing
    # from it and present in the re-measure - inflating the
    # difference with pairs that are in both. That is not a
    # hypothesis worth carrying when it costs two lines to
    # settle, and this is the second candidate for this gap to
    # be checked rather than argued.
    u_rec = set(frozenset(x) for x in rec)
    u_new = set(frozenset(x) for x in new)

    print("THE TWO PAIR SETS, DIFFED BY NAME  {}".format(
        Path(run).name))
    print("  recorded by the run     {}".format(sayn(len(rec))))
    print("  related by a re-measure {}".format(sayn(len(new))))
    print("  in BOTH                 {}".format(
        sayn(len(rec & new))))
    print("")

    def census(pairs, label):
        # THREE BUCKETS, AND THEY ARE DIFFERENT NEWS. A pair on
        # a NAMED indicator missing from one side is a defect;
        # one on an UNNAMED indicator is a surface difference;
        # one on plain columns is neither and has to be looked
        # at on its own.
        if not pairs:
            print("  {}: none".format(label))
            return
        _b = classify_pairs(pairs, named, has=_S.HAS)
        b_named = _b["named"]
        b_unnamed = _b["unnamed"]
        b_plain = _b["plain"]
        print("  {}: {}".format(label, sayn(len(pairs))))
        print("      {:>5}  touch an indicator the blueprint "
              "NAMES  (both surfaces should hold these)"
              .format(sayn(len(b_named))))
        print("      {:>5}  touch an indicator it does NOT "
              "name  (this re-measure's own columns)"
              .format(sayn(len(b_unnamed))))
        print("      {:>5}  are on plain columns          "
              "     (neither explanation covers these)"
              .format(sayn(len(b_plain))))
        for bucket, tag in ((b_plain, "plain"),
                            (b_named, "named")):
            for c, par in sorted(bucket)[:6]:
                print("        [{}] {} <- {}".format(
                    tag, c, par))

    _flip = orientation_artifacts(rec, new)
    print("  ignoring DIRECTION, the re-measure adds {}"
          .format(sayn(len(u_new - u_rec))))
    if _flip > 0:
        print("    so {} of the extra pair(s) ARE in the "
              "recorded set, recorded the other way round - "
              "an ordering difference, not a missing pair"
              .format(sayn(_flip)))
    else:
        print("    so none of the difference is an orientation "
              "artifact - the extra pairs are absent from the "
              "recorded set in BOTH directions")
    print("")

    census(sorted(new - rec), "RE-MEASURE ONLY")
    census(sorted(rec - new), "RECORDED ONLY")

    # ---- IS THE EXTRA PAIR IN THE CONTRACT AT ALL?
    #
    # Three candidates for this gap have already died by
    # measurement - the token cap, the run's vocabulary, and
    # orientation. This is the fourth, and it is a question
    # about the CONTRACT rather than about the tooling: a run
    # writes its fidelity from the relationships its blueprint
    # DECLARES, while a re-measure relates any pair whose
    # source correlation clears the floor. If the extra pairs
    # are not declared edges, the run never undertook to
    # measure them and the two surfaces are answering two
    # different questions.
    _edges, _named = edge_index(bp)
    _extra = sorted(new - rec)

    # ---- HOW STRONG ARE THE EXTRA PAIRS IN THE SOURCE?
    #
    # The pair floor is 0.1. A run whose fidelity was measured
    # on the 85% TRAINING SPLIT sees the same correlations on
    # fewer patients, so a pair sitting just above the floor on
    # the whole cohort can fall below it on the split - and
    # would be absent from the run while present in a
    # re-measure, with no defect anywhere. If the extra pairs
    # cluster just above 0.1 that is the mechanism; if they are
    # strong, it is not, and no amount of resampling explains
    # them away.
    # A SOURCE CORRELATION THAT IS NOT A NUMBER IS A THIRD
    # CASE, and folding it into 0.0 hid it. The first reading
    # of this census printed `strongest nan` - which survived
    # the screen-read only because it is a WORD - and the two
    # summary branches, written as if every pair had a number,
    # both failed to fire. A pair whose source cannot be
    # computed is not a weak pair; it is an unmeasurable one,
    # and this project's rule is to count the categories a
    # reader can check rather than average over them.
    _str = {}
    for r in ((fresh.get("relationships") or {}).get("pairs")
              or []):
        c, par = r.get("child"), r.get("parent")
        if c and par:
            _str[(str(c), str(par))] = r.get("source")
    _sc = strength_census(_extra, _str)
    _nan, _absent = _sc["nan"], _sc["absent"]
    _vals = _sc["numeric"]
    if _vals:
        _near = [v for v in _vals if v < 0.15]
        print("")
        print("  HOW STRONG ARE THE EXTRA PAIRS IN THE SOURCE? "
              "(the pair floor is 0.10)")
        print("      weakest {:.3f}   median {:.3f}   "
              "strongest {:.3f}".format(
                  _vals[0], _vals[len(_vals) // 2], _vals[-1]))
        print("      {:>5}  sit under 0.15, within reach of the "
              "floor on a smaller sample".format(
                  sayn(len(_near))))
        print("      {:>5}  have a source correlation that is "
              "NOT A NUMBER - unmeasurable, not weak"
              .format(sayn(_nan)))
        print("      {:>5}  carry no source figure at all"
              .format(sayn(_absent)))
        print("      {:>5}  TOTAL, which must equal the extra "
              "pairs above".format(
                  sayn(len(_vals) + _nan + _absent)))
        if _nan:
            print("      A PAIR WHOSE SOURCE CANNOT BE "
                  "COMPUTED is the likeliest reason a run "
                  "skipped it: both sides must be numeric with "
                  "variance, and a token indicator that is "
                  "constant on one frame gives no correlation "
                  "at all. That is a SKIP, and a skip nobody "
                  "counts is invisible - which is exactly how "
                  "22 declared edges went missing without a "
                  "line in the report.")
        if _nan == 0 and len(_near) == len(_vals):
            print("      EVERY extra pair is marginal, so a "
                  "fidelity measured on the 85% training split "
                  "would plausibly drop them all - that is a "
                  "DENOMINATOR difference with no defect in "
                  "the engine, and it is testable by "
                  "re-measuring on a patient subsample.")
        elif not _near:
            print("      NOT ONE is marginal, so a smaller "
                  "sample does not explain them - the run "
                  "omitted strong declared structure and the "
                  "cause is in what it measured, not in how "
                  "many rows it had.")
    if _extra:
        _cens = {}
        for pr in _extra:
            st = edge_status(pr, _edges, _named)
            _cens.setdefault(st, []).append(pr)
        print("")
        print("  ARE THE EXTRA PAIRS IN THE CONTRACT? "
              "({} declared edge(s) in the blueprint)"
              .format(sayn(len(_edges))))
        for st in ("declared", "declared-reversed",
                   "both-named-no-edge", "one-named",
                   "neither-named"):
            got = _cens.get(st) or []
            print("      {:>5}  {}".format(
                sayn(len(got)), st))
            for pr in got[:3]:
                print("             {} <- {}".format(
                    str(pr[0])[:36], str(pr[1])[:36]))
        _dec = len(_cens.get("declared") or []) + len(
            _cens.get("declared-reversed") or [])
        if _dec == 0:
            print("      NOT ONE extra pair is a declared edge."
                  " The run wrote its fidelity from the "
                  "contract; this re-measure relates whatever "
                  "correlates. The two surfaces answer "
                  "DIFFERENT QUESTIONS, and the run did not "
                  "lose these pairs - it never undertook to "
                  "measure them.")
        else:
            print("      {} extra pair(s) ARE declared edges, "
                  "so the run omitted structure its own "
                  "contract claims - that is a defect, not a "
                  "difference of scope.".format(sayn(_dec)))

    # AND WHERE THE EXTRA PAIRS' TOKENS SIT IN THE PUBLISHED
    # ORDER, which is what turns a candidate into an answer.
    #
    # If the difference is the token vocabulary the run was
    # built with, the indicators it missed are the ones past
    # the position a capped expansion would have reached -
    # EXPAND_CAP per set column, by published order. If their
    # ranks are spread through the list instead, the
    # vocabulary is not the cause and the candidate dies here
    # rather than being carried another week.
    order = published_order(bp)
    _tr = token_ranks(sorted(new - rec), order,
                      _S.EXPAND_CAP, has=_S.HAS)
    beyond, inside = _tr["beyond"], _tr["inside"]
    unknown = _tr["unknown"]
    ranks = beyond + inside
    if ranks or unknown:
        print("")
        print("  WHERE THE EXTRA PAIRS' TOKENS SIT IN THEIR "
              "COLUMN'S PUBLISHED ORDER (cap is {} per set "
              "column):".format(sayn(_S.EXPAND_CAP)))
        print("      {:>5}  rank at or BEYOND the cap"
              .format(sayn(len(beyond))))
        print("      {:>5}  rank INSIDE the cap"
              .format(sayn(len(inside))))
        print("      {:>5}  token not in the published list at "
              "all".format(sayn(unknown)))
        for rk, base, tok in sorted(ranks)[:6]:
            print("        rank {:>5}  {}  {}".format(
                sayn(rk), base, tok))
        if ranks and not inside and not unknown:
            print("      EVERY extra token sits beyond a capped "
                  "expansion's reach, so the vocabulary the run "
                  "was built with accounts for all of them.")
        elif inside:
            print("      {} token(s) sit INSIDE the cap, so the "
                  "vocabulary does NOT account for the "
                  "difference on its own - that candidate is "
                  "refuted for those pairs."
                  .format(sayn(len(inside))))

    print("")
    _v = surface_verdict(len(new), len(rec))
    if _v == "more":
        print("  THE SIGN RULES OUT A NARROWER SURFACE: this "
              "re-measure relates MORE pairs than the run "
              "recorded, and a cap that removed columns could "
              "not do that. Whatever moves this number, it is "
              "not the token cap.")
    elif _v == "fewer":
        print("  The re-measure relates FEWER pairs, which is "
              "consistent with a narrower surface - see the "
              "--surface mode for whether the cap is the "
              "cause.")
    else:
        print("  The two counts agree, so there is no surface "
              "difference to explain in this run.")
    return 0


def main(argv):
    # A HELP REQUEST IS NOT A RUN. This script dispatches on
    # MEMBERSHIP in its argument list, so there is no parser to
    # refuse for it and it has to refuse for itself: exit ZERO
    # for --help, and WITHOUT doing any of the work. The standing
    # audit in `smoke_lint` exists for this class and its filter
    # keyed on the spelling `in sys.argv`, so a script taking
    # `sys.argv[1:]` and dispatching on the local list fell
    # outside it.
    if any(a in ("--help", "-h", "/?") for a in argv):
        print(__doc__ or "")
        print("usage: close_gap.py RUNDIR")
        print("       close_gap.py RUNDIR --surface SRC.csv")
        print("       close_gap.py RUNDIR --pairs SRC.csv")
        print("       close_gap.py RUNDIR --declared SRC.csv")
        return 0
    if not argv:
        print(__doc__)
        print("usage: close_gap.py RUNDIR")
        print("       close_gap.py RUNDIR --surface SRC.csv")
        print("       close_gap.py RUNDIR --pairs SRC.csv")
        print("       close_gap.py RUNDIR --declared SRC.csv")
        return 2
    if "--declared" in argv:
        rest = [x for x in argv if x != "--declared"]
        if len(rest) < 2:
            print("usage: close_gap.py RUNDIR --declared "
                  "SRC.csv")
            return 2
        return declared(rest[0], rest[1])
    if "--pairs" in argv:
        rest = [x for x in argv if x != "--pairs"]
        if len(rest) < 2:
            print("usage: close_gap.py RUNDIR --pairs SRC.csv")
            return 2
        return pair_diff(rest[0], rest[1])
    if "--surface" in argv:
        rest = [x for x in argv if x != "--surface"]
        if len(rest) < 2:
            print("usage: close_gap.py RUNDIR --surface SRC.csv")
            return 2
        return surface(rest[0], rest[1])
    run = Path(argv[0])
    fid_p = run / "fidelity.json"
    bp_p = run / "blueprint.json"
    for need in (fid_p, bp_p):
        if not need.exists():
            print("STOP: no {} in {}".format(need.name, run))
            return 1
    fid = json.loads(fid_p.read_text(encoding="utf-8"))
    bp = json.loads(bp_p.read_text(encoding="utf-8"))

    # THE KEY IS `relationships`, read from the file rather
    # than remembered. Writing the field name that sounds
    # right instead of the one the contract uses is a fault
    # this project recorded three times in one day.
    pf = fid.get("relationships") or {}
    rows = pf.get("pairs") or []
    if not rows:
        print("STOP: fidelity.json carries no per-pair rows - "
              "this run predates them, so the gap cannot be "
              "attributed. Re-run the fit to get them.")
        return 1

    # COLUMNS WHOSE MAGNITUDE THE k RULE TOOK. Reported by the
    # run itself, not inferred here - a diagnostic that decides
    # for itself which losses privacy explains would be free to
    # explain away anything.
    bound_cols = set()
    for c, v in (fid.get("spread") or {}).items():
        if isinstance(v, dict) and (v.get("beyond_bound_share")
                                    or 0) > 0.5:
            bound_cols.add(c)

    strong = [r for r in rows
              if r.get("kind") == "numeric"
              and abs(float(r.get("source") or 0)) >= 0.1]

    # THREE BUCKETS, EACH DECIDED BY ITS OWN TEST. A count
    # taken by SUBTRACTION hands every row it cannot judge to
    # whichever bucket it did not count - and this one handed
    # them to CLOSE, the flattering side. A pair whose
    # generated correlation is NOT FINITE is neither close nor
    # a miss: the output never emitted that token, so there is
    # nothing to correlate. On the real extract three pairs on
    # one never-emitted indicator read as close and the
    # headline said 130 where the gate said 127. Both NaN
    # tests below are False, so such a row lands in neither.
    def _mag(r):
        try:
            return abs(float(r.get("delta")))
        except (TypeError, ValueError):
            return float("nan")

    inside = [r for r in strong if _mag(r) <= 0.2]
    miss = [r for r in strong if _mag(r) > 0.2]
    nomeas = [r for r in strong if not math.isfinite(_mag(r))]
    if len(inside) + len(miss) + len(nomeas) != len(strong):
        print("STOP: the three buckets do not add up to the "
              "pairs related ({} + {} + {} against {}), so one "
              "row is counted twice or not at all."
              .format(len(inside), len(miss), len(nomeas),
                      len(strong)))
        return 1
    print("CLOSE GAP  {}".format(run.name))
    print("  pairs the source relates at 0.1 or more: {}"
          .format(sayn(len(strong))))
    print("  of those, within 0.2 (CLOSE): {}"
          .format(sayn(len(inside))))
    print("  MISSING close: {}".format(sayn(len(miss))))
    if nomeas:
        # WHAT IS KNOWN IS THAT THE RUN COULD NOT READ IT, and
        # the cause is NOT assumed. "A token the output never
        # emitted" was the obvious explanation and it is REFUTED
        # on run_vr_off: `procedures__has__Oxygen Therapy` is in
        # 1,955 of 57,684 generated rows, and all three of its
        # pairs correlate perfectly well when computed from the
        # written file (-0.047, +0.732, -0.030). So the variation
        # is in the DATA and absent from the FRAME THE RUN
        # MEASURED ON - an instrument gap, not an engine one -
        # and two of those three would have PASSED. Naming one
        # cause here would send the next reader at the engine.
        print("  NOT MEASURABLE: {} - the generated side had no "
              "variation to correlate IN THE FRAME THIS RUN "
              "MEASURED ON, so the pair is neither close nor a "
              "miss."
              .format(sayn(len(nomeas))))
        print("    Two causes, and they take opposite fixes: a "
              "published token the output never emitted (the "
              "engine), or an indicator the measurement frame "
              "failed to rebuild (the instrument). Compute the "
              "pair from generated.csv to tell them apart - on "
              "run_vr_off it was the instrument, and two of the "
              "three would have passed.")
        for r in nomeas[:6]:
            print("    {} <- {}  src {}  gen none"
                  .format(str(r.get("child"))[:28],
                          str(r.get("parent"))[:28],
                          say(float(r.get("source") or 0), 3)))
    if strong:
        print("  which is {}".format(
            say(100.0 * len(inside) / len(strong), 1)))

    # AND IT IS CHECKED AGAINST THE NUMBER IT IS EXPLAINING.
    # This file's docstring claimed it could not disagree with
    # the gate; it disagreed by three. A mechanism table printed
    # beside a count the release verdict does not share is a
    # breakdown of a different pair set, so the table is
    # WITHHELD rather than printed under a contradicting
    # number - the same rule `curve_why` already follows. An
    # ABSENT field is a weaker answer, not a mismatch.
    gate_close = (fid.get("summary") or {}).get("pairs_close")
    if gate_close is None:
        print("  (this run records no pairs_close, so the "
              "headline could not be crossed against the gate)")
    elif int(gate_close) != len(inside):
        print("")
        print("STOP: this disagrees with the gate. The run's own "
              "summary records {} close and this reads {}. One "
              "of the two is counting a different pair set, so "
              "the mechanism table is withheld rather than "
              "printed beside a number the release verdict does "
              "not share."
              .format(sayn(int(gate_close)), sayn(len(inside))))
        return 2

    # FADE AND OVERSHOOT ARE DIFFERENT FAULTS, and one count
    # hides that. A relationship the generator LOST is a draw
    # or a trim problem; one it INVENTED beyond the source is
    # a tier over-enforcing, and this project already records
    # the sweeps over-correlating dense neighbours (0.989
    # against a source 0.967). Treating them as one number
    # sends a fix at the wrong half.
    over = [r for r in miss
            if abs(float(r.get("generated") or 0))
            > abs(float(r.get("source") or 0))]
    fade = [r for r in miss if r not in over]
    print("")
    print("  FADED (the generator lost it):     {}"
          .format(sayn(len(fade))))
    print("  OVERSHOT (the generator invented): {}"
          .format(sayn(len(over))))

    # AND WHETHER THE PAIR SITS IN A CYCLE, because that is
    # the suspect for overshoot: the refinement sweeps pull
    # cyclic neighbours together, which helps a ring whose
    # true adjacent correlation is high and overshoots one
    # whose source correlation is only moderate.
    kids = {}
    for rel in (bp.get("relationships") or []):
        for par in (rel.get("parents") or []):
            kids.setdefault(par, set()).add(rel.get("child"))

    def cyclic(r):
        a_, b_ = r.get("child"), r.get("parent")
        return (b_ in kids.get(a_, ())) and (a_ in kids.get(b_, ()))

    if over:
        n_cyc = sum(1 for r in over if cyclic(r))
        print("    of the overshot, {} sit in a CYCLE (both "
              "directions in the graph)".format(sayn(n_cyc)))
        print("    their source correlations: {}".format(
            ", ".join("{:+.2f}".format(float(r.get("source") or 0))
                      for r in over[:8])))
        print("    and what they became:       {}".format(
            ", ".join("{:+.2f}".format(
                float(r.get("generated") or 0))
                for r in over[:8])))
    # THE SAME QUESTION OF THE PAIRS THAT PASSED, which is the
    # control: if cyclic pairs overshoot generally, the ones
    # inside 0.2 should lean high too.
    good = inside
    gc = [r for r in good if cyclic(r)]
    if gc:
        lean = sum(1 for r in gc
                   if abs(float(r.get("generated") or 0))
                   > abs(float(r.get("source") or 0)))
        print("    CONTROL - of {} cyclic pairs that DID pass, "
              "{} also lean high".format(sayn(len(gc)),
                                         sayn(lean)))

    groups = {}
    for r in miss:
        groups.setdefault(classify(r, bound_cols), []).append(r)
    print("")
    print("  BY MECHANISM - the group with the most pairs is "
          "where a fix would pay, and the bound-explained group "
          "is NOT a defect:")
    for g in sorted(groups, key=lambda k: -len(groups[k])):
        rs = groups[g]
        worst = max(abs(float(x.get("delta") or 0)) for x in rs)
        # THE COUNT IS SPELLED, because it is the number that
        # decides where a fix would pay and the digits channel
        # off the data machine's screen drops a zero: this very
        # table rendered the LARGEST group - ten cross-set token
        # pairs - as "1", which reads as the smallest. The drift
        # beside it was spelled all along; the count was not.
        print("    {:<46} {}  worst drift {}".format(
            g, sayn(len(rs)), say(worst)))

    print("")
    print("  THE TEN WORST, with their mechanism:")
    for r in sorted(miss,
                    key=lambda x: -abs(float(x.get("delta") or 0))
                    )[:10]:
        print("    {:<22} <- {:<22} src {} gen {}".format(
            str(r.get("child"))[:22], str(r.get("parent"))[:22],
            say(float(r.get("source") or 0)),
            say(float(r.get("generated") or 0))))
        print("       {}".format(classify(r, bound_cols)))

    # HOW MANY PAIRS A FIX WOULD HAVE TO LAND TO MOVE THE GATE.
    # Without this the groups are interesting and not
    # actionable - eleven pairs in a group sounds like a lot
    # until you learn the criterion needs two.
    bar = 0.879
    need = 0
    while strong and (len(inside) + need) \
            < bar * len(strong):
        need += 1
    print("")
    print("  TO CLEAR THE 87.9% BAR this run needs {} more "
          "pair(s) inside 0.2.".format(sayn(need)))
    if need == 0:
        print("  (this run already clears it - the question is "
              "head-room, not a failure)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
