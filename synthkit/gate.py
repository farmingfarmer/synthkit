"""The M0 gate as ONE computation, shared by the script and the bench.

WHY THIS IS A MODULE AND NOT TWENTY LINES IN TWO PLACES. The gate
began as numbers in a chat log and went unreachable when the pair
count moved; `scripts/m0_gate.py` fixed that by making it a script.
Then the bench needed to show the same verdicts, and copying the
criteria into gui.py is the exact mechanism by which two halves of
this codebase have repeatedly come to disagree - screening tokens
twice in two files, two categorical draw paths each reading the
blueprint. The computation lives here once; the script and the UI
both call it.

The bar, restated from the counts it was set at (124/132 direction,
116/132 close, when the run related 132 pairs):

    direction   >= 93.9%   of the pairs the run relates
    close       >= 87.9%
    inverted    == 0       absolute - an inverted relationship reads
                           as a finding, whatever the denominator

plus coverage, set token shares and the set EMPTY rate at full
marks where the run measured them at all.
"""
from __future__ import annotations

from typing import Any, Dict, List

DIRECTION_MIN = 0.939
CLOSE_MIN = 0.879
SET_AT = 132


def assess(fid: Dict[str, Any],
           bars: Dict[str, float] = None) -> Dict[str, Any]:
    """Judge a fidelity report against the gate.

    `bars` may override the DIRECTION and CLOSE thresholds - the
    two proportional criteria are POLICY, and the operator sets
    policy; the defaults remain the recorded ones, and a chosen
    bar is STATED beside its verdict so a reader always knows
    which contract a MET was met against. What is NOT a dial:
    INVERTED stays absolute at zero, because a relationship
    pointing the wrong way reads as a finding at any threshold;
    and the full-marks criteria (coverage, token shares, EMPTY,
    shapes, surfaces) stay full marks. Bars are clamped to
    [0.5, 1.0]: below half, "most patterns wrong" could read
    MET, which is not a policy this module will print.

    Returns {"criteria": [...], "met": bool, "pairs": int,
    "bars": {...}}; each criterion is {"name", "ok", "detail"}.
    Raises ValueError when the report relates no pairs - that is
    a finding, not a pass."""
    bars = bars or {}

    def _bar(name, default):
        try:
            v = float(bars.get(name, default))
        except (TypeError, ValueError):
            return default, False
        v = min(1.0, max(0.5, v))
        return v, abs(v - default) > 1e-9
    dir_bar, dir_custom = _bar("direction", DIRECTION_MIN)
    close_bar, close_custom = _bar("close", CLOSE_MIN)
    s = fid.get("summary") or {}
    pairs = int(s.get("pairs") or 0)
    if not pairs:
        raise ValueError(
            "this run related no pairs, so the gate cannot be read - "
            "that is a finding in itself, not a pass")

    def pct(num):
        return float(num or 0) / float(pairs)

    direction = pct(s.get("pairs_sign_ok"))
    close = pct(s.get("pairs_close"))
    inverted = int(s.get("pairs_inverted") or 0)

    crit: List[Dict[str, Any]] = []

    def add(name, ok, detail):
        crit.append({"name": name, "ok": bool(ok), "detail": detail})

    # THE SPLIT, STATED BESIDE THE HEADLINE. The `__has__` token
    # indicators are search machinery dropped before the file is
    # written, and mixing them into one percentage cost a round
    # trip: fixing the set columns took the pair count from 21 to
    # 115, so the absolute counts ROSE while the percentage FELL
    # and it read as a large regression. A reader given only the
    # percentage cannot tell an expanded measurement surface from
    # a real loss.
    own_n = s.get("pairs_own")
    scaf = s.get("pairs_scaffold") or 0
    own_note = ""
    if own_n and scaf:
        own_note = ("  [of these, {} are your own columns "
                    "({} direction, {} close, {} inverted) and "
                    "{} are set-token search scaffolding]"
                    .format(own_n, s.get("pairs_own_sign_ok"),
                            s.get("pairs_own_close"),
                            s.get("pairs_own_inverted"), scaf))

    add("direction kept", direction >= dir_bar,
        "{}/{} = {:.1%}  ({}){}".format(
            s.get("pairs_sign_ok"), pairs, direction,
            "need {:.1%}, YOUR bar - the recorded default is "
            "{:.1%}".format(dir_bar, DIRECTION_MIN)
            if dir_custom else
            "need {:.1%}, which is the {}/{} the gate was set "
            "at".format(dir_bar, 124, SET_AT),
            own_note))
    # THE OWN/SCAFFOLDING NOTE BELONGS ON THIS LINE TOO, and it
    # was only on `direction kept`. It matters MORE here, and
    # not in the direction a reader would guess: measured on the
    # real extract, close reads 120/137 = 87.6% over all pairs
    # and 23/27 = 85.2% over the operator's OWN columns. The 110
    # set-token scaffolding pairs are FLATTERING the total - a
    # 0/1 indicator tied to its own set survives better than a
    # clinical column does - so the headline number is kinder
    # than the file the operator receives.
    #
    # The criterion still judges the TOTAL, deliberately. This
    # project switched the INVERTED stop to the operator's own
    # columns because nobody can read a column that is not
    # there, and the same argument applies here - but switching
    # close would move a release gate's verdict on a bar that
    # was SET against the total, which is a product decision and
    # not a bug fix. So the stricter number is PRINTED beside
    # the one being judged, and whoever owns the bar can see
    # both.
    add("close", close >= close_bar,
        "{}/{} = {:.1%}  ({}){}".format(
            s.get("pairs_close"), pairs, close,
            "need {:.1%}, YOUR bar - the recorded default is "
            "{:.1%}".format(close_bar, CLOSE_MIN)
            if close_custom else
            "need {:.1%}, which is {}/{}".format(
                close_bar, 116, SET_AT),
            own_note))
    _own_inv = s.get("pairs_own_inverted")
    _inv_judged = inverted if _own_inv is None else int(_own_inv)
    _inv_scaf = max(0, inverted - _inv_judged)
    if _own_inv is None:
        _inv_detail = ("{} - absolute, and it stays absolute: an "
                       "inverted relationship reads as a finding "
                       "(this run predates the own/scaffolding "
                       "split, so every pair is counted)"
                       .format(inverted))
    elif _inv_scaf:
        _inv_detail = ("{} in your own columns - absolute, and it "
                       "stays absolute: an inverted relationship "
                       "reads as a finding. {} further inversion(s) "
                       "sit on set-token search scaffolding, which "
                       "is dropped before the file is written - "
                       "reported, not counted, because nobody can "
                       "read a column that is not there"
                       .format(_inv_judged, _inv_scaf))
    else:
        _inv_detail = ("{} - absolute, and it stays absolute: an "
                       "inverted relationship reads as a finding"
                       .format(_inv_judged))
    add("inverted", _inv_judged == 0, _inv_detail)

    cov_n, cov_d = s.get("coverage_ok"), s.get("columns")
    if cov_d:
        add("coverage", cov_n == cov_d, "{}/{}".format(cov_n, cov_d))
    tk_n, tk_d = s.get("set_tokens_ok"), s.get("set_tokens_compared")
    if tk_d:
        add("set token shares", tk_n == tk_d,
            "{}/{}".format(tk_n, tk_d))
    em_n, em_d = s.get("set_empty_ok"), s.get("set_empty_compared")
    if em_d:
        add("set EMPTY rate", em_n == em_d,
            "{}/{} - measured, and the token shares cannot see "
            "it".format(em_n, em_d))
    # SHAPE AND SURFACE CRITERIA - conditional, like the three
    # above: a run that measured none does not fail on absence.
    # Rank correlation is monotone, so a U-shaped relationship is
    # invisible to `close`; these two see what it cannot.
    sh_n, sh_d = s.get("shapes_ok"), s.get("shapes_compared")
    if sh_d:
        # THE TOTAL A READER CAN CHECK AGAINST, and the skips by
        # reason. This line read `6/9` on an extract publishing 281
        # curves - 3.2% of the contract, reported as a proportion
        # of itself, with nothing saying 272 were never looked at.
        # The surface criterion was fixed for exactly that and this
        # one never was.
        sh_pub = s.get("shapes_published")
        sh_ur = s.get("shapes_not_readable") or 0
        sh_sc = s.get("shapes_skipped_scaffolding") or 0
        sh_tr = s.get("shapes_skipped_thin_rows") or 0
        sh_fb = s.get("shapes_skipped_few_bins") or 0
        sh_cp = s.get("shapes_skipped_categorical") or 0
        # NOT `sh_sc` - that is the SCAFFOLDING count four lines
        # up, and reusing the name silently zeroed it so the
        # scaffolding clause vanished from the line. The same
        # shadowing fault as `gate.plain`, in the same file, in
        # the same session. The existing skip-bucket check caught
        # it.
        sh_sv = s.get("shapes_missed_surface_consumed") or 0
        _sh_tot = ""
        if sh_pub:
            _bits = []
            if sh_ur:
                _bits.append(
                    "{} NOT READABLE - their own sampling noise "
                    "reaches the bar".format(sh_ur))
            if sh_sc:
                _bits.append(
                    "{} on set-token scaffolding the reader never "
                    "receives".format(sh_sc))
            if sh_tr:
                _bits.append(
                    "{} on too few rows to bin".format(sh_tr))
            if sh_sv:
                _bits.append(
                    "{} of the misses are curves a published "
                    "SURFACE consumes - generation applies the "
                    "surface and never the individual curve, so "
                    "those are not curves the engine lost"
                    .format(sh_sv))
            if sh_cp:
                _bits.append(
                    "{} over a CATEGORICAL parent, whose grid holds "
                    "level labels rather than numbers, so this "
                    "measure cannot grade them at all".format(sh_cp))
            if sh_fb:
                _bits.append(
                    "{} with too few bins on one side".format(
                        sh_fb))
            _sh_tot = ("  [GRADED {} of {} curves the contract "
                       "PUBLISHES{}]".format(
                           sh_d, sh_pub,
                           "; " + "; ".join(_bits) if _bits
                           else ""))
        add("shapes tracked", sh_n == sh_d,
            "{}/{} effect curves within 0.35 sd - what `close` "
            "cannot see: a U-shape has no rank "
            "correlation{}".format(sh_n, sh_d, _sh_tot))
    su_n, su_d = s.get("surfaces_ok"), s.get("surfaces_compared")
    # A SURFACE WHOSE OWN NOISE REACHES THE BAR IS NOT READABLE, and
    # the line SAYS SO - absent, never false, on an older run that
    # did not measure it. A measure without a stated noise floor
    # manufactures findings at the thin end, and a thin end is where
    # a clinical extract's sparse columns live; a criterion that
    # quietly dropped them would read as every surface being fine.
    su_u = s.get("surfaces_not_readable")
    _unread = ("; {} NOT READABLE - their own sampling noise "
               "reaches the bar, which is a statement about how "
               "many rows fill their cells rather than about the "
               "synthetic data".format(su_u)) if su_u else ""
    # THE OWN/SCAFFOLDING SPLIT BELONGS ON THIS LINE TOO. A token
    # indicator is DERIVED from its set after the draw, so a
    # surface whose CHILD is one cannot be applied by the engine at
    # all - and on the real extract every single failing surface
    # was of that kind while every surface on the operator's own
    # columns tracked. A reader given one percentage cannot tell a
    # structural gap on search machinery from a fidelity gap on
    # their data, which is exactly why the pair criteria carry this
    # note.
    su_own, su_own_d = (s.get("surfaces_own_ok"),
                        s.get("surfaces_own_compared"))
    su_scaf = s.get("surfaces_scaffold") or 0
    _ssplit = ""
    if su_own_d and su_scaf:
        _ssplit = ("  [of these, {}/{} are on YOUR OWN columns and "
                   "{} have a derived token indicator as their "
                   "child, which the engine cannot apply a surface "
                   "to at all]".format(su_own, su_own_d, su_scaf))
    if su_d:
        add("interaction surfaces", su_n == su_d,
            "{}/{} two-variable surfaces within 0.35 sd - "
            "higher-order structure is not published, so nothing "
            "above two-way is measured{}{}".format(
                su_n, su_d, _ssplit, _unread))
    # DYNAMICS - a patient's course over TIME, conditional on the
    # data having repeat visits and a measurable order. Per-row
    # fidelity is blind to it: a file can match every marginal
    # and every pair and still have each patient's visits in the
    # wrong sequence, or no sequence at all. This criterion sees
    # whether within-patient structure (lag-1 persistence,
    # categorical stickiness) survived - the question every other
    # criterion cannot ask. A run on cross-sectional data
    # measures none and does not fail on absence.
    dy_n, dy_d = s.get("dynamics_ok"), s.get("dynamics_compared")
    if dy_d:
        # THE OWN-COLUMN SPLIT, for the same reason `direction
        # kept` and `close` carry theirs. On the real extract
        # EVERY listed dynamics miss is a set-token indicator
        # dropped before the file is written, so a bare 40/92
        # sends a reader after a trajectory problem in columns
        # they never receive.
        _dyo = s.get("dynamics_own_ok")
        _dyod = s.get("dynamics_own_compared")
        _dmiss = s.get("dynamics_misses")
        _dshow = s.get("dynamics_detail_shown")
        _dnote = ""
        if _dyod:
            _dnote = (" [of these, {}/{} are on YOUR OWN columns; "
                      "the rest are set-token search scaffolding "
                      "dropped before the file is written]"
                      .format(_dyo, _dyod))
        # AND A CAPPED LIST SAYS SO. 52 properties missed and 40
        # were listed, with nothing naming the gap - a reader
        # counting the list concluded there were forty.
        if _dmiss and _dshow is not None and _dmiss > _dshow:
            _dnote += (" [{} of the {} misses are listed, the "
                       "largest by size]".format(_dshow, _dmiss))
        add("dynamics tracked", dy_n == dy_d,
            "{}/{} within-patient properties within 0.15 - "
            "whether a patient's course over time survived, "
            "which per-row fidelity is blind to{}".format(
                dy_n, dy_d, _dnote))

    # THE DENOMINATOR'S OWN STORY, CARRIED BUT NOT GRADED.
    #
    # Every proportional criterion here is over the pairs the run
    # MEASURED, and for a week nobody could say how that number
    # related to the relationships the contract DECLARES - a
    # re-measure related 22 the run did not, and the cause was
    # chased from two totals because no artifact carried the
    # decomposition. `_pair_fidelity` now accounts for every
    # declared edge, and the gate passes it through so a reader
    # judging 133/148 can see what 148 is.
    #
    # Deliberately NOT a criterion. Adding one would change what
    # a MET means and make this run incomparable with the last,
    # which is the denominator fault wearing a fix. It is
    # context for the ones already here.
    _de = ((fid.get("relationships") or {}).get("declared_edges")
           or {})
    # AND THE DISTANCE, ON THE AXIS THE COMMERCIAL TOOLS
    # PUBLISH ON - carried for the same reason and under the
    # same rule. Every criterion above is a pass/fail on the
    # pairs the SOURCE relates; this is a continuous distance
    # over EVERY pair, so it moves when the engine moves and
    # it sees a generator inventing structure where there was
    # none. NOT a criterion: a bar for it would change what a
    # MET means on a threshold nobody has measured a basis
    # for, and this project does not move a bar and a number
    # in the same commit.
    _tv = fid.get("tvd") or {}
    _mg_b = fid.get("marginals") or {}
    # EVERY CRITERION CARRIES ITS READER-FACING NAME AND A LINE
    # SAYING WHAT IT IS FOR. Attached here rather than in a
    # renderer, so the bench, the sign-off page and the terminal
    # cannot each describe the same criterion differently - which
    # is the two-halves fault this file already records for the
    # gate's own numbers. The internal `name` is untouched: it is
    # the on-disk contract.
    for _c in crit:
        _c["plain"] = plain_name(_c.get("name", ""))
        _c["why"] = plain_why(_c.get("name", ""))
    # HOW SEVERAL COLUMNS MOVE TOGETHER ACROSS VISITS, carried
    # under the same rule as the two blocks above: REPORTED, not
    # gated. `dynamics tracked` grades each column's own course
    # and the pair criteria are correlations WITHIN a visit, so a
    # relationship that acts only ACROSS visits is invisible to
    # every criterion here - shuffling one column within each
    # patient leaves its marginal byte-identical and takes a
    # measured 0.538 coupling to 0.003. Adding a bar would change
    # what a MET means on a threshold nobody has measured a basis
    # for, which this project does not do in the same commit as
    # the measurement.
    _cl = s.get("cross_lag") or {}
    return {"criteria": crit,
            "met": all(c["ok"] for c in crit),
            "pairs": pairs,
            "declared_edges": _de,
            "cross_lag": dict(
                (k, _cl.get(k)) for k in (
                    "compared", "tracked", "not_readable",
                    "off_compared", "off_tracked",
                    "diag_compared", "diag_tracked",
                    "carried_compared", "carried_tracked",
                    "off_arithmetic", "misses_total",
                    "misses_shown", "column_sets_differ",
                    "columns", "misses", "why")),
            # REPORTED, NEVER GATED, AND CARRIED WHOLE. Nothing
            # downstream could see these: the measures reach
            # `fidelity.json` and the gate's own block is what the
            # sign-off page and the dashboard metrics read, so a
            # measurement that never entered here was invisible to
            # every reader of the verdict - the wired-to-nothing
            # fault, in the block built to carry reported numbers.
            # The whole dict travels rather than a picked key list,
            # because a list is a second place for the truth to
            # drift and `cross_lag` above already carries that
            # risk.
            #
            # AND THE GATE CANNOT SEE SPACING, WHICH A PAIRED REAL
            # ARM PROVED RATHER THAN ASSERTED: on a slice of the
            # extract the rhythm pass took `same_day_drift` from
            # 0.0509 to 0.0000 and left all NINE criteria
            # identical, on two files that differ by 142 rows. A
            # bar here would move a release verdict on a threshold
            # nobody has measured a basis for.
            "visit_spacing": s.get("visit_spacing"),
            "token_persistence": s.get("token_persistence"),
            "tvd": {"accuracy": _tv.get("accuracy"),
                    "univariate": (_tv.get("univariate")
                                   or {}).get("mean_tvd"),
                    "bivariate": (_tv.get("bivariate")
                                  or {}).get("mean_tvd"),
                    "pairs_measured": (_tv.get("bivariate")
                                       or {}).get("n")},
            # REPORTED, NOT GATED, like the distance above. The
            # per-column criteria ask about PRESENCE, CENTRE and
            # SPREAD; none of them asks whether a column's SHAPE
            # came out right, and the pair criteria are rank
            # correlations and cannot see it either.
            # THE FIELD NAMES ARE THE MEASURE'S OWN. This block
            # used to rename `worst_source_vs_output` to `worst`
            # on the way through, so one quantity had two names
            # depending on which dict a caller happened to hold -
            # and an hour was then spent "fixing" two renderers
            # that were reading the right key for the dict in
            # front of them. Carrying the names through means a
            # rename in `marginals` breaks the checks here rather
            # than a page somewhere.
            "marginals": dict(
                (k, _mg_b.get(k)) for k in (
                    "columns_measured", "off_source",
                    "worst_source_vs_output", "sampler_faults",
                    "no_power")),
            # THE SURFACE MEASURE'S OWN FIELD NAMES, for the
            # same reason as `marginals` above: a rename in
            # `curvecheck` must break a check here rather than a
            # page somewhere. `not_readable` is the only one the
            # criterion itself cannot express, because a criterion
            # has two sides and this is a third answer.
            "surfaces": dict(
                (k, (fid.get("surfaces") or {}).get(k))
                for k in ("compared", "tracked", "published",
                          "not_readable")),
            "bars": {"direction": dir_bar, "close": close_bar,
                     "custom": bool(dir_custom or close_custom)}}


# STATION REFERENCES ARE TOKENS, RENDERED BY EACH CALLER. When
# guidance names a place in the bench ("draw the Dashboard"), the
# text carries [[station]] and the caller decides the form: the
# bench renders a miniature station button the operator can press,
# the CLI prints the station's name. One text, two renderings -
# the same reason this module exists at all.
STATIONS: Dict[str, Dict[str, str]] = {
    "dashboard": {"num": "VIEW", "label": "Visualize",
                  "route": "map"},
    "fitsrc": {"num": "01", "label": "Source", "route": "measure"},

    "fitrun": {"num": "ALT", "label": "Fit", "route": "map"},
    "fitver": {"num": "02", "label": "Verdict",
               "route": "measure"},
}


def plain(text: str) -> str:
    """Render [[station]] tokens as plain names, for terminals."""
    for key, st in STATIONS.items():
        text = text.replace(
            "[[{}]]".format(key),
            "the {} {} station".format(st["num"], st["label"]))
    return text


# WHAT EACH CRITERION MEANS IN THE DATA, pass or fail, and how to
# INSPECT it yourself - shown under every verdict row, because a
# PASS the operator cannot check for themselves is just a claim.
# A PLAIN NAME FOR EVERY CRITERION, because the internal names are
# the thing a non-technical reader meets first and seven of the nine
# mean nothing outside this team. Asked for in review: "rather than
# just saying [the k rule] let's just explicitly put that out
# there" - the same complaint, one level up. The KEYS do not change:
# they are the on-disk contract, and renaming a published field is a
# format break wearing a copy-edit's clothes.
PLAIN_NAME: Dict[str, str] = {
    "direction kept": "Relationships point the same way",
    "close": "...and are about as strong",
    "inverted": "Nothing runs backwards",
    "coverage": "Every field is filled in as often as in real life",
    "set token shares": "Individual codes appear as often as they do",
    "set EMPTY rate": "\u201cNothing recorded\u201d is as common as in real life",
    "shapes tracked": "Relationships that bend keep their bend",
    "interaction surfaces":
        "Effects that depend on two things at once survive",
    "dynamics tracked": "A patient's course over time looks right",
}

# ...and one line saying what each is FOR, in the register somebody
# outside the team reads in. The longer EXPLAIN text below stays for
# a reader who wants the mechanism.
PLAIN_WHY: Dict[str, str] = {
    "direction kept":
        "If one thing rises with another in the real data, it must "
        "rise with it here too.",
    "close":
        "Not just the right direction - roughly the right size, so "
        "an effect is not reported as far weaker or stronger than "
        "it really is.",
    "inverted":
        "Something that falls in real life must not rise here. This "
        "is the one we refuse to release on: a reversed "
        "relationship reads as a finding, which is worse than a "
        "missing one.",
    "coverage":
        "A test recorded on one visit in five should still be "
        "recorded on about one visit in five.",
    "set token shares":
        "Each diagnosis, procedure and medication should turn up "
        "about as often as it really does.",
    "set EMPTY rate":
        "Visits where nothing was recorded are a fact about care, "
        "not a gap - they have to be as common here as in real "
        "life.",
    "shapes tracked":
        "Some relationships are not straight lines. Height against "
        "age rises then flattens, and a straight line is the wrong "
        "answer.",
    "interaction surfaces":
        "Where the effect of one thing changes depending on "
        "another. Harder to carry than a plain relationship, and "
        "this is where the engine is weakest.",
    "dynamics tracked":
        "How one visit relates to that same patient's next one. A "
        "per-visit check cannot see this at all.",
}


def plain_name(name: str) -> str:
    """The reader-facing name for a criterion, or the name itself.

    NOT `plain` - that name is taken by the station-token renderer
    above, and defining a second one silently replaced it: the
    terminal gate stopped expanding [[station]] tokens and printed
    the raw markup instead. Caught by calling it; nothing else
    would have.
    """
    return PLAIN_NAME.get(name, name)


def plain_why(name: str) -> str:
    """One line on what a criterion is for, in plain words."""
    return PLAIN_WHY.get(name, "")


EXPLAIN: Dict[str, Dict[str, str]] = {
    "direction kept": {
        "explain": "Of the relationships the source really "
                   "contains, how many still POINT THE SAME WAY in "
                   "the synthetic file. A falling relationship that "
                   "generates as rising would read as a false "
                   "finding.",
        "inspect": "In [[dashboard]], press and hold a correlation "
                   "heatmap: a cell that changes colour family "
                   "under the crossfade is a direction loss. The "
                   "pattern cards draw the worst as curves that "
                   "disagree about which way they run."},
    "close": {
        "explain": "How many relationships keep their STRENGTH - "
                   "the generated correlation within 0.2 of the "
                   "source's. A pair can point the right way and "
                   "still arrive diluted.",
        "inspect": "In [[dashboard]], hold a heatmap: the cells "
                   "that visibly blink are the drifted pairs, and "
                   "the gate-issues section there lists EVERY "
                   "drifted pair by name with its source, "
                   "generated and drift."},
    "inverted": {
        "explain": "Relationships that come out OPPOSITE to the "
                   "source. Worse than missing, because an "
                   "inverted relationship reads as a finding. The "
                   "bar is zero, always.",
        "inspect": "Any inverted pair is named in the gate-issues "
                   "section of [[dashboard]] and shows as mirrored "
                   "curves in its pattern card."},
    "coverage": {
        "explain": "Each column should be PRESENT (non-missing) at "
                   "the source's own rate, within 0.05. A miss "
                   "here usually means a column was read as the "
                   "wrong type upstream.",
        "inspect": "In [[dashboard]], every column's stats table "
                   "shows missing % original beside synthetic - "
                   "scan for rows where the two disagree."},
    "set token shares": {
        "explain": "Each published list token - a condition, a "
                   "medication - should appear at its source "
                   "frequency, within 0.05.",
        "inspect": "In [[dashboard]], the paired bars on each set "
                   "column draw original beside synthetic share "
                   "for every published token."},
    "shapes tracked": {
        "explain": "Each published effect CURVE re-measured on "
                   "both tables - the bend itself, not a "
                   "correlation. A U-shape has rank correlation "
                   "near zero, so the close criterion cannot see "
                   "it; this one can.",
        "inspect": "In [[dashboard]], the pattern cards draw each "
                   "curve three ways - published, original, "
                   "synthetic - and state the miss in sd; DEPARTS "
                   "is the same 0.35 bar this criterion gates."},
    "interaction surfaces": {
        "explain": "When two things act together, the effect can "
                   "be more than either one alone. A drug that "
                   "only matters in older patients is an example. "
                   "We find those pairs in the real data, then "
                   "check whether the synthetic file shows the "
                   "same thing. WHICH ENGINE MADE THE FILE "
                   "MATTERS HERE. One engine is handed these "
                   "pairs and uses them. The other works a "
                   "different way and never looks at them, so it "
                   "fails this line every time, by design. A FAIL "
                   "here does not mean the pattern is missing "
                   "from the file. The table that does not depend "
                   "on the engine is the combination-effect one "
                   "on [[dashboard]]: it asks which pairs the "
                   "data actually holds, rather than whether ours "
                   "survived. Only pairs are checked. Three "
                   "things acting together is not measured here.",
        "inspect": "The gate-issues section of [[dashboard]] names "
                   "any departing surface with its column pair "
                   "and gap - and the mined-interaction table on "
                   "the same page ranks the joint effects "
                   "actually present, with a published? column, "
                   "which is the number to read for this "
                   "question."},
    "dynamics tracked": {
        "explain": "Whether a patient still looks like the same "
                   "person from one visit to the next. Somebody "
                   "with high blood pressure at one visit "
                   "usually has it at the next, and the same "
                   "goes for which ward they are on. Every "
                   "other line on this page looks at one visit "
                   "at a time, so a file can pass all of them "
                   "and still put a patient's visits in no "
                   "order at all. This is the only line that "
                   "would notice.",
        "inspect": "In [[dashboard]], the patient-question section "
                   "reads each column's course original beside "
                   "synthetic; a column whose persistence "
                   "flattened is a course that did not survive."},
    "set EMPTY rate": {
        "explain": "Visits holding an EMPTY list in the source "
                   "should be empty at the same rate in the "
                   "synthetic file. Token shares cannot see this.",
        "inspect": "In [[dashboard]], each set column section "
                   "states the empty rate for both sides."},
}


# WHAT A FAIL MEANS AND WHAT TO DO NEXT, per criterion - here, in
# the shared module, so the bench and the script print the same
# words. A gate that says NOT MET and stops talking leaves the
# operator to invent next steps under pressure; these are stated in
# order of cheapness, and "proceed with the failure stated" is a
# legitimate option on the list, because the gate is a floor and
# not a release decision.
NEXT_STEPS: Dict[str, Dict[str, Any]] = {
    "direction kept": {
        "means": "Fewer pairs kept their sign than the bar - "
                 "relationships are being lost, not just weakened.",
        "steps": [
            "Read the dropped/trimmed section of findings.txt: a "
            "relationship found and then trimmed to break a cycle "
            "is invisible in the output, and the trims are counted "
            "there.",
            "Run 2-3 more seeds before believing a small margin. "
            "Use `--seed 11` and `--seed 37`, each into a NEW "
            "--out directory with all other flags identical. "
            "This measurement moves several points from one seed "
            "to the next, so one run cannot settle a small gap.",
            "Draw [[dashboard]] and read the pattern cards: a "
            "DEPARTS verdict names which relationships, in sd.",
            "If lags are off and the data is temporal, refit with "
            "lags - lagged pairs cannot be found without them."]},
    "close": {
        "means": "Direction survives but strength drifts on too "
                 "many pairs - the shapes are there, weaker or "
                 "stronger than the source.",
        "steps": [
            "Draw [[dashboard]]: each pattern card states the miss "
            "in standard deviations, and the gate-issues table "
            "lists every drifted pair by name.",
            "Run it again on 2-3 different seeds. This number "
            "moves several points on the seed alone, so a margin "
            "inside that much noise is a draw rather than a "
            "verdict. Exactly: run `python -m synthkit.cli fit "
            "--src THE_SAME_CSV --out A_NEW_DIRECTORY_YOU_CHOOSE "
            "--group-by THE_SAME_COLUMN --seed 11 --generate`. "
            "Then run it again with `--seed 37` into another new "
            "directory. The default seed is 20260731, so any "
            "other whole number gives a fresh draw. Keep every "
            "flag except --out and --seed identical. Open each "
            "run in [[fitver]] and compare the lines.",
            "Read the k-rule column in the gate-issues table of "
            "[[dashboard]]. A drifted pair is MARKED there when "
            "its column loses range to the published limit. That "
            "part of the drift is the ten-patient rule working as "
            "intended, not a fault to chase.",
            "Proceed with the number stated, when the use needs "
            "direction rather than exact strength - direction "
            "PASS with zero inversions means no false findings, "
            "only fainter ones. Say '76.5% close' to whoever "
            "receives the file rather than rounding it away."]},
    "inverted": {
        "means": "STOP. A generated relationship runs OPPOSITE to "
                 "the source. Inverted is worse than missing, "
                 "because it reads as a finding.",
        "steps": [
            "Do not send this file to anyone.",
            "Note the pair from the fidelity report and re-run one "
            "different seed: reproducible inversion is a defect to "
            "report, single-seed inversion is still a stop for "
            "THIS file.",
            "The sweep gate for code changes holds at zero "
            "inversions; a run that shows one is exactly what the "
            "gate exists to catch."]},
    "coverage": {
        "means": "A column is present at the wrong rate - the "
                 "classic signature of a column read as the wrong "
                 "type, which fails silently everywhere else.",
        "steps": [
            "Run the types check on the source and read EVERY "
            "column's type and sentinel share - seconds, and one "
            "glance catches what five minutes of discovery "
            "cannot.",
            "Check the long/EAV note: a concept+value extract "
            "needs --long, and a date parsed as labels shows up "
            "here first.",
            "Fix the reading, refit. Do not tune anything else "
            "until coverage passes - every other number is "
            "measured through it."]},
    "shapes tracked": {
        "means": "A relationship's SHAPE drifted - the synthetic "
                 "curve bends differently from the source's, even "
                 "if the correlation survived.",
        "steps": [
            "Open the departing claim's pattern card in "
            "[[dashboard]]: the gray and cardinal curves show "
            "WHERE along the range the shapes disagree.",
            "Check whether the drift sits at a k-screened tail - "
            "a bend the privacy rule flattened is the rule "
            "working.",
            "Re-run a second seed (`--seed 11` into a NEW --out "
            "directory, all other flags identical): single-seed "
            "shape gaps move, and one measurement is worth "
            "nothing here."]},
    "interaction surfaces": {
        "means": "A published two-variable surface did not "
                 "survive. FIRST establish which engine wrote the "
                 "file: the neural engine never reads these "
                 "surfaces, so it fails this by construction and "
                 "the finding is about the criterion's scope, not "
                 "the data. For the rules engine, which does "
                 "apply them, the child responds to the PAIR "
                 "differently in the synthetic file.",
        "steps": [
            "Read the MINED-interaction table in [[dashboard]] "
            "before anything else: it ranks the joint effects the "
            "source actually holds and says whether each has a "
            "published surface. The two engines were once run "
            "side by side on the real extract: one read 0.000 on "
            "every one of the top eight pairs, the other held "
            "the strong ones at full strength. So this line and "
            "that table can disagree. The table is the one that "
            "answers whether pairs are being reproduced at all.",
            "Read the surface's pair and gap in the gate-issues "
            "section of [[dashboard]] - the pair names the two "
            "columns whose joint effect drifted.",
            "RULES ENGINE ONLY - check the trimmed-parents "
            "report in findings.txt: a surface whose parent was "
            "cut to break a cycle cannot fire at generation. The "
            "neural engine has no trim machinery, so this step "
            "does not apply to it.",
            "Run a second seed before treating the gap as real. "
            "Use `--seed 11` into a NEW --out directory with all "
            "other flags identical. A fix for this was once "
            "shipped on seed 0 and failed completely on seed 3."]},
    "dynamics tracked": {
        "means": "A patient's COURSE OVER TIME drifted - values "
                 "that should persist from visit to visit, or "
                 "categories that should stick, came out with the "
                 "wrong within-patient structure (or none).",
        "steps": [
            "This is the neural engine's known limit: it generates "
            "row by row with invented patient identity but does "
            "NOT model a patient's sequence. A low score here is "
            "expected from it and honest - the rules engine "
            "publishes dynamics and scores where it does not.",
            "If the neural engine wrote this file and the use is "
            "longitudinal (anything computed ALONG one patient's "
            "timeline), say so in the sign-off: the output is "
            "faithful per row and per population, not per "
            "trajectory.",
            "For a longitudinal need, generate with the rules "
            "engine, which measures and applies within-patient "
            "persistence - or wait for dynamics in the neural "
            "path."]},
    "set token shares": {
        "means": "Published list tokens (conditions, medications) "
                 "generate at the wrong frequencies.",
        "steps": [
            "Run `python scripts/peek.py RUNDIR empty` - it "
            "separates a count-column fault from a set-draw fault "
            "from the run directory alone, and the fix differs.",
            "Read the refused-token count in findings.txt: tokens "
            "under the k floor are removed on purpose, and the "
            "price is reported in tokens per row."]},
    "set EMPTY rate": {
        "means": "Visits that hold an empty list in the source do "
                 "not in the generated file, or the reverse - "
                 "token shares cannot see this.",
        "steps": [
            "Run `python scripts/peek.py RUNDIR empty`: if the "
            "size partner is zero at the generated empty rate the "
            "count column is the cause; at the source rate, the "
            "set draw is.",
            "Check zero_share on the partner count column - excess "
            "zeros there drag the set empty with them."]},
}


def next_steps(assessment: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Guidance for each FAILED criterion, in the gate's own order.

    Returns [{"name", "means", "steps": [...]}] - empty when the
    gate is met, because advice under a green gate is noise."""
    out: List[Dict[str, Any]] = []
    for c in assessment.get("criteria") or []:
        if c.get("ok"):
            continue
        g = NEXT_STEPS.get(c.get("name"))
        if g:
            out.append({"name": c["name"], "means": g["means"],
                        "steps": list(g["steps"])})
    return out


def report(verdict, rundir) -> "tuple":
    """The gate verdict as text, ONE place - `synthkit gate`,
    scripts/m0_gate.py and any future caller print these same
    lines, because two renderings of one verdict is how the
    terminal and the bench would come to disagree.

    Returns (lines, exit_code)."""
    lines = []
    lines.append("M0 gate on {}".format(rundir))
    lines.append("")
    for c in verdict["criteria"]:
        lines.append("  {}  {:<18} {}".format(
            "PASS" if c["ok"] else "FAIL", c["name"], c["detail"]))
    # WHAT THE DENOMINATOR IS MADE OF, under the criteria that
    # rest on it. Printed whether the gate passes or fails,
    # because a reader judging "133 of 148" needs to know what
    # 148 counts - and for a week nobody could say, which is how
    # 22 declared relationships went unmeasured with no line
    # anywhere. Silent only when the run predates the account,
    # since absent is not the same fact as zero.
    # THE DISTANCE, ON THE AXIS A BUYER WILL COMPARE US ON.
    #
    # A measurement that never reaches a page might as well
    # not exist for the person deciding. Every criterion above
    # is a PASS/FAIL on the pairs the SOURCE relates; this is
    # a continuous distance over EVERY pair, so it moves when
    # the engine moves and it sees a generator inventing
    # structure where there was none. Printed as INFORMATION,
    # never as a verdict - the line says so itself, because a
    # number under a verdict list reads as a criterion.
    _tv = verdict.get("tvd") or {}
    if _tv.get("accuracy") is not None:
        lines.append("")
        lines.append(
            "  distance (not a criterion): accuracy {:.4f} - "
            "univariate {:.4f}, bivariate {:.4f} over {} "
            "pair(s)".format(
                _tv["accuracy"], _tv.get("univariate") or 0.0,
                _tv.get("bivariate") or 0.0,
                _tv.get("pairs_measured")))
        lines.append(
            "  total variation distance on discretised "
            "distributions over EVERY pair, not only the "
            "related ones;")
        lines.append(
            "  1.0 is identical. This is the form MOSTLY AI "
            "and SDV publish, so it can be compared "
            "directly.")
    # SHAPE, which no criterion above asks about. A column can
    # pass coverage, centre and spread and still put most of its
    # rows on one value.
    _mv = verdict.get("marginals") or {}
    # A COHORT TOO THIN TO READ MUST SAY SO. Without this branch a
    # run whose every numeric column falls under the measure's own
    # noise floor printed NOTHING about shape and read as clean -
    # which is the absent-measurement-reported-as-safe fault the
    # linkage element already refuses.
    # AND THE SAME FOR THE SURFACES. `interaction surfaces` is a
    # GATED criterion, so a run that can measure none OMITS it
    # rather than failing on absence - which means the only place a
    # reader learns the cohort was too thin to judge them is here.
    # A criterion that silently disappears is indistinguishable
    # from every surface being fine.
    _sf = verdict.get("surfaces") or {}
    _su_u = _sf.get("not_readable")
    if _su_u and not _sf.get("compared"):
        lines.append("")
        lines.append(
            "  interaction surfaces: NOT READABLE on this run - "
            "all {} comparable surface(s) have their own sampling "
            "noise at or above the 0.35 bar, so a faithful "
            "generator would fail them too. That is a statement "
            "about how many rows fill their cells, NOT about the "
            "synthetic data.".format(_su_u))
    elif _su_u:
        lines.append("")
        lines.append(
            "  interaction surfaces: {} further surface(s) are NOT "
            "READABLE and are counted in neither side of that "
            "criterion - their own sampling noise reaches the "
            "bar.".format(_su_u))
    if not _mv.get("columns_measured") and _mv.get("no_power"):
        lines.append("")
        lines.append(
            "  marginal shape (not a criterion): NOT READABLE on "
            "this run - all {} numeric column(s) have too few "
            "rows for the share bar to mean anything, so a "
            "distance here would be sampling noise".format(
                len(_mv.get("no_power") or [])))
    if _mv.get("columns_measured"):
        lines.append("")
        _off = _mv.get("off_source") or []
        lines.append(
            "  marginal shape (not a criterion): {} of {} numeric "
            "column(s) have more than the share bar of their rows "
            "in the wrong band against the SOURCE".format(
                len(_off), _mv.get("columns_measured")))
        if _off:
            lines.append("    " + ", ".join(_off[:8]))
            lines.append(
                "    worst {:.4f}; of these the SAMPLER's are: "
                "{}".format(
                    _mv.get("worst_source_vs_output") or 0.0,
                    ", ".join(_mv.get("sampler_faults") or [])
                    or "none - every gap here is the published "
                       "grid, which is a different fix"))
        else:
            lines.append(
                "    every numeric column tracks its own "
                "published marginal and its source")
        # AND THE ONES THAT COULD NOT BE READ AT ALL, named
        # beside the measured ones. A column whose own sampling
        # noise reaches the share bar is neither clean nor a
        # finding, and leaving it out of this line would make a
        # partly-unreadable cohort look like a short list of
        # healthy columns - which is the absent-measurement-
        # reported-as-safe fault.
        _npw = _mv.get("no_power") or []
        if _npw:
            lines.append(
                "    and {} column(s) could NOT be read at this "
                "row count - two samples of the same "
                "distribution would differ by more than the bar: "
                "{}".format(len(_npw),
                            ", ".join(r["column"]
                                      for r in _npw[:8])))
    _de = verdict.get("declared_edges") or {}
    if _de.get("declared"):
        lines.append("")
        lines.append(
            "  the contract DECLARES {} edge(s); this run "
            "measured {}".format(_de.get("declared"),
                                 _de.get("measured")))
        _skipped = [
            ("absent from the source frame", "absent_source"),
            ("absent from the generated frame",
             "absent_generated"),
            ("too thin or unmeasurable", "thin_or_unmeasurable")]
        for label, key in _skipped:
            n = _de.get(key) or 0
            if n:
                lines.append(
                    "    {:>4}  {}".format(n, label))
        if not _de.get("balances", True):
            lines.append(
                "    THE ACCOUNT DOES NOT BALANCE - declared {} "
                "against {} accounted for, so an edge is being "
                "dropped by a path nothing counts. That is a "
                "defect in the measurement, not in the data."
                .format(_de.get("declared"), _de.get("accounted")))
    lines.append("")
    failed = [c["name"] for c in verdict["criteria"]
              if not c["ok"]]
    if failed:
        lines.append("M0 NOT MET - {}".format(", ".join(failed)))
        lines.append("The two proportions restate counts set when "
                     "the run related {} pairs; this one relates "
                     "{}.".format(SET_AT, verdict["pairs"]))
        for g in next_steps(verdict):
            lines.append("")
            lines.append("  {} - {}".format(g["name"].upper(),
                                            g["means"]))
            for i, step in enumerate(g["steps"], 1):
                lines.append("    {}. {}".format(i, plain(step)))
        lines.append("")
        lines.append("A gate is a floor, not a certificate - and "
                     "NOT MET is a reading, not a wall.")
        return lines, 1
    lines.append("M0 MET on all {} criteria.".format(
        len(verdict["criteria"])))
    lines.append("One cohort, one seed. A gate is a floor, not a "
                 "certificate.")
    return lines, 0
