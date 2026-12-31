"""Discover, explain, blueprint and generate - one command, on a
machine this code has never run on.

    synthkit fit --src TIDY.csv --out DIR

IT LIVES IN THE PACKAGE BECAUSE `scripts/` IS NOT INSTALLED. This was
1,526 lines under `scripts/`, reachable only as `python
scripts/run_discovery.py` from a checkout - so `pip install synthkit`
shipped everything except the path the README leads with, and
`synthkit --help` listed eighteen subcommands, none of them this one.
`scripts/run_discovery.py` is still there and still works; it is now
a shim over this module, because the Windows guide names it and that
ritual is pasted by hand.

Writes into DIR, which the person running it chooses:

    catalogue.json   every claim with its evidence
    blueprint.json   the editable contract - marginals, effect curves,
                     dynamics, and a dial beside each measured value
    findings.txt     the same thing in sentences, for reading
    generated.csv    synthetic rows            (with --generate)
    fidelity.json    source against generated  (with --generate)

WRITTEN TO RUN WHERE IT CANNOT BE DEBUGGED. Progress prints per column
with a running clock, because 170 columns take minutes and a silent
process looks hung. Every failure that can be anticipated is caught
and explained in a sentence rather than a traceback. Nothing is
written outside DIR.

NOTHING HERE UPLOADS, PRINTS OR RETURNS A RECORD. The catalogue and
blueprint hold aggregates only - quantiles, level shares, response
curves, correlations. findings.txt names columns and shapes. If any of
it is to leave the machine, read it first; that is a decision for the
person holding the data, not for this script.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

from . import contradictions as _contra
from .measured import measured
from . import invariants as _invar
from . import provenance as _prov
from pathlib import Path

T0 = time.time()


def say(msg):
    print("[{:7.1f}s] {}".format(time.time() - T0, msg), flush=True)


def die(msg):
    print("\nSTOPPED: {}".format(msg), file=sys.stderr, flush=True)
    raise SystemExit(2)


def build_parser(prog=None, add_help=True):
    """The flags, defined ONCE.

    `synthkit fit` adopts this parser with argparse's `parents=`
    rather than restating fifteen flags in `cli.py`. Two copies of a
    flag list is how they come to disagree, and a flag that is
    accepted in one place and ignored in the other is the failure this
    project already has a rule about."""
    ap = argparse.ArgumentParser(
        prog=prog, add_help=add_help,
        description="Find patterns, explain them, and generate data "
                    "carrying them.")
    ap.add_argument("--src", required=True,
                    help="tidy CSV: one row per visit")
    ap.add_argument("--out", required=True,
                    help="output directory (you choose it; it is "
                         "created if missing)")
    ap.add_argument("--group-by", default="person_id",
                    help="the patient id column")
    ap.add_argument("--time-col", default="",
                    help="visit ordering column; detected if omitted")
    ap.add_argument("--force-implications", type=float,
                    default=None, metavar="COND",
                    help="FORCE an implied token into the "
                         "row wherever an implying token "
                         "was drawn, for published "
                         "conditionals at or above COND "
                         "(0.90 is the tier's bar). A "
                         "near-deterministic implication "
                         "cannot be reached by multiplying "
                         "a weight, and on the real extract "
                         "the worst misses read published "
                         "1.0 against achieved 0.0. Forcing "
                         "is capped at each token's own "
                         "published share, and a token over "
                         "half the rows keeps its own "
                         "placement. OFF by default: three "
                         "fixture seeds land 4-to-20, "
                         "9-to-19 and 13-to-28 more pairs "
                         "with no share over the bar, and a "
                         "fixture result is not the "
                         "standard for a default here.")
    ap.add_argument("--token-solve-scale", type=float,
                    default=None,
                    help="extra draw-measure-adjust passes "
                         "per published conditional pair, on "
                         "top of the base 24. The solve is "
                         "ITERATION-STARVED at a real "
                         "vocabulary: on a feasible "
                         "1,827-token frame with 400 pairs "
                         "it lands 27 of 400 at 24 passes "
                         "and 93 at 224, monotone, with the "
                         "token marginals unharmed in every "
                         "arm. 0.5 reaches the cap at 400 "
                         "pairs. DEFAULT 0, which is "
                         "byte-identical to every run made "
                         "so far - the evidence is from "
                         "fixtures and the paired real arm "
                         "decides it.")
    ap.add_argument("--solve-token-targets",
                    action="store_true",
                    help="ask the bisection for the "
                         "correlation each routed token "
                         "claim implies, instead of using "
                         "that number as a blend weight, and "
                         "place the least-free token first. A "
                         "two-valued child reaches only "
                         "phi(z)/sqrt(p(1-p)) of whatever it "
                         "is rank-matched to - 0.78 at a 0.35 "
                         "share, 0.58 at 0.10 - so every "
                         "routed indicator lands short by a "
                         "factor of its own share. OFF: three "
                         "fixture seeds read within-0.2 1/4 "
                         "to 2/4 with signs 4/4 both arms, "
                         "and a fixture result is not the "
                         "standard for a default here.")
    ap.add_argument("--no-token-cooccurrence",
                    action="store_true",
                    help="draw set tokens INDEPENDENTLY "
                         "within a row, as the engine did "
                         "before the published co-occurrence "
                         "structure existed. A CONTROL ARM, "
                         "not a recommended setting: on three "
                         "seeds of the real extract the "
                         "conditional draw gains close by 4, "
                         "7 and 5 pairs with direction up 2 "
                         "on every seed and zero own-column "
                         "inversions throughout.")
    ap.add_argument("--no-identities", action="store_true",
                    help="do NOT enforce the arithmetic "
                         "identities the blueprint published. "
                         "Enforcement makes a length of stay "
                         "agree with its own two dates - the "
                         "alternative held on 11.9%% of rows on "
                         "a "
                         "fixture - and it OVERWRITES a column, "
                         "so it moves that column against every "
                         "other one. This is the CONTROL ARM for "
                         "that cost, not a recommended setting")
    ap.add_argument("--no-reorder-dates", action="store_true",
                    help="do NOT put each entity's dates in visit "
                         "order. The reorder makes the file "
                         "self-consistent - `visit_number` and the "
                         "dates agree - and it moves a date "
                         "column's values against every non-date "
                         "column, which on a fixture costs 0.061 "
                         "of rank correlation on a date-driven "
                         "numeric. This is the CONTROL ARM for "
                         "that cost, not a recommended setting")
    ap.add_argument("--lags", action="store_true",
                    help="add col__prev features so a LAGGED "
                         "cross-column effect can be found at all")
    ap.add_argument("--generate", action="store_true",
                    help="also write synthetic rows and compare them "
                         "against the source")
    ap.add_argument("--patients", type=int, default=0,
                    help="how many patients to generate (default: as "
                         "many as the source had)")
    ap.add_argument("--sheet", default=None,
                    help="which worksheet to read, for .xlsx "
                         "input. The first sheet is used when "
                         "this is not given, and the run says "
                         "which one it took and what else was "
                         "in the book")
    ap.add_argument("--max-rows", type=int, default=0,
                    help="read only the first N rows - for a quick "
                         "first pass before committing to the full "
                         "extract")
    ap.add_argument("--exclude", default="",
                    help="comma-separated columns to leave out "
                         "entirely - bookkeeping the wrangler "
                         "computed rather than anything the clinic "
                         "recorded")
    ap.add_argument("--pair", action="append", default=[],
                    metavar="CHILD=PARENT",
                    help="DERIVE a coded column from the one that "
                         "determines it, instead of drawing it. A DRG "
                         "code and its description are one fact in two "
                         "columns; drawn independently they agree only "
                         "by coincidence - measured on the nairy "
                         "release, ZERO of the rows carrying both held "
                         "a pairing the source contains. The direction "
                         "is CHECKED: a parent that carries more than "
                         "one child in the source is REFUSED rather "
                         "than silently resolved. Repeat per pair.")
    ap.add_argument("--coded", action="append", default=[],
                    metavar="COL",
                    help="declare a column as a CODED VOCABULARY - a "
                         "label that happens to look like a number. "
                         "An MS-DRG (001-999) or an ICD-10 code read "
                         "as a quantity publishes quantiles, and "
                         "generation then interpolates BETWEEN codes "
                         "and emits arithmetic artifacts like 859.0. "
                         "A declared code is modelled as levels, is "
                         "screened to the values at least k PATIENTS "
                         "carry, and is NEVER replaced by an invented "
                         "label: every released value is a real code, "
                         "with the withheld share reported. Repeat "
                         "the flag per column.")
    ap.add_argument("--ordinal", action="append", default=[],
                    metavar="COL=a,b,c",
                    help="declare an ORDER on a categorical, lowest "
                         "first: --ordinal severity=mild,moderate,"
                         "severe. Repeatable. Nothing infers this - "
                         "mild/moderate/severe and north/south/east/"
                         "west look identical to any test on the "
                         "strings, and inventing an order the data "
                         "never declared is worse than missing it")
    ap.add_argument("--types-only", action="store_true",
                    help="stop after reporting how every column was "
                         "typed. Seconds instead of minutes, and it "
                         "is the check most likely to catch a fault "
                         "on a file nobody has looked at yet")
    ap.add_argument("--emit-spec", action="store_true",
                    help="also write tablespec.json - the fitted "
                         "marginals as an authorable TableSpec, so a "
                         "campaign can run on measured shape instead "
                         "of guessed. Relationships and dynamics do "
                         "NOT cross; the file says so itself")
    ap.add_argument("--enforce-constraints", action="store_true",
                    help="repair orderings the source never broke, "
                         "such as a visit ending before it began, by "
                         "SWAPPING the two values - which leaves both "
                         "columns' distributions exactly as they "
                         "were. Off by default because it changes the "
                         "output")
    ap.add_argument("--plant-outcome", action="append", default=[],
                    metavar="COLUMN=EFFECT",
                    help="with --emit-spec, plant a KNOWN outcome on "
                         "the measured covariates, e.g. "
                         "--plant-outcome creatinine=0.9 "
                         "--plant-outcome sex=M:0.4. Effects are in "
                         "STANDARD DEVIATIONS of that column. This is "
                         "what lets a vendor be graded on realistic "
                         "covariates against an answer key")
    ap.add_argument("--outcome-name", default="outcome",
                    help="what to call the planted outcome")
    ap.add_argument("--outcome-prevalence", type=float, default=0.25,
                    help="share of rows carrying the positive label; "
                         "the intercept is solved for it")
    ap.add_argument("--long", default="", metavar="CONCEPT=VALUE",
                    help="reshape a one-row-per-measurement extract "
                         "to one column per concept, e.g. --long "
                         "measurement_concept=value_as_number. The "
                         "shape is DETECTED and reported either way; "
                         "this performs the pivot")
    ap.add_argument("--dial", action="append", default=[],
                    metavar="COLUMN.NAME=VALUE",
                    help="tune a measured value before generating, "
                         "e.g. --dial age.shift=5 --dial "
                         "lab.scale=1.5 --dial patients.count=200. "
                         "Repeatable. What was asked for and what "
                         "arrived are both reported")
    ap.add_argument("--dials-file", default="",
                    help="a JSON overlay {\"column\": {\"shift\": "
                         "5}} - the better shape, because it can be "
                         "written and reviewed on the machine with "
                         "no data on it")
    ap.add_argument("--expand-by", default="frequency",
                    choices=["frequency", "signal"],
                    help="which set tokens become search columns. "
                         "`frequency` keeps the most common and is "
                         "the default. `signal` keeps the ones that "
                         "MEASURE as related to a numeric column - it "
                         "finds relationships frequency misses, but "
                         "the budget is fixed so it also gives some "
                         "up. Which is better has NOT been settled on "
                         "real data; run both and compare.")
    ap.add_argument("--refine-sweeps", type=int, default=2,
                    help="how many times to re-apply the parents that "
                         "had to be trimmed to order a cycle. 0 "
                         "restores the older behavior exactly, which "
                         "is the thing to try first if a cyclic "
                         "column looks wrong on real data - this has "
                         "not been measured on a real extract yet")
    ap.add_argument("--no-copy-presence-from-source",
                    action="store_true",
                    help=("choose WHICH rows a copied column is "
                          "present on from the two published "
                          "grids, instead of a flat draw. A "
                          "column carried by an `==` constraint "
                          "equals its source wherever it is "
                          "present, so its own marginal is the "
                          "source's restricted to those rows - a "
                          "flat mask reproduces the SOURCE's "
                          "distribution instead. Measured on a "
                          "fixture: the sparse column's gap to "
                          "its own grid 0.4449 flat, 0.0372 if "
                          "the copy is refused, 0.0078 this way, "
                          "with the identity held on 100 percent "
                          "of rows rather than destroyed. ON by "
                          "default since the real extract agreed: "
                          "0.3255 to 0.0847 on the worst column "
                          "with the declared identity going from "
                          "broken on 90.1 percent of rows to 59.0 "
                          "percent. OFF AGAIN from 2026-11-13: a "
                          "paired arm at seed 11 showed it "
                          "manufactures an own-column INVERTED, "
                          "which is the absolute stop and is not "
                          "a dial at any setting. This flag is "
                          "now the default and changes nothing - "
                          "pass --copy-presence-from-source to "
                          "turn the tier ON."))
    ap.add_argument("--copy-presence-model", action="store_true",
                    help=("let a COPIED column use its own "
                          "published presence model - a parent "
                          "plus a k-screened response curve, "
                          "measured on the source - instead of a "
                          "flat mask. The ordinary draw has "
                          "consulted that model since it existed; "
                          "the copy branch never looked, so a "
                          "column carried by an `==` constraint "
                          "had the one model describing the "
                          "source's own presence rule published "
                          "for it and unused. Different mechanism "
                          "from --copy-presence-from-source: the "
                          "density ratio selects rows to make the "
                          "MARGINAL land, which is a stronger "
                          "bias than the source's rule and is "
                          "what inverted procedure_quantity "
                          "against span_days; the published curve "
                          "is what the source DID. OFF by "
                          "default - it changes which values a "
                          "shipped column carries and the paired "
                          "real arm decides it."))
    ap.add_argument("--copy-presence-parent",
                    action="store_true",
                    help=("choose a copied column's present rows "
                          "where its PARENT varies, reproducing "
                          "the enrichment the source has. On the "
                          "real extract the source's present rows "
                          "are enriched 4.58x in the parent's own "
                          "variability and ours are enriched "
                          "1.01x, which is 76%% of that pair's "
                          "gap. A THIRD mechanism: "
                          "--copy-presence-model selects on the "
                          "source's presence rule and was measured "
                          "worse than flat, and the child-residual "
                          "solve selects on the CHILD. OFF by "
                          "default - the paired real arm decides "
                          "it."))
    ap.add_argument("--copy-presence-from-source",
                    action="store_true",
                    help=("turn the copy-presence tier ON. It "
                          "buys the worst column's shape - "
                          "procedure_quantity 0.4002 to 0.1621 on "
                          "the real extract - and COSTS an "
                          "own-column INVERTED at seed 11, with "
                          "close unchanged and one direction pair "
                          "lost. The keep probability depends on "
                          "the copied VALUE, so presence becomes "
                          "correlated with it and that column's "
                          "relationships are measured on a "
                          "value-biased subset: "
                          "procedure_quantity against "
                          "active_drug_count reads source +0.497 "
                          "and generated -0.106. Both arms are on "
                          "record; this is an operator's trade, "
                          "not a default."))
    ap.add_argument("--raw-knots", action="store_true",
                    help=("publish the RAW interior quantiles "
                          "instead of screening them. A quantile "
                          "is an order statistic, so on a thin "
                          "column it is one person's recorded "
                          "value - the same argument the "
                          "published minimum and maximum rest "
                          "on - and the default publishes the "
                          "mean of a window backed by at least k "
                          "distinct patients instead. Measured on "
                          "the real extract at seed 11, the "
                          "screen costs NOTHING on any gate "
                          "criterion (direction 132 both ways, "
                          "close 128, INVERTED 0) while the worst "
                          "column pays 0.2264 of its own spread. "
                          "This flag exists so that claim can be "
                          "measured again on another seed: a "
                          "default that cannot be turned off "
                          "cannot be measured against. It is NOT "
                          "a release setting - passing it "
                          "publishes order statistics."))
    ap.add_argument("--extra-knots", type=int, default=0,
                    metavar="N",
                    help=("publish N extra evenly spaced interior "
                          "quantiles. The inverse CDF is "
                          "interpolated LINEARLY between knots, "
                          "which assumes uniform density in "
                          "between - so mass concentrated near a "
                          "knot is spread across the segment. "
                          "Measured on an spo2-shaped column "
                          "against the SOURCE: 0.1008 at the "
                          "shipping eleven knots, 0.0150 with "
                          "nine more, and NOT monotone beyond "
                          "that (0.0162 at 19, 0.0205 at 39). "
                          "COSTS DISCLOSURE: every added knot "
                          "publishes one more quantile value of "
                          "the real column. The outer bounds are "
                          "unchanged and stay the mean of the k "
                          "most extreme patients."))
    ap.add_argument("--floor-share", action="store_true",
                    help=("put a count's point mass back at its "
                          "own MINIMUM, the way `zero_share` "
                          "already does at zero. A column whose "
                          "mode is its minimum - 52.8 percent of "
                          "procedure_quantity's rows sit on the "
                          "value one, and it has no zeros at all - "
                          "gets nothing from a fix that only knows "
                          "about zero. The blueprint publishes "
                          "`floor_share` either way; this consumes "
                          "it. Measured on a fixture: the mode "
                          "share becomes exact and the band gap "
                          "against the source falls 0.0295 to "
                          "0.0252. OFF by default."))
    ap.add_argument(
        "--carry-date-children", action="store_true",
        help="carry a date's CHILDREN through the within-patient "
             "date reorder. The reorder sorts a patient's date "
             "VALUES and leaves every other column where it was, "
             "so a child drawn from a date's curve keeps its "
             "value while the parent's moves - measured on a "
             "fixture through the engine's own probe at 0.9785 "
             "before the reorder and 0.8612 after. The carry "
             "applies the SAME permutation to the child, which "
             "only ever moves values WITHIN one patient, so the "
             "child's multiset and every patient-level statistic "
             "of it are preserved exactly. SAFE RULE ONLY: a "
             "child is carried when every one of its published "
             "parents is a date, because carrying one with a "
             "non-date parent would trade one pairing for "
             "another. The children it DECLINES are named in the "
             "run's report either way. OFF by default - the "
             "reorder itself was measured on a paired real arm "
             "as costing ZERO close pairs, so this fixes a loss "
             "the gate's pair criteria never saw and has to earn "
             "its default on the extract.")
    ap.add_argument(
        "--no-carry-guard", dest="carry_guard",
        action="store_false", default=None,
        help="turn the carry's token guard OFF. It is ON whenever "
             "--token-carry is, and it refuses the carry on a token "
             "whose published parent is another column's size - the "
             "one shape the per-pair arm measured inverting on the "
             "real extract. This is the arm that measures against "
             "it; a default with no off switch cannot be measured "
             "against at all.")
    ap.add_argument(
        "--no-visit-rhythm", dest="visit_rhythm",
        action="store_false", default=None,
        help="turn the visit-rhythm reallocation OFF. It is ON by "
             "default, earned on three paired seeds of the real "
             "extract; this is the arm that measures against it, "
             "because a default with no off switch cannot be "
             "measured against at all.")
    ap.add_argument(
        "--visit-rhythm", dest="visit_rhythm",
        action="store_true", default=None,
        help="reallocate WHICH PATIENT holds which drawn date so "
             "episodes form - a patient gets same-day encounters "
             "and long gaps instead of an even spread. A SWAP: "
             "two patients exchange dates, so the column's own "
             "distribution cannot move AND every patient's span "
             "is preserved exactly - the date given up is "
             "interior to the giver and the one received sits "
             "inside the receiver's range, so neither end moves. "
             "Measured on a whole-patient slice of the real "
             "extract, one flag apart at seed 11: the same-day "
             "share goes 0.0628 to 0.1191 against a published "
             "0.1191 - it LANDS the ask - with zero of 56 "
             "patient spans moved and the date multiset "
             "identical. The mean GAP cannot move either, "
             "because within-patient gaps telescope to the span. "
             "A high ask saturates and the run records that it "
             "did. The gate is UNMOVED on every criterion in that "
             "arm - close 70 of 91, inverted 2, dynamics 22 of 64 "
             "both ways - because NO gate criterion grades "
             "spacing: what this buys is visible only in "
             "fidelity.summary.visit_spacing, which is reported "
             "and never gated. OFF by default pending a "
             "full-extract arm.")
    ap.add_argument(
        "--token-carry", action="store_true",
        help="carry what a patient already had into their next "
             "visit. A quarter of the real extract's condition "
             "tokens recur at the same patient's PREVIOUS visit "
             "and this engine reproduces 1.7%% - about what "
             "independent draws give by coincidence, so the "
             "structure is ABSENT rather than weakened. A token "
             "the patient held last visit is offered to this one "
             "at the rate the blueprint publishes as the EXCESS "
             "over the coincidence floor. OFF: it is a TRADE, and "
             "the costs are measured. It needs the set "
             "rearrangement restricted to whole PATIENT BLOCKS, "
             "which keeps the carry essentially intact (+0.3158 "
             "of a planted +0.4512, against the +0.3134 no "
             "rearrangement achieves) and spends "
             "token-relationship fidelity on a ROW-level driver "
             "(a planted child at +0.781 source reads +0.787 "
             "unrestricted against +0.184 in blocks); it costs "
             "token SHARES, worst drift 0.0186 -> 0.0564 against "
             "a 0.05 bar, because an acute token that never "
             "recurs is offered as often as a chronic one; and "
             "every measurement so far is a FIXTURE. The paired "
             "real arm decides it.")
    ap.add_argument(
        "--joint-residual", action="store_true",
        help="let a CYCLIC column's residual carry the published "
             "rank structure the cycle trim discarded. "
             "`_apply_numeric` orders a cyclic column by "
             "mean + systematic + shrink*noise and `noise` is that "
             "column's own INDEPENDENT draw, so a trimmed edge's "
             "dependence has nowhere to live. This PERMUTES the "
             "residual to follow a joint draw of the pairs "
             "`correlations` already publishes - the multiset is "
             "untouched, so the published marginal cannot move. "
             "Measured on an extract-shaped fixture with a planted "
             "ring of eight, three seeds: ring pairs inside the "
             "0.35 sd bar 13/16 -> 16/16 with the median gap "
             "0.210 -> 0.032-0.049. NOT `--impose-correlations`, "
             "which imposed the whole matrix as a post-pass over "
             "every column and was refuted on the real extract. "
             "OFF by default: fixture evidence is not the standard "
             "for a default here, and the paired real arm decides "
             "it.")
    ap.add_argument(
        "--impose-correlations", action="store_true",
        help="consume the joint correlation structure the "
             "blueprint already publishes. `correlations` carries "
             "every numeric pair the SOURCE relates at 0.1 or "
             "more - the gate's own floor - and the fitted path "
             "never read it, while the authored path has carried "
             "an imposition all along. Measured on three frames x "
             "two seeds: close 75-100%% to 100%% on six of six and "
             "never worse, shapes never worse and better on four, "
             "the between-patient share preserved EXACTLY and "
             "every marginal identical, because the permutation "
             "moves whole PATIENT BLOCKS. It acts only on pairs "
             "the output currently misses, so a frame already "
             "inside the bar comes back byte-identical - an "
             "unconditional version took shapes 15/15 to 10/15 "
             "there, and a global reorder emptied the patients "
             "(icc 0.83 to 0.12) while the gate still read MET. "
             "OFF until a paired real arm settles it.")
    ap.add_argument(
        "--rearrange-copied", action="store_true",
        help="rearrange a COPIED numeric column onto the pair "
             "correlations the blueprint publishes, among the "
             "rows it is present on. A TRADE, measured on the "
             "real extract's own written file rather than a "
             "fixture: procedure_quantity against span_days goes "
             "from +0.1279 to +0.3531 - exactly the ceiling those "
             "rows permit - so the drift against a published "
             "+0.459 falls from 0.331 to 0.106 and the pair "
             "crosses a 0.2 bar from a MISS to CLOSE, with the "
             "second graded parent unharmed and the multiset "
             "identical, because a permutation cannot move a "
             "published marginal. What it gives up is the "
             "identity to the column it was copied from: "
             "tightness 0.441 to 0.004 on the extract, where "
             "three fixture seeds priced that at 0.92. OFF, "
             "because a researcher-facing pair against a declared "
             "identity is an operator's decision rather than a "
             "default, and both arms are on record.")
    ap.add_argument(
        "--revalue-copied", action="store_true",
        help="draw a COPIED numeric column's values from its OWN "
             "published grid, placed at the ranks the copy "
             "produced. An `==` constraint between columns of "
             "different coverage is not a whole-column identity - "
             "they are equal where both are present - so copying "
             "hands the sparse column the dense one's "
             "distribution. Measured on the real extract: "
             "procedure_quantity goes from 0.4002 off its own "
             "source marginal to 0.0255, with direction kept "
             "rising 132 to 135 of 151 and ZERO inversions. "
             "Coverage is untouched because only rows that "
             "survive the presence mask are re-valued.")
    ap.add_argument("--copy-coverage-guard", action="store_true",
                    help=("refuse to carry an `==` constraint by "
                          "copying when the two columns have "
                          "different COVERAGE. They are equal "
                          "where both are present, which clears "
                          "the detector's bar, but copying hands "
                          "the sparse column the dense one's "
                          "distribution and it is never drawn "
                          "from its own published marginal. On "
                          "the 800-patient extract that is "
                          "procedure_quantity := procedure_count, "
                          "coverage 0.19 against 1.00, landing "
                          "0.3255 from its own grid. The mismatch "
                          "is REPORTED either way. OFF by "
                          "default."))
    ap.add_argument("--presence-rerank", action="store_true",
                    help=("re-rank a partially-covered numeric "
                          "child among the rows that will SURVIVE "
                          "its presence mask, so the published "
                          "rows carry the published marginal. The "
                          "cyclic sweep has done this since it was "
                          "written; the acyclic path never did. "
                          "Measured on a fixture whose presence "
                          "shares a driver with the value: mode "
                          "share off its own grid by 0.1064, "
                          "0.0268 with this on, with a flat-presence "
                          "control unmoved. OFF by default."))
    ap.add_argument("--tail-spread", action="store_true",
                    help="consume the published spread of the top "
                         "segment as well as its mean. Without it "
                         "the power curve's one parameter is solved "
                         "from the mean and the spread is whatever "
                         "that leaves - and two placements agreeing "
                         "on the mean differ by a factor of two in "
                         "spread. Measured on fixtures: inert on 5 "
                         "of 8 shapes because the smooth curve "
                         "already exceeds the k-safe floor, and "
                         "where it binds the paired per-seed gain in "
                         "delivered spread ran +0.022 to +0.111 over "
                         "eight generate seeds. NOT measured on a "
                         "real extract")
    ap.add_argument("--tail-band-knots", type=int, default=None,
                    metavar="N",
                    help="extra k-screened knots INSIDE the top "
                         "segment, each a band of at least k "
                         "patients. The cap does not move - the "
                         "outermost band IS the cap - so nothing new "
                         "is published and only the resolution below "
                         "it improves. Measured on a fixture as the "
                         "largest single gain on a heavy-tailed "
                         "count (mean absolute delivered error 0.345 "
                         "to 0.168, better on 4 of 4 seeds), with "
                         "two of the four readings OVERSHOOTING. NOT "
                         "measured on a real extract")
    ap.add_argument("--seed", type=int, default=20260731)
    ap.add_argument("--holdout", type=float, default=0.3,
                    help="share of PATIENTS held out; every number "
                         "reported is measured on them")
    return ap


def main(argv=None, args=None):
    a = args if args is not None else build_parser().parse_args(argv)

    # ECHO WHAT ACTUALLY ARRIVED, before anything else runs.
    #
    # This terminal has mangled the command line three times - a
    # wrapped paste once put `--src` inside the filename, and twice a
    # flag simply never reached the program while the log looked
    # normal. Reading the settings back is the difference between
    # diagnosing that in one line and losing a round trip guessing
    # whether the code or the invocation was at fault.
    # WHICH TREE IS THIS. The machine that holds the extract is not a
    # git checkout, so nothing else in the output can answer it, and
    # several rounds of results were read against fixes the running
    # code did not contain.
    from synthkit.build_id import describe as _build_line
    say(_build_line())
    say("invocation: --src {} --out {}{}{}{}{}{}{}{}{}".format(
        a.src, a.out,
        " --group-by " + a.group_by if a.group_by != "person_id"
        else "",
        " --time-col " + a.time_col if a.time_col
        else " (no --time-col: the axis will be DETECTED)",
        " --lags" if a.lags else "",
        " --generate" if a.generate else "",
        " --enforce-constraints" if a.enforce_constraints else "",
        "" if a.refine_sweeps == 2
        else " --refine-sweeps " + str(a.refine_sweeps),
        "".join(" --pair " + o for o in a.pair),
        "".join(" --coded " + o for o in a.coded),
        "".join(" --ordinal " + o for o in a.ordinal),
        " --emit-spec" if a.emit_spec else "",
        " --exclude " + a.exclude if a.exclude else ""))

    try:
        import numpy  # noqa: F401
        import pandas as pd
        import sklearn  # noqa: F401
        import scipy  # noqa: F401
    except ImportError as e:
        die("a required package is missing ({}). Install them with:\n"
            "    python -m pip install -r requirements.txt".format(e))

    coded = set(c.strip() for c in a.coded if c.strip())
    from synthkit import codepair as _CP
    pairs = []
    for item in a.pair:
        try:
            pairs.append(_CP.parse(item))
        except ValueError as e:
            die(str(e))
    ordinals = {}
    for item in a.ordinal:
        if "=" not in item:
            die("--ordinal wants COL=level1,level2,... - got {!r}"
                .format(item))
        col, _, rest = item.partition("=")
        levels = [x.strip() for x in rest.split(",") if x.strip()]
        if len(levels) < 2:
            die("--ordinal {} needs at least two levels, lowest first"
                .format(col))
        if len(set(levels)) != len(levels):
            die("--ordinal {} repeats a level".format(col))
        ordinals[col.strip()] = levels

    src = Path(a.src)
    if not src.exists():
        die("no such file: {}".format(src))
    out = Path(a.out)
    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        die("cannot create the output directory {}: {}".format(out, e))

    from synthkit import blueprint as B
    from synthkit.discover import discover
    from synthkit.generate import generate

    # THE READER DISPATCHES ON THE EXTENSION NOW. An operator
    # with an .xlsx export or a .jsonl dump had to convert it
    # first, and the error when they did not was pandas'
    # own - a parser complaint about a binary file, which says
    # nothing about what to do next. `intake` keeps the CSV
    # path's semantics for every format: all strings, blanks
    # preserved as "", nothing dropped or renamed.
    say("reading {}".format(src))
    from synthkit.intake import read_table, IntakeError
    try:
        df, _how = read_table(src, max_rows=(a.max_rows or None),
                              sheet=getattr(a, "sheet", None))
    except IntakeError as e:
        die(str(e))
    except Exception as e:
        die("could not read {}: {}".format(src, e))
    # SAID OUT LOUD, because a workbook has sheets and a CSV
    # does not - a run over somebody's notes tab should not be
    # silent about which tab it read.
    say("  read {}".format(_how))
    unknown_pair = sorted({c for pr in pairs for c in pr
                           if c not in df.columns})
    if unknown_pair:
        die("--pair names {} which {} not a column in {}".format(
            ", ".join(unknown_pair),
            "is" if len(unknown_pair) == 1 else "are", a.src))
    unknown_cod = [c for c in coded if c not in df.columns]
    if unknown_cod:
        die("--coded names {} which {} not a column in {}".format(
            ", ".join(sorted(unknown_cod)),
            "is" if len(unknown_cod) == 1 else "are", a.src))
    both = sorted(set(coded) & set(ordinals))
    if both:
        die("--coded and --ordinal both name {} - a coded vocabulary "
            "has no order to declare, so one of the two is a "
            "mistake".format(", ".join(both)))
    unknown_ord = [c for c in ordinals if c not in df.columns]
    if unknown_ord:
        die("--ordinal names {} which {} not a column in {}"
            .format(", ".join(unknown_ord),
                    "is" if len(unknown_ord) == 1 else "are",
                    src.name))
    if a.group_by not in df.columns:
        die("--group-by {!r} is not a column in {}. Columns are: {}"
            .format(a.group_by, src.name,
                    ", ".join(list(df.columns)[:25])))
    say("{} rows x {} columns, {} patients".format(
        len(df), df.shape[1], df[a.group_by].nunique()))

    drop = [c.strip() for c in a.exclude.split(",") if c.strip()]
    unknown = [c for c in drop if c not in df.columns]
    if unknown:
        die("--exclude names {} which {} not in the file"
            .format(", ".join(unknown),
                    "is" if len(unknown) == 1 else "are"))
    if drop:
        df = df.drop(columns=drop)
        say("excluded {} column(s): {}".format(len(drop),
                                               ", ".join(drop)))

    # TYPING IS THE CHEAP CHECK AND IT RAN LAST. Every silent fault
    # this tool has had was a column read as the wrong type - a date
    # as 200 labels, money as a sentinel, a set as one label per
    # combination - and the listing that catches them sat behind five
    # minutes of discovery. On a file nobody has looked at, that is
    # the wrong way round.
    # ONE ROW PER MEASUREMENT IS MODELED WRONG, SILENTLY, so this
    # runs BEFORE the type listing and before any discovery.
    #
    # It belongs with the cheap checks for the same reason the type
    # listing does: a value column stacking five labs has a marginal
    # that describes none of them, and coverage, center and spread
    # all pass on it. Learning that after five minutes of discovery
    # is learning it too late.
    #
    # The pivot key uses the REQUESTED --time-col, never the detected
    # one. Detection is a good guess for an ordering axis and not
    # good enough to reshape somebody's extract on.
    from synthkit import longshape as _long
    found_long = _long.detect(df, a.group_by,
                              a.time_col or None)
    if a.long:
        if "=" not in a.long:
            die("--long wants CONCEPT=VALUE, for example "
                "--long measurement_concept=value_as_number")
        c_col, _, v_col = a.long.partition("=")
        c_col, v_col = c_col.strip(), v_col.strip()
        for nm in (c_col, v_col):
            if nm not in df.columns:
                die("--long names {!r}, which is not a column in this "
                    "file. Columns are: {}".format(
                        nm, ", ".join(map(str, df.columns[:12]))))
        prep = {}
        df = _long.pivot(df, c_col, v_col, a.group_by,
                         a.time_col or None, report=prep)
        say("pivoted {} -> {} rows, {} concepts became columns"
            .format(prep["rows_before"], prep["rows_after"],
                    prep["concepts_as_columns"]))
        say("  " + prep["note"])
        if prep["dropped_varies_within_key"]:
            say("  DROPPED (varies within the key, so it cannot sit "
                "on one wide row): {}".format(
                    ", ".join(prep["dropped_varies_within_key"])))
        if prep["carried_through"]:
            say("  carried through unchanged: {}".format(
                ", ".join(prep["carried_through"])))
        long_report = {"detected": found_long, "pivot": prep}
    else:
        for line in _long.describe(found_long).splitlines():
            say(line)
        long_report = {"detected": found_long, "pivot": None}

    if a.types_only:
        say("typing columns - no discovery, this is the quick look")
        bp = B.build(df, {"claims": [], "unexplained": [],
                          "skipped": []},
                     group_by=a.group_by, ordinals=ordinals,
                     coded=coded)
        _report_types(bp, df, say)
        say("")
        say("that is the typing only. Nothing was discovered and "
            "nothing was generated - re-run without --types-only "
            "once these look right.")
        return

    time_col = a.time_col or None
    if a.lags:
        from synthkit.temporal import (add_lag_features,
                                       column_time_kind,
                                       detect_time_column)
        rows = df.to_dict("records")
        tc, tk, ev = detect_time_column(rows, a.group_by)
        # AN EXPLICIT --time-col MUST ACTUALLY BE USED. It was carried
        # into the blueprint and then ignored when the lag features
        # were built, which are what every temporal statistic is
        # measured on - so passing it changed nothing and the message
        # still named the detected column. Detection picks the date
        # with the most distinct values, which chose visit_END_date on
        # a real extract; an end date misorders overlapping stays.
        if time_col:
            if time_col not in df.columns:
                die("--time-col {!r} is not a column in {}"
                    .format(time_col, src.name))
            kind = column_time_kind(rows, a.group_by, time_col)
            if kind is None:
                die("--time-col {!r} does not look like a date or a "
                    "sequence, so it cannot order visits"
                    .format(time_col))
            if time_col != tc:
                say("time axis: {} ({}) AS REQUESTED - detection "
                    "would have chosen {}".format(time_col, kind, tc))
            else:
                say("time axis: {} ({}) - as requested, and detection "
                    "agrees".format(time_col, kind))
            tc, tk = time_col, kind
        else:
            say("time axis: {} ({}) - {}".format(tc or "file order",
                                                 tk, ev))
            time_col = tc
        rows, lrep = add_lag_features(rows, a.group_by, tc, tk)
        df = pd.DataFrame(rows)
        say("{} columns earned a lag feature -> {} columns".format(
            len(lrep["lagged_columns"]), df.shape[1]))
    elif not time_col:
        from synthkit.temporal import detect_time_column
        tc, tk, ev = detect_time_column(df.to_dict("records"),
                                        a.group_by)
        time_col = tc
        say("time axis: {} ({})".format(tc or "file order", tk))

    n_cols = df.shape[1]
    say("searching {} columns of the file - this is the slow "
        "part".format(n_cols))

    # THE TWO NUMBERS HAVE TO AGREE, OR NEITHER IS BELIEVED. A set
    # column becomes one indicator per token, so a four-column file
    # was announced as "searching 4 columns" and then reported
    # "10/27". Said once, the first time the real total is known.
    seen_total = []

    def progress(i, n, col):
        if not seen_total:
            seen_total.append(n)
            if n != n_cols:
                say("  {} to search after set columns were expanded "
                    "into one indicator per token".format(n))
        if i and i % 10 == 0:
            done = max(i, 1)
            rate = (time.time() - T0) / done
            say("  {}/{} columns, about {:.0f}s left ({})".format(
                i, n, rate * (n - i), col))

    cat = discover(df, group_by=a.group_by, seed=a.seed,
                   holdout_frac=a.holdout, progress=progress,
                   ordinals=ordinals, coded=coded,
                   expand_by=getattr(a, "expand_by", None))
    # SAY WHICH RULE CHOSE THE SEARCH COLUMNS, and say it whichever
    # rule ran. A flag that is read and not reported is the
    # `--time-col` failure: the operator passes it, the run looks
    # normal, and nothing tells them whether it took effect.
    _eb = getattr(a, "expand_by", None) or "frequency"
    say("set tokens expanded BY {}{}".format(
        _eb.upper(),
        "" if _eb == "signal" else
        " (the default; `--expand-by signal` spends the same budget "
        "on tokens that measure as related to a numeric column "
        "instead of the most common ones)"))
    say("{} claims | {} unexplained | {} skipped | {} identifiers "
        "dropped".format(len(cat["claims"]), len(cat["unexplained"]),
                         len(cat["skipped"]),
                         len(cat.get("identifiers_dropped") or [])))
    # SAY WHEN AN ATTRIBUTION IS SEED-FRAGILE. A parent under 2% of
    # its claim's top importance flickers in and out of discovery
    # with the seed, and on the triangle fixture the asymmetric
    # appearance of one such edge flipped the generated file's SHAP
    # attribution. Cutting them was measured and reverted (it cost
    # the pressure fixture its surfaces); naming them costs nothing
    # and tells the reader which driver shares not to lean on.
    _frag = [(cl["child"], f["column"])
             for cl in cat["claims"]
             for f in (cl.get("attribution_fragile_parents")
                       or [])]
    if _frag:
        say("{} borderline parent(s) flagged - attribution "
            "involving them is seed-fragile: {}".format(
                len(_frag),
                ", ".join("{}<-{}".format(c, p_)
                          for c, p_ in _frag[:6])
                + (", ..." if len(_frag) > 6 else "")))
    (out / "catalogue.json").write_text(
        json.dumps(cat, indent=1), encoding="utf-8")

    # THE BAND COUNT IS SET ON THE MODULE BEFORE THE BUILD, because
    # it changes the published GRID rather than the draw. The run
    # prints what it is about to use: a flag that is read and not
    # used is this project's own named failure mode, and this one
    # also moves which segment the tail aggregates describe, so a
    # silent setting would be worse than usual.
    _bands = getattr(a, "tail_band_knots", None)
    if _bands is not None:
        import synthkit.blueprint as _bp
        _bp.TAIL_BAND_KNOTS = int(_bands)
        say("up to {} extra k-screened knot(s) inside the top "
            "segment; the published cap does not move".format(
                int(_bands)))
    # BEFORE THE BUILD, because this changes what the blueprint
    # PUBLISHES. Set with the generate-time flags it printed its
    # message and reached nothing - the blueprint was already
    # built - and the real arm read identical to its control on
    # every column while the log said the dial had fired. Caught
    # by comparing blueprint SIZES: 60 bytes apart where nine
    # knots across thirty-one columns is thousands.
    # A BLUEPRINT DIAL, SO IT IS SET BEFORE THE BUILD. The
    # static audit caught this assignment at the generate flags
    # within a minute of being written - which is the same fault
    # `--extra-knots` cost half an hour of machine time for.
    if getattr(a, "raw_knots", False):
        import synthkit.blueprint as _bp_rk
        _bp_rk.K_SCREEN_KNOTS = False
        say("publishing RAW interior quantiles - each one is an "
            "order statistic, so on a thin column it is one "
            "person's recorded value. This is a MEASUREMENT arm, "
            "not a release setting")
    _xk = int(getattr(a, "extra_knots", 0) or 0)
    if _xk > 0:
        import synthkit.blueprint as _bp_xk
        _bp_xk.EXTRA_KNOTS = _xk
        say("publishing {} extra interior quantile(s) per numeric "
            "column - better resolution where mass sits near a "
            "knot, and one more published value per knot"
            .format(_xk))
    say("building the blueprint")
    bp = B.build(df, cat, group_by=a.group_by, time_col=time_col,
                 ordinals=ordinals, coded=coded)
    # WHICH COLUMNS WERE READ AS DATES, AND WHAT IT COST.
    #
    # A date that does not parse becomes missing, and missing is
    # exactly the direction a whole column was once destroyed in while
    # coverage still read 1.0. On the tidy fixture 1.9% of
    # visit_start_date is impossible - 2002-09-31, 2002-02-29 in a
    # non-leap year - and real extracts carry typing errors too. Under
    # the 0.05 coverage bar it would pass silently, so it is said out
    # loud here rather than left in blueprint.json for nobody to open.
    dated = [(c, v["date"]) for c, v in (bp.get("columns") or {}).items()
             if v.get("date")]
    if dated:
        say("read as dates: {}".format(", ".join(
            "{} ({})".format(c, d["format"]) for c, d in dated)))
        for c, d in dated:
            if d.get("unparsed_share"):
                say("  WARNING {}: {:.2%} of present values are not "
                    "valid dates and became MISSING - check for a "
                    "second format or impossible days".format(
                        c, d["unparsed_share"]))
            if d.get("ambiguous"):
                say("  WARNING {}: day/month order is AMBIGUOUS; read "
                    "as {} over {}".format(c, d["parsed_format"],
                                           ", ".join(d["alternatives"])))
            if d.get("floored_to_day"):
                say("  {}: a time of day was present and floored to "
                    "the day".format(c))
    _report_types(bp, df, say)

    probs = B.validate(bp)
    if probs:
        say("WARNING - the blueprint it just built does not validate, "
            "which is a bug rather than an edit:")
        for p in probs[:10]:
            say("    {}".format(p))
    # DIALS GO IN BEFORE THE FILE IS WRITTEN, so blueprint.json is
    # the thing that was actually generated from rather than the
    # thing before somebody's overlay.
    from synthkit import dials as _dials
    overlay = dict(_dials.parse(a.dial))
    if a.dials_file:
        try:
            more = json.loads(Path(a.dials_file).read_text(
                encoding="utf-8"))
        except (OSError, ValueError) as e:
            die("could not read --dials-file {}: {}".format(
                a.dials_file, e))
        for k, v in (more or {}).items():
            overlay.setdefault(k, {}).update(v)
    if overlay:
        bad = _dials.apply(bp, overlay)
        for msg in bad:
            say("DIAL IGNORED: " + msg)
        if bad:
            die("a dial that does not exist is a dial that does "
                "nothing, and a misspelled one looks exactly like a "
                "dial with no effect. Fix the names above and re-run.")
        say("dials applied: " + ", ".join(
            "{}.{}={:g}".format(c, k, v)
            for c, d in sorted(overlay.items())
            for k, v in sorted(d.items())))
        if not a.generate:
            say("NOTE: --dial only changes GENERATED data, and "
                "--generate was not passed, so nothing was tuned "
                "yet.")

    # IS THE CONTRACT COHERENT WITH ITSELF? Before a row is
    # generated, and without any source data, so it runs anywhere.
    #
    # A distribution published as quantiles carries a mean beside
    # them, and generation draws the QUANTILES. On a dataset where
    # one entity held half the rows, `patients.visits` published mean
    # 1.9983 against a grid implying 1.60 - and generation came out
    # 27% short on rows with nothing saying why. Any heavy-tailed
    # count does this: orders per customer, events per session,
    # claims per member.
    _bpbad = _contra.find_blueprint(bp)
    if _bpbad:
        say("{} NUMBER(S) THE BLUEPRINT PUBLISHES CONTRADICT EACH "
            "OTHER - generation follows the quantiles, so the output "
            "will not match the stated mean:".format(len(_bpbad)))
        for _h in _bpbad:
            say("  {} - {}".format(_h["where"], _h["detail"]))
        bp["contradictions"] = _bpbad
    (out / "blueprint.json").write_text(
        json.dumps(bp, indent=1), encoding="utf-8")
    (out / "findings.txt").write_text(render(bp), encoding="utf-8")
    # A MIRROR IS NEVER A LOSS, whatever else is true of it. The
    # relationship is generated the other way round, so a mirrored
    # edge whose child kept no other parent still reaches the data.
    orphans = [d for d in _will_drop(bp)
               if not d.get("harmless")
               and not d.get("child_keeps_parents")]
    if orphans:
        say("{} relationship(s) will NOT reach the generated data - "
            "see the end of findings.txt".format(len(orphans)))
    # BUILT BEFORE THE RECORD IS WRITTEN, which is the dial-order
    # rule applied to an argument rather than to a module constant:
    # a value assigned after the stage that consumes it reaches
    # nothing, and `--extra-knots` once cost half an hour of
    # machine time proving exactly that.
    _gen_args = _generate_args(a)
    # WHAT MADE THIS, so a file found in six months can be placed.
    #
    # Nothing recorded which extract, which code, which seed or which
    # flags produced an output directory. A synthetic file that
    # circulates without that is one somebody eventually analyses
    # believing it is real, or compares against a run it has nothing
    # to do with.
    #
    # The source is recorded by NAME, not by path. The path on the
    # machine holding the extract contains a work login, and this file
    # is the one most likely to travel with the output - the same
    # reason `smoke_no_personal` bans that pattern from everything
    # tracked.
    import datetime as _dt
    try:
        from synthkit.gui import build_fingerprint
        code = build_fingerprint()
    except Exception:
        code = None
    from synthkit.build_id import build_id as _build_id
    _bid = _build_id()
    prov = {
        "made_at": _dt.datetime.now().replace(microsecond=0).isoformat(),
        "code_fingerprint": code,
        # The fingerprint says whether two runs used the same bytes.
        # This says WHICH COMMIT, which a content hash cannot - and
        # the release gate is "proven on real data", so the tree that
        # was proven has to be nameable. Owner and repo are stripped
        # upstream: this file travels.
        "build": _bid,
        # WHICH STACK IT RAN ON, not just which commit.
        #
        # This project has twice been bitten by a version it did
        # not record: pandas 3 turned a FutureWarning into a
        # TypeError on the one machine that mattered, and Python
        # 3.14 turned a latent help-string bug into a crash on
        # every invocation. Both were diagnosed by asking what was
        # installed - after the fact, by hand, on a machine
        # somebody still had access to.
        #
        # It matters more in a container than on a laptop. In a
        # hospital AWS account the IMAGE is the environment, and
        # the Dockerfile pins the INTERPRETER while pip resolves
        # the libraries fresh at build time - measured, the image
        # carries pandas 3.1.1 where the data machine runs 3.0.5.
        # So two runs of the same commit can differ by a stack
        # nobody wrote down, which is the one thing a run is
        # supposed to make answerable about itself.
        "stack": _stack_versions(),
        "blueprint_version": bp.get("blueprint_version"),
        # A BASENAME CANNOT IDENTIFY A FILE. Six files called
        # tidy_visits.csv sit on the data machine and all six
        # have exactly 55,428 rows, so a run recording the name
        # and the row count could not be traced to the one that
        # produced it - and a paired arm rested on an inference
        # about a directory. The record now carries a CONTENT
        # DIGEST, and the containing directory's NAME rather than
        # its path, because a path there carries a username and
        # provenance travels with a run.
        "source": _prov.source_record(
            src, len(df), df.shape[1],
            patients=int(df[a.group_by].nunique()),
            max_rows=a.max_rows or None),
        "settings": {
            "group_by": a.group_by,
            "time_col_requested": a.time_col or None,
            "time_col_used": time_col,
            "lags": bool(a.lags),
            "generate": bool(a.generate),
            "seed": a.seed,
            "holdout": a.holdout,
            "excluded": drop,
            # EVERY KEYWORD GENERATE WAS CALLED WITH. See
            # `_generate_args`: without this, two runs differing
            # in eight generation behaviours produce provenance
            # files that agree to the byte.
            "generate_args": _gen_args,
        },
        # EVERY DIAL THE ENGINE ACTUALLY HAD, read off the module
        # constants rather than off argv.
        #
        # WHY. `settings` recorded eight fields and not one dial -
        # not the extra knots, not the tail spread, not the token
        # co-occurrence, not the copy-presence tier - so two runs
        # could differ in what the engine DID and agree in every
        # recorded field. That is what made a cross-build control
        # arm invisible: the older run's fidelity simply had no
        # copy/presence field, and a comparison against it would
        # have differed by two things and been written up as one.
        #
        # READ FROM THE MODULE, never from the parsed flags: a
        # flag that is read and not used is this project's oldest
        # recorded fault, and an inherited environment variable is
        # the same thing wearing a different hat. What is recorded
        # is what the sampler was holding.
        #
        # It enumerates rather than listing, so a dial added
        # tomorrow appears here with no edit - a hand-kept list is
        # the thing that goes stale the day somebody adds one.
        "dials": _engine_dials(),
        "privacy": {"k": (bp.get("privacy") or {}).get("k")},
        "note": "the source is named, not pathed, on purpose: this "
                "file travels with the output and a path on that "
                "machine carries a work login.",
    }
    if a.emit_spec:
        from synthkit.bridge import blueprint_to_tablespec
        made = blueprint_to_tablespec(bp, title=src.stem)
        (out / "tablespec.json").write_text(
            json.dumps(made, indent=1), encoding="utf-8")
        car = made["carried"]
        say("wrote tablespec.json - {} column(s) crossed, {} dropped"
            .format(len(made["tablespec"]["columns"]),
                    len(car["columns_dropped"])))
        say("  what did NOT cross: {}".format(
            ", ".join(car["did_not_cross"][:5])))
        if a.plant_outcome:
            # REAL COVARIATES, A PLANTED ANSWER KEY. The only way this
            # instrument can grade a model on data shaped like the
            # customer's: the marginals are measured, the label is
            # chosen here, and the ceiling is therefore computable.
            from synthkit import semisynth as _ss
            effects = {}
            for item in a.plant_outcome:
                # `sex=M:0.4` names a level; `age=0.5` names a column.
                if ":" in item:
                    key, _, val = item.rpartition(":")
                elif "=" in item:
                    key, _, val = item.rpartition("=")
                else:
                    die("--plant-outcome wants COLUMN=EFFECT or "
                        "COLUMN=LEVEL:EFFECT - got {!r}".format(item))
                try:
                    effects[key.strip()] = float(val)
                except ValueError:
                    die("--plant-outcome {} needs a number, got {!r}"
                        .format(key, val))
            try:
                made = _ss.plant(made, effects,
                                 name=a.outcome_name,
                                 prevalence=a.outcome_prevalence)
            except ValueError as e:
                die(str(e))
            (out / "tablespec.json").write_text(
                json.dumps(made, indent=1), encoding="utf-8")
            for line in _ss.describe(made).splitlines():
                say("  " + line)
            for r_ in (made["planted"].get("refused") or []):
                say("  REFUSED {}: {}".format(r_["effect"],
                                              r_["why"]))
        else:
            say("  outcomes are EMPTY by construction - a campaign "
                "grades against planted signal")
            say("  whose answer is known, and no fitted blueprint can "
                "supply one. Author them, or pass --plant-outcome "
                "to plant one here.")
    (out / "provenance.json").write_text(
        json.dumps(prov, indent=1), encoding="utf-8")
    say("wrote catalogue.json, blueprint.json, findings.txt, "
        "provenance.json")

    if not a.generate:
        say("done. Read findings.txt first; edit blueprint.json to "
            "tune, then re-run with --generate")
        return

    # THE PASS RATE IS SET ON THE MODULE, because the draw reads
    # it at generate time. A flag that is read and not used is this
    # project's own named failure mode, so the run PRINTS the value
    # it is about to use rather than leaving a reader to assume the
    # default.
    _force = getattr(a, "force_implications", None)
    if _force is not None:
        import synthkit.generate as _gen
        _gen.COOC_FORCE_MIN = float(_force)
        say("forcing implications at a published "
            "conditional of {} or above, capped at each "
            "token's own share (a token over {} of rows "
            "keeps its own placement)".format(
                float(_force), _gen.COOC_FORCE_MAX_SHARE))
    _scale = getattr(a, "token_solve_scale", None)
    if _scale is not None:
        import synthkit.generate as _gen
        _gen.TOKEN_SOLVE_PER_PAIR = float(_scale)
        say("token solve: {} extra pass(es) per published "
            "conditional pair, capped at {}".format(
                float(_scale), _gen.TOKEN_SOLVE_MAX_PASSES))
    if getattr(a, "copy_presence_model", False):
        import synthkit.generate as _gen
        _gen.COPY_PRESENCE_MODEL = True
        say("a copied column may use its OWN published presence "
            "model - the source's measured rule - rather than a "
            "flat mask")
    if getattr(a, "copy_presence_parent", False):
        import synthkit.generate as _gen
        _gen.COPY_PRESENCE_PARENT = True
        say("choosing a copied column's present rows where its "
            "PARENT varies, to reproduce the source's own "
            "enrichment. The run REPORTS the share it asked for "
            "beside the share it achieved, and says when the ask "
            "sat outside what the generated frame's varying rows "
            "can reach")
    if getattr(a, "copy_presence_from_source", False):
        import synthkit.generate as _gen
        _gen.COPY_PRESENCE_FROM_SOURCE = True
        say("choosing WHICH rows a copied column is present on "
            "from the two published grids. This buys that "
            "column's own shape and has been measured to "
            "manufacture an own-column INVERTED on the real "
            "extract at seed 11 - read the whole gate, not only "
            "the marginal block")
    # A FLAG THAT SILENTLY DOES NOTHING IS WORSE THAN NO FLAG.
    # `--no-copy-presence-from-source` turned a default OFF, and
    # the default is now off - so rather than accept it as a
    # no-op, it says so. The read-but-not-used fault is this
    # project's oldest, and a documented flag that quietly stopped
    # mattering is the same shape.
    if getattr(a, "no_copy_presence_from_source", False):
        say("note: --no-copy-presence-from-source is now the "
            "DEFAULT and this flag changes nothing. The tier was "
            "turned off on 2026-11-13 because a paired arm showed "
            "it manufactures an own-column INVERTED. Pass "
            "--copy-presence-from-source to turn it on.")
    if getattr(a, "floor_share", False):
        import synthkit.generate as _gen
        _gen.FLOOR_SHARE = True
        say("placing each count's published point mass back at its "
            "own minimum, by rank, the way zero_share does at zero")
    if getattr(a, "copy_coverage_guard", False):
        import synthkit.generate as _gen
        _gen.COPY_COVERAGE_GUARD = True
        say("refusing a whole-column copy where an `==` constraint "
            "joins columns of different coverage - the sparse one "
            "is drawn from its own published marginal instead")
    if getattr(a, "presence_rerank", False):
        import synthkit.generate as _gen
        _gen.PRESENCE_RERANK = True
        say("re-ranking partially-covered numeric children among "
            "the rows that survive their presence mask, so the "
            "published rows carry the published marginal")
    if getattr(a, "tail_spread", False):
        import synthkit.generate as _gen
        _gen.TAIL_SPREAD = True
        say("consuming the published tail SPREAD as well as its "
            "mean; where the smooth curve already exceeds the "
            "k-safe floor the solve declines and the output is "
            "unchanged")
    say("generating")
    rep = {}
    # AND THE DIALS ARE RE-READ HERE, BECAUSE THE FIRST SNAPSHOT
    # WAS TAKEN BEFORE THE FLAGS WERE APPLIED.
    #
    # `prov["dials"]` is built from the module constants at the
    # point provenance is WRITTEN, which is above the early
    # `--no-generate` return - and every CLI flag that sets a
    # generate dial runs BELOW it. So a run made with
    # `--copy-presence-model` recorded that dial at its DEFAULT,
    # and two runs differing in any such flag produced provenance
    # files that agree. That is exactly the fault the dials block
    # was added to close, which this project recorded as "a run
    # made with `--no-identities` and a run without it produced
    # provenance files that agree to the byte", and the same
    # ordering fault `smoke_dial_order` already guards one stage
    # earlier.
    #
    # Found on the real extract: a `--copy-presence-model` arm and
    # its control had IDENTICAL recorded dials while the run's own
    # generation report showed the tier firing on one of them, so
    # the pairing had to be established from the report instead of
    # from the record that exists to establish it.
    prov["dials"] = _engine_dials()
    (out / "provenance.json").write_text(
        json.dumps(prov, indent=1), encoding="utf-8")
    # THE RECORD IS THE CALL. `_gen_args` was built before
    # provenance was written and is splatted in here, so a keyword
    # the engine receives cannot be one the run failed to record.
    g = generate(bp, seed=a.seed, report=rep, **_gen_args)
    # A DERIVED CODE IS LOOKED UP, NOT DRAWN, so the pair cannot
    # disagree. This runs AFTER generation and BEFORE the write,
    # because the map is screened by what the released file actually
    # contains - a parent value the output never emitted has no
    # business carrying a child into it.
    if pairs:
        rep["code_pairs"] = []
        for child, parent in pairs:
            spec = _CP.learn(df, child, parent, released=g)
            did = _CP.apply(g, spec)
            did["pairs_known"] = spec["pairs_known"]
            ver = _CP.verify(df, g, child, parent)
            did["verify"] = ver
            rep["code_pairs"].append(did)
            say("derived {} from {} - {} pairing(s) read from the "
                "source, {} row(s) set, {} left empty because the "
                "parent was not in the map: {}".format(
                    child, parent, spec["pairs_known"],
                    did.get("rows_set"),
                    did.get("rows_parent_unmapped_so_child_left_empty"),
                    ver.get("verdict")))
            if str(ver.get("verdict", "")).startswith("INCOHERENT"):
                die("the derived pairing is still incoherent, which "
                    "means the derivation did not take: {}".format(
                        ver.get("verdict")))
    g.to_csv(out / "generated.csv", index=False, encoding="utf-8")
    say("{} rows for {} patients -> generated.csv".format(
        rep["rows"], rep["patients"]))
    # ANY COLUMN THE SOURCE DID NOT HAVE, named.
    #
    # `visit_number` used to be written into every generated file -
    # measured across 23 dataset shapes, all 23 came back carrying a
    # column nobody handed in, and a flat table with no grouping
    # column came back with two. It is genuinely useful where the
    # source has repeated measures, so it stays there and is named;
    # where every entity has one row it is no longer emitted at all.
    #
    # A grouping column is different: generation is entity-based, so
    # one has to exist. That cannot be removed, only declared.
    _inv = [c for c in (rep.get("invented_columns") or [])
            if c not in df.columns]
    if _inv:
        say("the output carries {} column(s) your source did not: {} - "
            "generation is entity-based, so a grouping column has to "
            "exist, and a within-entity order is only written when "
            "entities have more than one row".format(
                len(_inv), ", ".join(_inv)))
    # TRIMMED IS NOT LOST, and saying "dropped" for both would tell
    # the operator that sixteen relationships left their data when
    # the refinement sweeps put them back.
    dd = rep.get("edges_dropped") or []
    back = [d for d in dd if d.get("restored_by_refinement")]
    gone = [d for d in dd if not d.get("harmless")]
    if back:
        say("{} relationship(s) were trimmed so the graph could be "
            "ordered, then APPLIED AGAIN by {} refinement sweep(s) "
            "over {} column(s) in a cycle - they are in the output"
            .format(len(back), rep.get("refinements_applied", 0),
                    rep.get("cyclic_columns", 0)))
    if gone:
        say("{} relationship(s) genuinely do NOT reach the generated "
            "data - see the end of findings.txt".format(len(gone)))

    # WHAT WAS ASKED FOR AGAINST WHAT ARRIVED. Re-measured on the
    # generated frame, not read back out of the blueprint: reading a
    # number out of the file you wrote it into proves the write
    # happened and nothing else.
    if overlay:
        dial_rows = _dials.verify(bp, overlay, df, g, a.group_by)
        fid_dials = dial_rows
        for r in dial_rows:
            if r.get("hit") is False:
                say("DIAL MISS: {} requested {:g}, got {:g} - see "
                    "findings.txt for why a miss is not always a "
                    "fault".format(r["dial"], r["requested"],
                                   r["achieved"]))
    else:
        fid_dials = []

    say("comparing source against generated")
    fid = compare(df, g, bp, a.group_by, time_col,
                  ordinals=ordinals, gen_report=rep, coded=coded)
    fid["dials"] = fid_dials
    fid["generation"] = rep
    # THE REPORT CHECKED AGAINST ITSELF, before anybody reads it.
    # Every measurement error this project has had was caught by two
    # numbers disagreeing, and until now always by a person looking.
    # AND CHECKED AGAINST ITS OWN BLUEPRINT: what was declared, the
    # frame must obey. Resemblance is fidelity's job; this is the
    # pass that catches a patient born in two different years while
    # every aggregate stays green.
    _dis = _invar.find(g, bp, a.group_by)
    if _dis:
        fid["disobedience"] = _dis
        say("{} DECLARED PROPERTY(IES) VIOLATED by the generated "
            "data - see the end of findings.txt".format(len(_dis)))
    _bad = _contra.find(fid)
    if _bad:
        fid["contradictions"] = _bad
        say("{} NUMBER(S) IN THIS REPORT CONTRADICT EACH OTHER - see "
            "the end of findings.txt. These are not fidelity "
            "findings; at least one of each pair is measured wrong."
            .format(len(_bad)))
    (out / "fidelity.json").write_text(
        json.dumps(fid, indent=1), encoding="utf-8")
    # THE READABLE HALF, appended to the document people actually
    # open. findings.txt is written before generation, so this is the
    # only place the per-column verdicts can reach it.
    with (out / "findings.txt").open("a", encoding="utf-8") as fh:
        fh.write(render_verdicts(fid) + "\n")
        fh.write(_invar.render(_dis))
        fh.write(_contra.render(_bad))
        if fid_dials:
            fh.write(_dials.render(fid_dials))
    s = fid["summary"]
    say("coverage within 0.05 on {}/{} columns".format(
        s["coverage_ok"], s["columns"]))
    say("center within 10% of spread on {}/{} numeric columns".format(
        s["centre_ok"], s["numeric"]))
    # A COUNT CANNOT BE DIAGNOSED. 18/34 was reported once with
    # nothing to say which mechanism moved them, so the misses are
    # split here by whether the known one - a skewed column whose
    # extreme segment had no published tail mean to shape it - could
    # account for them at all.
    misses = [(c["column"], c["centre_miss"]) for c in fid["columns"]
              if c.get("centre_miss")]
    if misses:
        skewed = [m for _c, m in misses
                  if abs(m.get("skew_source") or 0.0) >= 1.0]
        unshaped = [m for _c, m in misses
                    if not m["tail_shape_published"]]
        say("  of the {} that missed: {} are skewed (|skew| >= 1), "
            "{} had no tail shape published".format(
                len(misses), len(skewed), len(unshaped)))
        say("  worst: " + ", ".join(
            "{} {:.2f}sd {}".format(c, m["by_sd"],
                                    "skew {:.1f}".format(m["skew_source"])
                                    if m.get("skew_source") is not None
                                    else "")
            for c, m in sorted(misses, key=lambda x: -x[1]["by_sd"])[:4]))
    say("spread within 25% on {}/{} numeric columns".format(
        s["spread_ok"], s["numeric"]))
    narrow = [(c["column"], c["spread_miss"]) for c in fid["columns"]
              if c.get("spread_miss")]
    if narrow:
        # A SHORTFALL THE BOUND EXPLAINS IS NOT A FAULT. Naming the
        # share of the column that sits outside the published bound is
        # what stops this line being read as a bug when it is the k
        # rule doing its job.
        bounded = [m for _c, m in narrow
                   if (m.get("share_of_magnitude_outside_bounds") or 0)
                   > 0.1]
        say("  of the {} that missed: {} lose most of their magnitude "
            "to the published bound (privacy, not a fault)".format(
                len(narrow), len(bounded)))
        say("  worst: " + ", ".join(
            "{} {:.0%} of source{}".format(
                c, m["ratio"],
                "" if not m.get("share_of_magnitude_outside_bounds")
                else " ({:.0%} beyond bound)".format(
                    m["share_of_magnitude_outside_bounds"]))
            for c, m in sorted(narrow, key=lambda x: x[1]["ratio"])[:4]))
    say("persistence within 0.15 on {}/{} numeric columns".format(
        s["lag1_ok"], s["numeric_dynamic"]))
    say("clustering within 0.15 on {}/{} partly-covered "
        "columns".format(s["cluster_ok"], s["partly_covered"]))
    if s.get("set_empty_compared"):
        say("set columns EMPTY at their source rate on {}/{} - "
            "measured, not assumed; on the extract `procedures` is "
            "empty on four fifths of visits and the token shares "
            "cannot see that, because they are measured among rows "
            "that HAVE tokens".format(
                s["set_empty_ok"], s["set_empty_compared"]))
        for _r in (fid.get("set_shape") or []):
            if abs(_r["delta"]) > 0.05:
                say("  {} empty {:.1%} in source, {:.1%} "
                    "generated".format(_r["column"],
                                       _r["empty_source"],
                                       _r["empty_generated"]))
    if s.get("set_tokens_compared"):
        say("set tokens within 0.05 of their source share on {}/{} - "
            "counted apart from the columns above, which are yours"
            .format(s["set_tokens_ok"], s["set_tokens_compared"]))
    # SAID WHERE THE TOKEN SHARES ARE SAID, because a reader
    # who sees "45/45 token shares within 0.05" and is not
    # told that 250 published tokens were never emitted has
    # been given a pass on a question nobody asked.
    _ne = s.get("set_tokens_never_emitted") or 0
    if _ne:
        say("  {} of {} PUBLISHED tokens appear in NO generated "
            "row - not a drifted share, a share with nothing to "
            "compare. The contract names tokens the file does "
            "not contain.".format(
                _ne, s.get("set_tokens_published")))
        for _r in (fid.get("set_tokens_absent") or []):
            if _r["never_emitted"]:
                say("    {:<22} published {:>5}  in output "
                    "{:>5}  never emitted {:>5}".format(
                        _r["column"], _r["published"],
                        _r["in_output"], _r["never_emitted"]))
    say("RELATIONSHIPS: {}/{} keep their direction, {}/{} land within "
        "0.2".format(s["pairs_sign_ok"], s["pairs"],
                     s["pairs_close"], s["pairs"]))
    _nm = s.get("pairs_not_measurable") or 0
    if _nm:
        say("  of those {} pairs, {} could NOT BE MEASURED at all - "
            "the generated side has no variation to correlate, so "
            "the pair is neither close nor a miss. Both counts "
            "above are pessimistic by that many, because every "
            "comparison on an unmeasurable value is False while "
            "the denominator still counts it."
            .format(s["pairs"], _nm))
    if s.get("constraints_checked"):
        # SCAFFOLDING IS COUNTED APART FROM THE OPERATOR'S COLUMNS.
        #
        # `conditions__has__ICD10-CM|E03.9` and `procedures__n` are
        # built at generation so a set can carry a relationship, and
        # they are DROPPED before the file is written. A real run
        # reported 843/933 orderings held and then listed page after
        # page of `procedures__has__Oxygen Therapy <= procedure_count
        # broken on 52,197 rows (94.9%)` - none of which name a
        # column the operator receives. The one ordering that WAS
        # about their data sat buried among them.
        #
        # This is the same fault the fidelity summary already fixed
        # for column counts, where a four-column file expanded to
        # twenty-seven reported "coverage on 27/27". It was fixed
        # there and left standing here.
        from synthkit import sets as _SETS
        _scaffold = _SETS.is_scaffolding

        rows = fid.get("constraints") or []
        mine = [c for c in rows
                if not (_scaffold(c["lhs"]) or _scaffold(c["rhs"]))]
        scaf = [c for c in rows if c not in mine]
        if mine:
            held = sum(1 for c in mine
                       if c["holds_in_generated"] >= 0.999)
            say("orderings the source never broke, held on {}/{} in "
                "the generated data".format(held, len(mine)))
        else:
            say("orderings the source never broke: NONE were between "
                "columns of yours - every one involved set "
                "scaffolding, reported below")
        for c in mine:
            if c["holds_in_generated"] < 0.999:
                say("  {} {} {} broken on {} rows ({:.1%}){}".format(
                    c["lhs"], c.get("op", "<="), c["rhs"],
                    c["rows_violating"],
                    1.0 - c["holds_in_generated"],
                    "" if a.enforce_constraints
                    else " - --enforce-constraints repairs this by "
                         "swapping the pair, which leaves both "
                         "distributions untouched"))
        if scaf:
            n_bad = sum(1 for c in scaf
                        if c["holds_in_generated"] < 0.999)
            say("  ({} further ordering(s) involve set SCAFFOLDING - "
                "`{}` / `{}` columns that are built for the search "
                "and dropped before the file is written; {} do not "
                "hold, and none of them name a column you "
                "receive)".format(len(scaf), _SETS.HAS, _SETS.SIZE,
                                  n_bad))
    if s.get("categorical_compared"):
        say("categorical and mixed associations kept on {}/{} pairs "
            "- these were never measured before".format(
                s["categorical_kept"], s["categorical_compared"]))
        for r in (fid["relationships"].get("categorical_weakened")
                  or [])[:4]:
            say("  {} <- {}: {} {:.2f} -> {:.2f}".format(
                r["child"], r["parent"], r["measure"],
                r["source"], r["generated"]))
    if s.get("deterministic_compared"):
        say("near-deterministic identities hold on {}/{} pairs".format(
            s["deterministic_kept"], s["deterministic_compared"]))
        for r in (fid["relationships"].get("deterministic_loosened")
                  or [])[:4]:
            say("  {} <- {}: tightness {:.2f} -> {:.2f} - the identity "
                "is looser in the generated data".format(
                    r["child"], r["parent"], r["tightness_source"],
                    r["tightness_generated"]))
    if s["pairs_inverted"]:
        say("  {} relationship(s) came out INVERTED - the opposite "
            "sign to the source. This is worse than a missing one; it "
            "reads as a finding:".format(s["pairs_inverted"]))
        for r in fid["relationships"]["inverted"][:6]:
            say("    {} ~ {}   source {:+.3f}   generated {:+.3f}"
                .format(r["child"], r["parent"], r["source"],
                        r["generated"]))
    if s.get("pairs_invented"):
        say("  {} relationship(s) were INVENTED - strong in the "
            "generated data where the source has none. As bad as an "
            "inversion, for the same reason:".format(
                s["pairs_invented"]))
        for r in fid["relationships"]["invented"][:6]:
            say("    {} ~ {}   source {:+.3f}   generated {:+.3f}"
                .format(r["child"], r["parent"], r["source"],
                        r["generated"]))
    say("done -> {}".format(out))


def _will_drop(bp, refine=True):
    """What the sampler will have to discard, worked out before it
    runs, so the reader is told in the document they actually read."""
    return _will_drop_full(bp, refine)[0]


def _will_drop_full(bp, refine=True):
    """(dropped, reconnected). The repair list too, because a parent
    removed from one relationship and reconnected by a direct edge is
    NOT missing from the data, and the report has to be able to tell
    the reader which of the two happened to each one."""
    try:
        from synthkit.blueprint import resolve
        from synthkit.generate import _order
        o = _order(resolve(bp), refine=refine)
        return o[2], o[3]
    except Exception:
        return [], []


def verdicts(fid):
    """One line per column that failed something, naming what.

    THE COUNTS DO NOT TELL A READER WHICH COLUMNS TO DISTRUST. A run
    reports coverage 42/42, center 29/33, spread 30/33, persistence
    29/33 and clustering 18/18, and every one of those is a different
    subset. Answering "can I use this column" meant opening
    fidelity.json and cross-referencing five lists by hand, which is
    why nobody did it.

    Per column is also the honest granularity for the question people
    actually ask. "Trust these 27, be careful with these 6" is a
    statement this evidence supports; "the data is good" is not."""
    rel = fid.get("relationships") or {}
    inverted = {}
    for r in (rel.get("inverted") or []):
        inverted.setdefault(r["child"], []).append(r["parent"])
        inverted.setdefault(r["parent"], []).append(r["child"])
    loosened = {}
    for r in (rel.get("deterministic_loosened") or []):
        loosened[r["child"]] = r
    out = []
    for c in fid.get("columns") or []:
        name, notes = c["column"], []
        sent = c.get("sentinel_share")
        if sent and sent >= 0.5:
            notes.append(
                "{:.0%} of it is the `__other__` sentinel - too many "
                "distinct values to publish as labels, so this column "
                "is destroyed in the output. Check whether it is "
                "really a category".format(sent))
        cov = c.get("coverage_delta")
        if cov is not None and abs(cov) > 0.05:
            notes.append("present on {:+.0%} of rows against the "
                         "source".format(cov))
        cm = c.get("centre_miss")
        if cm:
            notes.append("average off by {:.2f} of its own spread"
                         .format(cm["by_sd"]))
        sm = c.get("spread_miss")
        if sm:
            beyond = sm.get("share_of_magnitude_outside_bounds")
            notes.append(
                "spread {:.0%} of source{}".format(
                    sm["ratio"],
                    "" if not beyond or beyond <= 0.1 else
                    " ({:.0%} of it sits beyond what k allows to be "
                    "published, so this one is privacy rather than a "
                    "fault)".format(beyond)))
        ls, lg = c.get("lag1_source"), c.get("lag1_generated")
        if ls is not None and lg is not None and abs(lg - ls) > 0.15:
            notes.append(
                "steadiness {:.2f} against {:.2f}{}".format(
                    lg, ls,
                    "" if not c.get("steadiness_capped") else
                    " (its parents explain so much of it that the "
                    "column's own noise cannot carry this much "
                    "persistence - the sampler asked for the "
                    "maximum and this is what it reached, so this "
                    "one is the relationship, not a fault)"))
        if name in inverted:
            notes.append("INVERTED against {} - the generated "
                         "relationship runs the opposite way to the "
                         "source".format(", ".join(
                             sorted(set(inverted[name]))[:3])))
        if name in loosened:
            r = loosened[name]
            notes.append("an identity it is computed from is looser "
                         "here: {:.2f} against {:.2f}".format(
                             r["tightness_generated"],
                             r["tightness_source"]))
        if notes:
            out.append((name, notes))
    return out


def render_verdicts(fid):
    s = fid["summary"]
    bad = verdicts(fid)
    L = ["", "", "WHICH COLUMNS TO BE CAREFUL WITH", "-" * 60]
    total = s.get("columns") or 0
    L.append("{} of {} columns passed every check this run makes. The "
             "rest are".format(total - len(bad), total))
    L.append("named here with what went wrong, because a count cannot "
             "tell you which")
    L.append("column it was about.")
    L.append("")
    if not bad:
        L.append("(none - every column passed)")
        return "\n".join(L)
    for name, notes in sorted(bad):
        L.append("    {}".format(name))
        for n in notes:
            L.append("        {}".format(n))
    L.append("")
    L.append("A column absent from this list passed coverage, center, "
             "spread, steadiness")
    L.append("and every relationship it takes part in. That is not the "
             "same as being")
    L.append("fit for any particular purpose - see fidelity.json for "
             "the numbers behind")
    L.append("each line.")
    return "\n".join(L)


def _report_types(bp, df, say):  # noqa: C901
    """How every column was read, and a stop-and-read block if
    any of them became the sentinel.

    Pulled out of the run so `--types-only` can reach it
    without paying for discovery first."""
    # HOW EVERY COLUMN WAS TYPED, before an hour is spent on it.
    #
    # A column read as the wrong type is the most expensive fault this
    # tool has: it is silent, it survives every per-column check, and
    # it is only visible by opening the blueprint. Dates went that way
    # at 88% sentinel; a currency column and a time-of-day column have
    # since gone the same way at 100%. One glance at this list would
    # have caught all three.
    from synthkit import sets as _SETS
    say("column types:")
    destroyed = []
    # SCAFFOLDING IS SUMMARIZED ON ITS SET'S OWN LINE, not listed.
    # This block exists to be READ - one glance caught three silent
    # type faults - and twenty-five `conditions__has__t07  numeric
    # (whole numbers)` rows is how a list stops being glanced at.
    derived_of = {}
    for c, spec in (bp.get("columns") or {}).items():
        d = spec.get("derived_from") or {}
        if d.get("column"):
            derived_of.setdefault(d["column"], []).append(c)
    for c, spec in sorted((bp.get("columns") or {}).items()):
        if (spec.get("derived_from") or {}).get("column"):
            continue
        mg = spec.get("marginal") or {}
        if spec.get("kind") == "numeric":
            what = "numeric"
            if spec.get("date"):
                what = "date {}".format(spec["date"]["format"])
            elif mg.get("integral"):
                what = "numeric (whole numbers)"
        elif mg.get("type") == "suppressed":
            what = "SUPPRESSED - too few patients to publish"
        elif mg.get("type") == "list":
            # Named here rather than warned about. It was a warning
            # while nothing could model these; now that the set is
            # modeled as a set, the honest report is what it became.
            sz = mg.get("set_size") or {}
            avg = sum(float(v) * float(p_) for v, p_
                      in zip(sz.get("v") or [1], sz.get("p") or [1.0]))
            n_tok = len(mg.get("tokens") or [])
            # NO SILENT CAP. Only the expanded tokens can carry a
            # relationship, so a reader who is not told how many were
            # expanded cannot tell an absent finding from an
            # unexamined one.
            n_ind = len([x for x in (derived_of.get(c) or [])
                         if not x.endswith(_SETS.SIZE)])
            what = ("SET of {} tokens, {:.1f} per row, from {} "
                    "distinct combinations".format(
                        n_tok, avg, mg.get("distinct_combinations", 0)))
            if n_ind:
                what += "; {} expanded for the search".format(n_ind)
                if n_tok > n_ind:
                    what += (", {} NOT expanded (cap {}) so they "
                             "cannot carry a relationship".format(
                                 n_tok - n_ind, _SETS.EXPAND_CAP))
            # WHAT THE K RULE TOOK, IN THE OPERATOR'S OWN UNITS.
            # Sets are drawn at the size of the PUBLISHABLE subset,
            # so a generated row carries fewer tokens than the source
            # row did - on the real extract `conditions` found 7,974
            # tokens where 1,050 cleared the floor, and the rare ones
            # carried 1.02 of a 4.27-per-row budget. Drawing at the
            # source size instead would make every published token
            # about 1.32x too common, which reads as a sampler fault
            # and is the privacy rule working. Say it in tokens per
            # row, because that is what someone opening the file sees.
            src_avg = mg.get("mean_set_size_source")
            if src_avg and src_avg - avg > 0.05:
                what += ("; generated sets carry {:.2f} tokens/row "
                         "against {:.2f} in the source - the {} "
                         "token(s) below the k floor cannot be "
                         "published (privacy, not a fault)".format(
                             avg, float(src_avg),
                             int(mg.get("tokens_found", 0)) - n_tok))
            # TWO SHARES, because they mean different things to a
            # reader. An empty set is a visit that HELD nothing and
            # generation says so. A visit whose content was entirely
            # below the k floor is not empty - that patient had
            # conditions - so it draws a token rather than claiming
            # they had none, and the reader is told how often that
            # substitution happened.
            empty = float(mg.get("empty_in_source_share") or 0.0)
            if empty > 0.005:
                # STATED AS A SOURCE FACT ONLY. This line is
                # printed while COLUMNS ARE BEING TYPED, before any
                # generation has happened, and it used to say
                # "generated empty at that rate" - a claim about
                # output that did not exist yet and that nothing
                # measured. Whether generation reproduced the rate is
                # measured after the fact and reported in the
                # fidelity section, the same way a dial reports
                # requested against achieved.
                what += ("; EMPTY on {:.1%} of rows - present, not "
                         "missing".format(empty))
            unpub = float(mg.get("unpublishable_row_share") or 0.0)
            if unpub > 0.005:
                what += ("; {:.1%} of rows held ONLY sub-k tokens - "
                         "they draw one published token instead, "
                         "because an empty set would claim the "
                         "patient had none".format(unpub))
        else:
            n = len(mg.get("levels") or [])
            sent = float(mg.get("sentinel_share") or 0.0)
            what = "categorical, {} level(s)".format(n)
            # WHY it will survive or not, in the units that decide it.
            #
            # A level is published when at least k PATIENTS hold it,
            # so what governs a categorical column is not its distinct
            # count but its patients-per-level. Measured on a
            # 200-patient, 2,400-row frame: 100 distinct values gives
            # 22.8 patients per level and publishes cleanly; 240 gives
            # 9.8 and the sentinel starts to appear; 1,436 gives 2.1
            # and the column comes out as a single `__other__`.
            #
            # "Destroyed" is a verdict. This is the diagnosis, and it
            # is the number that says whether aggregating the column -
            # a code to its chapter, a city to its region - would
            # rescue it or is hopeless.
            _gid = ((bp.get("patients") or {}).get("id_column"))
            if _gid and _gid in df.columns and c in df.columns:
                try:
                    _per = df.groupby(c)[_gid].nunique()
                    _k = int(mg.get("levels_are_k_anonymous") or 10)
                    _lo = float(_per.mean()) if len(_per) else 0.0
                    _ok = int((_per >= _k).sum())
                    what += ("; {:.0f} patients per level on average, "
                             "{} of {} clear the k floor of {}".format(
                                 _lo, _ok, int(_per.shape[0]), _k))
                except Exception:
                    pass
            if sent >= 0.5:
                what += "  <-- {:.0%} is the `__other__` SENTINEL".format(
                    sent)
                destroyed.append((c, sent))
        say("  {:<28} {}".format(c, what))
    if destroyed:
        say("")
        say("STOP AND READ THIS. {} column(s) are mostly or entirely "
            "the sentinel:".format(len(destroyed)))
        for c, sent in sorted(destroyed, key=lambda x: -x[1]):
            say("  {}: {:.0%} `__other__` - too many distinct values "
                "to publish as labels".format(c, sent))
        say("  These columns are DESTROYED in the output, and every "
            "per-column check will still pass,")
        say("  because coverage counts whether a value is present and "
            "the sentinel is present.")
        say("  A number wearing punctuation does this - currency, a "
            "percent sign, a time of day, an")
        say("  identifier. Check whether these are really categories "
            "before trusting anything downstream.")

    # IS A SUPPRESSED CATEGORICAL ACTUALLY LIST-VALUED?
    #
    # Four columns lost 10-28% of their content to level suppression
    # on the real run - conditions, procedures, active_drugs,
    # drug_routes. If a patient has several drugs recorded in one
    # field, then every distinct COMBINATION becomes its own level,
    # the combinations explode, and almost all of them fall under k.
    # The column would then be suppressed not because its values are
    # rare but because it is the wrong shape for a single categorical
    # - the same class of fault as a date modeled as 200 labels.
    #
    # That is a HYPOTHESIS about those four columns and cannot be
    # settled from a machine with no clinical data on it. So the run
    # measures it: how many present values carry a separator, and how
    # much of the column was suppressed. One run confirms or kills it.
    listy = []
    for c, spec in (bp.get("columns") or {}).items():
        mg = spec.get("marginal") or {}
        lost = ((mg.get("suppressed_levels") or {}).get("share") or 0.0)
        lost += ((mg.get("tail") or {}).get("share_omitted") or 0.0)
        # Only columns that fell back to being ONE LABEL. A column
        # already modeled as a set is not a problem to report.
        if mg.get("type") != "levels" or lost < 0.05:
            continue
        if c not in df.columns:
            continue
        vals = df[c].astype(str).str.strip()
        vals = vals[vals.str.len() > 0]
        if not len(vals):
            continue
        for sep in (";", "|", ","):
            share = float(vals.str.contains(sep, regex=False).mean())
            if share >= 0.3:
                listy.append((c, sep, share, lost,
                              int(vals.nunique())))
                break
    if listy:
        say("these look LIST-VALUED but could NOT be modeled as sets "
            "- too few tokens cleared k, so every combination is "
            "still its own level:")
        for c, sep, share, lost, nun in listy:
            say("  {}: {:.0%} of values contain {!r}, {} distinct "
                "combinations, {:.0%} of the column suppressed or "
                "truncated".format(c, share, sep, nun, lost))
        say("  (modeling these as a set of indicators rather than one "
            "label would recover most of that)")


def _were(n, singular="was", plural="were"):
    """Agreement, so a run with one of something does not read like a
    typo in the one document meant for someone who has never seen the
    data."""
    return singular if n == 1 else plural


def render(bp, refine=True):
    """The blueprint in sentences. This is the part meant to be read
    by somebody who has never seen the data."""
    L = ["WHAT THE DATA SAYS", "=" * 60, ""]
    p = bp.get("patients") or {}
    if p.get("count"):
        L.append("{} patients, {} rows, {:.1f} visits each on "
                 "average.".format(p["count"], p["rows"],
                                   p["visits"]["mean"]))
    ex = bp.get("excluded") or {}
    if ex.get("identifiers"):
        L.append("Excluded as identifiers: {}".format(
            ", ".join(ex["identifiers"])))
    L.append("")
    L.append("RELATIONSHIPS FOUND, strongest first. Every number was "
             "measured on")
    L.append("patients the search never saw.")
    L.append("")
    rels = sorted(bp.get("relationships") or [],
                  key=lambda r: -(r.get("evidence") or {}).get(
                      "skill_out_of_sample", 0))
    # A catalogue is direction-agnostic, so `age <- year_of_birth` and
    # `year_of_birth <- age` are both true and both reported. That is
    # correct in the data and noise on the page: the same relationship
    # twice. The stronger direction is shown once and the mirror is
    # named as symmetric rather than dropped without saying so.
    seen, shown = {}, []
    for r in rels:
        key = frozenset([r["child"]] + list(r["parents"]))
        if key in seen:
            seen[key]["_mirrored"] = True
            continue
        seen[key] = r
        shown.append(r)
    rels = shown
    # ARITHMETIC IS SEPARATED FROM DISCOVERY, not hidden. A column
    # computed from another sits at the top of any ranking by skill
    # and pushes the real findings off the first page. Both are
    # printed; only one is called a finding.
    arith = [r for r in rels
             if (r.get("evidence") or {}).get("near_deterministic")]
    rels = [r for r in rels if r not in arith]
    for r in rels:
        ev = r["evidence"]
        L.append("{} <- {}".format(r["child"], ", ".join(r["parents"])))
        L.append("    explains {:.0%} of it, on {} held-out "
                 "patients{}".format(
                     ev["skill_out_of_sample"],
                     ev.get("holdout_patients"),
                     " (holds in both directions)"
                     if r.get("_mirrored") else ""))
        for col, e in (ev.get("effect") or {}).items():
            if e.get("description"):
                L.append("    {}".format(e["description"]))
        it = ev.get("interaction")
        if it and it.get("description"):
            L.append("    [{}] {}".format(it["pattern"],
                                          it["description"]))
        L.append("")
    if not rels:
        L.append("(none)")
        L.append("")
    if arith:
        L.append("")
        L.append("NEAR-DETERMINISTIC, listed separately. Each of "
                 "these is one column")
        L.append("computed from another - a subtraction, a threshold, "
                 "a restatement. True,")
        L.append("and not a discovery. The cut is at 97% and is a "
                 "rule of thumb, not a law:")
        L.append("on this data arithmetic measured 98-100% and the "
                 "strongest genuine")
        L.append("relationship measured 96%. Check any that surprise "
                 "you.")
        L.append("")
        for r in arith:
            ev = r["evidence"]
            L.append("{} <- {}   ({:.0%})".format(
                r["child"], ", ".join(r["parents"]),
                ev["skill_out_of_sample"]))
            for col, e in (ev.get("effect") or {}).items():
                if e.get("description"):
                    L.append("    {}".format(e["description"]))
            L.append("")
    L.append("")
    L.append("COLUMNS NOTHING EXPLAINED: {}".format(
        ", ".join(ex.get("unexplained") or []) or "(none)"))
    dropped, reconnected = _will_drop_full(bp, refine)
    direct = set(frozenset([r["child"], r["parent"]])
                 for r in reconnected)
    # TRIMMED-THEN-RE-APPLIED IS ITS OWN CATEGORY, and leaving it out
    # would make it invisible in every other way. These used to be
    # counted as losses because the ordered pass was the only pass;
    # the refinement sweeps put them back, so they are neither a loss
    # nor a mirror and they belong under their own heading.
    reapplied = [d for d in dropped
                 if d.get("restored_by_refinement")]
    # AND THEY LEAVE THE LOSS SECTION ENTIRELY. It ends with a
    # catch-all bucket, so a record that is not a mirror and not a
    # trim still gets listed there - which put every re-applied edge
    # in BOTH sections, counted once as put back and once as lost.
    dropped = [d for d in dropped
               if not d.get("restored_by_refinement")]
    mirrors = [d for d in dropped if d.get("harmless")]
    trimmed = [d for d in dropped if not d.get("harmless")
               and d.get("partial")]
    orphans = [d for d in dropped if not d.get("harmless")
               and not d.get("partial")
               and not d.get("child_keeps_parents")]
    other = [d for d in dropped if d not in mirrors
             and d not in trimmed and d not in orphans]
    L.append("")
    if reapplied:
        n_par = sum(len(d.get("parents") or []) for d in reapplied)
        L.append("")
        L.append("TRIMMED TO ORDER A CYCLE, THEN PUT BACK")
        L.append("-" * 52)
        L.append("A cycle cannot be ordered, so the sampler removes "
                 "parents until it can.")
        L.append("Those parents are RE-APPLIED afterwards, once every "
                 "column holds a value,")
        L.append("so these are not losses - they are listed because "
                 "an earlier version of")
        L.append("this file reported them as losses and a reader had "
                 "no way to tell.")
        L.append("")
        L.append("{} relationship(s), {} parent(s) in total:".format(
            len(reapplied), n_par))
        for d in reapplied:
            L.append("  {} <- {}".format(
                d["child"], ", ".join(d.get("parents") or [])))
        L.append("")
        L.append("Re-run with --refine-sweeps 0 to see the older "
                 "behavior, where these")
        L.append("parents really were dropped. The difference between "
                 "the two runs is the")
        L.append("evidence for whether the sweeps help on YOUR data - "
                 "they have not been")
        L.append("measured on a real extract.")
        L.append("")
    L.append("WHAT WILL NOT REACH THE GENERATED DATA")
    L.append("-" * 60)
    L.append("A catalogue may hold a relationship in both directions "
             "and may hold loops.")
    L.append("A sampler cannot: something has to be drawn first. "
             "{} {} dropped,".format(len(dropped),
                                     _were(len(dropped))))
    L.append("in {} kinds - and the counts below add up to that "
             "total.".format(
                 sum(1 for g in (mirrors, trimmed, orphans, other)
                     if g)))
    L.append("")
    if mirrors:
        L.append("{} {} of structure already taken - the "
                 "same dependence,".format(
                     len(mirrors),
                     "RESTATEMENT" if len(mirrors) == 1
                     else "RESTATEMENTS"))
        L.append("generated the other way round. Nothing is missing.")
        L.append("")
    if trimmed:
        # Reported because it IS a partial loss - and the first
        # version of this section omitted the category entirely, so
        # ten of twelve drops on the real extract were invisible.
        #
        # BUT NOT EVERY REMOVED PARENT IS A LOST ONE, and saying so
        # was the next mistake. This section read "the ones listed
        # here contribute nothing to it in the generated data" over a
        # list that included `age_at_visit lost year_of_birth`, while
        # fidelity.json recorded `parents_lost: []` for that same drop
        # because the pair is generated the other way round. Two
        # shipped files disagreeing about the same relationship. The
        # split below is per PARENT rather than per relationship,
        # since one drop can do both.
        moved, gone = [], []
        for d in sorted(trimmed, key=lambda x: -x.get("skill", 0)):
            # `parents_lost` is computed after pair repair has run. An
            # older report without the field cannot claim anything
            # survived, so it falls back to naming them all.
            lost = d.get("parents_lost")
            if lost is None:
                lost = list(d["parents"])
            kept = ", ".join(d.get("kept_parents") or []) or "nothing"
            for p in d["parents"]:
                if p in lost:
                    gone.append("    {} lost {}   (kept {})".format(
                        d["child"], p, kept))
                else:
                    moved.append("    {} <- {}   ({})".format(
                        d["child"], p,
                        "kept as a direct edge"
                        if frozenset([d["child"], p]) in direct
                        else "generated the other way round"))
        L.append("{} had SOME PARENTS REMOVED to break a loop, {} "
                 "parent(s) between them.".format(
                     len(trimmed), len(moved) + len(gone)))
        L.append("Removing one is not the same as losing it, so both "
                 "kinds are named")
        L.append("below and {} + {} adds back to {}.".format(
            len(moved), len(gone), len(moved) + len(gone)))
        L.append("")
        if moved:
            L.append("{} {} STILL IN THE DATA, just not inside this "
                     "relationship - the".format(
                         len(moved), _were(len(moved), "IS", "ARE")))
            L.append("pair reaches the output another way:")
            L.append("")
            L.extend(moved)
            L.append("")
        if gone:
            L.append("{} {} GONE. The column is still explained by "
                     "the parents that remain,".format(
                         len(gone), _were(len(gone), "IS", "ARE")))
            L.append("but these contribute nothing to it in the "
                     "generated data:")
            L.append("")
            L.extend(gone)
            L.append("")
    if other:
        L.append("{} were dropped for other reasons:".format(
            len(other)))
        for d in other:
            L.append("    {} <- {}   ({})".format(
                d["child"], ", ".join(d["parents"]),
                d["why"].split(";")[0]))
        L.append("")
    if orphans:
        L.append("{} left their column with NO parent at all. Each of "
                 "these was shown".format(len(orphans)))
        L.append("above as a finding and is NOT in generated.csv - "
                 "the column is drawn from")
        L.append("its own distribution and nothing else:")
        L.append("")
        for d in sorted(orphans, key=lambda x: -x.get("skill", 0)):
            L.append("    {} <- {}   ({:.0%}, {})".format(
                d["child"], ", ".join(d["parents"]),
                d.get("skill", 0.0), d["why"].split(";")[0]))
        L.append("")
    if not dropped:
        L.append("(nothing was dropped)")
        L.append("")
    L.append("")
    L.append("TO CHANGE ANY OF IT, edit blueprint.json. Each column "
             "and each")
    L.append("relationship has a `dials` block beside the measured "
             "value. null means")
    L.append("use what was measured. strength 0 removes a "
             "relationship, 1 is as")
    L.append("measured, above 1 extrapolates past anything observed.")
    return "\n".join(L)


def _cramers_v(a, b):
    """Association between two CATEGORICAL columns, 0 to 1.

    Spearman cannot see this at all - it coerces both sides to numeric,
    gets NaN, and the pair is skipped in silence. Measured on a
    perfectly associated pair, `_pair_fidelity` compared ZERO of them,
    which means every categorical relationship the catalogue reports
    has been going unchecked: gender, race, ethnicity, visit_type,
    admitted_from and the four list-shaped columns on the real
    extract.

    V is biased upward when a column has many levels, and that is
    tolerable here because the SAME bias lands on the source and the
    generated side and the number that matters is the difference."""
    import numpy as np
    import pandas as pd
    ct = pd.crosstab(a, b)
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return None
    obs = ct.to_numpy(dtype=float)
    n = obs.sum()
    if n < 30:
        return None
    exp = np.outer(obs.sum(axis=1), obs.sum(axis=0)) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = np.nansum(np.where(exp > 0, (obs - exp) ** 2 / exp, 0.0))
    denom = n * (min(obs.shape) - 1)
    if denom <= 0:
        return None
    return float(np.sqrt(max(chi2 / denom, 0.0)))


def _eta(num, cat):
    """Correlation ratio: how much of a NUMERIC column's spread is
    explained by which level of a categorical it sits in. 0 to 1, and
    unsigned - a category has no direction to invert."""
    import numpy as np
    import pandas as pd
    d = pd.DataFrame({"y": pd.to_numeric(num, errors="coerce"),
                      "g": cat.astype(str)}).dropna()
    if len(d) < 30 or d["g"].nunique() < 2:
        return None
    y = d["y"].to_numpy(dtype=float)
    grand = y.mean()
    ss_tot = float(((y - grand) ** 2).sum())
    if ss_tot <= 0:
        return None
    ss_b = 0.0
    for _lv, grp in d.groupby("g", observed=False)["y"]:
        ss_b += len(grp) * (float(grp.mean()) - grand) ** 2
    return float(np.sqrt(max(min(ss_b / ss_tot, 1.0), 0.0)))


def _tightness(fr, child, parents):
    """How much of the child is determined by ALL its parents at once.

    1 minus the share of the child's spread left over after a least
    squares fit on the parent set. Near 1 means the column is computed
    from them.

    MEASURED AGAINST THE WHOLE PARENT SET, not one parent at a time.
    The first version binned a single parent, reported 3/3 identities
    intact, and was wrong: `age_at_visit` is the visit year MINUS the
    year of birth, so neither parent determines it alone and the
    source never looked tight to begin with. The identity held on
    21.4% of generated rows while that check called it kept.

    Least squares because these are arithmetic - the catalogue calls
    them "a subtraction, a threshold, a restatement" - and a
    subtraction is exactly linear. A threshold will read looser than
    it is, which errs toward reporting a problem rather than hiding
    one."""
    import numpy as np
    import pandas as pd
    cols = [child] + [p for p in parents if p != child]
    if any(c not in fr.columns for c in cols):
        return None
    d = fr[cols].apply(pd.to_numeric, errors="coerce").dropna()
    if len(d) < 50:
        return None
    y = d[child].to_numpy(dtype=float)
    sd = float(y.std())
    if sd <= 0:
        return None
    X = d[cols[1:]].to_numpy(dtype=float)
    X = np.column_stack([X, np.ones(len(X))])
    try:
        beta, _r, _rk, _sv = np.linalg.lstsq(X, y, rcond=None)
    except np.linalg.LinAlgError:
        return None
    resid = y - X.dot(beta)
    return round(max(0.0, 1.0 - float(resid.std()) / sd), 4)


def _is_scaffold_pair(r):
    """Does either side of this pair live only inside the search?

    The predicate lives in `sets.py` and BOTH halves call it -
    two files deciding separately what counts as scaffolding is
    how the two sides come to disagree, which this repository has
    recorded once already for the constraint section."""
    from synthkit import sets as _S
    return bool(_S.is_scaffolding(str(r.get("child")))
                or _S.is_scaffolding(str(r.get("parent"))))


def _pair_fidelity(Xs, Xg, bp):
    """Did the RELATIONSHIPS survive, not just the columns?

    Everything else here checks one column at a time - its coverage,
    its center, its steadiness. A table can pass all of it and carry
    no structure between columns at all, which is the classic way a
    synthetic generator looks right and is useless.

    Worse than absent is INVERTED. A conditional effect curve used
    without the parents it was conditioned on generated systolic
    against diastolic at -0.720 where the source had +0.888, and every
    per-column check passed while it did. A number with the wrong sign
    reads as a finding.

    Spearman rather than Pearson: a relationship may be a threshold or
    a saturation rather than a line, and rank correlation follows any
    monotone shape. A genuinely non-monotone pair reads near zero in
    BOTH tables, so comparing them stays fair."""
    import pandas as pd

    # EVERY DECLARED EDGE IS ACCOUNTED FOR, MEASURED OR NOT.
    #
    # This loop drops an edge silently at four points, and
    # nothing counted them - so a run could publish 22 declared
    # relationships it never measured and no line in the report
    # would say so. That is precisely how a re-measure came to
    # relate 22 pairs the run did not, and a week went into
    # guessing at the cause from two totals.
    #
    # `measure_surfaces` has held the identity
    # published == measured + token + absent + thin for months.
    # The pair measurement never got the same treatment. It
    # does now: declared == measured + the skip reasons, as an
    # identity, because a category with no count is invisible
    # in any other way.
    seen, rows = set(), []
    skips = {"absent_source": [], "absent_generated": [],
             "thin_or_unmeasurable": []}
    declared = set()
    for rel in (bp.get("relationships") or []):
        child = rel.get("child")
        for par in (rel.get("parents") or []):
            key = frozenset([child, par])
            if key in seen or child == par:
                continue
            declared.add(key)
            if child not in Xs.columns or par not in Xs.columns:
                skips["absent_source"].append((child, par))
                seen.add(key)
                continue
            if child not in Xg.columns or par not in Xg.columns:
                skips["absent_generated"].append((child, par))
                seen.add(key)
                continue
            seen.add(key)

            # WHICH MEASURE THE PAIR NEEDS. Spearman only speaks for
            # two numeric columns; used on anything else it coerces to
            # NaN and the pair vanishes without a word. Categorical
            # pairs get Cramer's V and mixed pairs get the correlation
            # ratio, both unsigned - a category has no direction, so
            # they are reported as strength kept or lost rather than
            # as inverted.
            num_c = pd.api.types.is_numeric_dtype(Xs[child])
            num_p = pd.api.types.is_numeric_dtype(Xs[par])
            if num_c and num_p:
                kind = "numeric"

                def assoc(fr):
                    a = pd.to_numeric(fr[child], errors="coerce")
                    b = pd.to_numeric(fr[par], errors="coerce")
                    m = a.notna() & b.notna()
                    if int(m.sum()) < 30:
                        return None
                    return float(a[m].corr(b[m], method="spearman"))
            elif not num_c and not num_p:
                kind = "categorical"

                def assoc(fr):
                    return _cramers_v(fr[child].astype(str),
                                      fr[par].astype(str))
            else:
                kind = "mixed"

                def assoc(fr):
                    if num_c:
                        return _eta(fr[child], fr[par])
                    return _eta(fr[par], fr[child])
            rs, rg = assoc(Xs), assoc(Xg)
            if rs is None or rg is None:
                # THIN OR UNMEASURABLE, and the two are worth
                # separating from "absent": the column is
                # there, and either fewer than 30 rows carry
                # both values or the measure returned nothing
                # because a column is constant on one side. A
                # token indicator that no generated row carries
                # lands here, which is the likeliest reason a
                # declared edge goes unmeasured.
                skips["thin_or_unmeasurable"].append(
                    (child, par))
                continue
            ev = rel.get("evidence") or {}
            eff = (ev.get("effect") or {}).get(par) or {}
            # WHY A PAIR CAME OUT INVERTED, on the record. Discovery
            # already knows: it fits each parent a second time on its
            # own, and sets `reverses_when_controlled` when that curve
            # disagrees in SIGN with the conditional one. That is the
            # documented cause - mean arterial pressure is (S + 2D)/3,
            # so holding it fixed diastolic falls as systolic rises,
            # and generating from the conditional curve produced
            # -0.720 where the source had +0.888. Carrying the flag
            # here means an inverted pair names its own mechanism
            # instead of leaving the reader to rediscover it.
            row = {"child": child, "parent": par,
                   "kind": kind,
                   "measure": {"numeric": "spearman",
                               "categorical": "cramers_v",
                               "mixed": "correlation_ratio"}[kind],
                   "source": round(rs, 4),
                   "generated": round(rg, 4),
                   "delta": round(rg - rs, 4),
                   "reverses_when_controlled": bool(
                       eff.get("reverses_when_controlled")),
                   "near_deterministic": bool(
                       ev.get("near_deterministic"))}
            # HOW TIGHT THE RELATIONSHIP IS, not just which way it
            # leans. A near-deterministic pair is an ARITHMETIC
            # IDENTITY - age is the visit year minus the year of
            # birth - and correlation cannot see it break. Measured on
            # a fixture where the identity held on 100% of source
            # rows: it held on 23.7% of generated rows while the
            # correlation stayed strong, both means stayed right, and
            # every check in this file passed. Someone opening the
            # file would find patients whose age contradicts their
            # birth year.
            #
            # Tightness is what survives that: bin the parent, remove
            # the within-bin median, and see how much of the child's
            # spread is left. An identity leaves almost none.
            if row["near_deterministic"]:
                ps = [x for x in (rel.get("parents") or [])]
                row["parents_used"] = ps
                row["tightness_source"] = _tightness(Xs, child, ps)
                row["tightness_generated"] = _tightness(Xg, child, ps)
            rows.append(row)

    # THE NUMERIC COUNTERS KEEP THEIR OLD MEANING. Folding the new
    # pairs into `compared` would silently change what "25/28 keep
    # their direction" refers to and make this run incomparable with
    # the last one. They are counted separately instead.
    numeric_rows = [r for r in rows if r["kind"] == "numeric"]
    other_rows = [r for r in rows if r["kind"] != "numeric"]
    strong_other = [r for r in other_rows if r["source"] >= 0.15]
    kept_other = [r for r in strong_other
                  if r["generated"] >= 0.6 * r["source"]]
    strong = [r for r in numeric_rows if abs(r["source"]) >= 0.1]
    inverted = [r for r in strong
                if r["source"] * r["generated"] < 0
                and abs(r["generated"]) >= 0.1]
    det = [r for r in rows if r.get("near_deterministic")
           and r.get("tightness_source") is not None
           and r.get("tightness_generated") is not None]
    det_kept = [r for r in det
                if r["tightness_generated"] >= r["tightness_source"] - 0.2]
    _own = [r for r in strong
            if not _is_scaffold_pair(r)]
    # THE THREE BUCKETS, computed once so the gate and the
    # close-gap diagnostic cannot disagree about which pairs could
    # be judged at all.
    _close, _miss, _nomeas = pair_buckets(strong)
    # THE IDENTITY, ASSERTED RATHER THAN DESCRIBED. If these
    # ever disagree there is a fifth silent exit, and the whole
    # point of this block is that such an exit cannot hide.
    _acct = {
        "declared": len(declared),
        "measured": len(rows),
        "absent_source": len(skips["absent_source"]),
        "absent_generated": len(skips["absent_generated"]),
        "thin_or_unmeasurable": len(
            skips["thin_or_unmeasurable"]),
        "examples": dict(
            (k, [list(x) for x in v[:6]])
            for k, v in skips.items() if v),
    }
    _acct["accounted"] = (
        _acct["measured"] + _acct["absent_source"]
        + _acct["absent_generated"]
        + _acct["thin_or_unmeasurable"])
    _acct["balances"] = _acct["accounted"] == _acct["declared"]
    return {
        "declared_edges": _acct,
        "categorical_compared": len(strong_other),
        "categorical_kept": len(kept_other),
        "categorical_weakened": sorted(
            [r for r in strong_other if r not in kept_other],
            key=lambda r: r["source"] - r["generated"], reverse=True),
        "deterministic_compared": len(det),
        "deterministic_kept": len(det_kept),
        "deterministic_loosened": sorted(
            [r for r in det if r not in det_kept],
            key=lambda r: r["tightness_source"] - r["tightness_generated"],
            reverse=True),
        "compared": len(strong),
        "sign_kept": sum(1 for r in strong
                         if r["source"] * r["generated"] > 0),
        "close": len(_close),
        # REPORTED, NOT SUBTRACTED FROM THE DENOMINATOR. A pair
        # nobody could measure is neither close nor a miss, and
        # both numerators already excluded it silently. Naming it
        # is what lets a reader see that `close` and `sign_kept`
        # are pessimistic by this many.
        "not_measurable": len(_nomeas),
        "not_measurable_pairs": [
            "{} <- {}".format(r.get("child"), r.get("parent"))
            for r in _nomeas],
        # SCAFFOLDING IS NOT THE OPERATOR'S DATA, and one mixed
        # percentage hides which half moved. The `__has__` token
        # indicators exist only inside the search and are DROPPED
        # before the file is written; the fidelity summary
        # already separates them when it counts COLUMNS and did
        # not when it counted PAIRS.
        #
        # It cost a round trip: fixing the set columns took the
        # pair count from 21 to 115 - ninety-odd token pairs that
        # had been silently unmeasurable became measurable - and
        # the headline percentage FELL while the absolute counts
        # rose. A reader with only the percentage cannot tell an
        # expanded measurement surface from a regression. Counted
        # apart, both questions have their own answer.
        "own_compared": len(_own),
        "own_sign_ok": sum(1 for r in _own
                           if r["source"] * r["generated"] > 0),
        "own_close": sum(1 for r in _own
                         if abs(r["delta"]) <= 0.2),
        "own_inverted": sum(
            1 for r in inverted
            if not _is_scaffold_pair(r)),
        "scaffold_compared": len(strong) - len(_own),
        "inverted": sorted(inverted,
                           key=lambda r: r["source"] - r["generated"],
                           reverse=True),
        "worst": sorted(rows, key=lambda r: -abs(r["delta"]))[:10],
        "pairs": rows,
        "note": "Spearman on pairs the blueprint related, counting "
                "only those the SOURCE relates at 0.1 or more. "
                "`inverted` is the serious column: a generated "
                "relationship with the opposite sign reads as a "
                "finding and is worse than one that is missing.",
    }


def blueprint_vocab(bp):
    """The tokens a measurement of THIS run actually needs.

    Read from the artifact rather than re-derived, so a
    measurement lands on the SAME surface the run was measured
    on. Published tokens have already cleared the k floor, so
    this changes what is measured and not what is disclosed.

    BOUNDED, AND THE BOUND IS NOT ARBITRARY. Expanding every
    published token would build one indicator column per token
    on BOTH frames: on the real extract that is 1,827 columns
    over 56,065 rows, **1.64 GB for the pair** - the same
    order as the allocation that once killed a run outright.
    So the set is the UNION of two things, each of which a
    criterion genuinely needs:

      - every token the blueprint's RELATIONSHIPS name, which
        is what the pair criteria measure and the whole reason
        the surface was wrong (37 of them on the real extract
        could not be rebuilt under the cap); and
      - the first EXPAND_CAP by published order, which is what
        the token-share criterion saw before, so that criterion
        keeps its meaning rather than quietly narrowing; and
      - every token an INTERACTION SURFACE names, which is a
        third list again - `pair` is the top two by importance
        where `parents` is the filtered order, so the two
        disagree whenever a parent is dropped or ranked
        differently.

    The first two were about 133 columns on the real extract and
    119 MB for the pair. The third is bounded by two per
    published surface - at most ~122 more on that extract before
    overlaps, so a few hundred megabytes for the pair rather
    than the 1.64 GB an unbounded expansion would take. A
    measurement that cannot run is worth less than one that is
    slightly narrow, and what it leaves out is named.
    """
    import synthkit.sets as _S
    named = set()
    for rel in ((bp or {}).get("relationships") or []):
        ch = rel.get("child")
        if ch and _S.HAS in str(ch):
            named.add(str(ch))
        for par in (rel.get("parents") or []):
            if par and _S.HAS in str(par):
                named.add(str(par))
        # AND WHAT THE INTERACTION SURFACES NAME, which is a
        # DIFFERENT list. `pair` is the top two by IMPORTANCE and
        # `parents` is the blueprint's order after filtering, so
        # they disagree whenever a parent is dropped or ranked
        # differently - this project already recorded a surface
        # measured on (a, b) being applied to (c, a) for exactly
        # that reason. Without these tokens the surface criterion
        # cannot rebuild its own columns, and on the real extract
        # it reported 54 of 61 published surfaces as unmeasurable.
        for mem in (((rel.get("evidence") or {})
                     .get("interaction") or {}).get("pair") or []):
            if mem and _S.HAS in str(mem):
                named.add(str(mem))
    out = {}
    for c, v in ((bp or {}).get("columns") or {}).items():
        mg = v.get("marginal") or {}
        if (mg.get("type") or "") != "list":
            continue
        toks = mg.get("tokens") or []
        if not toks:
            continue
        keep, seen = [], set()
        for t in toks[:_S.EXPAND_CAP]:
            keep.append(t)
            seen.add(str(t.get("value")))
        pre = c + _S.HAS
        for t in toks:
            tv = str(t.get("value"))
            if tv in seen:
                continue
            if pre + tv in named:
                keep.append(t)
                seen.add(tv)
        out[c] = keep
    return out


def _engine_dials():
    """Every scalar module constant the engine exposes as a dial.

    Scalars only: a grid or a quantile list is the contract rather
    than a setting, and the blueprint already carries it.
    """
    import synthkit.blueprint as _b
    import synthkit.generate as _g
    out = {}
    for mod, tag in ((_g, "generate"), (_b, "blueprint")):
        got = {}
        for k in dir(mod):
            if not k.isupper():
                continue
            v = getattr(mod, k)
            if isinstance(v, bool) or isinstance(v, (int, float,
                                                     str)):
                got[k] = v
        out[tag] = dict(sorted(got.items()))
    return out


def _generate_args(a):
    """Every keyword `generate` is CALLED with, built once.

    WHY THIS IS NOT A SECOND LIST BESIDE THE CALL. `provenance`
    already enumerates the engine's module constants, for a
    recorded reason: `settings` carried eight fields and not one
    dial, so two runs could differ in what the sampler DID and
    agree in every recorded field - which is what made a
    cross-build control arm invisible.

    These are the same hole one layer over. They are not module
    constants but per-run ARGUMENTS - whether the constraints were
    enforced, how many refinement sweeps ran, whether the dates
    were reordered, whether the identities were enforced, whether
    the co-occurrence draw was on - and none of them was recorded
    anywhere. A run with `--no-identities` and a run without it
    produced provenance files that agree to the byte.

    So the record IS the call: this dict is built here, written
    into provenance, and then splatted into `generate`. A ninth
    argument added to the call cannot be unrecorded, because there
    is nowhere else to add it - and a check asserts the recorded
    keys against `generate`'s own signature, so a parameter added
    to the engine and left out of here goes red rather than
    silently joining the things a run cannot say about itself.
    """
    return {
        # NONE MEANS "USE THE MODULE DEFAULT", which is how both
        # `--visit-rhythm` and `--no-visit-rhythm` can reach the
        # one parameter without either silently winning.
        "visit_rhythm": getattr(a, "visit_rhythm", None),
        "carry_guard": getattr(a, "carry_guard", None),
        "carry_date_children": bool(
            getattr(a, "carry_date_children", False)),
        "n_patients": a.patients or None,
        "enforce_constraints": bool(a.enforce_constraints),
        "refine_sweeps": int(a.refine_sweeps),
        "reorder_dates": not a.no_reorder_dates,
        "enforce_identities": not a.no_identities,
        "use_cooccurrence": not bool(
            getattr(a, "no_token_cooccurrence", False)),
        "solve_token_targets": bool(
            getattr(a, "solve_token_targets", False)),
        "revalue_copied": bool(
            getattr(a, "revalue_copied", False)),
        "rearrange_copied": bool(
            getattr(a, "rearrange_copied", False)),
        "impose_correlations": bool(
            getattr(a, "impose_correlations", False)),
        "joint_residual": bool(
            getattr(a, "joint_residual", False)),
        "token_carry": bool(
            getattr(a, "token_carry", False)),
        # LEFT AT ITS DEFAULT ON PURPOSE, and recorded as such.
        # `--presence-rerank` sets the module CONSTANT, which
        # `dials` already carries; this parameter is the other
        # route to the same pass and pipeline does not use it.
        # Recording None says "the engine was called without it",
        # which is a different fact from False.
        "presence_rerank": None,
    }


def _stack_versions():
    """Interpreter and numeric library versions, for the record.

    REPORTED, NEVER PINNED HERE. A run states what it ran on; it
    does not decide what that should be. `smoke_packaging` already
    asserts our declared floors against each dependency's own, and
    this is the other half: the floor says what is ALLOWED and this
    says what was USED.

    An import that is not there is recorded as absent rather than
    raising - a provenance writer that can fail takes the whole run
    with it, and this project has lost a command to an import at a
    write step before.
    """
    import sys
    out = {"python": "{}.{}.{}".format(*sys.version_info[:3])}
    for name in ("pandas", "numpy", "sklearn", "scipy"):
        try:
            out[name] = __import__(name).__version__
        except Exception:
            out[name] = None
    return out


def pair_buckets(strong):
    """The three ways a related pair can end up, as a PURE FUNCTION.

    A pair whose generated side could not be measured is NEITHER
    close NOR a miss, and the distinction was invisible because
    every comparison on NaN is False: `abs(nan) <= 0.2` put it
    outside `close`, `nan * src > 0` put it outside `sign_kept`,
    and the DENOMINATOR counted it anyway. So both criteria were
    pessimistic by exactly the number of unmeasurable pairs - on
    run_vr_off, direction read 134/151 where the honest reading is
    137, and close 127 where two of the three are genuinely close.

    The buckets must SUM to the pairs related. `close_gap` derived
    its headline by SUBTRACTION instead and handed every pair it
    could not judge to whichever side it had not counted - the
    flattering one - which made the one number anybody acts on
    wrong by a factor of two. Returning three lists that add up is
    what makes that impossible rather than merely unlikely.

    THE DENOMINATOR IS NOT MOVED. The bars were set against the
    total, so dropping these from it would turn a reading into a
    better one by changing what is counted - a product decision
    and not a bug fix, which is how the own-column split was
    handled too.
    """
    close, miss, nomeas = [], [], []
    for r in strong:
        if not measured(r.get("generated")) or not measured(r.get("delta")):
            nomeas.append(r)
        elif abs(r["delta"]) <= 0.2:
            close.append(r)
        else:
            miss.append(r)
    if len(close) + len(miss) + len(nomeas) != len(strong):
        raise AssertionError(
            "pair buckets do not add up: {} + {} + {} != {}".format(
                len(close), len(miss), len(nomeas), len(strong)))
    return close, miss, nomeas


def dyn_gradeable(sv, gv, floor=None):
    """Whether a patient-course pair can be GRADED at all.

    A PURE FUNCTION because this decision IS the denominator of
    the worst criterion on the file, and it used to be three
    separate tests at the call site, each of which a NaN defeats.
    `within_lag1` is derived from lag1 AND icc; the caller tested
    only `lag1_total is not None`, so a MEASURED lag1 beside a
    DECLINED icc produced NaN - which is not None, is not refused
    by the floor because `abs(nan) < x` is False, and was then
    labelled `overstated` because `abs(gv) < abs(sv)` is False
    too. A column nobody could measure was reported as structure
    the engine INVENTED, and this project treats an invented
    finding as worse than a missing one.

    Absent and unmeasurable are both NOT GRADEABLE, and a source
    below the floor is not gradeable either, because the
    criterion cannot read a course the source does not have."""
    if sv is None or gv is None:
        return False
    sv, gv = float(sv), float(gv)
    if not (math.isfinite(sv) and math.isfinite(gv)):
        return False
    if floor is not None and abs(sv) < floor:
        return False
    return True


def compare(df, g, bp, group_by, time_col, ordinals=None,
            gen_report=None, coded=None):
    """Source against generated, column by column."""
    import numpy as np
    import pandas as pd
    from synthkit import sets as _SETS
    from synthkit.discover import prepare
    from synthkit.dynamics import measure

    # THE SAME TYPING ON BOTH SIDES AND IN THE BLUEPRINT. A
    # declared ordinal is numeric in the contract, so comparing
    # it as a category here would measure a different column
    # from the one that was generated.
    # MEASURE ON THE SURFACE THE RUN WAS MEASURED ON. Without
    # `vocab` this re-derives the token indicators under
    # EXPAND_CAP and builds a NARROWER frame than the run that
    # wrote the blueprint, so a later comparison is over a
    # different pair set - measured on the real extract as 137
    # recorded against 57 re-measured, with 37 indicators the
    # blueprint names that could not be rebuilt at all.
    _vocab = blueprint_vocab(bp)
    Xs, _, _, _, _ = prepare(df, group_by, ordinals=ordinals,
                             coded=coded,
                             vocab=_vocab)
    Xg, _, _, _, _ = prepare(g, group_by, ordinals=ordinals,
                             coded=coded,
                             vocab=_vocab)
    gt = "visit_number" if "visit_number" in g.columns else None
    ds = measure(df, Xs, group_by, time_col)
    dg = measure(g, Xg, group_by, gt)

    # HOW SEVERAL COLUMNS MOVE TOGETHER, which nothing else here
    # grades. The per-column dynamics above read each column's own
    # course; the pair criteria read correlations WITHIN a visit. A
    # relationship that acts only ACROSS visits is invisible to
    # both - on a planted fixture a cross-lag coefficient of 0.52
    # reads 0.096 same-visit - so a generator can destroy it while
    # every published number stays healthy. Demonstrated rather
    # than argued: shuffling one column WITHIN each patient leaves
    # its marginal byte-identical and takes that coefficient from
    # 0.538 to 0.003.
    from synthkit import multivar as _MV
    _cl_src = (bp.get("patients") or {}).get("cross_lag")
    if _cl_src is None:
        # An older blueprint has no matrix to compare against.
        # ABSENT IS NOT ZERO: re-measuring the source here would
        # grade the run against a contract it was not built from.
        _cl_src = {"published": False,
                   "why": "this run's blueprint predates the "
                          "cross-lag measurement"}
    # READ k FROM THE CONTRACT, never a default: screening the
    # generated matrix at a different floor from the source's would
    # compare two measurements taken under different rules.
    _cl_k = int(((bp.get("privacy") or {}).get("k")) or 10)
    # PIN THE GENERATED MATRIX TO THE SOURCE'S COLUMNS. A VAR
    # coefficient is conditional on the other columns in the model,
    # so letting each side pick its own set compares two different
    # quantities - measured at 0.2379 against 0.3221 for one entry
    # on a frame with a shared driver, which is omitted-variable
    # bias and would read as the generator losing structure.
    _cl_cols = (_cl_src.get("columns")
                if _cl_src.get("published") else None)
    _cl_gen = _MV.measure(g, Xg, group_by, gt, k=_cl_k,
                          columns=_cl_cols)
    cross_lag = _MV.compare(_cl_src, _cl_gen)

    # DOES A PATIENT KEEP A DIAGNOSIS TO THEIR NEXT VISIT? Nothing
    # above asks. `dynamics` grades each NUMERIC column's own
    # course, `multivar` grades how numeric columns move together,
    # and the set criteria grade each token's SHARE OF ROWS and the
    # empty rate - all pooled over every patient and blind to which
    # patient held what when. So a file in which no patient ever
    # keeps a condition passes every criterion, and on the real
    # extract that is close to what happens.
    #
    # THE SET COLUMNS COME FROM THE CONTRACT, never inferred per
    # frame. A generated set column is EMPTIER than its source, so
    # the share of cells holding two things falls below SEP_SHARE
    # and an inferred separator returns None - every cell then
    # reads as ONE token and the measure reports a confident number
    # computed on garbage. This project has already paid for that
    # once, on `procedures` at 0.4068 in the source against 0.2546
    # in the output.
    from synthkit import persistence as _PS
    _ps_cols = [c for c, m in (bp.get("columns") or {}).items()
                if ((m.get("marginal") or {}).get("type") == "list")
                and not _SETS.is_scaffolding(c)]
    if _ps_cols:
        _ps_src = _PS.measure(df, group_by, time_col, columns=_ps_cols)
        _ps_gen = _PS.measure(g, group_by, gt, columns=_ps_cols)
        token_persistence = _PS.compare(_ps_src, _ps_gen)
        token_persistence["source"] = _ps_src
        token_persistence["generated"] = _ps_gen
    else:
        # ABSENT IS NOT CLEAN. A cohort with no set column has
        # nothing to carry over, which is a different fact from one
        # that carried nothing.
        token_persistence = {"compared": 0, "tracked": 0,
                             "not_readable": 0, "misses": [],
                             "why": "this blueprint publishes no set "
                                    "column, so there is no token "
                                    "that could carry over"}

    # WHEN THE VISITS HAPPEN, as against what is in them.
    #
    # Every criterion here grades the CONTENTS of a visit, and
    # `token_persistence` above grades what a patient keeps between
    # them. Nothing graded the SPACING of the output. Measured by
    # hand on the real extract: one return visit in eight is
    # same-day in the source against one in twenty-eight in ours,
    # with the typical gap 9 days against 13, while the overall
    # span a patient is followed for is about right - so the
    # rhythm is wrong and the range is not, and no run said so.
    #
    # THE MEASUREMENT ALREADY EXISTED AND IS CALLED, NOT REBUILT.
    # `blueprint._visit_rhythm` has published this for the SOURCE
    # all along, so the generate pass has something to aim at; it
    # carries the patient floor (contributors, never gaps - one
    # person seen two hundred times would otherwise supply the
    # whole distribution) and publishes the SPAN beside the gaps,
    # because the pass can buy one by spending the other. What
    # nothing did was measure the OUTPUT the same way and report
    # the difference. A first cut of this block was a second copy
    # of that function, which is the fault this project records
    # more than any other, and it was deleted rather than shipped.
    # BOTH SIDES ON THE SAME DATE COLUMN, which is not `gt`.
    # `gt` is the ORDERING axis and falls back to `visit_number`;
    # measuring spacing along it gives a gap of exactly one
    # everywhere, so a first cut compared the source's spacing in
    # DAYS against the output's spacing in VISIT NUMBER and
    # returned a perfectly plausible same-day share of 0.0 while
    # the source read None. A wrong column that fails by returning
    # something believable is worse than one that raises.
    from synthkit import blueprint as _BPR
    _rh_col = time_col if (time_col and time_col in df.columns
                           and time_col in g.columns) else None
    _rh_src = (_BPR._visit_rhythm(df, group_by, _rh_col)
               if _rh_col else None)
    _rh_gen = (_BPR._visit_rhythm(g, group_by, _rh_col)
               if _rh_col else None)
    if _rh_src and _rh_gen:
        def _d(key):
            a, b = _rh_src.get(key), _rh_gen.get(key)
            if a is None or b is None:
                return None
            return round(abs(float(a) - float(b)), 6)
        _sp_s = (_rh_src.get("span_quantiles") or [None] * 6)
        _sp_g = (_rh_gen.get("span_quantiles") or [None] * 6)
        _mid = len(_sp_s) // 2
        visit_spacing = {
            "source": _rh_src,
            "generated": _rh_gen,
            "same_day_drift": _d("same_day_share"),
            "gap_mean_drift": _d("gap_mean"),
            # THE SPAN IS REPORTED BESIDE THE RHYTHM for the reason
            # the source-side measure already gives: a pass can
            # raise the same-day share by concentrating a patient's
            # visits, which buys the rhythm by spending the range.
            "median_span_source": _sp_s[_mid] if _sp_s else None,
            "median_span_generated": _sp_g[_mid] if _sp_g else None,
            "note": "how a patient's consecutive visits are spaced, "
                    "source against generated, through the same "
                    "function the blueprint publishes the source "
                    "figure with. Reported, never gated.",
        }
    else:
        # ABSENT IS NOT CLEAN: a cross-sectional cohort, or one
        # with too few patients contributing a gap, has no spacing
        # to reproduce - a different fact from one that lost it.
        visit_spacing = {
            "source": _rh_src, "generated": _rh_gen,
            "column": _rh_col,
            "why": "not readable on one side or the other - either "
                   "no date axis this run could measure on both "
                   "tables, or too few patients with two visits "
                   "for the patient floor",
        }

    # DYNAMICS FIDELITY, source against generated. ds/dg already
    # hold each column's within-patient structure; nothing had
    # ever COMPARED them, so "a patient's course over time" was
    # prose on the sign-off page and never a number. Graded only
    # on columns where the SOURCE has structure to lose
    # (within-patient lag-1 or categorical stickiness above a
    # floor) - a flat column any output trivially matches is not
    # evidence - and only when the source has repeat visits at
    # all. The within-patient AR coefficient and stickiness are
    # the two the dynamics module already derives unbiased; a
    # 0.15 tolerance, the steadiness band this file uses
    # elsewhere.
    from synthkit import sets as _S_dyn
    dyn_cmp, dyn_ok = 0, 0
    # WHICH columns, not just how many. This criterion reads
    # 35 of 92 on the real extract - the worst on the file - and
    # recorded a bare COUNT, so nobody could say which patient
    # properties were lost or by how much. A count cannot answer
    # a question about WHICH, which this file records for a
    # dropped-edge report, for a twelve-pair difference guessed at
    # four times, and for the refinement sweep.
    dyn_rows = []
    _DYN_FLOOR, _DYN_TOL = 0.10, 0.15
    for c in ds:
        if c not in dg:
            continue
        sd, gd = ds[c], dg[c]
        sv = gv = None
        if "within_lag1" in sd and sd.get("lag1_total") is not None:
            sv = sd.get("within_lag1")
            gv = gd.get("within_lag1")
        elif "stickiness" in sd:
            sv = sd.get("stickiness")
            gv = gd.get("stickiness")
        # ONE DECISION SITE for whether this pair can be
        # graded - absent, unmeasurable and below-floor are all
        # NOT GRADEABLE, and deciding that in three separate
        # tests here is how a NaN came to be graded and accused.
        if not dyn_gradeable(sv, gv, _DYN_FLOOR):
            continue
        dyn_cmp += 1
        _measure = ("within_lag1" if "within_lag1" in sd
                    and sd.get("lag1_total") is not None
                    else "stickiness")
        _hit = abs(sv - gv) <= _DYN_TOL
        if _hit:
            dyn_ok += 1
        dyn_rows.append({
            "column": c, "measure": _measure,
            "source": round(float(sv), 4),
            "generated": round(float(gv), 4),
            "delta": round(float(gv - sv), 4),
            # DIRECTION, because losing a patient's course and
            # inventing one are different faults with different
            # fixes, and a magnitude alone cannot tell them apart.
            "direction": ("flattened" if abs(gv) < abs(sv)
                          else "overstated"),
            "ok": bool(_hit),
            "scaffolding": bool(_S_dyn.is_scaffolding(c))})

    cols, n_ok = [], dict(cov=0, ctr=0, spr=0, lag=0, clu=0, num=0, dyn=0,
                          part=0)
    # A SHORTFALL THE SAMPLER CANNOT FIX IS NOT A SAMPLER FAULT, and
    # it has to say so beside the number. `spo2 48% of source (0%
    # beyond bound)` sent a day into hunting a sampler bug that was
    # the privacy rule all along; a column reading `steadiness 0.01
    # against 0.64` with no note would do it again.
    capped = set(
        r.get("column") for r in
        ((gen_report or {}).get("persistence_solved") or [])
        if r.get("capped"))
    pairs = _pair_fidelity(Xs, Xg, bp)

    # SHAPES AND SURFACES, MEASURED PER RUN. Rank correlation is
    # monotone, so a U-shaped relationship - Spearman near zero on
    # both sides - was excluded from the pair gate entirely; and
    # the published interaction surfaces' survival had only ever
    # been proven on the instrumented fixture. synthkit.curvecheck
    # is the ONE implementation; the dashboard draws from the same
    # functions.
    from synthkit import curvecheck as _curves
    _gid = Xs[group_by] if group_by in Xs.columns else None
    _kk = 10
    for _spec in (bp.get("columns") or {}).values():
        _m = (_spec or {}).get("marginal") or {}
        _kk = int(_m.get("bounds_are_k_anonymous") or _kk)
        break
    shapes = _curves.measure_shapes(Xs, Xg, bp, _gid, _kk)
    surfaces = _curves.measure_surfaces(Xs, Xg, bp, _gid, _kk)

    # TOTAL VARIATION DISTANCE, over EVERY pair rather than
    # only the related ones. The pair criteria are a pass/fail
    # on a correlation delta over the pairs the source relates
    # at 0.1 or more - blind to a generator INVENTING structure
    # where there was none, and a threshold, so it moves in
    # steps while the thing underneath moves continuously.
    # This is the axis the commercial tools publish on.
    # REPORTED, NOT GATED.
    try:
        from synthkit import tvd as _tvd
        from synthkit import sets as _S_tvd
        _skip = set([group_by]) | set(
            c for c in Xs.columns
            if _S_tvd.is_scaffolding(c))
        tvd_block = _tvd.measure(Xs, Xg, skip=_skip)
    except Exception as _e:          # pragma: no cover
        # A REPORTED measure must never take a run down.
        tvd_block = {"error": str(_e)[:200]}

    # DOES EACH NUMERIC COLUMN MATCH ITS OWN PUBLISHED MARGINAL?
    #
    # Nothing asked until now. Every per-column criterion is about
    # PRESENCE, CENTRE or SPREAD - so a column could put 93% of
    # rows on the value 1 where the source puts 53%, pass coverage,
    # and the pair criteria would see nothing because they are rank
    # correlations. Measured on the SAME frames the rest of
    # fidelity uses, so this block and the gate cannot disagree
    # about what the column contains.
    # REPORTED, NOT GATED.
    try:
        from synthkit import marginals as _mg
        from synthkit import sets as _S_mg
        _mskip = set([group_by]) | set(
            c for c in Xs.columns
            if _S_mg.is_scaffolding(c))
        marg_block = _mg.measure(Xs, Xg, bp, skip=_mskip)
    except Exception as _e:          # pragma: no cover
        marg_block = {"error": str(_e)[:200]}

    # SCAFFOLDING IS COUNTED SEPARATELY, or the headline is inflated.
    # A four-column file expanded to twenty-seven, and the run
    # reported "coverage within 0.05 on 27/27 columns" - a reader
    # takes that for twenty-seven columns of their data. The
    # indicators ARE worth measuring, since a token that did not
    # survive generation is a real fault, so they are measured and
    # reported under their own count rather than dropped. The same
    # answer categorical pairs got: counted apart so the existing
    # numbers keep the meaning they had.
    derived_cols = set(
        c for c, spec in ((bp.get("columns") or {}).items())
        if (spec.get("derived_from") or {}).get("column"))
    # Measured in their OWN pass below, with their own criterion.
    # Recomputing the main loop's tests here would be two places to
    # keep in step, and a diagnostic that drifts from what it names is
    # the fault this file keeps finding.
    tokens = []
    for c in sorted(derived_cols):
        if c not in Xs.columns or c not in Xg.columns:
            continue
        a_, b_ = Xs[c].dropna(), Xg[c].dropna()
        if not len(a_) or not len(b_):
            continue
        if c.endswith(_SETS.SIZE):
            continue
        ps_, pg_ = float(a_.mean()), float(b_.mean())
        tokens.append({"column": c, "share_source": round(ps_, 4),
                       "share_generated": round(pg_, 4),
                       "delta": round(pg_ - ps_, 4)})

    # AND WHICH PUBLISHED TOKENS THE OUTPUT NEVER CARRIES.
    #
    # The loop above skips a token absent from the generated
    # frame with a `continue`, so a token the engine never
    # emits is invisible to `set token shares` - it is not a
    # share that drifted, it is a share with nothing to
    # compare. Measured on the real extract: the blueprint
    # publishes 1,050 `conditions` tokens and the output
    # carries exactly 800, the engine's own cap, so 250
    # published tokens appear in no generated row at all.
    #
    # That is the contract promising what the file does not
    # contain - this project's two-halves fault - and the
    # first thing it needs is to stop being invisible. It is
    # REPORTED rather than made a criterion, because whether
    # to fix it by raising the engine's cap or by publishing
    # less is a costed decision somebody has to make.
    absent = []
    for c, spec in ((bp.get("columns") or {}).items()):
        m = (spec or {}).get("marginal") or {}
        if m.get("type") != "list":
            continue
        if c not in g.columns:
            continue
        sep = m.get("separator") or ";"
        seen = set()
        for v in g[c].fillna("").astype(str):
            for t in v.split(sep):
                t = t.strip()
                if t:
                    seen.add(t)
        pub = [str(t.get("value")) for t in (m.get("tokens") or [])
               if t.get("value")]
        gone = [t for t in pub if t not in seen]
        if pub:
            absent.append({"column": c,
                           "published": len(pub),
                           "in_output": len(seen),
                           "never_emitted": len(gone),
                           "examples": sorted(gone)[:5]})

    # DID THE EMPTY SETS COME OUT AT THE SOURCE'S RATE? MEASURED.
    #
    # The typing report states how often a set column is empty in the
    # source; it used to go on to say generation matched it, which
    # was a claim about output that did not exist when the line was
    # printed and that nothing checked. An empty set is 80.7% of
    # `procedures` on the real extract, so if generation missed that
    # rate it would be the largest single error in the column - and
    # the token shares CANNOT see it, because they are measured among
    # rows that have tokens.
    set_shape = []
    for c, spec in ((bp.get("columns") or {}).items()):
        m = (spec or {}).get("marginal") or {}
        if m.get("type") != "list":
            continue
        if c not in df.columns or c not in g.columns:
            continue

        def _empty_share(col):
            p_ = col.dropna().astype(str).str.strip()
            return float((p_ == "").mean()) if len(p_) else 0.0

        es, eg = _empty_share(df[c]), _empty_share(g[c])
        set_shape.append({"column": c,
                          "empty_source": round(es, 4),
                          "empty_generated": round(eg, 4),
                          "delta": round(eg - es, 4)})

    for c in Xs.columns:
        if c not in Xg.columns or c in derived_cols:
            continue
        s, q = Xs[c], Xg[c]
        row = {"column": c,
               "coverage_source": round(float(s.notna().mean()), 4),
               "coverage_generated": round(float(q.notna().mean()), 4)}
        row["coverage_delta"] = round(
            row["coverage_generated"] - row["coverage_source"], 4)
        if abs(row["coverage_delta"]) <= 0.05:
            n_ok["cov"] += 1
        _mg = (((bp.get("columns") or {}).get(c) or {})
               .get("marginal") or {})
        if _mg.get("sentinel_share"):
            row["sentinel_share"] = _mg["sentinel_share"]
        if pd.api.types.is_numeric_dtype(s) and \
                pd.api.types.is_numeric_dtype(q):
            n_ok["num"] += 1
            sd = float(s.std() or 0.0)
            row.update({
                "mean_source": round(float(s.mean()), 4),
                "mean_generated": round(float(q.mean()), 4),
                "sd_source": round(sd, 4),
                "sd_generated": round(float(q.std() or 0.0), 4)})
            # SPREAD WAS RECORDED AND NEVER ASSERTED. Coverage,
            # center, persistence and clustering all had a bar; the
            # standard deviation sat in the file with nothing checking
            # it. On the 800-patient run `6690_2` came out at 27% of
            # its source spread - three quarters of the column's
            # variance gone - and passed every check, because its
            # CENTER was fine at 7.05 against 7.05.
            #
            # A shortfall is not automatically a fault. Reproduced
            # here: when five patients hold values above the published
            # bound and 54% of the column's magnitude sits up there,
            # the k rule removes it deliberately and the spread drops
            # to a quarter. That is the protection working. So the
            # miss is reported WITH the share of the source that sits
            # outside the published bound, which is what separates
            # "privacy did this" from "the sampler did this".
            sd_g = float(q.std() or 0.0)
            if sd > 0 and abs(sd_g / sd - 1.0) <= 0.25:
                n_ok["spr"] += 1
            elif sd > 0:
                mg = (((bp.get("columns") or {}).get(c) or {})
                      .get("marginal") or {})
                vv = mg.get("v") or []
                out_of_bounds = None
                if vv:
                    # SHARE OF VARIANCE, NOT OF MAGNITUDE.
                    #
                    # Squared raw values are dominated by the mean on
                    # any column that does not sit near zero, so a
                    # clipped tail looks like nothing. Measured on an
                    # spo2-shaped column centered at 98.6 whose low
                    # tail the k rule removes: this reported 0.0%
                    # where the honest answer is 26.5%, and a real
                    # run then read `spo2 48% of source (0% beyond
                    # bound)` and sent me looking for a sampler bug
                    # that was the privacy rule all along.
                    #
                    # Spread is a statement about deviation from the
                    # center, so the attribution has to be too.
                    lo_b, hi_b = float(vv[0]), float(vv[-1])
                    sv = s.astype(float)
                    total = float(((sv - sv.mean()) ** 2).sum())
                    beyond = sv[(sv > hi_b) | (sv < lo_b)]
                    out_of_bounds = (
                        round(float(((beyond - sv.mean()) ** 2).sum())
                              / total, 4) if total > 0 else None)
                row["spread_miss"] = {
                    "ratio": round(sd_g / sd, 4),
                    "direction": ("generated wider" if sd_g > sd
                                  else "generated narrower"),
                    "share_of_magnitude_outside_bounds": out_of_bounds,
                    "tail_shape_published": bool(
                        "tail_mean_high" in mg or "tail_mean_low" in mg),
                }
            if sd > 0 and abs(row["mean_generated"]
                              - row["mean_source"]) <= 0.1 * sd:
                n_ok["ctr"] += 1
            elif sd > 0:
                # WHY THIS ONE MISSED, not just that it did. The known
                # mechanism is the quantile grid's extreme segment
                # being drawn as a straight line to the safe bound,
                # which overshoots on a skewed column and is corrected
                # by the published tail mean. So a miss is only
                # EXPLAINED by that mechanism if the column is skewed
                # AND the correction was unavailable. Sixteen columns
                # missed this bar on the 800-patient run with nothing
                # to say why, and a count cannot be diagnosed twice.
                mg = (((bp.get("columns") or {}).get(c) or {})
                      .get("marginal") or {})
                row["centre_miss"] = {
                    "by_sd": round(abs(row["mean_generated"]
                                       - row["mean_source"]) / sd, 4),
                    "direction": ("generated above source"
                                  if row["mean_generated"]
                                  > row["mean_source"]
                                  else "generated below source"),
                    "skew_source": round(float(s.skew()), 4)
                    if len(s) > 2 else None,
                    "tail_shape_published": bool(
                        "tail_mean_high" in mg
                        or "tail_mean_low" in mg),
                    "integral": bool(mg.get("integral")),
                }
            a_, b_ = ds.get(c, {}), dg.get(c, {})
            row.update({"icc_source": a_.get("icc"),
                        "icc_generated": b_.get("icc"),
                        "lag1_source": a_.get("lag1_total"),
                        "lag1_generated": b_.get("lag1_total")})
            # Carried only when the estimator DECLINED, so its
            # absence means the number was measured.
            for _side, _d in (("source", a_), ("generated", b_)):
                for _k in ("icc_reason", "lag1_reason"):
                    if _d.get(_k):
                        row["{}_{}".format(_k, _side)] = _d[_k]
            if c in capped:
                row["steadiness_capped"] = True
            if a_.get("lag1_total") is not None and \
                    b_.get("lag1_total") is not None:
                n_ok["dyn"] += 1
                if abs(a_["lag1_total"] - b_["lag1_total"]) <= 0.15:
                    n_ok["lag"] += 1
        if 0.02 < row["coverage_source"] < 0.98:
            n_ok["part"] += 1
            cs = (ds.get(c) or {}).get("missing_clustering")
            cg = (dg.get(c) or {}).get("missing_clustering")
            row.update({"clustering_source": cs,
                        "clustering_generated": cg})
            if cs is not None and cg is not None and \
                    abs(cs - cg) <= 0.15:
                n_ok["clu"] += 1
        cols.append(row)

    # DID THE ORDERINGS SURVIVE? A constraint is a statement about
    # each ROW, and every other number in this file is a statement
    # about a distribution, so nothing here could see one break.
    cons = []
    for con in (bp.get("constraints") or []):
        lhs, rhs = con["lhs"], con["rhs"]
        if lhs not in Xg.columns or rhs not in Xg.columns:
            continue
        a_ = pd.to_numeric(Xg[lhs], errors="coerce")
        b_ = pd.to_numeric(Xg[rhs], errors="coerce")
        m_ = a_.notna() & b_.notna()
        if int(m_.sum()) < 30:
            continue
        held = (float((a_[m_] == b_[m_]).mean())
                if con.get("op") == "=="
                else float((a_[m_] <= b_[m_]).mean()))
        cons.append({"lhs": lhs, "op": con.get("op", "<="), "rhs": rhs,
                     "holds_in_source": con["holds_in_source"],
                     "holds_in_generated": round(held, 6),
                     "rows_violating": int(
                         (~(a_[m_] == b_[m_])).sum()
                         if con.get("op") == "=="
                         else (~(a_[m_] <= b_[m_])).sum())})
    return {
        "columns": cols,
        "set_tokens": tokens,
        "set_shape": set_shape,
        "set_tokens_absent": absent,
        "constraints": cons,
        "relationships": pairs,
        "shapes": shapes,
        "surfaces": surfaces,
        # WHICH SET COLUMNS WERE INFORMED, AND WHAT EACH CHILD WAS
        # ASKED FOR. `generate` has recorded this for as long as the
        # routing existed and the CLI consumed only one field of the
        # report - so a tier acting on the real extract could not be
        # seen from the run's own artifacts, and reading the key off
        # fidelity.json returned None and read as "the routing never
        # fired". It had fired. A fix that cannot prove it executed
        # has not been deployed, which this project has already paid
        # for twice in round trips to the data machine.
        #
        # ABSENT, not empty, when nothing was routed: a run with no
        # informed set column is a different fact from one where the
        # field did not exist.
        "sets_informed": ((gen_report or {}).get("sets_informed")
                          or None),
        "tvd": tvd_block,
        "marginals": marg_block,
        "summary": {
            "columns": len(cols), "numeric": n_ok["num"],
            # Counted APART from the columns above, which are the
            # operator's own. These are indicators this tool built.
            "set_tokens_compared": len(tokens),
            "set_empty_compared": len(set_shape),
            "set_empty_ok": sum(1 for x in set_shape
                                if abs(x["delta"]) <= 0.05),
            "set_tokens_ok": sum(1 for x in tokens
                                 if abs(x["delta"]) <= 0.05),
            # PUBLISHED BUT NEVER EMITTED. Not a drifted share -
            # a share with nothing to compare, because the
            # output carries no row holding the token.
            "set_tokens_published": sum(
                x["published"] for x in absent),
            "set_tokens_never_emitted": sum(
                x["never_emitted"] for x in absent),
            "numeric_dynamic": n_ok["dyn"],
            # source-vs-generated within-patient fidelity: 0
            # when the data has no repeat-visit structure to
            # grade, so the gate criterion stays silent on
            # cross-sectional data rather than failing on
            # absence.
            "dynamics_compared": dyn_cmp,
            "dynamics_ok": dyn_ok,
            "cross_lag": cross_lag,
            "token_persistence": token_persistence,
            "visit_spacing": visit_spacing,
            # WORST FIRST, and scaffolding flagged - four fifths of
            # the graded surface on this extract is search
            # machinery dropped before the file is written, and a
            # list that did not say so would send a reader after
            # columns nobody receives.
            # THE OPERATOR'S OWN COLUMNS ARE NEVER CROWDED OUT.
            # Sorting purely by size put set-token scaffolding at
            # the top - its deltas are the largest - and the cap
            # then hid every own-column miss on the real extract.
            # Reading the capped list, the honest-looking
            # conclusion was that the operator's columns were
            # clean; the counts say 15 of 20, so five were
            # missing from a list that did not say it was
            # bounded. Own columns first, in full, then the
            # largest scaffolding misses fill what is left.
            "dynamics_detail": (
                sorted([r for r in dyn_rows
                        if not r["ok"] and not r["scaffolding"]],
                       key=lambda r: -abs(r["delta"]))
                + sorted([r for r in dyn_rows
                          if not r["ok"] and r["scaffolding"]],
                         key=lambda r: -abs(r["delta"]))
            )[:40],
            # THE LIST IS CAPPED AND THE CAP WAS SILENT. On the
            # real extract 52 properties miss and 40 are shown,
            # so a reader counting the list concluded there were
            # forty - and could not tell whether the twelve
            # unshown ones were on their own columns or on search
            # machinery. A bounded list that does not say what it
            # dropped reads as "this is all of them".
            "dynamics_misses": sum(1 for r in dyn_rows
                                   if not r["ok"]),
            "dynamics_detail_shown": min(
                40, sum(1 for r in dyn_rows if not r["ok"])),
            # AND THE SPLIT, WHICH IS THE PART THAT DECIDES WHAT
            # A READER SHOULD DO. `direction kept` and `close`
            # already report their own-column figures for exactly
            # this reason: four fifths of the graded surface on
            # this extract is set-token scaffolding dropped before
            # the file is written, so a criterion reported whole
            # sends somebody after columns nobody receives.
            "dynamics_own_compared": sum(
                1 for r in dyn_rows if not r["scaffolding"]),
            "dynamics_own_ok": sum(
                1 for r in dyn_rows
                if r["ok"] and not r["scaffolding"]),
            "partly_covered": n_ok["part"],
            "constraints_checked": len(cons),
            "constraints_held": sum(1 for c in cons
                                    if c["holds_in_generated"] >= 0.999),
            "coverage_ok": n_ok["cov"], "centre_ok": n_ok["ctr"],
            "spread_ok": n_ok["spr"],
            "lag1_ok": n_ok["lag"], "cluster_ok": n_ok["clu"],
            "pairs": pairs["compared"],
            "pairs_sign_ok": pairs["sign_kept"],
            "pairs_close": pairs["close"],
            # A PAIR NOBODY COULD MEASURE IS NEITHER CLOSE NOR A
            # MISS. It is still in `pairs`, because the bars were
            # set against that total - so both criteria above are
            # pessimistic by exactly this many, and a reader who
            # is not told cannot know it.
            "pairs_not_measurable": pairs.get("not_measurable", 0),
            "pairs_inverted": len(pairs["inverted"]),
            # THE SAME THREE, over the operator's OWN columns
            # only. The `__has__` token indicators are search
            # machinery and are dropped before the file is
            # written; one mixed percentage cannot say which
            # half moved, and a denominator that grows makes a
            # rising absolute count look like a regression.
            "pairs_own": pairs["own_compared"],
            "pairs_own_sign_ok": pairs["own_sign_ok"],
            "pairs_own_close": pairs["own_close"],
            "pairs_own_inverted": pairs["own_inverted"],
            "pairs_scaffold": pairs["scaffold_compared"],
            "shapes_compared": shapes["compared"],
            "shapes_ok": shapes["tracked"],
            "surfaces_compared": surfaces["compared"],
            "surfaces_ok": surfaces["tracked"],
            # NOT READABLE REACHES THE GATE LINE. A surface whose
            # own sampling noise reaches the bar is counted in
            # neither, and a criterion that silently narrows its
            # own denominator reads as every surface being fine.
            "surfaces_not_readable": surfaces.get("not_readable"),
            # THE SHAPE CRITERION'S OWN TOTAL AND SKIPS. It read
            # 6/9 on an extract publishing 281 curves, with no
            # total - 3.2% of the contract reported as a
            # proportion of itself.
            "shapes_published": shapes.get("published"),
            "shapes_not_readable": shapes.get("not_readable"),
            "shapes_skipped_scaffolding": shapes.get(
                "skipped_scaffolding"),
            "shapes_skipped_thin_rows": shapes.get(
                "skipped_thin_rows"),
            "shapes_skipped_few_bins": shapes.get(
                "skipped_few_bins"),
            # A CURVE OVER A CATEGORICAL PARENT cannot be graded by
            # a measure that bins the parent numerically. Named,
            # because it had been absorbed by `skipped_thin_rows` -
            # measured, 2 without the field against 1 with it - and
            # a reader was being sent after a thin cohort when the
            # cause was a parent nobody can bin.
            "shapes_skipped_categorical": shapes.get(
                "skipped_categorical_parent"),
            # A MISS ON A CURVE A PUBLISHED SURFACE CONSUMES is
            # not a curve the engine lost: `_apply_numeric`
            # applies the surface and marks both pair members
            # done, so the individual curve is never applied by
            # design. Counted beside the total, never taken out
            # of it.
            "shapes_missed_surface_consumed": shapes.get(
                "missed_surface_consumed"),
            "shapes_surface_consumed": shapes.get(
                "compared_surface_consumed"),
            "surfaces_own_compared": surfaces.get("compared_own"),
            "surfaces_own_ok": surfaces.get("tracked_own"),
            "surfaces_scaffold": surfaces.get("compared_scaffold"),
            "categorical_compared": pairs["categorical_compared"],
            "categorical_kept": pairs["categorical_kept"],
            "deterministic_compared": pairs["deterministic_compared"],
            "deterministic_kept": pairs["deterministic_kept"],
        },
        "note": "coverage_ok counts columns within 0.05 of the "
                "source's share of present values; centre_ok within "
                "a tenth of the column's own spread; lag1_ok and "
                "cluster_ok within 0.15 of the source statistic. "
                "These are aggregates - no record is reproduced here.",
    }


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\ninterrupted - nothing further was written",
              file=sys.stderr)
        raise SystemExit(130)
