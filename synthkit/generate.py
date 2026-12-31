"""Make data from a blueprint, and from nothing else.

This closes the loop. Discovery says what is true, the blueprint lets a
person change it, and this module builds a table from the edited
document. It never sees the source data and holds no fitted model -
the only inputs are marginals, effect curves and dials, all of which
are aggregates. That is what lets the output leave the machine that
held the extract.

WHERE DIRECTION FINALLY GETS DECIDED. A catalogue is symmetric: both
`y <- x` and `x <- y` can be true, and today's fixture reports both.
Sampling cannot be. So the arrow is chosen HERE, by out-of-sample
skill - the better-explained column becomes the child - and any edge
that would close a cycle is dropped and named in the report. This is
the constraint that used to be paid for during the search.

HOW A CHILD IS BUILT, and why it is not just the curve:

    child = mean + strength * (curve(parents) - curve_mean)
                 + shrink * (marginal_draw - mean)

Three parts, each doing one job. The curve supplies the systematic
part - the actual shape, threshold or saturation included. The
marginal draw supplies the spread, so the column keeps its own
distribution instead of collapsing onto a smooth line. And `shrink` is
sqrt(1 - skill * strength), which is what stops the two from being
double-counted: a relationship explaining 90% of the variance leaves
only sqrt(0.1) of the original spread to add back. Predicting the
curve alone would make every column far too tidy; adding a full
marginal draw on top would make it far too noisy.

At strength 0 the shrink is 1 and the child is its marginal, with the
relationship gone. At strength 1 it reproduces the measured
decomposition. Above 1 it extrapolates, which the blueprint warns
about rather than hides.

AN INTERACTION IS USED AS A SURFACE, not as two curves. Where one was
found, the joint response replaces the separate contributions of those
two parents - otherwise an exclusive-or would generate as two flat
nothings, which is exactly how it fails to survive.

ACROSS VISITS, two properties the first version did not model and
named as absent. Both now come from the blueprint's `dynamics`:
  * missingness CLUSTERS - a panel not drawn last visit is unlikely
    to be drawn now - as a two-state chain whose stationary share is
    exactly the coverage, so runs appear without the share moving
  * a value PERSISTS - partly because of the patient's own level
    (icc) and partly because it drifts rather than jumps (within) -
    carried as correlated uniforms so the marginal is untouched
    however steady the column is asked to be
"""
from __future__ import annotations

import zlib
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .blueprint import resolve
from . import sets as _sets
from . import identities as _identities
from .dates import DATE_ORIGIN, from_ordinal
from .quantities import from_number
from .dynamics import (clustered_presence, persistent_uniform,
                       sticky_pick)

# What `resolve()` already clamps every persistence dial to, and what
# `persistent_uniform` treats as the top of its range.
CEIL = 0.98


def _draw_numeric(m: Dict[str, Any], u: np.ndarray) -> np.ndarray:
    """Inverse-transform from the recorded quantiles.

    Interpolating the quantile function reproduces a skewed or
    multi-modal column; drawing a normal from the mean and sd would
    quietly turn every one of them into a bell.

    Takes the uniforms rather than making them, so a PERSISTENT
    sequence can be substituted without touching the marginal. That
    substitution is the whole trick: steadiness enters as correlation
    between uniforms, and the values that come out are distributed
    exactly as before however steady they are."""
    q = np.asarray(m["q"], dtype=float)
    v = np.asarray(m["v"], dtype=float)
    out = np.interp(u, q, v)
    out = _shape_tail(out, u, q, v, m.get("tail_mean_high"), True,
                      sd_target=m.get("tail_sd_high"))
    out = _shape_tail(out, u, q, v, m.get("tail_mean_low"), False)
    return _to_integers(out, m) if m.get("integral") else out


# USE THE PUBLISHED TAIL SPREAD AS WELL AS ITS MEAN. Off by
# default: this is an engine change whose only evidence is a
# fixture, and five real-extract arms this week have each
# overturned or traded away a fixture-measured gain. The paired
# real arm decides it.
TAIL_SPREAD = False

# RE-RANK AN ACYCLIC CHILD AMONG THE ROWS THAT WILL SURVIVE.
#
# The acyclic re-rank at the draw site keys on `isfinite`; the
# PRESENCE MASK is computed after it and held back to the end. So
# the marginal is preserved over EVERY row while the published grid
# describes the PRESENT rows - which is where the source was
# measured - and on a column whose presence and whose value share a
# driver the surviving subset comes out off its own grid.
#
# The cyclic sweep already solves this and says so in its own
# comment, with the measurement beside it: re-ranked on kept rows
# +0.630 against +0.242 on all rows. This is that same device for
# the acyclic path, which never got it.
#
# Measured on a fixture whose presence is driven by the column's own
# driver, share on the mode against the grid's own:
#     presence flat (the control)        +0.0176
#     presence keeps LOW-driver rows     +0.1064
#     presence keeps HIGH-driver rows    -0.0880
# The flat control is what makes the other two the mask rather than
# noise, and the SIGN follows which rows presence keeps.
#
# OFF BY DEFAULT on fixture evidence alone, which is the standard
# this file sets: five real-extract arms have each overturned or
# traded away a fixture-measured gain.
PRESENCE_RERANK = False

# REFUSE A WHOLE-COLUMN COPY BETWEEN COLUMNS OF DIFFERENT COVERAGE.
#
# An exact `==` constraint means one column IS the other, and
# generation carries that by copying. That is right when both are
# present on the same rows. It is NOT an identity about the whole
# column when one is present everywhere and the other on a fifth of
# rows: the two are equal where both are present, which clears the
# 0.999 bar the detector applies, and copying hands the sparse
# column the dense one's distribution - masked afterwards by a
# presence model that selects different rows than the source's did.
# The sparse column is then never drawn from its own published
# marginal at all, so the refinement sweep skips it reporting "no
# marginal draw was kept for it".
#
# Measured on the 800-patient extract: `procedure_quantity` is
# copied from `procedure_count`, coverage 0.19 against 1.00, and
# lands 0.3255 from its own published grid where its source column
# lands 0.0594. It is the largest single fidelity gap on that file.
COPY_COVERAGE_GUARD = False

# A COPIED COLUMN CARRIES ITS OWN PUBLISHED MARGINAL.
#
# An `==` constraint between a column present on EVERY row and one
# present on a fifth of them is not a whole-column identity: the
# two are equal where BOTH are present, and copying the dense one
# wholesale hands the sparse one the DENSE column's distribution,
# masked afterwards. The sparse column is then never drawn from
# its own published grid at all.
#
# Measured on the real extract, `procedure_quantity` against its
# own source marginal:
#
#     copying (what ships)                      0.4002
#     --copy-coverage-guard (refuse the copy)   0.0254  direction -1
#     re-valuing from its own grid              0.0255  direction +3
#
# The guard and the re-value reach the SAME marginal; the
# difference is that the guard throws the ORDER away and this
# keeps it, which is worth three relationship directions.
#
# It costs no identity that was being delivered: the shipping
# default already breaks `procedure_count == procedure_quantity`
# on 90.1% of rows, because the bound-pinning pass clamps the
# copied column to its own published cap.
REVALUE_COPIED = False

# REARRANGE A COPIED COLUMN ONTO ITS PUBLISHED CORRELATIONS.
#
# OFF, and the trade is the reason rather than caution. Measured
# on the extract's own written file (gf_s11): rearranging
# `procedure_quantity` takes its pair with `span_days` from
# +0.1279 to +0.3531 - exactly the ceiling those rows permit - so
# the drift against a published +0.459 goes 0.331 to 0.106 and
# the pair crosses from a MISS to CLOSE, with the second graded
# parent unharmed (+0.0383 -> +0.0647) and the multiset identical
# because a permutation cannot move one.
#
# WHAT IT COSTS IS THE IDENTITY, and the revalue above keeps that
# deliberately: its comment records that placing the draw at the
# copy's own ranks "keeps the order - and with it the rank
# relationship to the column it was copied from", and the run
# reports 4 of 4 near-deterministic identities kept. This pass
# gives that up. On the extract the identity starts at 0.441
# rather than the 0.92 three fixture seeds read, so the trade is
# half what the fixture priced - but it is still a trade between
# a researcher-facing pair and a declared identity, which is an
# operator's decision and not a default.
REARRANGE_COPIED = False

# IMPOSE THE PUBLISHED JOINT CORRELATION STRUCTURE.
#
# OFF. `blueprint.build` publishes every numeric pair the SOURCE
# relates at 0.1 or more and the fitted path never read it; the
# authored path has had a correlation imposition all along. See
# `synthkit/impose.py` for the measurements that shaped this -
# unconditionally it takes close to full marks on six of six arms
# and then empties the patients (icc 0.83 -> 0.12) while the gate
# still reads MET, so the permutation moves whole patient BLOCKS;
# and an unconditional pass took shapes 15/15 -> 10/15 on a frame
# that was already right, so it acts only on pairs the output
# currently MISSES.
IMPOSE_CORRELATIONS = False

# THE RESIDUAL A CYCLE LEAVES BEHIND.
#
# OFF BY DEFAULT, on fixture evidence alone - the paired real arm
# decides it, which is this project's standard and the thing four
# refuted token tiers were built without.
#
# `_apply_numeric` orders a cyclic column by
# `mean + systematic + shrink * noise`, and `noise` is that
# column's OWN INDEPENDENT marginal draw - so the dependence the
# cycle trim removed is not weakened, it is discarded. With this
# on, the residual is PERMUTED to follow a joint draw of the
# published rank structure. See `synthkit/joint.py`: on an
# extract-shaped fixture with a planted ring of eight, ring pairs
# inside the 0.35 sd bar go 13/16 to 16/16 with the median gap
# 0.210 -> 0.032-0.049, on three seeds.
#
# It is NOT `--impose-correlations`: that imposed the whole matrix
# as a post-pass over every column and was refuted on the real
# extract. This changes which residual a row gets, inside the
# sweep, on cyclic NUMERIC columns only.
JOINT_RESIDUAL = False

# REPLACING A CYCLIC COLUMN'S ORDERING WITH THE PUBLISHED JOINT WAS
# BUILT AND REFUTED, AND THE CODE IS DELETED WITH THE MEASUREMENT
# IN ITS PLACE. `--joint-residual` above keeps the published curve
# and permutes only the residual inside it. The stronger form -
# replace the ordering outright with a draw from the published
# joint, CONDITIONED on the columns already drawn so it cannot
# fight them - was measured on an extract-shaped fixture,
# `scripts/joint_arms.py`, one discovery per seed so the arms are
# one flag apart BY CONSTRUCTION, denominators unmoved:
#
#     seed  arm        shapes    surfaces    close
#     11    off         33/42     18/19      27/32
#     11    residual    32/42     16/19      29/32
#     11    DRAW        15/42     14/19      14/32
#     37    off         30/41     17/17      29/33
#     37    residual    30/41     15/17      28/33
#     37    DRAW        13/41     11/17      12/33
#
# LESS THAN HALF the curves and less than half the close pairs, on
# both seeds, on every criterion. And it REACHED the mechanism -
# 25 to 26 cyclic columns with 14 conditioning anchors - so this is
# a measured no rather than an arm that could not reach what it
# tested.
#
# The reason is the one its own design named as its cost: a rank
# correlation cannot BEND, so replacing the ordering discards the
# column's published CURVE - and `shapes tracked` grades exactly
# that curve. Conditioning on the drawn neighbours removes the
# fault that killed the earlier BLENDED variant (the field fought
# the systematic term instead of completing it) and does not make
# replacement worth doing.
#
# SO THE JOINT IS WORTH THE RESIDUAL AND NOT THE ORDERING, and
# that now has two independent refutations behind it - blending
# the field into the ordering score, and replacing the ordering
# outright - against one confirmation for permuting the residual.


# THE GATE'S OWN CLOSE BAR. A pair inside it is one the criterion
# already counts as kept, so acting on it can only trade a
# satisfied pair for a disturbed curve.
IMPOSE_BAR = 0.2
# THE DATE RHYTHM SHIPS ON, EARNED ON THREE PAIRED SEEDS OF THE
# REAL EXTRACT. It shipped OFF for as long as it was a TRADE: the
# position-dealing mechanism bought a rhythm by halving the
# patient span, and this project's rule is that fixture evidence
# does not earn a default. The swap is not that mechanism, and the
# trade is gone - the span is preserved EXACTLY for every patient
# by construction. Measured at 800 patients, one flag apart on
# each seed, every figure from the run's own artifacts:
#
#   seed            11        37     20260731
#   same-day ON    0.1279    0.1279    0.1279
#   the SOURCE     0.1279    0.1279    0.1279
#   spans moved   0 of 800  0 of 800  0 of 800
#   multiset      IDENTICAL IDENTICAL IDENTICAL
#   close          125       122       123
#   INVERTED        1         1         1
#   own INVERTED    0         0         0
#   dynamics      39/92     37/92     37/92
#   gate OFF/ON   IDENTICAL IDENTICAL IDENTICAL
#
# It LANDS the published figure to four decimals on all three, not
# one of 2,400 patient spans moves, and NO gate criterion moves on
# any of them - so no recorded gate number is invalidated by the
# default changing, which is what makes the change safe to make.
# Three paired extract seeds is the bar the conditional token draw
# met when it became a default, and it is met here.
#
# `--no-visit-rhythm` turns it off, because a default with no off
# switch cannot be measured against - the `--raw-knots` lesson.
VISIT_RHYTHM = True

# CARRY WHAT THE PATIENT ALREADY HAD INTO THEIR NEXT VISIT.
#
# Measured on the real extract: a quarter of a visit's condition
# tokens also appeared at that patient's PREVIOUS visit (25.2% over
# 197,189 tokens) and this engine reproduced 1.7% - about what
# independent draws give by coincidence, so the structure was
# ABSENT rather than weakened. It is structural rather than a
# tuning miss: `lag_parents` is read ONLY inside `_apply_numeric`,
# so cross-visit structure was NUMERIC-ONLY and never reached a set
# column at all.
#
# OFF BY DEFAULT, because this project records SIX fixture-measured
# fidelity gains that a paired real arm later overturned or traded
# away. The flag exists so that arm can be run at all.
TOKEN_CARRY = False
# THE CARRY'S GUARD, ON WHENEVER THE CARRY IS. It refuses the carry
# on a token whose published parent is ANOTHER column's size, which
# is the one shape the per-pair arm measured inverting. It has an
# off switch for the reason `--raw-knots` exists: a default nobody
# can turn off cannot be measured against, and this file records a
# knot screen becoming a default reachable only by editing a module
# constant on the machine holding the data, so its claim could not
# be re-measured at all.
CARRY_GUARD = True

# CARRY A DATE'S CHILDREN THROUGH THE REORDER. The within-patient
# date reorder moves a date column's values and leaves every
# other column where it was, so a child drawn from a date's curve
# keeps its value while the parent's moves - measured on a
# fixture through the engine's own probe at 0.9785 before the
# reorder and 0.8612 after, a fall of 0.117, and the real
# extract's curve trace records `condition_count <-
# visit_start_date` DROPPED at that exact pass.
#
# OFF BY DEFAULT. The reorder itself was measured on a PAIRED
# REAL ARM as costing ZERO close pairs, so this fixes a loss the
# gate's pair criteria never saw - and a change that moves values
# a measured-clean pass leaves alone has to earn its default on
# the extract rather than on a fixture. Five real arms have each
# overturned or traded away a fixture-measured gain.
CARRY_DATE_CHILDREN = False

# CHOOSE WHICH ROWS A COPIED COLUMN IS PRESENT ON, from the two
# published grids - which keeps the identity AND the marginal
# where the guard above keeps one at the cost of the other.
#
# If the sparse column EQUALS the dense one wherever it is present,
# then its published marginal IS the dense one restricted to those
# rows. So copying is right and the thing to reproduce is WHICH
# rows are present. The keep probability for a row is the ratio of
# the two published densities at that row's value, normalised to
# the column's own coverage - the same shape `_presence_p` already
# uses, with the response derived rather than published.
#
# ON BY DEFAULT since 2026-11-12, on the strength of a three-arm
# paired comparison on the real extract rather than a fixture:
#     arm                           pq vs its grid   identity broken
#     control                               0.3255            90.1%
#     --copy-coverage-guard                 0.0254            97.9%
#     this                                  0.0847            59.0%
# It is the only arm BETTER ON BOTH AXES than what shipped. The
# control already broke the declared identity on 90.1% of rows -
# the bound-pinning pass clamps the copied column to its own cap -
# so this repairs a third of an identity that was never being
# delivered while closing most of the marginal gap.
#
# WHAT IT DOES NOT DO, said beside the gain: the gate barely moves
# (direction 132 -> 131, close identical, surfaces 14 -> 15). It
# improves the FILE a recipient receives rather than the criteria,
# because close and direction are rank correlations over pairs.
#
# OFF AGAIN FROM 2026-11-13, BECAUSE IT MANUFACTURES THE ABSOLUTE
# STOP. A paired arm on the real extract - same tree, same source,
# seed 11, this flag the only difference, every figure spelled back
# by the machine:
#
#     criterion                      ON        OFF
#     pairs related                 151        151
#     direction kept                131        132
#     close                         128        128
#     INVERTED                        1          0
#     own-column INVERTED             1          0
#     marginal: off the source     6/33       6/33
#     marginal: the sampler's      2/33       2/33
#     marginal worst             0.1621     0.4002
#
# So it buys the worst column's SHAPE - `procedure_quantity` from
# 0.4002 to 0.1621 - and costs an INVERTED on one of the
# operator's own columns, with close unchanged and one direction
# pair lost. The mechanism is the tier's own: the keep probability
# depends on the copied VALUE, so presence becomes correlated with
# it, and the relationships of that column are then measured on a
# value-biased subset. `procedure_quantity <- active_drug_count`
# reads source +0.497 against a generated -0.106.
#
# INVERTED IS NOT A DIAL AT ANY SETTING. A generated relationship
# with the opposite sign to its source is worse than a missing one
# because it reads as a finding, and this project's own rule is
# that the verdict means STOP, do not send the file. A marginal
# gain on one column cannot buy that, and a default must not
# manufacture it. The flag stays available with both arms on
# record.
#
# THE FIX WORTH BUILDING, named rather than guessed: the tier
# should REFUSE on a column whose published relationships would
# change sign under the biased subset - the same shape as the
# forcing budget, which caps at each token's own published share
# rather than choosing between landing a conditional and keeping a
# marginal. That needs its own arm.
COPY_PRESENCE_FROM_SOURCE = False

# A COPIED COLUMN IGNORED ITS OWN PUBLISHED PRESENCE MODEL.
#
# The ordinary draw consults `spec["presence"]` - a PARENT plus a
# k-screened response curve, measured on the source - and only
# falls back to a flat or clustered mask when there is none. The
# COPY branch never looked: it went straight to a flat draw, or
# to the density-ratio tier above. So a column carried by an `==`
# constraint had the one model that describes the source's own
# presence rule published for it and unused, which is this
# project's most repeated fault - a capability present in one
# branch and absent from the branch that needs it.
#
# IT IS A DIFFERENT MECHANISM FROM THE DENSITY RATIO, which is
# why it is worth measuring rather than assuming settled. The
# ratio selects rows to make the column's MARGINAL land, which is
# a stronger bias than the source's own rule and is what inverted
# `procedure_quantity` against `span_days`. The published curve
# is what the source DID - a quantity is recorded when there were
# procedures - so the subset it selects is distributed like the
# source's subset, and a relationship measured on it should carry
# the source's bias rather than an artifact of the reconstruction.
#
# OFF by default: it changes which values a shipped column
# carries, and the paired real arm decides it. The prediction is
# written down before the arm runs.
COPY_PRESENCE_MODEL = False

# CHOOSE THE COPY'S PRESENT ROWS WHERE ITS PARENT VARIES.
#
# A partially-covered column is not present on a RANDOM subset. The
# extract records `procedure_quantity` on the admissions that HAD
# procedures, and those are the longer stays - so its rows carry a
# `span_days` that varies, on a column that is 98.38% zero overall.
# Measured: the source's present rows are enriched 4.58x in the
# parent's own variability and the engine's mask is enriched 1.01x,
# which is 76% of that pair's whole gap. The other 24% is the dense
# count's own loss, and fixing THAT alone leaves the pair at about
# +0.208 against a published +0.459 - still a miss. This is the
# larger half.
#
# A THIRD MECHANISM, and the two before it are refuted rather than
# forgotten: `--copy-presence-model` aims at the source's own
# presence RULE and was measured worse than flat on three seeds,
# and the child-residual solve selects on the CHILD. This selects
# on the PARENT, which is what bounds the rank correlation.
COPY_PRESENCE_PARENT = False

# CONSUME THE PUBLISHED MASS AT A NON-ZERO FLOOR.
#
# `zero_share` puts a count's point mass back at ZERO, by rank, and
# a column whose mode is its own MINIMUM needs the same device
# aimed at that value instead - `procedure_quantity` on the real
# extract has no zeros at all and 52.8% of its rows on the value
# one. The blueprint PUBLISHES `floor_share` either way, because a
# contract field costs nothing to carry and lets a reader see the
# mass; consuming it changes output, so it waits for a real arm.
#
# Measured on a fixture with that shape: the mode share goes from
# 0.5575 to 0.5280 against a source 0.5280 - exact by construction
# - and the whole-column band gap against the SOURCE from 0.0295
# to 0.0252.
FLOOR_SHARE = False
# Carry a published point mass into the POOL the cyclic refinement
# sweep re-ranks onto, as well as into the relationship draw.
#
# OFF, and the reason is a measured TRADE rather than caution. On a
# fixture at the extract's own coordinates it lands the marginal
# EXACTLY - span's zero share 0.95092 -> 0.98375 against a published
# 0.98375 - and that opens the presence-enrichment band from 1.50x to
# 4.43x against a source 4.57x. It also costs the pair: qty~span
# drift -0.2565 -> -0.3643 and cnt~span -0.0773 -> -0.1790.
#
# WHY THE FIXTURE MAY NOT TRANSFER, said rather than assumed: there
# `span` is oriented as a CHILD of cnt and qty, so its partial curve
# from cnt is flattened by the `qty == cnt` collinearity and the
# sweep's ordering carries almost no cnt signal. On the real extract
# span_days is the PARENT of both. So the marginal half of this
# measurement is orientation-independent and the PAIR half is not.
POINT_MASS_IN_POOL = False


def _point_mass(base, m):
    """Put a published point mass back into a drawn multiset.

    ONE implementation, called from two places, because two halves
    each deciding what a published point mass means is how they come
    to disagree - and they did: `_apply_numeric` applied this and the
    MARGINAL POOL the cyclic refinement sweep re-ranks onto did not,
    so the correction was made and then overwritten. Measured on a
    fixture at the extract's own coordinates, span's zero share read
    0.95092 against a published 0.98375 with the sweep on and
    0.98375 exactly with it off.

    The zeros go to the LOWEST values, so a caller that has already
    arranged the column by a relationship keeps that arrangement and
    a caller holding a bare marginal pool gets the right MULTISET -
    which is all the sweep needs, since it re-ranks onto a sort.
    """
    if not m.get("integral"):
        return base
    zs = m.get("zero_share")
    floor = 0.0
    if zs is None and FLOOR_SHARE:
        fs = m.get("floor_share")
        if fs is not None and m.get("v"):
            zs, floor = fs, float(m["v"][0])
    if zs is None:
        return base
    b = np.asarray(base, dtype=float).copy()
    fin = np.isfinite(b)
    nf = int(fin.sum())
    if not nf:
        return b
    want = int(round(float(zs) * nf))
    idx = np.where(fin)[0]
    rank = idx[np.argsort(b[idx], kind="stable")]
    b[rank[:want]] = floor
    if want < nf:
        rest = rank[want:]
        b[rest] = np.maximum(b[rest], floor + 1.0)
    return b
# How far the two coverages may differ before the copy is refused.
COPY_COVERAGE_TOL = 0.05


def _tail_moments(a, b, p, f):
    """Mean and sd of the two-parameter tail placement.

    A power curve over (1 - f) of the segment's mass, and the
    remaining f sitting AT the cap. Closed form, so the solve
    below needs no sampling:

        E[v]   = s*a + c*s/(p+1) + f*b
        E[v^2] = s*a^2 + 2ac*s/(p+1) + c^2*s/(2p+1) + f*b^2

    with c = b - a and s = 1 - f.
    """
    c, sfrac = b - a, 1.0 - f
    m = sfrac * a + c * sfrac / (p + 1.0) + f * b
    m2 = (sfrac * a * a + 2.0 * a * c * sfrac / (p + 1.0)
          + c * c * sfrac / (2.0 * p + 1.0) + f * b * b)
    var = max(m2 - m * m, 0.0)
    return m, float(np.sqrt(var))


def _solve_tail(a, b, mean_t, sd_t):
    """(p, f) matching the published mean AND spread, or None.

    The mean alone fixes p and leaves the spread to fall out - and
    two placements agreeing on the mean differ by a factor of two
    in spread, which is the whole reason the spread is published.
    f is the share of the segment sitting at the cap; raising it
    raises the spread while p is re-solved to hold the mean, so a
    bisection on f lands both.

    Returns None when the ask is below what f=0 already gives: no
    member of this family has less spread than the pure power
    curve, and clamping silently would put back a bias of unknown
    size - the same reason `_shape_tail` leaves an out-of-range
    mean alone.
    """
    def p_for(f):
        denom = mean_t - (1.0 - f) * a - f * b
        if denom <= 1e-12:
            return None
        pv = (1.0 - f) * (b - a) / denom - 1.0
        return pv if pv > 0.0 else None

    p0 = p_for(0.0)
    if p0 is None:
        return None
    _, sd0 = _tail_moments(a, b, p0, 0.0)
    if sd_t <= sd0:
        return None
    lo_f, hi_f = 0.0, 0.0
    # find an f whose spread reaches the ask, within what the mean
    # can still support
    for cand in (0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5):
        pv = p_for(cand)
        if pv is None:
            break
        _, sdc = _tail_moments(a, b, pv, cand)
        hi_f = cand
        if sdc >= sd_t:
            break
    if hi_f <= 0.0:
        return None
    for _ in range(40):
        mid = (lo_f + hi_f) / 2.0
        pv = p_for(mid)
        if pv is None:
            hi_f = mid
            continue
        _, sdm = _tail_moments(a, b, pv, mid)
        if sdm < sd_t:
            lo_f = mid
        else:
            hi_f = mid
    f = (lo_f + hi_f) / 2.0
    pv = p_for(f)
    return None if pv is None else (pv, f)


def _shape_tail(out, u, q, v, target, upper: bool, sd_target=None):
    """Bend the extreme segment so it averages what the source did.

    A straight line from the last knot to the safe bound spreads the
    top 1% evenly across a range that is enormous and a density that
    is collapsing. Measured: knots at 316.1 and 2175.0, true segment
    mean 529.0, straight-line mean 1241.7 - and that one segment
    carried 7.13 of the column's 9.97 excess.

    The replacement is the same segment under a power curve,
    value = a + (b - a) * t**p, whose mean over a uniform t is
    a + (b - a) / (p + 1). So p falls straight out of the mean the
    blueprint published, with no fitting and no extra parameter, and
    the segment still starts and ends exactly where it did - the
    bound is untouched and the draw stays monotone in u.

    Left alone when the target is not strictly inside the segment: no
    monotone curve between a and b can average something outside it,
    and silently clamping would put back a bias of unknown size."""
    if target is None:
        return out
    i = len(q) - 2 if upper else 0
    a, b = float(v[i]), float(v[i + 1])
    lo_q, hi_q = float(q[i]), float(q[i + 1])
    if not (b > a and hi_q > lo_q and a < float(target) < b):
        return out
    t = np.clip((u - lo_q) / (hi_q - lo_q), 0.0, 1.0)
    if upper:
        p = (b - a) / (float(target) - a) - 1.0
    else:
        p = (b - a) / (b - float(target)) - 1.0
        t = 1.0 - t
    p = min(max(p, 0.02), 60.0)
    f = 0.0
    if upper and TAIL_SPREAD and sd_target:
        # THE SPREAD IS CHOSEN, NOT INHERITED. With only the mean,
        # p is forced and the spread is whatever that leaves -
        # measured as half of what the same mean permits.
        got = _solve_tail(a, b, float(target), float(sd_target))
        if got is not None:
            p, f = got
            p = min(max(p, 0.02), 60.0)
    if f > 0.0:
        sfrac = max(1.0 - f, 1e-9)
        shaped = np.where(t < sfrac,
                          a + (b - a) * np.clip(t / sfrac, 0.0,
                                                1.0) ** p, b)
    else:
        shaped = (a + (b - a) * t ** p if upper
                  else b - (b - a) * t ** p)
    inside = (u >= lo_q) if upper else (u < hi_q)
    return np.where(inside, shaped, out)


def _to_integers(out, m):
    """Round a whole-number column WHERE THE MASS ACTUALLY SITS.

    Rounding at .5 is only right if the value is equally likely either
    side of it, and between two knots holding different integers it is
    not. Measured on a count column that is 73.8% zeros: the published
    grid steps from 0 at q=0.50 to 1 at q=0.75, the straight line ramps
    across that quarter of the draw, and everything above the halfway
    point rounds up - 11.3 points of mass moved off zero, and the mean
    read 0.4165 against 0.3019.

    So the cut is placed where the column's own mean says it belongs.
    floor(x + t) is monotone in t, which makes this a bisection with no
    local minima. It is the published mean doing the work, not a new
    number, and the whole distribution improves rather than only the
    statistic being matched: total variation against the source fell
    from 0.124 to 0.042 on that column."""
    target = m.get("mean")
    if target is None:
        return np.round(out)
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2.0
        if float(np.floor(out + mid).mean()) < float(target):
            lo = mid
        else:
            hi = mid
    return np.floor(out + (lo + hi) / 2.0)


def _draw_list(m: Dict[str, Any], n: int, rng, cooc=None,
               col=None, ctx_fn=None,
               prev=None, carry_p=0.0,
               carry_skip=None) -> np.ndarray:
    """Draw a SET per row and join it back into one field.

    The size comes from its own observed distribution and the tokens
    from SOLVED weights - the published token p is a share of rows,
    not a sampling weight, and feeding it in raw skewed 44 of 96
    shares past tolerance on the real extract. Co-occurrence is not
    modeled - the blueprint says so on the marginal itself."""
    return _draw_list_sized(m, [None] * n, rng, cooc=cooc,
                            prev=prev, carry_p=carry_p,
                            col=col, ctx_fn=ctx_fn,
                            carry_skip=carry_skip)


def _invented_labels(inv: Dict[str, Any], n: int, rng):
    """Labels the source never held, shaped like the ones it did.

    A level carried by fewer than k patients cannot be published - a
    code two people share names them - so a column made of such
    levels came out as `__other__` on every row: honest, and a
    CONSTANT column for anything downstream. Codes, SKUs, postcodes,
    order ids and free text are all that shape.

    The blueprint publishes what CAN be said about them - how many
    there were, what share of rows they covered, and the profile of
    their frequencies with the extremes k-screened - and the labels
    are invented here to match. Nothing real leaks because no label
    is real, and the column keeps the cardinality and skew a model
    needs.

    The names are deliberately obvious. A synthetic code that LOOKS
    like a real one invites somebody to look it up."""
    card = int(inv.get("distinct") or 0)
    if card < 1 or n < 1:
        return np.array([], dtype=object)
    q = [float(x) for x in (inv.get("profile_q") or [])]
    pv = [float(x) for x in (inv.get("profile_p") or [])]
    if len(q) >= 2 and len(q) == len(pv):
        w = np.interp(np.linspace(0.0, 1.0, card), q, pv)
    else:
        w = np.ones(card)
    w = np.clip(w, 1e-12, None)
    w = w / w.sum()
    idx = rng.choice(card, size=n, p=w)
    return np.array(["synthetic_{:06d}".format(int(i) + 1)
                     for i in idx], dtype=object)


def effective_levels(m: Dict[str, Any]):
    """The levels a categorical column may be drawn from, and their
    probabilities - INCLUDING the invented ones.

    ONE VOCABULARY, AND EVERY PATH CALLS IT. There are two places a
    categorical column is produced: the sticky draw, for a column
    with visit-to-visit persistence, and the plain draw. Both read
    `m["levels"]` straight out of the blueprint, so a capability
    added to one of them silently does not exist in the other -
    `note` came out 100% `__other__` while `code`, the same kind of
    column, generated invented labels correctly. This file already
    records that shape of bug for set tokens: screening twice, in two
    files, is how the two sides come to disagree.

    So the invented labels are materialised into the level list here,
    once, and neither draw path needs to know they are special."""
    levels = m.get("levels") or []
    inv = m.get("invented_labels") or None
    share = float((inv or {}).get("share") or 0.0)
    real = [l for l in levels if str(l.get("value")) != "__other__"]
    if not inv or share <= 0:
        use = levels if not inv else (real or levels)
        vals = [l["value"] for l in use]
        p = np.asarray([max(float(l.get("p", 0.0)), 0.0) for l in use])
        return vals, (p / p.sum() if p.sum() > 0
                      else np.full(max(len(vals), 1), 1.0)
                      / max(len(vals), 1))
    card = int(inv.get("distinct") or 0)
    q = [float(x) for x in (inv.get("profile_q") or [])]
    pv = [float(x) for x in (inv.get("profile_p") or [])]
    if card > 0 and len(q) >= 2 and len(q) == len(pv):
        w = np.interp(np.linspace(0.0, 1.0, card), q, pv)
    else:
        w = np.ones(max(card, 1))
    w = np.clip(w, 1e-12, None)
    w = w / w.sum() * min(share, 1.0)
    vals = ["synthetic_{:06d}".format(i + 1) for i in range(card)]
    p = list(w)
    keep_share = max(0.0, 1.0 - min(share, 1.0))
    if real and keep_share > 0:
        rp = np.asarray([max(float(l.get("p", 0.0)), 0.0)
                         for l in real])
        rp = (rp / rp.sum() * keep_share) if rp.sum() > 0 else rp
        vals = [l["value"] for l in real] + vals
        p = list(rp) + p
    p = np.asarray(p, dtype=float)
    return vals, (p / p.sum() if p.sum() > 0
                  else np.full(len(vals), 1.0 / max(len(vals), 1)))


def _draw_categorical(m: Dict[str, Any], n: int, rng) -> np.ndarray:
    levels = m.get("levels") or []
    inv = m.get("invented_labels") or None
    share = float((inv or {}).get("share") or 0.0)
    if inv and share > 0:
        # THE UNPUBLISHABLE MASS GETS INVENTED LABELS instead of the
        # sentinel. The published levels keep their real values and
        # their own probabilities; only the part that could not be
        # published is replaced.
        out = np.array([None] * n, dtype=object)
        take = rng.random_sample(n) < min(share, 1.0)
        n_inv = int(take.sum())
        if n_inv:
            out[take] = _invented_labels(inv, n_inv, rng)
        rest = int(n - n_inv)
        if rest:
            keep = [l for l in levels
                    if str(l.get("value")) != "__other__"]
            if keep:
                vals = [l["value"] for l in keep]
                p = np.asarray([max(float(l["p"]), 0.0) for l in keep])
                tot = p.sum()
                p = (p / tot if tot > 0
                     else np.full(len(vals), 1.0 / len(vals)))
                out[~take] = rng.choice(vals, size=rest, p=p)
            else:
                out[~take] = _invented_labels(inv, rest, rng)
        return out
    if not levels:
        return np.array([None] * n, dtype=object)
    vals = [l["value"] for l in levels]
    p = np.asarray([max(float(l["p"]), 0.0) for l in levels])
    tot = p.sum()
    p = (p / tot if tot > 0 else np.full(len(vals), 1.0 / len(vals)))
    return rng.choice(vals, size=n, p=p)


def _rhythm_swap(vals, gids, want_same, seed, report=None):
    """Exchange dates between patients until same-day pairs land.

    ONE SWAP, ONE PAIR. To give patient A a second copy of a date
    X they already hold, A takes a row holding X from some other
    patient B and hands B one of their own dates in return. After
    the within-patient reorder sorts them, A's two copies of X sit
    adjacent and their gap is zero - which is what a same-day
    encounter IS.

    THE SPAN IS PRESERVED EXACTLY, FOR BOTH PATIENTS, BY
    CONSTRUCTION - and that is the casualty the position-dealing
    version paid: it bought a rhythm by halving the patient span
    (2,267 days -> 1,188 against a source 2,422). Here the value A
    gives up must be INTERIOR to A, and the value B receives must
    fall INSIDE B's own range, so neither patient's earliest or
    latest date can move. Every patient's span comes out identical
    to the unflagged arm, which is an assertion rather than a
    hope.

    AND IT CANNOT OVERSHOOT, because it is draw-measure-adjust
    rather than a plan: each accepted swap is re-counted on the
    two patients it touched, and the loop stops the moment the
    achieved count reaches the ask. The recorded failure was a
    pass whose achieved share was FLAT IN THE ASK - .692/.685/.697
    against asks of .13/.30/.655 - because nothing it did was
    measured against the target.
    """
    import numpy as _np
    # .copy() IS LOAD-BEARING: to_numpy can hand back a READ-ONLY
    # view, and the first run of this pass died on
    # `assignment destination is read-only` at the swap itself.
    v = pd.to_numeric(vals, errors="coerce").to_numpy(
        dtype=float).copy()
    n = len(v)
    rows_of = {}
    for i in range(n):
        if _np.isfinite(v[i]):
            rows_of.setdefault(gids[i], []).append(i)
    pats = [g for g, r in rows_of.items() if len(r) > 1]
    gaps = sum(len(rows_of[g]) - 1 for g in pats)
    if gaps <= 0:
        return v

    def _pairs(g):
        srt = _np.sort(v[rows_of[g]])
        return int((srt[1:] == srt[:-1]).sum())

    have = sum(_pairs(g) for g in pats)
    want = int(round(float(want_same) * gaps))
    by_val = {}
    for i in range(n):
        if _np.isfinite(v[i]):
            by_val.setdefault(float(v[i]), set()).add(i)

    rng = _np.random.RandomState((int(seed) + 7717) % (2 ** 32))
    started, tries = have, 0
    # A SAME-DAY PAIR CAN ONLY COME FROM A DATE THE POOL HOLDS
    # TWICE, so the search starts from those rather than from a
    # random patient and a hope. A swap exchanges two values, so
    # the global multiset NEVER MOVES - which means the set of
    # duplicated dates is INVARIANT and this list stays correct
    # for the whole loop. Picking blind first cost 114,800
    # attempts for 620 accepted swaps, a 0.5% hit rate.
    dup = [x for x, rr in by_val.items() if len(rr) >= 2]
    cap = max(2000, 40 * max(0, want - have))
    while have < want and tries < cap and dup:
        tries += 1
        X = float(dup[int(rng.randint(len(dup)))])
        holders = {}
        for r in by_val.get(X, ()):
            holders.setdefault(gids[int(r)], []).append(int(r))
        # BOTH SIDES MUST HOLD X EXACTLY ONCE. A patient already
        # holding it twice has the pair; taking a copy from them
        # breaks one to make one.
        #
        # A VISIT-COUNT TEST USED TO SIT HERE AND WAS DEAD CODE,
        # proven by a mutation that broke NOTHING. The span guards
        # below already exclude a patient who cannot take part: a
        # patient with one date has lo == hi, so the interior
        # candidate list is empty and they cannot GIVE; and
        # `blo < X < bhi` is false for them, so they cannot
        # DONATE. The same arithmetic excludes a patient with two
        # dates, since X is then one of their own endpoints - so
        # the swap needs a patient with at least THREE distinct
        # dates on both sides, which is the span guard's own
        # consequence rather than a separate rule. A guard no
        # mutation can break implies a protection that lives
        # somewhere else, and this file records that for a
        # `_STATE_HINT` exclusion and a redundant campaign guard.
        hs = [g for g, rr in holders.items() if len(rr) == 1]
        if len(hs) < 2:
            continue
        i1 = int(rng.randint(len(hs)))
        i2 = int(rng.randint(len(hs)))
        if i1 == i2:
            continue
        ga, gb = hs[i1], hs[i2]
        va = v[rows_of[ga]]
        vb = v[rows_of[gb]]
        lo, hi = float(va.min()), float(va.max())
        blo, bhi = float(vb.min()), float(vb.max())
        # X MUST BE INTERIOR TO B, and the value B receives must
        # sit INSIDE B's own range - so neither patient's earliest
        # or latest date can move and both spans are exact.
        if not (blo < X < bhi):
            continue
        cand = [r for r in rows_of[ga]
                if lo < v[r] < hi and v[r] != X
                and blo <= v[r] <= bhi]
        if not cand:
            continue
        r_a = int(cand[int(rng.randint(len(cand)))])
        r_b = int(holders[gb][0])
        y = float(v[r_a])
        before = _pairs(ga) + _pairs(gb)
        by_val[y].discard(r_a)
        by_val[X].discard(r_b)
        v[r_a], v[r_b] = X, y
        by_val.setdefault(X, set()).add(r_a)
        by_val.setdefault(y, set()).add(r_b)
        after = _pairs(ga) + _pairs(gb)
        if after <= before:
            # A SWAP THAT DID NOT PAY IS UNDONE.
            by_val[X].discard(r_a)
            by_val[y].discard(r_b)
            v[r_a], v[r_b] = y, X
            by_val.setdefault(y, set()).add(r_a)
            by_val.setdefault(X, set()).add(r_b)
            continue
        have += (after - before)
    if report is not None:
        report["visit_rhythm_swaps"] = {
            "pairs_before": int(started),
            "pairs_after": int(have),
            "pairs_wanted": int(want),
            "within_patient_gaps": int(gaps),
            "attempts": int(tries),
            "exhausted": bool(have < want),
        }
    return v


def _visit_rhythm_pass(df, gid, dcols, time_col, rhythm, seed,
                       report=None):
    """Reallocate drawn dates between patients so episodes form.

    WHAT IS WRONG, MEASURED: one source gap in eight is zero days
    and one in twenty-eight is generated. A patient needs REPEATED
    dates to produce a same-day encounter, and a random sample of
    a pool holding 4,692 distinct dates over 57,684 rows almost
    never hands one person the same date twice.

    WHAT THIS DOES: it walks the sorted pool in RUNS - taking
    several rows of the same or neighbouring dates together - and
    deals those runs to patients. Run length is drawn so the share
    of same-day pairs lands on the published figure. Each patient
    keeps their visit COUNT and the pool is consumed exactly once,
    so the column's multiset is identical before and after.

    WHAT IT MUST NOT COST: the patient SPAN. Dealing adjacent runs
    to one patient would give them a window of days instead of the
    2,478 the source has, buying a rhythm by spending the range.
    So a patient's runs start at positions scattered across the
    pool, and the pass REPORTS the span it produced so the trade
    is visible rather than assumed.

    The TIME AXIS column is the one reallocated; every other date
    column travels with it keeping that row's own offset, so a
    declared identity between two dates survives untouched.
    """
    import numpy as _np
    col = time_col if (time_col and time_col in df.columns) else None
    if col is None:
        for c in dcols:
            if c in df.columns:
                col = c
                break
    if col is None:
        return df
    # DATES ARE NUMBERS HERE. `_dcols` selects columns whose kind
    # is "numeric" precisely because this runs BEFORE rendering -
    # the reorder beside it says so in as many words. A first cut
    # called `pd.to_datetime` on them, which read days-since-epoch
    # as NANOSECONDS: every patient collapsed to one instant, the
    # pass reported a same-day share of 1.0 and a span of 0.0, and
    # the total range came out as zero so the window became the
    # whole pool and the span blew out to 2,532 days against a
    # source 916. The wrong-type fault, in the one place this file
    # records it most often.
    vals = pd.to_numeric(df[col], errors="coerce")
    if int(vals.notna().sum()) < 20:
        return df
    want_same = float((rhythm or {}).get("same_day_share") or 0.0)
    if want_same <= 0.0:
        return df

    gids = df[gid].astype(str).to_numpy()
    pool = _np.sort(vals.dropna().to_numpy(dtype=float))
    n = len(pool)
    # q - HOW OFTEN TWO ADJACENT POOL ENTRIES ALREADY SHARE A
    # DATE, and the number that turned out to govern this pass.
    # MEASURED 2026-12-06, old arm against new on one input: the
    # achieved same-day share is FLAT IN THE ASK and tracks q.
    #     rows/date 12 (q 0.92)  asked .13/.30/.655
    #                            got   .692/.685/.697
    #     rows/date  2 (q 0.50)  asked .13/.30/.655
    #                            got   .355/.346/.326
    # Three targets spanning a factor of five, one answer. The
    # pass has NO CONTROL AUTHORITY over the thing it exists to
    # set, and that single relationship explains both recorded
    # numbers: the extract (q 0.92) came out 0.59 against an
    # asked 0.13, and the fixture (q 0.50) came out 0.32 against
    # an asked 0.655 - one mechanism, two opposite symptoms, and
    # neither of them a response to the target.
    #
    # WHY: the pool is consumed EXACTLY - every drawn date goes
    # to somebody, so occupancy is 100% and there is no slack.
    # Whatever the plan asks for, the linear probe hands patients
    # consecutive positions once their preferred ones are taken,
    # and consecutive positions in a sorted pool share a date
    # with probability q.
    #
    # A q-AWARE RUN LENGTH WITH DRAW-MEASURE-ADJUST WAS BUILT FOR
    # THIS AND REVERTED. It is the fix this file's own record
    # called for, and a paired arm on one input says it moves the
    # share the WRONG WAY at low asks (0.692 -> 0.715 where 0.13
    # was wanted) and costs span where it helps (58.4 -> 26.6
    # days at the high ask). A change with no measured benefit is
    # a change to delete, which this file says about a set-size
    # coupling and a ceiling-mass field.
    #
    # WHAT WOULD ACTUALLY WORK is named rather than half-built:
    # choosing WHICH dates travel together rather than which
    # POSITIONS, so the pass has a degree of freedom that full
    # occupancy does not take away.
    q_adj = (float((_np.diff(pool) == 0).mean())
             if len(pool) > 1 else 0.0)
    # CHOOSE WHICH DATES TRAVEL TOGETHER, NOT WHICH POSITIONS -
    # which is the fix the comment above names and the reason this
    # pass now has control authority over the thing it exists to
    # set. Dealing POSITIONS out of a sorted pool cannot work at
    # full occupancy: whatever is asked, a patient ends up with
    # consecutive positions and those share a date at rate q.
    # EXCHANGING VALUES between two patients has no such ceiling -
    # it is a swap, so the pool is still consumed exactly once and
    # the multiset cannot move, and the loop STOPS when the
    # measured share reaches the ask, so it cannot overshoot.
    assigned = _rhythm_swap(vals, gids, want_same, seed, report)

    out = df.copy()
    newv = pd.Series(assigned, index=df.index)
    for c in dcols:
        if c not in df.columns:
            continue
        if c == col:
            out[c] = newv
            continue
        # EVERY OTHER DATE COLUMN TRAVELS WITH THIS ROW'S OWN
        # OFFSET, so a declared identity between two dates - the
        # real extract has `visit_start_date <-> visit_end_date` at
        # skill 0.9999 - survives the reallocation untouched.
        #
        # AND IT IS READ AS A NUMBER, like the axis above. A first
        # cut called `pd.to_datetime` HERE, one line below the
        # comment warning against exactly that, and the real
        # extract refused it: `ufunc 'subtract' cannot use operands
        # with types dtype('<M8[ns]') and dtype('float64')`. No
        # fixture could reach it - this loop body runs only from
        # the SECOND date column, and the fixture had one.
        other = pd.to_numeric(df[c], errors="coerce")
        out[c] = newv + (other - vals)

    if report is not None:
        s2 = pd.DataFrame({"g": gids, "d": newv.to_numpy(dtype=float)})
        s2 = s2.sort_values(["g", "d"])
        gaps, spans = [], []
        for _, grp in s2.groupby("g", sort=False):
            v = grp["d"].to_numpy(dtype=float)
            if len(v) > 1:
                gaps.extend((v[1:] - v[:-1]).tolist())
                spans.append(float(v[-1] - v[0]))
        ga = _np.asarray(gaps, dtype=float) if gaps else _np.zeros(0)
        before = _np.sort(vals.dropna().to_numpy(dtype=float))
        after = _np.sort(newv.dropna().to_numpy(dtype=float))
        _sw = report.get("visit_rhythm_swaps") or {}
        report["visit_rhythm"] = {
            "column": col,
            # THE SATURATION RIDES BESIDE THE CEILING, because a
            # reader holding only one of them cannot tell a share
            # the swap DECLINED to reach from one it COULD NOT. A
            # high ask runs out of patients with an interior date
            # to trade, and that is a reported limit rather than a
            # silent miss.
            "swaps_exhausted": (bool(_sw.get("exhausted"))
                                if _sw else None),
            "swaps_accepted": (int(_sw.get("pairs_after", 0))
                               - int(_sw.get("pairs_before", 0))
                               if _sw else None),
            "same_day_asked": round(want_same, 4),
            "same_day_got": (round(float((ga == 0).mean()), 4)
                             if len(ga) else None),
            # THE CEILING, so a missed target is not read as a
            # sampler fault that tuning could fix. A same-day gap
            # can only come from two ADJACENT pool entries
            # sharing a date, so no arrangement reaches a share
            # above q - and measurement says the pass lands near
            # a fixed fraction of q whatever it is asked for.
            "same_day_ceiling": round(float(q_adj), 4),
            "ask_outside_band": bool(want_same > q_adj + 1e-9),
            "gap_median": (round(float(_np.median(ga)), 2)
                           if len(ga) else None),
            "patient_span_mean": (round(float(_np.mean(spans)), 1)
                                  if spans else None),
            # THE CLAIM THIS PASS RESTS ON, ASSERTED RATHER THAN
            # STATED: a reallocation cannot move a multiset.
            "multiset_preserved": bool(
                len(before) == len(after)
                and bool((before == after).all()))}
    return out


def date_driven_children(bp, date_cols):
    """Numeric children whose published parents are ALL dates.

    THE REORDER MOVES A DATE'S VALUES AND LEAVES EVERY OTHER
    COLUMN WHERE IT WAS, so a child drawn from a date's curve
    keeps its value while the parent's moves and the pairing it
    was drawn to satisfy is broken. Reproduced on a fixture
    through the engine's own probe: a date-driven numeric reads
    rho 0.9785 at `after-size-identity` and 0.8612 at
    `after-date-reorder`, a fall of 0.117 - the same order as the
    real extract's recorded 0.128 on
    `condition_count <- visit_start_date`.

    CARRYING THE CHILD ALONG IS THE ONLY WAY TO KEEP THE PAIR.
    The permutation is forced - it is whatever sorts the dates -
    so if the pairing is to survive, the child must move by the
    same permutation. And because that permutation only ever
    moves values WITHIN one patient, carrying a child preserves
    every patient-level statistic of it EXACTLY: the patient's
    multiset of values is unchanged, so its mean, its spread and
    every between-patient correlation are untouched. What moves
    is within-patient pairing, and nothing else.

    ALL-DATE PARENTS ONLY, which is deliberately conservative. A
    child with a non-date parent as well would have THAT pairing
    broken by the carry - one relationship traded for another -
    and which to prefer is not a question this function can
    answer. Those children are reported by name as DECLINED, so
    the reach of the safe rule is a measurement rather than an
    assumption: on a blueprint where it reaches nothing, the
    honest next step is a joint re-rank against every parent at
    once, which is a different and larger change.
    """
    dates = set(date_cols or ())
    out = []
    for rel in (bp.get("relationships") or []):
        child = rel.get("child")
        pars = [p for p in (rel.get("parents") or [])]
        if not child or child in dates or not pars:
            continue
        if all(p in dates for p in pars):
            out.append(child)
    return sorted(set(out))


def declined_date_children(bp, date_cols):
    """Children a date drives that the safe rule will NOT carry.

    Reported BY NAME rather than counted, because a count cannot
    be acted on and this list is the measurement that decides
    whether the conservative rule is worth having on a given
    blueprint.
    """
    dates = set(date_cols or ())
    out = {}
    for rel in (bp.get("relationships") or []):
        child = rel.get("child")
        pars = list(rel.get("parents") or [])
        if not child or child in dates or not pars:
            continue
        if any(p in dates for p in pars) and not all(
                p in dates for p in pars):
            out[child] = [p for p in pars if p not in dates]
    return out


def _dates_in_visit_order(df, gid_col, date_cols, time_col,
                          report=None, carry=None,
                          declined=None):
    """Put each entity's DATES in ascending order down its rows.

    TWO COLUMNS IN ONE FILE DISAGREED ABOUT THE ORDER OF A
    PATIENT'S VISITS. `visit_number` is emitted as 1..n in ROW
    order, which asserts a sequence; a date column is drawn from
    its marginal, which does not - measured on a two-date fixture,
    the start dates came out in row order on 0.2% of patients.
    Any consumer computing a temporal statistic by date was
    reading a scrambled sequence, and the lagged-parent path
    applies its curve in ROW order, so without this the two
    readings of one file disagree about whether a lagged
    relationship is there at all.

    THE GATE WAS NOT THE VICTIM, and the first version of this
    docstring said it was. `pipeline.compare` already orders the
    generated frame by `visit_number` rather than by the date, so
    it was reading the output correctly all along - and the whole
    gate is IDENTICAL on both arms of this change, seven criteria
    unmoved. The claim that a scrambled date was costing the
    engine a dynamics criterion was mine and it was wrong; what
    this fixes is the FILE, for whoever reads it next.

    THE VALUES MOVE, NOT THE ROWS. Reordering rows would preserve
    every within-row relationship exactly - but the persistence
    lives in the ROW layout, so it would destroy the very thing
    this repairs. Sorting the date VALUES keeps the layout.

    AND ONE PERMUTATION SERVES EVERY DATE COLUMN, which is what
    makes a date-to-date identity survive: the real extract
    declares `visit_start_date <-> visit_end_date` at skill
    0.9999, and permuting the start dates while the end dates
    stayed would destroy it. Applying the SAME permutation keeps
    each row's (start, end) pair together. A relationship between
    a date and a NON-date does change, and that is the price -
    reported rather than hidden.
    """
    if not time_col or time_col not in df.columns:
        return df
    if gid_col not in df.columns:
        return df
    movable = [c for c in date_cols if c in df.columns]
    if time_col not in movable or len(df) < 2:
        return df
    key = pd.to_numeric(df[time_col], errors="coerce").to_numpy(
        dtype=float)
    g = df[gid_col].astype(str).to_numpy()
    # Entities are contiguous by construction, so one lexsort over
    # (key, group) gives each entity's rows in time order while
    # leaving the entity blocks where they are.
    perm = np.lexsort((key, g))
    if np.array_equal(perm, np.arange(len(df))):
        return df
    # THE CHILDREN A DATE DRIVES, CARRIED BY THE SAME
    # PERMUTATION. Without this a child drawn from a date's curve
    # keeps its value while the parent's moves, and the pairing
    # it was drawn to satisfy is broken - measured on a fixture
    # at 0.117 of rank correlation. The permutation only ever
    # moves values WITHIN one patient, so a carried child keeps
    # its multiset per patient and therefore every patient-level
    # statistic of it exactly; what moves is within-patient
    # pairing.
    carried = [c for c in (carry or [])
               if c in df.columns and c not in movable]
    moved = 0
    for c in movable + carried:
        before = df[c].to_numpy(copy=True)
        after = before[perm]
        if not np.array_equal(
                np.nan_to_num(np.asarray(before, dtype=float), nan=-1e18),
                np.nan_to_num(np.asarray(after, dtype=float), nan=-1e18)):
            moved += 1
        df[c] = after
    if report is not None:
        report["dates_put_in_visit_order"] = {
            "time_column": time_col,
            "columns": list(movable),
            "carried_children": list(carried),
            # NAMED, NOT COUNTED. These are the children a date
            # drives that the safe rule declines because they
            # have a non-date parent too - carrying them would
            # trade one pairing for another, and which to prefer
            # is not a decision this pass can make. The list is
            # the measurement that says whether the conservative
            # rule reaches anything on this blueprint.
            "declined_children": dict(declined or {}),
            "columns_changed": moved,
            "why": "a patient's visits happen in time order, and "
                   "the file numbers them in ROW order - a date "
                   "column drawn from its marginal agrees with "
                   "that on a minority of patients, so every "
                   "temporal statistic read off the output by "
                   "date was read off a scrambled sequence",
            "note": "one permutation for every date column, so a "
                    "date-to-date identity survives; a "
                    "relationship between a date and a non-date "
                    "survives only where that child was CARRIED, "
                    "which the safe rule does when every one of "
                    "its published parents is a date",
        }
    return df


def _prev_within(v, pidx) -> np.ndarray:
    """Each row's value at that patient's PREVIOUS visit, else NaN.

    WHY THIS EXISTS. `discover._source` folds `x__prev` to `x` so
    the catalogue reads in the operator's own column names, and the
    curve it publishes under that name is the LAG's curve - on a
    planted fixture whose same-visit pair reads 0.00, the published
    curve for `x` comes back `increasing` with a response range of
    37 over a child of sd 10, which no same-visit curve could be.
    So the shape was already right and the COLUMN it was read from
    was wrong: applying it to the current visit produced a
    same-visit correlation of +0.79 where the source has -0.004.

    Generation lays a patient's rows out contiguously and in visit
    order (`pidx = repeat(arange(n_pat), counts)`), so the previous
    visit is the previous ROW as long as it belongs to the same
    patient. A first visit has no previous value and gets NaN,
    which `_curve_delta` already turns into no push at all - the
    same thing it does for a missing parent, which is what a
    patient's first visit genuinely is.
    """
    v = np.asarray(v, dtype=float)
    out = np.full(len(v), np.nan, dtype=float)
    if len(v) < 2:
        return out
    out[1:] = v[:-1]
    pidx = np.asarray(pidx)
    if len(pidx) == len(v):
        first = np.concatenate(([True], pidx[1:] != pidx[:-1]))
        out[first] = np.nan
    else:
        out[0] = np.nan
    return out


def _curve_delta(eff: Dict[str, Any], parent_vals,
                 present=None) -> np.ndarray:
    """How far this parent pushes the child from its average.

    A PRESENCE-ONLY EFFECT NEVER READS THE VALUE GRID. Discovery
    labels such a curve in as many words - "does not depend on the
    VALUE of spo2 at all - it depends on whether spo2 was measured" -
    and stores a value grid anyway, which on the real extract spans
    0.3 of pure noise. Interpolating that grid MANUFACTURED a
    relationship: spearman -0.41 generated where the source holds
    +0.03, on complete values because the mask is applied last. An
    invented relationship reads as a finding, the same severity as an
    inversion.

    So the labeled branch reads `present` - the pending presence
    mask for the parent, which is decided before the mask is applied
    - and pushes by observed-vs-absent, exactly what the label says
    the effect is. With no presence information the contribution is
    ZERO: a presence effect on an always-present parent is constant,
    and an unknown mask must not fall back to the disowned grid."""
    if eff.get("shape") == "presence-only":
        obs = eff.get("centre")
        mv = eff.get("response_when_missing")
        if present is None or obs is None or mv is None:
            return np.zeros(len(parent_vals))
        pr = np.asarray(present, dtype=bool)
        share = float(pr.mean())
        overall = share * float(obs) + (1.0 - share) * float(mv)
        return np.where(pr, float(obs), float(mv)) - overall
    grid, resp = eff.get("grid"), eff.get("response")
    if not grid or not resp or len(grid) != len(resp):
        return np.zeros(len(parent_vals))
    r = np.asarray(resp, dtype=float)
    # The curve's average over the parent's REAL distribution, stored
    # at build time. Falling back to the grid mean shifts the child's
    # center by the amount the curve bends - see shapes.curve_center.
    center = float(eff.get("centre", r.mean()))
    if isinstance(grid[0], str):
        table = dict(zip([str(g) for g in grid], r))
        return np.asarray([table.get(str(v), center) - center
                           for v in parent_vals])
    pv = pd.to_numeric(pd.Series(parent_vals), errors="coerce")
    out = np.interp(pv.to_numpy(dtype=float),
                    np.asarray(grid, dtype=float), r,
                    left=r[0], right=r[-1])
    out = np.where(np.isnan(pv.to_numpy(dtype=float)), center, out)
    return out - center


def _surface_delta(it: Dict[str, Any], va, vb) -> np.ndarray:
    ga = np.asarray(it["grid_a"], dtype=float)
    gb = np.asarray(it["grid_b"], dtype=float)
    r = np.asarray(it["response"], dtype=float)
    center = float(it.get("centre", r.mean()))
    a = pd.to_numeric(pd.Series(va), errors="coerce").to_numpy(
        dtype=float)
    b = pd.to_numeric(pd.Series(vb), errors="coerce").to_numpy(
        dtype=float)
    # NEAREST grid point, not the cell below it.
    #
    # searchsorted-minus-one floors, and across a sharp 2-D boundary
    # that is not a rounding detail. Measured on the exclusive-or:
    # the grid ran [0.027, 0.256, 0.496, 0.739, 0.983] and every
    # x_a between 0.50 and 0.74 - all of it genuinely HIGH - floored
    # onto the 0.496 row, which sits exactly on the boundary and
    # behaves like LOW. The high/high corner came out 0.565 where the
    # source had 0.005, so the interaction did not survive generation
    # at all while every other check passed.
    ia = np.abs(a[:, None] - ga[None, :]).argmin(axis=1)
    ib = np.abs(b[:, None] - gb[None, :]).argmin(axis=1)
    out = r[ia, ib] - center
    return np.where(np.isnan(a) | np.isnan(b), 0.0, out)


# HOW MUCH OF EACH PUBLISHED CURVE SURVIVES EACH PASS.
#
# WHY THIS EXISTS. On the real extract the published curve for
# `height <- year_of_birth` spans 6.5473 raw over 27,336 rows, and
# the rank correlation of that curve against the GENERATED height
# is 0.0405 - the output does not follow it at all. Four mechanisms
# were measured and refuted: the cyclic sweep's rank map AMPLIFIES
# rather than compressing (0.94 to 2.34 over nine cells), the
# parents' own correlation SURVIVES (-0.9563 source against -0.9634
# generated), the published partials DO reconstruct both marginals
# on a fixture with the same collinearity, and the sweep does NOT
# skip the column (17 refined, 2 skipped, height not among them).
#
# A fifth story is not worth telling. This function moves a column
# at a dozen points after it is drawn - the sweeps, the final
# synchronized pass, the patient-level collapse, the bound pin, the
# presence re-rank, the masks, the size identity, the constraint
# repair, the date reorder, the arithmetic identities - and the
# question is simply WHICH of them drops the curve. That is a
# measurement, and this is the instrument: the same correlation,
# taken at every pass boundary, so the trajectory names the pass.
#
# READ-ONLY AND OFF BY DEFAULT. It touches nothing, and with the
# flag off not one probe runs, so the output is byte-identical and
# the cost is zero.
TRACE_CURVES = False


def _curve_trace(vals, bp, stage, trace):
    """Append, per published numeric curve, the rank correlation of
    the curve's own delta against the child's CURRENT values.

    `vals` is either the working dict of columns or the assembled
    frame - both index by name and both yield something
    `pd.Series` accepts, so one probe serves every pass.
    """
    if trace is None:
        return
    for rel in (bp.get("relationships") or []):
        ch = rel.get("child")
        if not ch or ch not in vals:
            continue
        yv = pd.to_numeric(pd.Series(vals[ch]).replace("", None),
                           errors="coerce").to_numpy(dtype=float)
        for par, e in (((rel.get("evidence") or {}).get("effect"))
                       or {}).items():
            if par not in vals or not (e or {}).get("grid"):
                continue
            if not (e or {}).get("response"):
                continue
            try:
                d = np.asarray(_curve_delta(e, pd.Series(vals[par]),
                                            None), dtype=float)
            except Exception:
                continue
            if len(d) != len(yv):
                continue
            m = np.isfinite(d) & np.isfinite(yv)
            if int(m.sum()) < 60:
                continue
            if float(np.std(d[m])) <= 0 or float(np.std(yv[m])) <= 0:
                continue
            r = float(pd.Series(d[m]).corr(pd.Series(yv[m]),
                                           method="spearman"))
            # THE SAMPLE SIZE TRAVELS WITH THE READING.
            #
            # `m` is the rows where BOTH the curve's delta and the
            # child are finite - and `_curve_delta` is not finite
            # where the PARENT is absent. So once a presence mask
            # is applied the correlation is re-measured on the
            # parent's surviving rows rather than on all of them:
            # on the real extract `procedure_count <-
            # mean_arterial_pressure_invasive` reads 0.172 before
            # the masks and 0.007 after, and the parent is present
            # on 0.20% of rows while the CHILD is present on
            # 100% - so the child cannot have changed at that
            # pass and the whole fall is the probe's sample
            # collapsing.
            #
            # Without the count a reader cannot tell that from the
            # engine losing a curve, and they take completely
            # different fixes. Recorded here rather than inferred
            # downstream, because the probe is the only place that
            # knows.
            # TWO SAMPLE SIZES, AND THE SECOND IS THE ONE THAT
            # MATTERS.
            #
            # `m` is the rows where both the delta and the child
            # are finite. The first cut recorded only that, on
            # the reasoning that masking a parent would make the
            # delta NaN and shrink the sample - and it does not:
            # `_curve_delta` returns ZERO where the parent is
            # absent, which is finite. Measured directly: a
            # parent of [0, 1, 2, nan, nan] gives a delta of
            # [-1, 4, 9, 0, 0], all finite.
            #
            # So on `procedure_count <-
            # mean_arterial_pressure_invasive` the finite count
            # HELD at 55,684 across the masks while the
            # correlation fell 0.172 to 0.007 - because the delta
            # is zero on 99.8% of rows and a Spearman over a
            # vector that is constant on 99.8% of its entries is
            # a statement about the other 0.2%, drowned in one
            # enormous tie block.
            #
            # The rows the curve can ACT on is therefore the
            # honest sample, and it is recorded beside the finite
            # one rather than instead of it: a child going sparse
            # and a parent going sparse are different faults and
            # the two counts separate them.
            eff_n = int(np.count_nonzero(d[m] != 0.0))
            trace.setdefault(
                "{} <- {}".format(ch, par), []).append(
                    [stage, None if r != r else round(r, 4),
                     int(m.sum()), eff_n])

        # ---- AND THE SAME PROBE FOR THE TWO-FACTOR SURFACE ----
        #
        # The curves above answer "did the output follow this
        # published curve"; a surface is a different object and
        # nothing asked the same question of it. `interaction
        # surfaces` reads 23 of 53 on the re-scored deliverable
        # and no instrument says WHERE the other thirty go - the
        # sprint item is to trace one and find out.
        #
        # The pair comes from `surface_pair`, the engine's OWN
        # predicate, and not from the first two parents: `pair`
        # is the top two by IMPORTANCE where `parents` is the
        # filtered order, and this project has already measured a
        # surface applied to the wrong two columns because those
        # two lists disagree.
        sp = surface_pair(rel, vals)
        if sp:
            a, b = sp
            it = ((rel.get("evidence") or {}).get("interaction")) or {}
            try:
                sd = np.asarray(_surface_delta(it, pd.Series(vals[a]),
                                               pd.Series(vals[b])),
                                dtype=float)
            except Exception:
                sd = None
            if sd is not None and len(sd) == len(yv):
                ms = np.isfinite(sd) & np.isfinite(yv)
                if (int(ms.sum()) >= 60
                        and float(np.std(sd[ms])) > 0
                        and float(np.std(yv[ms])) > 0):
                    rs = float(pd.Series(sd[ms]).corr(
                        pd.Series(yv[ms]), method="spearman"))
                    # The same two counts as a curve, and for the
                    # same reason: a surface delta is ZERO where
                    # either parent is absent, so the finite count
                    # can hold while the rows it can ACT on
                    # collapse.
                    trace.setdefault(
                        "{} <- {} x {}".format(ch, a, b), []).append(
                            [stage, None if rs != rs else round(rs, 4),
                             int(ms.sum()),
                             int(np.count_nonzero(sd[ms] != 0.0))])


def _order(bp: Dict[str, Any], refine: bool = True):
    """Pick a direction per relationship and a safe drawing order.

    Strongest first: the better-explained column becomes the child,
    since that is the direction the evidence actually supports. An
    edge that would close a cycle is dropped and reported rather than
    silently reordered - a cycle cannot be sampled at all."""
    cols = list((bp.get("columns") or {}).keys())
    rels = sorted(bp.get("relationships") or [],
                  key=lambda r: -float(
                      (r.get("evidence") or {}).get(
                          "skill_out_of_sample") or 0.0))
    # AN INDICATOR IS DERIVED, SO ITS SET MUST COME FIRST, and no
    # discovered edge says so. `conditions__has__t03` is read off the
    # set that was drawn; nothing relates the two, because a set and
    # its own indicators are excluded from each other's search as
    # arithmetic. Without this the topological order is free to place
    # the indicator first and derive it from a column not yet drawn.
    derived = {}
    for c in cols:
        b = _sets.source_of(c)
        if b is not None and b in cols:
            derived[c] = b

    parents: Dict[str, List[Dict[str, Any]]] = {}
    size_partners_o = _size_partners(bp)
    copy_partners_o = _copy_partners(bp)
    # which relationship claimed each pair, so a routed direction can
    # tell whether its blocker used the indicator as a mere parent
    used_by: Dict[frozenset, Dict[str, Any]] = {}
    # Relationships whose child is a derived indicator, keyed by the
    # SET column that will express them by rearranging its draw.
    set_rels: Dict[str, List[Dict[str, Any]]] = {}
    used, dropped = set(), []
    for r in rels:
        child = r.get("child")
        if child not in cols:
            continue
        # A DERIVED CHILD IS ROUTED TO ITS SET, NOT DROPPED.
        #
        # An indicator is read off the set that was drawn, so nothing
        # can be applied TO the indicator itself. For weeks that meant
        # the relationship was dropped outright, and on the real
        # extract the entire worst-pairs list was this shape -
        # `drug_routes__has__Charge <- midazolam` at 0.4034 in the
        # source and -0.0075 generated, bit-identical across two runs
        # because the loss is by construction.
        #
        # A token CAN be selected by another column, though: not by
        # drawing the indicator, but by choosing WHICH ROW receives
        # WHICH of the sets already drawn. So the relationship is
        # handed to the set column, which rearranges its own draw at
        # generation time. The multiset of sets is untouched - sizes,
        # token shares, combinations - only the assignment moves,
        # which is the same device the refinement sweeps use.
        #
        # The restatement rule still applies first: sorted by skill,
        # the stronger direction takes the pair, and both directions
        # of one dependence must not enter twice.
        if child in derived:
            ps_d = [p for p in (r.get("parents") or []) if p in cols]
            sk_d = round(float((r.get("evidence") or {}).get(
                "skill_out_of_sample") or 0.0), 4)
            pairs_d = [frozenset([child, p]) for p in ps_d]
            if not ps_d:
                continue
            if all(q in used for q in pairs_d):
                # A PAIR CLAIMED BY INDICATOR-AS-PARENT DOES NOT
                # BLOCK THE ROUTE. `procedure_count <- [severity,
                # procedures__n, visit_type]` outranks
                # `procedures__n <- procedure_count` and claims their
                # pair - but that direction leaves the SET's sizes a
                # free marginal draw, so everything mediated through
                # the set dies: vtype -> count -> size read 0.49 in
                # the source and 0.019 generated, with routing never
                # firing at all. The dependence must still enter
                # exactly once, so the indicator is STRIPPED from the
                # claiming relationship's parents and the pair moves
                # to the routed direction, where mediation flows -
                # the set follows the count, and whatever follows the
                # count reaches the set.
                blockers = [q for q in pairs_d
                            if q in used_by and any(
                                pp in derived
                                for pp in used_by[q].get("parents",
                                                         []))]
                if len(blockers) != len(
                        [q for q in pairs_d if q in used]):
                    dropped.append({
                        "child": child, "parents": ps_d,
                        "skill": sk_d,
                        "why": "every pair of these columns is "
                               "already related in another "
                               "direction, so the dependence "
                               "reaches the data once",
                        "harmless": True})
                    continue
                for q in blockers:
                    r2 = used_by[q]
                    r2["parents"] = [pp for pp in r2["parents"]
                                     if pp not in derived
                                     or frozenset([r2.get("child"),
                                                   pp]) != q]
            # THE STRIP FIRES ON EVERY ROUTE, not only when the
            # route would otherwise be dropped. The extract's routed
            # rel has three parents, so its other pairs kept it
            # alive, no strip fired, and the (count, __n) dependence
            # entered TWICE - count applied FROM the indicator while
            # the sizes were arranged BY the count - reading 0.9847
            # generated against a source of 0.8485. Enters once,
            # every time.
            for q in pairs_d:
                r2 = used_by.get(q)
                if r2 is not None and any(pp in derived
                                          for pp in r2.get("parents",
                                                          [])):
                    r2["parents"] = [
                        pp for pp in r2["parents"]
                        if pp not in derived
                        or frozenset([r2.get("child"), pp]) != q]
            set_rels.setdefault(derived[child], []).append(r)
            used.update(pairs_d)
            for q in pairs_d:
                used_by[q] = r
            continue
        ps = [p for p in (r.get("parents") or []) if p in cols]
        if not ps:
            continue
        # SKIP A RESTATEMENT OF STRUCTURE ALREADY TAKEN.
        #
        # Matched on the whole COLUMN SET, not on one pair. The first
        # version compared single parents, so it recognized a mirror
        # only when a claim had exactly one - and on a real extract
        # almost every claim has two or three. `A <- B, C` and
        # `B <- A, C` went unrecognized, formed a cycle, and were
        # reported to the reader as structure that had vanished from
        # their data. All twelve drops on the 800-patient run were
        # announced as losses on that basis.
        #
        # Generating A from B and C puts the dependence among those
        # three columns into the output; drawing B from A and C
        # afterwards would be the same information a second time.
        skill = float((r.get("evidence") or {}).get(
            "skill_out_of_sample") or 0.0)
        # EVERY PAIR must already be covered, not merely the set.
        #
        # Matching on the column set alone called `B <- A, C` a
        # restatement of `C <- B, A` and dropped it. But C is drawn
        # FROM A and B, so A and B are both roots drawn independently
        # - and the A-B dependence, which the report showed as a
        # finding, was simply absent. Measured: source corr 0.995,
        # generated -0.029. A restatement is only redundant when every
        # pair it names is connected some other way.
        pairs = [frozenset([child, p]) for p in ps]
        if all(q in used for q in pairs):
            dropped.append({"child": child, "parents": ps,
                            "skill": round(skill, 4),
                            "why": "every pair of these columns is "
                                   "already related in another "
                                   "direction, so the dependence "
                                   "reaches the data once",
                            "harmless": True})
            continue
        parents.setdefault(child, [])
        parents[child].append(r)
        used.update(pairs)
        for q in pairs:
            used_by[q] = r

    order, placed = [], set()
    remaining = list(cols)
    guard = 0
    while remaining and guard <= len(cols) + 2:
        guard += 1
        progressed = False
        for c in list(remaining):
            need = set()
            for r in parents.get(c, []):
                need.update(p for p in r["parents"] if p != c)
            if c in derived:
                need.add(derived[c])
            # A set column that will rearrange its draw needs the
            # columns it rearranges BY to exist first - and one whose
            # size is an identity needs the partner that supplies it.
            for r in set_rels.get(c, []):
                need.update(p for p in r["parents"] if p != c)
            sp_ = size_partners_o.get(c)
            if sp_ is not None:
                need.add(sp_)
            cp_ = copy_partners_o.get(c)
            if cp_ is not None:
                need.add(cp_)
            if need <= placed:
                order.append(c)
                placed.add(c)
                remaining.remove(c)
                progressed = True
        if not progressed:
            break
    # WHAT A CYCLE COSTS, MEASURED. A ring of eight columns given
    # IDENTICAL curves and near-identical skill generated adjacent
    # correlations from 0.443 to 0.735 - it should be uniform - and
    # listing the same relationships in reverse moved individual pairs
    # by up to 0.192. The blueprint meant the same thing both times.
    #
    # The trimmed parents are kept here so a later pass can put them
    # back: the first pass needs SOME order to get values at all, and
    # once every column has a value the rest can be applied without
    # one.
    cyclic: Dict[str, List[Dict[str, Any]]] = {}
    for c in remaining:
        # A cycle. Keep the parents that CAN be satisfied rather than
        # discarding the relationship whole: `B <- C, A` inside a loop
        # still carries the A-B dependence once C is removed, and
        # throwing it away leaves A and B independent in the output.
        kept = []
        if parents.get(c):
            cyclic[c] = [dict(r) for r in parents[c]]
        for r in parents.get(c, []):
            sk = round(float((r.get("evidence") or {}).get(
                "skill_out_of_sample") or 0.0), 4)
            okp = [p for p in r["parents"] if p in placed]
            if len(okp) == len(r["parents"]):
                kept.append(r)
            elif okp:
                trimmed = dict(r)
                trimmed["_original_parents"] = list(r["parents"])
                trimmed["parents"] = okp
                ev = dict(trimmed.get("evidence") or {})
                # a surface names a pair; with half of it gone the
                # surface cannot be applied
                ev["interaction"] = None
                trimmed["evidence"] = ev
                kept.append(trimmed)
                dropped.append({
                    "child": c,
                    "parents": [p for p in r["parents"]
                                if p not in placed],
                    "kept_parents": list(okp),
                    "skill": sk,
                    "why": ("trimmed so the graph could be "
                            "ordered, then RE-APPLIED by the "
                            "refinement sweeps once every column had "
                            "a value" if refine else
                            "would close a cycle; the parents that "
                            "could be satisfied were kept and only "
                            "these removed"),
                    "harmless": bool(refine), "partial": True,
                    "restored_by_refinement": bool(refine)})
            else:
                dropped.append({
                    "child": c, "parents": r["parents"], "skill": sk,
                    "why": ("trimmed so the graph could be "
                            "ordered, then RE-APPLIED by the "
                            "refinement sweeps" if refine else
                            "would close a cycle; a cycle cannot be "
                            "sampled, and losing one edge beats "
                            "failing"),
                    "harmless": bool(refine),
                    "restored_by_refinement": bool(refine)})
        parents[c] = kept
        order.append(c)
        placed.add(c)

    # PAIR REPAIR: reconnect what the ordering pulled apart.
    #
    # Two columns that are both PARENTS of a third are drawn
    # independently - nothing links them - so a dependence the report
    # showed the user is absent from the data. On the real extract
    # that cost systolic against diastolic blood pressure, which are
    # co-parents of mean arterial pressure and would have come out
    # uncorrelated; the old engine lost the same pair the same way and
    # it read 0.66 down to 0.15.
    #
    # So after the order is fixed, every pair the catalogue related
    # but the kept graph does not carry is offered a direct edge,
    # oriented to respect the order already chosen. It uses that
    # pair's own curve, never a surface, since only one parent is
    # involved.
    covered = set()
    for c, rs in parents.items():
        for r in rs:
            for p in r["parents"]:
                covered.add(frozenset([c, p]))
    # A ROUTED PAIR IS ALREADY CARRIED - by the set column's own
    # arrangement - so repair must not offer it a direct edge. It
    # used to: the edge was oriented onto whichever column is drawn
    # later, which is always the indicator, and a rel whose child is
    # derived is skipped at application, so the pair was marked
    # covered by an edge that could never fire.
    for c, rs in set_rels.items():
        for r in rs:
            for p in r["parents"]:
                covered.add(frozenset([r["child"], p]))
    pos = dict((c, i) for i, c in enumerate(order))
    want = {}
    for r in rels:
        ch = r.get("child")
        sk = float((r.get("evidence") or {}).get(
            "skill_out_of_sample") or 0.0)
        for p in (r.get("parents") or []):
            if ch in cols and p in cols and ch != p:
                key = frozenset([ch, p])
                if key not in want or sk > want[key][0]:
                    want[key] = (sk, r)
    repaired = []
    for key in sorted(want, key=lambda k: -want[k][0]):
        if key in covered:
            continue
        a, b = tuple(key)
        # the one drawn later becomes the child, so the order holds
        if pos.get(a, -1) < pos.get(b, -1):
            par2, child2 = a, b
        else:
            par2, child2 = b, a
        # An indicator cannot be a repair child either: nothing is
        # applied to a derived column, so the edge would only mark
        # the pair covered while carrying nothing.
        if child2 in derived:
            continue
        src = None
        for r2 in rels:
            if r2.get("child") != child2:
                continue
            if par2 in ((r2.get("evidence") or {}).get("effect") or {}):
                src = r2
                break
        if src is None:
            continue
        add = dict(src)
        add["_original_parents"] = list(src.get("parents") or [])
        add["parents"] = [par2]
        ev = dict(add.get("evidence") or {})
        ev["interaction"] = None
        add["evidence"] = ev
        parents.setdefault(child2, []).append(add)
        covered.add(key)
        repaired.append({"child": child2, "parent": par2,
                         "skill": round(want[key][0], 4)})

    # What a trimmed parent actually cost, now that repair has run. A
    # parent removed from one relationship but reconnected elsewhere
    # is not missing from the data, and reporting it as a loss
    # overstates the damage - `age_at_visit lost year_of_birth` while
    # `year_of_birth <- age_at_visit` was kept all along.
    for d in dropped:
        still = [p for p in d["parents"]
                 if frozenset([d["child"], p]) in covered]
        d["reconnected"] = still
        d["parents_lost"] = [p for p in d["parents"] if p not in still]

    # WHICH CHILDREN ARE LEFT WITH NOTHING. A dropped mirror is
    # harmless - the same relationship is generated the other way
    # round. A child that loses EVERY parent is drawn from its own
    # marginal alone, so a relationship the report showed the user is
    # simply not in the file they were handed. Those are the ones
    # worth naming.
    for d in dropped:
        d["child_keeps_parents"] = bool(parents.get(d["child"]))
    return order, parents, dropped, repaired, derived, cyclic, \
        set_rels


def _collapse_to_patient(rows, pat_draw, pidx, n_pat, numeric):
    """One value per patient again, after a relationship was applied.

    NUMERIC: the patient's mean of the applied values gives their
    ORDER, and the patient-level marginal draw supplies the VALUES at
    those ranks. The relationship survives as the ordering it
    implies; the marginal is exactly the one already drawn.

    OTHERWISE: the value at the patient's first row. A category has no
    order to rank on, and taking one of the patient's own drawn values
    keeps the column inside its published level set."""
    if numeric:
        v = np.asarray(rows, dtype=float)
        sums = np.bincount(pidx, weights=np.nan_to_num(v),
                           minlength=n_pat)
        cnts = np.bincount(pidx, minlength=n_pat).astype(float)
        agg = np.divide(sums, np.maximum(cnts, 1.0))
        pool = np.sort(np.asarray(pat_draw, dtype=float))
        idx = np.argsort(np.argsort(agg))
        return pool[idx][pidx]
    first = np.zeros(n_pat, dtype=int)
    starts = np.concatenate(([0], np.flatnonzero(np.diff(pidx)) + 1))
    first[:len(starts)] = starts
    return np.asarray(rows, dtype=object)[first][pidx]


def _cooc_ctx(cooc, col, m, out, bp=None):
    """The multiplier a row already carries from EARLIER set
    columns, as a function of row index.

    This is where `drug -> route` lives. The within-column chain
    handles a column's own cluster; a route is implied by a drug in
    a DIFFERENT column, and that column has already been drawn, so
    its tokens are context rather than something to solve jointly.

    Returns None when nothing published applies, so the ordinary
    independent draw is reached unchanged - the change acts only
    where its mechanism lives.
    """
    import numpy as np
    from . import sets as _sets
    toks = [t["value"] for t in (m.get("tokens") or [])]
    if not cooc or not toks:
        return None
    _w, cross = _cooc_index(cooc, col, toks)
    if not cross:
        return None
    # Which ALREADY-DRAWN columns can supply a context token.
    want = {}
    for name in cross:
        src = _sets.source_of(name)
        if src and src in out and src != col:
            want.setdefault(src, []).append(name)
    if not want:
        return None
    seps = {}
    arrs = {}
    _cols = (bp or {}).get("columns") or {}
    for src in want:
        arrs[src] = np.asarray(out[src], dtype=object)
        # THE SOURCE COLUMN'S OWN SEPARATOR, not this one's.
        # They are usually both ';' and that is exactly how a
        # wrong one would go unnoticed.
        _sm = ((_cols.get(src) or {}).get("marginal") or {})
        seps[src] = _sm.get("separator") or ";"
    cache = {}

    def ctx(i):
        """The context NAMES a row carries, not a multiplier.

        Returning the names rather than a baked multiplier is what
        lets the solve ADJUST those multipliers: a published lift
        is where the solve starts, not where it ends."""
        hit = cache.get(i)
        if hit is not None:
            return hit
        active = []
        for src, names in want.items():
            try:
                cell = arrs[src][i]
            except (IndexError, TypeError):
                continue
            if cell is None or not isinstance(cell, str) or not cell:
                continue
            held = set(x.strip() for x in cell.split(seps[src])
                       if x.strip())
            if not held:
                continue
            for name in names:
                if name.split(_sets.HAS, 1)[-1] in held:
                    active.append(name)
        if len(cache) < 400000:
            cache[i] = active
        return active
    return ctx


def _cooc_index(cooc, col, toks):
    """Published lifts, arranged for the draw.

    Returns (within, cross):
      within[i] = (idx array, mult array) - what picking token i
                  does to the other candidates in THIS column
      cross[name] = (idx array, mult array) - what holding the
                  indicator `name` from an EARLIER column does
    """
    import numpy as np
    from . import sets as _sets
    if not cooc:
        return {}, {}
    pos = dict((t, i) for i, t in enumerate(toks))
    mine = _sets.indicator_name(col, "")
    w_tmp, c_tmp = {}, {}
    for rec in cooc:
        b = rec.get("b") or ""
        if not b.startswith(mine):
            continue
        bt = b[len(mine):]
        j = pos.get(bt)
        if j is None:
            continue
        a = rec.get("a") or ""
        try:
            lift = float(rec.get("lift"))
        except (TypeError, ValueError):
            continue
        if not np.isfinite(lift) or lift <= 0:
            continue
        try:
            want = float(rec.get("cond"))
        except (TypeError, ValueError):
            want = float("nan")
        if a.startswith(mine):
            i = pos.get(a[len(mine):])
            if i is None or i == j:
                continue
            w_tmp.setdefault(i, []).append((j, lift, want))
        else:
            c_tmp.setdefault(a, []).append((j, lift, want))

    def pack(d):
        out = {}
        for key, items in d.items():
            out[key] = {
                "idx": np.asarray([x[0] for x in items], dtype=int),
                # The multiplier STARTS at the published lift and is
                # then solved, the same draw-measure-adjust loop
                # every other fed-back statistic here uses.
                "mu": np.asarray([x[1] for x in items],
                                 dtype=float),
                "want": np.asarray([x[2] for x in items],
                                   dtype=float)}
        return out
    return pack(w_tmp), pack(c_tmp)


# A NEAR-DETERMINISTIC IMPLICATION CANNOT BE REACHED BY MULTIPLYING
# A WEIGHT, which is what the detector's own comment says and what the
# real extract then showed. `cooc_landing` on the shipping default's
# run: 4,471 published pairs, 2,729 landing within 0.15 - so the solve
# is NOT broadly broken - and the worst misses read **published 1.0,
# achieved 0.0**, three ophthalmic drugs against one procedure code.
# A source rank correlation of 0.885 IS a near-perfect implication, so
# the band that cannot be reached is exactly the band `close` is made
# of.
#
# Above this conditional the implied token is FORCED into the row
# rather than nudged. The neural engine has had this tier since
# 2026-09-30; the rules engine never did.
COOC_FORCE_MIN = None          # None = off; 0.90 is the tier's bar
# AND A BROAD TOKEN KEEPS ITS OWN PLACEMENT. Forcing b wherever any
# implier lands replaces b's own signal with the UNION of
# independently-placed impliers, and a union cannot carry a macro
# signal: this project measured exactly that when forcing `Oral`
# (share 0.86) flipped a guarded negative correlation from -0.13 to
# +0.19 against a source -0.25 - an INVERTED verdict manufactured by
# a fix for a close verdict.
COOC_FORCE_MAX_SHARE = 0.5
# ONE LEVEL, NOT A CASCADE. If forcing b pulled in whatever b implies,
# a chain of near-deterministic pairs would fill a row from one pick
# and the size distribution would be decided by the implication graph
# rather than by the published grid.
COOC_FORCE_DEPTH = 1


def _pick_row(n_tok, k_, w, rng, within=None, ctx=None,
              cross=None, share=None, budget=None,
              carry=None, carry_p=0.0):
    """One row's tokens, drawn AUTO-REGRESSIVELY.

    WHY THIS EXISTS AND WHAT IT REPLACES. The draw was
    `rng.choice(T, size=k_, replace=False, p=w)` - every token
    independent of every other, with `_token_weights` solving w so
    each token's MARGINAL share measures back. Nothing in it said
    which tokens travel together, and on the real extract about 110
    of the 135 pairs the gate relates are set-token pairs. So on
    roughly four fifths of the graded surface the engine had no
    mechanism at all, and "a drug implies its route" survived by
    chance.

    This is the state of the art applied to set membership: the
    joint is approximated as a chain of CONDITIONALS rather than a
    product of marginals, which is what auto-regressive tabular
    generators do over discretised columns. Each pick reweights the
    remaining candidates by the published lift of what is already
    in the row - including tokens drawn in EARLIER set columns,
    which is where `drug -> route` lives.

    THE SOLVE CALLS THIS TOO. If the weight solve measured an
    independent draw while generation drew conditionally, the
    marginals would not land and the two halves would disagree
    about the column's contents - which is the fault this project
    has recorded more than any other. One draw function, both
    callers.
    """
    import numpy as np
    if k_ <= 0:
        return []
    mult = np.ones(n_tok, dtype=float)
    if ctx:
        for name in ctx:
            hit = (cross or {}).get(name)
            if hit is not None:
                mult[hit["idx"]] *= hit["mu"]
    avail = np.ones(n_tok, dtype=bool)
    picks = []
    for _ in range(int(k_)):
        p = w * mult * avail
        s = float(p.sum())
        if not np.isfinite(s) or s <= 0:
            break
        j = int(rng.choice(n_tok, p=p / s))
        picks.append(j)
        avail[j] = False
        if within:
            hit = within.get(j)
            if hit is not None:
                mult[hit["idx"]] *= hit["mu"]
    _carry_on = bool(carry) and carry_p > 0.0
    if not picks:
        return picks
    if COOC_FORCE_MIN is None and not _carry_on:
        return picks

    # ---- THE FORCING PASS ------------------------------------
    # THE MARGINAL RESTORE IS FREE HERE, which is what makes this
    # cheap where the neural engine's version was not. The weight
    # SOLVE calls this same function, so it measures a draw that
    # already includes the forcing and compensates the shares by
    # construction - the neural tier had to drain the books by hand
    # and this project recorded both ways that went wrong.
    picked = set(picks)
    owed = set()

    def _owe(hit):
        if hit is None:
            return
        idx = hit["idx"]
        want = hit.get("want")
        if want is None:
            return
        for pos_ in range(len(idx)):
            wv = float(want[pos_])
            if not np.isfinite(wv) or wv < COOC_FORCE_MIN:
                continue
            j2 = int(idx[pos_])
            if j2 in picked:
                continue
            if share is not None and \
                    float(share[j2]) > COOC_FORCE_MAX_SHARE:
                continue
            # NO BUDGET TEST HERE. One was written and REMOVED:
            # the apply loop below already refuses an exhausted
            # token, so this one changed nothing - proven rather
            # than argued, by generating with and without it and
            # getting the identical md5. A guard no mutation can
            # break is dead code that implies a protection living
            # somewhere else, which is why this project removed a
            # redundant campaign guard rather than leaving it as an
            # untestable comment.
            owed.add(j2)

    if COOC_FORCE_MIN is not None:
        for name in (ctx or ()):
            _owe((cross or {}).get(name))
        for i in picks:
            _owe((within or {}).get(i))

    # ---- THE CARRY -------------------------------------------
    # A real patient comes back with their chronic conditions; this
    # engine drew every visit's set from scratch. A token the same
    # patient held at their PREVIOUS visit is offered here with
    # probability `carry_p`.
    #
    # IT JOINS `owed` RATHER THAN BRINGING ITS OWN MACHINERY, so a
    # carried token takes the BROAD-TOKEN CAP (a token on over half
    # the rows keeps its own placement, because forcing one flipped
    # a guarded negative correlation to positive) and the
    # DISPLACEMENT RULE (it displaces the weakest pick that was not
    # itself forced, so the row keeps the length the published size
    # grid drew for it). Two halves each deciding what forcing
    # means is how they come to disagree.
    #
    # WHAT DOES *NOT* PROTECT THE MARGINALS HERE IS THE BUDGET, and
    # that is said plainly because the first version of this
    # comment credited it. The budget caps each token at its own
    # published share in rows, which is the forcing tier's
    # guarantee - and it is never reached by the carry: instrumented
    # over a whole run it refused ZERO of 100,150 carried offers,
    # and removing the guard entirely breaks no check.
    #
    # WHAT DOES PROTECT THEM IS THE WEIGHT SOLVE SEEING THE CARRY.
    # The carry offers every previously-held token at one rate, so
    # an ACUTE token that never really recurs is offered as often
    # as a chronic one and its share inflates. Measured on a
    # fixture planting both, worst token-share drift against the
    # source:
    #     dial off                      0.0186
    #     dial ON, solve sees the carry 0.0564
    #     dial ON, solve BLIND to it    0.0923
    # with the acute token itself reading 0.284 in the source
    # against 0.376 generated when the solve is blind. The solve
    # halves the cost and does not remove it - which is one of the
    # three reasons this dial is OFF by default.
    if _carry_on:
        for j2 in carry:
            j2 = int(j2)
            if j2 in picked:
                continue
            if share is not None and \
                    float(share[j2]) > COOC_FORCE_MAX_SHARE:
                continue
            if float(rng.uniform()) < carry_p:
                owed.add(j2)

    if not owed:
        return picks

    # THE SIZE GRID STILL DECIDES THE SIZE. A forced token displaces
    # the weakest pick that was NOT itself forced, so the row keeps
    # the length the published grid drew for it.
    out = list(picks)
    for j2 in sorted(owed):
        # THE FORCED COUNT MAY NOT EXCEED THE TOKEN'S OWN PUBLISHED
        # SHARE, and this is the guard that enforces it - removing
        # it turns three checks red, including both marginal checks.
        #
        # The cost of not having it was measured rather than
        # imagined: forcing every near-deterministic pair landed 69
        # of 69 conditionals and pushed SEVENTEEN token shares past
        # the 0.05 bar, worst by 0.31. The reason is the UNION - a
        # token implied by many others is forced wherever ANY of
        # them lands, and that union can exceed the token's own
        # share even when each implier fits inside it. No weight can
        # undo it: the solve can drive the UNFORCED picks to zero
        # and the forced ones remain. This project recorded the same
        # union fault in the neural engine's tier.
        #
        # With the budget the conditional lands on as many rows as
        # the marginal can afford and no more - 4 to 20, 9 to 19 and
        # 13 to 28 landed across three seeds, with ZERO shares over
        # the bar in every arm.
        if budget is not None:
            if budget[j2] <= 0:
                continue
            budget[j2] -= 1
        if len(out) < int(k_):
            out.append(j2)
            continue
        cand = [(float(w[i2] * mult[i2]), i2) for i2 in out
                if i2 not in owed]
        if not cand:
            break
        cand.sort()
        out.remove(cand[0][1])
        out.append(j2)
    return out


# HOW MANY DRAW-MEASURE-ADJUST PASSES THE TOKEN SOLVE GETS. Named
# because it is the knob the extract's vocabulary bends: with
# FEASIBLE conditional asks the solve lands 10 of 10 published pairs
# at 40 tokens, 40 of 50 at 200, 124 of 200 at 800 and 28 of 400 at
# the extract's own 1,827 - so it is verified at fixture scale and
# collapses at real scale, which is exactly what this project
# recorded for the token MARGINAL solve when it was tested at EIGHT
# tokens and the ends swapped at 1,827.
TOKEN_SOLVE_PASSES = 24
# AND PASSES PROPORTIONAL TO THE PUSH, which is the rule this
# project already reached for token SHARPNESS: "sharpening alone
# trades the marginals away; passes proportional to the push restore
# them". Measured on a FEASIBLE 1,827-token vocabulary - shares
# scaled to sum to the mean set size, so every target can be met at
# once - with 400 published conditional pairs:
#
#   passes   conditionals landed   mean|miss|   worst share   >0.05
#      24          27 of 400          0.696        0.032        0
#      96          55 of 400          0.533        0.053        1
#     224          93 of 400          0.372        0.039        0
#
# So the solve is ITERATION-STARVED at real vocabulary and improves
# monotonically, while the NEIGHBOURING property holds: the token
# marginals are unharmed in every arm. The cost is 31s to 109s of
# generate on a run whose fit alone takes 29 minutes.
#
# THIS REFUTES A CLAIM IN THIS FILE'S OWN COMMENT, which said the
# solve "plateaus" by 30 passes - measured on ONE planted pair. At
# 400 pairs it does not plateau anywhere near there.
#
# AND IT IS NOT THE WHOLE CAUSE, said plainly: even 224 passes land
# only 23% of the published conditionals. The comment above names
# the remaining candidate - the set SIZE is drawn independently of
# context - and that is a different fix.
# ZERO BY DEFAULT, so the engine is BYTE-IDENTICAL to the build
# every existing run was made with. The evidence above is from
# FIXTURES, and this project has just been shown - on the token
# TARGET tier, the same night - that a fixture gain can be reversed
# by a real-extract control arm: that tier read within-0.2 1/4 to
# 2/4 on three fixture seeds and cost THREE close pairs on the
# extract. Both changes act by moving token placement, so the same
# risk applies here, and the paired real arm decides it.
TOKEN_SOLVE_PER_PAIR = 0.0
TOKEN_SOLVE_MAX_PASSES = 224


def _solve_passes(cross, within):
    """How many draw-measure-adjust passes this column earns.

    A column with NO published conditionals earns exactly the base,
    so a run that publishes none is BYTE-IDENTICAL to the old path -
    the change acts only where its mechanism lives.
    """
    n = 0
    for part in (within, cross):
        if not part:
            continue
        try:
            n += len(part)
        except TypeError:
            pass
    if n <= 0:
        return TOKEN_SOLVE_PASSES
    return int(min(TOKEN_SOLVE_MAX_PASSES,
                   TOKEN_SOLVE_PASSES
                   + int(round(n * TOKEN_SOLVE_PER_PAIR))))


def _token_weights(m, sizes_per_row, seed, within=None,
                   ctx_fn=None, cross=None,
                   prev=None, carry_p=0.0, carry_skip=None):
    """Sampling weights SOLVED so the drawn shares measure back.

    The published token `p` is a SHARE - the fraction of rows whose
    set contains the token - but the draw was feeding it straight in
    as a sampling weight for without-replacement picks, and inclusion
    under weighted sampling is not proportional to weight: common
    tokens saturate, rare ones ride along, and with the vocabulary
    capped below the source's the whole budget lands unevenly. On the
    real extract 44 of 96 token shares missed by more than 0.05.

    Two steps. The TARGETS are the published shares rescaled so their
    total equals the token budget actually being drawn - with only 24
    of 60 tokens published, every kept token must run proportionally
    hot, and that is a fact about the cap, not a knob. Then the
    WEIGHTS are solved by the same loop as every other fed-back
    statistic: draw, measure, adjust, with a fixed seed per trial so
    the iteration converges instead of wandering."""
    toks = [t["value"] for t in (m.get("tokens") or [])]
    if not toks:
        return None, None
    p_pub = np.asarray([max(float(t["p"]), 1e-6)
                        for t in m["tokens"]], dtype=float)
    ks = np.asarray([0 if k is None else int(k)
                     for k in sizes_per_row], dtype=int)
    ks = np.clip(ks, 0, len(toks))
    budget = float(ks.mean())
    if budget <= 0:
        return toks, p_pub / p_pub.sum()
    targets = p_pub * (budget / p_pub.sum())
    targets = np.clip(targets, 1e-6, 1.0)
    w = p_pub.copy()
    n = len(ks)
    # Trials on a SAMPLE of rows: the solve needs the k distribution,
    # not every row, and six calibration passes over 55k rows would
    # cost more than the draw itself.
    _carry_on = prev is not None and carry_p > 0.0
    # THE SAMPLE IS ORDERED AND CONTIGUOUS WHEN THE CARRY IS ON.
    # The solve exists so the drawn shares measure back, and it can
    # only do that by measuring the draw generation will actually
    # make. A row's carry comes from the row BEFORE it, so a random
    # unordered sample has no previous visit to carry from and the
    # solve would calibrate a draw that never happens - the two
    # halves disagreeing about the column's contents, which is the
    # one fault this file records more than any other. Rows are
    # patient-blocked and in visit order, so a contiguous prefix is
    # whole patients plus at most one partial.
    samp = (np.arange(n) if n <= 4000
            else (np.arange(4000) if _carry_on
                  else np.random.RandomState(seed % (2 ** 31)).choice(
                      n, 4000, replace=False)))
    # THE CONDITIONALS ARE SOLVED TOO, NOT ONLY THE MARGINALS.
    #
    # A published lift is a nudge: multiplying a weight by 3.4
    # moves a token a little and leaves a near-deterministic
    # implication at a fraction of its strength - measured, on a
    # planted `drug -> route` pair whose source association is
    # +1.000, the lift alone reached +0.18. What has to LAND is
    # the conditional P(b | a) the source published, so it is fed
    # back by the same draw-measure-adjust loop the marginals use,
    # with the same damping and for the same reason: an undamped
    # multiplicative update diverges once the vocabulary is large.
    # 24 rather than 12: the conditional starts far from its
    # target where the marginal starts close, and it is still
    # climbing at 14. Measured on a planted deterministic
    # pair: 14 passes reach +0.393, 30 reach +0.430, and it
    # plateaus there - the rest of the gap is the SIZE draw,
    # which is still independent of context, not the solve
    # running out of road.
    for it in range(_solve_passes(cross, within)):
        r2 = np.random.RandomState((seed + 977 * it) % (2 ** 31))
        got = np.zeros(len(toks))
        # A FRESH FORCED BUDGET EACH PASS, because each pass redraws
        # every row. Carrying it across passes would exhaust it in
        # the first one and the solve would measure a draw no later
        # pass could reproduce.
        _budget = _force_budget(p_pub, len(sizes_per_row))
        ww = w / w.sum()
        wtrig = {}
        whit = {}
        ctrig = {}
        chit = {}
        _prev_picks = {}
        for i in samp:
            k_ = ks[i]
            if k_ <= 0:
                continue
            names = () if ctx_fn is None else ctx_fn(int(i))
            _cr = None
            if _carry_on:
                _pj = int(prev[int(i)])
                if _pj >= 0:
                    _cr = _prev_picks.get(_pj)
                    if _cr and carry_skip:
                        _cr = [j for j in _cr
                               if int(j) not in carry_skip]
            # THE SAME DRAW THE REAL ONE USES. Measuring an
            # independent draw while generation draws
            # conditionally would leave the marginals
            # unlanded and the two halves disagreeing about
            # the column's contents.
            picks = _pick_row(len(toks), k_, ww, r2, within,
                              names, cross, share=p_pub,
                              budget=_budget,
                              carry=_cr, carry_p=carry_p)
            if _carry_on:
                _prev_picks[int(i)] = picks
            got[picks] += 1.0
            if not picks:
                continue
            ps = set(picks)
            for name in (names or ()):
                hit = cross.get(name) if cross else None
                if hit is None:
                    continue
                ctrig[name] = ctrig.get(name, 0) + 1
                acc = chit.get(name)
                if acc is None:
                    acc = chit[name] = np.zeros(len(hit["idx"]))
                acc += np.fromiter(
                    (1.0 if int(x) in ps else 0.0 for x in hit["idx"]),
                    dtype=float, count=len(hit["idx"]))
            if within:
                for j in picks:
                    hit = within.get(j)
                    if hit is None:
                        continue
                    wtrig[j] = wtrig.get(j, 0) + 1
                    acc = whit.get(j)
                    if acc is None:
                        acc = whit[j] = np.zeros(len(hit["idx"]))
                    acc += np.fromiter(
                        (1.0 if int(x) in ps else 0.0
                         for x in hit["idx"]),
                        dtype=float, count=len(hit["idx"]))
        for store, trig, acc in ((within, wtrig, whit),
                                 (cross, ctrig, chit)):
            if not store:
                continue
            for key, nt in trig.items():
                if nt < 20:
                    continue
                hit = store.get(key)
                if hit is None:
                    continue
                want = hit["want"]
                ok = np.isfinite(want) & (want > 0)
                if not ok.any():
                    continue
                ach = np.clip(acc[key] / float(nt), 1e-4, 1.0)
                adj = np.ones_like(hit["mu"])
                adj[ok] = (np.clip(want[ok], 1e-4, 0.999)
                           / ach[ok]) ** 0.5
                hit["mu"] = np.clip(hit["mu"] * adj, 1e-6, 1e6)
        ach = np.clip(got / len(samp), 1e-6, None)
        # DAMPED, because an undamped multiplicative update DIVERGES
        # once the vocabulary is large. At eight tokens the raw ratio
        # converges in six passes; at 2,538 - the scale a real
        # `conditions` column reaches once the level cap stops
        # truncating it - it oscillates, and the head and tail SWAP:
        # a token published at 0.4514 came out at 0.0227 while one
        # published at 0.0159 came out at 0.3657, and the misses pair
        # off - a solve that had merely run out of iterations would
        # miss LOW everywhere instead of swapping ends.
        #
        # It was undamped from the day it was written, and the check
        # that covered it used EIGHT tokens, which is inside the
        # range where the raw ratio converges. The cap was hiding the
        # scale: nothing could reach a large vocabulary while the
        # marginal published sixty, so uncapping it and this are one
        # change, not two.
        w = np.clip(w * (targets / ach) ** 0.5, 1e-9, None)
    return toks, w / w.sum()


def _force_budget(share, n_rows):
    """How many rows each token may be FORCED into.

    Its own published share, in rows. Beyond that the forcing would
    push the token's marginal past what the contract says, and no
    weight can take it back - the solve can drive the UNFORCED picks
    to zero and the forced ones remain.
    """
    if share is None or n_rows <= 0:
        return None
    return np.maximum(
        np.floor(np.asarray(share, dtype=float) * float(n_rows)),
        0.0).astype(np.int64)


def _pub_shares(m):
    """The published token shares, for the broad-token cap."""
    return np.asarray([max(float(t.get("p") or 0.0), 0.0)
                       for t in (m.get("tokens") or [])],
                      dtype=float)


def _draw_list_sized(m, ks, rng, cooc=None, col=None,
                     ctx_fn=None, prev=None, carry_p=0.0,
                     carry_report=None, carry_skip=None):
    """A set per row whose SIZE is handed in, not drawn.

    `active_drug_count == active_drugs__n` holds on every source row
    - the count IS the set's size - and generation broke it on 70.4%
    of rows, because the count column and the set's size distribution
    were drawn independently. Two separately drawn quantities cannot
    agree row-wise, and the `==` repair only patched the scaffolding
    column, which is dropped before the file is written.

    So when the blueprint declares the identity, the partner column
    is drawn first and each row's set is drawn AT that row's count.
    A count of zero is an EMPTY set - `_draw_list` never emits one,
    but the source's count runs from zero and a row with no drugs has
    no drug list. A row whose partner is missing falls back to the
    published size distribution."""
    toks = [t["value"] for t in (m.get("tokens") or [])]
    if not toks:
        return np.array([None] * len(ks), dtype=object)
    sz = m.get("set_size") or {}
    sizes = np.asarray(sz.get("v") or [1], dtype=int)
    sp = np.asarray(sz.get("p") or [1.0], dtype=float)
    sp = sp / sp.sum() if sp.sum() > 0 else None
    # resolve every row's size FIRST, so the weight solve sees the
    # real budget
    ks2 = []
    for k in ks:
        if k is None or (isinstance(k, float)
                         and not np.isfinite(k)):
            k_ = int(rng.choice(sizes, p=sp)) if sp is not None else 1
            # ZERO IS A SIZE THE DISTRIBUTION CAN CARRY, and this
            # floor threw it away. It was harmless while `set_size`
            # was measured over rows that HAD tokens - the value
            # never occurred - and became wrong the moment the
            # vocabulary started counting present-but-empty rows.
            # A `drug_routes` column empty on 36% of visits then
            # published 0 with p=0.36, the floor raised every one of
            # them to 1, and generation gave a route to every visit
            # including the ones with no drugs. The token SHARES
            # still measured back, because the sampler simply spread
            # the same mass more thinly - which is why this needed
            # the empty share checked beside them.
            ks2.append(max(0, min(k_, len(toks))))
        else:
            ks2.append(min(max(int(round(float(k))), 0), len(toks)))
    within, cross = ({}, {}) if not (cooc and col) \
        else _cooc_index(cooc, col, toks)
    _carry_on = prev is not None and carry_p > 0.0
    _t, w = _token_weights(m, ks2, int(rng.randint(0, 2 ** 31)),
                           within=within, ctx_fn=ctx_fn,
                           cross=cross,
                           prev=prev if _carry_on else None,
                           carry_p=carry_p if _carry_on else 0.0,
                           carry_skip=carry_skip)
    sep = m.get("separator", ";")
    _shares = _pub_shares(m)
    _budget = _force_budget(_shares, len(ks))
    out = []
    _prev_picks = {}
    for k_ in ks2:
        if k_ == 0:
            # EMPTY, NOT MISSING. A patient with zero drugs still has
            # a drug-list field - the extract carries active_drugs at
            # coverage 1.0 while its count runs to zero. Emitting
            # None here conflated the two and dropped the column's
            # generated coverage to 0.70 against a source of 1.00.
            # The empty string is present to the coverage measure and
            # excluded by `sizes_of` (which reads it as no tokens),
            # exactly how the source's own zero rows measure; whether
            # the row is MISSING remains the presence mask's job.
            out.append("")
            continue
        _cr = None
        if _carry_on:
            _pj = int(prev[len(out)])
            if _pj >= 0:
                _cr = _prev_picks.get(_pj)
                if _cr and carry_skip:
                    _cr = [j for j in _cr
                           if int(j) not in carry_skip]
        picked = _pick_row(len(toks), k_, w, rng, within,
                           () if ctx_fn is None
                           else ctx_fn(len(out)), cross,
                           share=_shares, budget=_budget,
                           carry=_cr, carry_p=carry_p)
        if _carry_on:
            _prev_picks[len(out)] = picked
        out.append(sep.join(sorted(toks[i] for i in picked)))
    return np.asarray(out, dtype=object)


def _copy_partners(bp, mismatched=None):
    """rhs -> lhs for every EXACT numeric identity the constraints
    carry between two ordinary columns.

    `procedure_count == procedure_quantity` on every source row means
    one column IS the other. Discovery no longer lets the pair explain
    each other - a twin blinds the search - so generation carries the
    identity the only honest way left: the rhs is COPIED from the lhs,
    always, not behind --enforce-constraints. The sized-set identity
    set the precedent; this is the same rule for plain columns."""
    cols = bp.get("columns") or {}
    out = {}
    for con in (bp.get("constraints") or []):
        if con.get("op") != "==":
            continue
        lhs, rhs = con.get("lhs"), con.get("rhs")
        if (lhs in cols and rhs in cols
                and _sets.source_of(lhs) is None
                and _sets.source_of(rhs) is None
                and float(con.get("holds_in_source") or 0) >= 0.999):
            # COVERAGE IS PART OF WHETHER THIS IS AN IDENTITY.
            def _cov(name):
                v = (cols.get(name) or {}).get("coverage")
                return 1.0 if v is None else float(v)
            gap = abs(_cov(lhs) - _cov(rhs))
            if gap > COPY_COVERAGE_TOL:
                if mismatched is not None:
                    mismatched[rhs] = {
                        "from": lhs, "coverage_rhs": _cov(rhs),
                        "coverage_lhs": _cov(lhs),
                        "note": ("equal where both are present, but "
                                 "not the same column: copying "
                                 "hands the sparse one the dense "
                                 "one's distribution and it is "
                                 "never drawn from its own "
                                 "published marginal")}
                if COPY_COVERAGE_GUARD:
                    continue
            out[rhs] = lhs
    return out


def _size_partners(bp):
    """set column -> the real column its size is declared EQUAL to.

    Read off the discovered `==` constraints: one side the derived
    `__n`, the other an ordinary column."""
    cols = bp.get("columns") or {}
    out = {}
    for con in (bp.get("constraints") or []):
        if con.get("op") != "==":
            continue
        for a, b in ((con.get("lhs"), con.get("rhs")),
                     (con.get("rhs"), con.get("lhs"))):
            src = _sets.source_of(a) if isinstance(a, str) else None
            if (src and isinstance(a, str) and a.endswith(_sets.SIZE)
                    and src in cols and isinstance(b, str)
                    and b in cols and _sets.source_of(b) is None):
                out[src] = b
    return out


def foreign_count_tokens(bp):
    """set column -> tokens whose published parent is ANOTHER
    column's size.

    THE CARRY INVERTS EXACTLY THIS SHAPE AND NOTHING ELSE. The
    per-pair arm measured three flips on the real extract and every
    one is a `drug_routes` token against `active_drug_count` - not
    one on `conditions` or `active_drugs`, and not one against its
    OWN column's size:

        pair, all <- active_drug_count   source     OFF       ON
        drug_routes__has__Oral          +0.7229  +0.5122  -0.1879
        drug_routes__has__Topical       +0.2927  +0.3140  -0.1972
        drug_routes__has__UBC           +0.3654  +0.3245  -0.1265

    The OFF arm HELD all three near source and the carry turned
    every one negative, so the carry inverts rather than coinciding
    with a count that moved elsewhere.

    WHY THAT SHAPE AND NOT ANOTHER, as a mechanism rather than a
    story: the carry makes a token a property of the PERSON, which
    is the whole point of it and why a patient-block permutation can
    place one. A count like `active_drug_count` is a property of the
    VISIT. A route token carried forward therefore stops tracking
    how many drugs THIS visit had, and a published relationship
    built on that tracking can go negative. A token against its OWN
    column's size does not have the conflict, because the carry and
    the size move together.

    Three other candidates are already refuted and each cost a
    measurement: excluding every routed token (made the driver
    relationship WORSE on both shapes), vocabulary size (the carry
    rises at every size from 8 to 64 tokens), and the two-regime
    shape (the baseline does not carry the relationship at all, so
    there is nothing to invert).
    """
    partners = _size_partners(bp)
    # Which set column does a count column belong to.  Both spellings
    # count: the derived `__n`, and the real column an `==` declares
    # it equal to - they are one quantity under two names, and a
    # guard that saw only one of them would refuse half the shape.
    owner = {}
    for set_col, real_col in partners.items():
        owner[real_col] = set_col
        owner[set_col + _sets.SIZE] = set_col
    out = {}
    for rel in (bp.get("relationships") or []):
        child = rel.get("child")
        if not isinstance(child, str) or _sets.HAS not in child:
            continue
        set_col = _sets.source_of(child)
        if not set_col:
            continue
        token = child.split(_sets.HAS, 1)[1]
        for par in (rel.get("parents") or []):
            if not isinstance(par, str):
                continue
            own = owner.get(par)
            if own is None and par.endswith(_sets.SIZE):
                own = _sets.source_of(par)
            if own is not None and own != set_col:
                out.setdefault(set_col, set()).add(token)
    return out


def block_groups(patient, fixed_sizes, n):
    """Which patients may exchange their whole block of sets.

    A block swap puts one patient's SEQUENCE of sets onto another
    patient's rows, in order, so the two must be exchangeable
    without damaging anything the draw already honoured:

      the same VISIT COUNT, because a shorter sequence cannot fill
        a longer patient's rows - numpy raises on the assignment
        rather than silently doing something, which is the better
        failure but still a crash;
      and, where the sizes are an IDENTITY with another column,
        the same SIZE SEQUENCE, because each row's set was drawn AT
        that row's own count and may not land on a row holding a
        different one.

    A patient with no partner forms a singleton group and is left
    alone - a no-op for them, which is honest rather than a swap
    that breaks an invariant.

    THIS IS A FUNCTION BECAUSE IT IS A DECISION. The fixture that
    exercises the carry gives every patient the same visit count,
    so grouping by count is vacuous there and a mutation keying
    every patient into ONE group broke nothing - a statement about
    the fixture, not the guard.
    """
    pa = np.asarray(patient, dtype=np.int64).reshape(-1)
    rows_of = {}
    for i in range(n):
        rows_of.setdefault(int(pa[i]), []).append(i)
    rows_of = {k: np.asarray(v, dtype=np.int64)
               for k, v in rows_of.items()}
    bkey = {}
    fs = None if fixed_sizes is None else np.asarray(
        fixed_sizes, dtype=np.int64)
    for p, rs in rows_of.items():
        if fs is None:
            bkey.setdefault(len(rs), []).append(p)
        else:
            bkey.setdefault(
                (len(rs), tuple(int(z) for z in fs[rs])), []).append(p)
    return rows_of, bkey


def _informative_sets(cname, m, base, routed, out, rng,
                      masks=None, fixed_sizes=None,
                      solve_token_targets=True,
                      patient=None, patient_blocks=False):
    """Rearrange the drawn sets so tokens land where their parents say.

    THE MULTISET OF SETS IS UNTOUCHED. Sizes, token shares and
    combinations are exactly what `_draw_list` produced; only the
    assignment of set to row changes - the same device the refinement
    sweeps and the TableSpec correlations use, and what makes this
    safe: the marginal cannot drift by construction.

    ONE CHILD AT A TIME, EACH INSIDE THE GROUPS THE EARLIER ONES
    FIXED. The first version collapsed every routed relationship into
    one scalar score and rank-matched once - and INVERTED a
    relationship doing it. Measured on the fixture: severity against
    the IVPush token read -0.232 where the source has +0.601, because
    the Oral token's curve FALLS with severity at weight 0.52 while
    IVPush's own severity curve is a weak inverted-U, so the blend
    handed Oral's negative direction to IVPush's placement - the two
    tokens' loadings are anti-correlated across sets, and a single
    axis cannot point two ways. That is the partial-dependence lesson
    from the numeric path, recommitted here and caught by the same
    kind of measurement.

    So: children strongest first. The strongest is placed by a plain
    1-D rank-match of its own systematic against its own indicator.
    Every later child is rank-matched WITHIN the groups of rows whose
    earlier indicators agree - inside such a group the earlier
    children cannot tell two sets apart, so rearranging there
    preserves their placement EXACTLY while giving the later child
    whatever freedom remains.

    Noise enters per child at sqrt(1 - skill), the numeric path's own
    shrinkage, so a weak claim arranges weakly.

    STILL NOT MODELED, on purpose and said here: within-patient
    persistence of sets (none exists anywhere today), token
    co-occurrence beyond what the drawn combinations carry, and a
    later child whose ordering conflicts with an earlier one inside
    every group - it simply loses, in skill order.

    Returns `(rearranged, note)`; `(base, None)` when nothing usable
    was routed, so a set with no informed children is BIT-IDENTICAL
    to the old path."""
    sep = m.get("separator", ";")
    n = len(base)
    if not n:
        return base, None

    jobs = []
    ser = pd.Series(base)
    for r in routed:
        ev = r.get("evidence") or {}
        strength = float(r.get("target_strength", 1.0))
        if strength == 0.0 or not all(p in out for p in r["parents"]):
            continue
        imp = ev.get("importance") or {}
        es_r = r.get("target_edge_strength") or {}
        imp = dict((p, max(float(imp.get(p, 0.0)), 0.0)
                    * float(es_r.get(p, 1.0)))
                   for p in r["parents"])
        tot = sum(imp.values()) or 1.0
        sys_ = np.zeros(n, dtype=float)
        for p in r["parents"]:
            eff = (ev.get("effect") or {}).get(p)
            if not eff:
                continue
            sys_ += (max(float(imp.get(p, 0.0)), 0.0) / tot) * \
                np.nan_to_num(_curve_delta(eff, out[p],
                                           (masks or {}).get(p)))
        sd = float(sys_.std())
        if not np.isfinite(sd) or sd == 0.0:
            continue
        child = r["child"]
        if child.endswith(_sets.SIZE):
            x = _sets.sizes_of(ser, sep).to_numpy(dtype=float)
        else:
            x = _sets.has_token(ser, sep,
                                child.split(_sets.HAS, 1)[1]
                                ).to_numpy(dtype=float)
        x = np.nan_to_num(x)
        if float(x.std()) == 0.0:
            continue
        # A SIZE THAT IS AN IDENTITY IS NOT A JOB. When the sizes
        # were drawn from the partner column, every row's size is
        # already exact, and the grouping below preserves it; a
        # rank-match on top could only disturb what is right.
        if fixed_sizes is not None and child.endswith(_sets.SIZE):
            continue
        skill = max(float(ev.get("skill_out_of_sample") or 0.0), 0.0)
        lam = float(np.sqrt(min(skill, 0.98)))
        sys_std = (sys_ - sys_.mean()) / sd
        # A TWO-VALUED DRIVER SATURATES UNDER RANK-MATCHING. A
        # presence-only effect pushes every row to one of two levels,
        # and blending noise at sqrt(1-skill) - which lands within
        # 0.02 of the source on continuous curves - drove the
        # conditional share to 1.00 against a source 0.85: with only
        # two ranks to order, modest noise cannot soften the split.
        # The curve states the exact conditional means it wants, so
        # the noise weight is SOLVED against them - the same rule as
        # the steadiness and clustering solves: a statistic fed back
        # as a parameter is bisected until the output measures it.
        solve_r = None
        effs = [(ev.get("effect") or {}).get(q) or {}
                for q in r["parents"]]
        if effs and all(e.get("shape") == "presence-only"
                        and e.get("response_when_missing") is not None
                        for e in effs):
            # THE TARGET THE CURVES THEMSELVES IMPLY. sys_ is already
            # in child units - a sum of observed-vs-absent deltas -
            # so mean + sys_ is the expected child value per row,
            # clipped to [0, 1] for an indicator. The correlation
            # between the systematic and a child that MEETS those
            # expectations is computable directly, and that is what
            # the bisection aims for. First shipped for one parent
            # only, matching the two-level separation; the extract's
            # very first rel had THREE presence-only parents, fell to
            # the sqrt(1-skill) blend, and saturated at 1.00/0.44
            # against a source 0.90/0.01.
            xm, xs = float(x.mean()), float(x.std())
            mu = xm + sys_
            if not child.endswith(_sets.SIZE):
                mu = np.clip(mu, 0.0, 1.0)
            num = float(np.cov(sys_std, mu)[0, 1])
            if xs > 0:
                solve_r = min(max(num / xs, 0.0), 0.99)
        # A BINARY CHILD SATURATES THE WAY A BINARY DRIVER DOES,
        # AND ONLY THE DRIVER CASE WAS HANDLED. `_place` builds
        # `lam * sys + sqrt(1 - lam^2) * noise`, so the target
        # correlates with the systematic at exactly `lam` - and
        # rank-matching a TWO-VALUED child onto it reaches only
        # `ceiling(p)` of that, where ceiling is the point-biserial
        # bound `phi(z)/sqrt(p(1-p))` for the token's own share. So
        # every routed indicator landed systematically short, by a
        # factor that depends on how common the token is:
        #
        #   share   ceiling   achieved/target, plain   bisected
        #    0.10     0.585            0.562             0.876
        #    0.20     0.700            0.687             0.966
        #    0.35     0.777            0.776             0.996
        #    0.50     0.798            0.797             0.998
        #
        # measured at 56,065 rows with nine routed children. The
        # plain column tracks the predicted ceiling to three decimals
        # - 0.776 measured against 0.7766 predicted at a 0.35 share -
        # which is two independent routes to one number and is what
        # makes this a mechanism rather than a tuning observation.
        #
        # The fix is to ASK THE BISECTION ALREADY HERE for the
        # correlation the claim implies, instead of using that number
        # as a blend weight. It measures the achieved correlation and
        # raises lam until it lands, so it needs no ceiling formula
        # and makes no distributional assumption. Where the ask
        # exceeds what the share can carry the bisection saturates
        # and the shortfall is REAL - a token on a tenth of rows
        # cannot correlate above 0.585 with anything, whatever the
        # arrangement does - so it is REPORTED rather than hidden.
        #
        # TWO ALTERNATIVES WERE MEASURED AND REFUSED. A whitened
        # joint solve over all children at once - the algebra that is
        # 6x tighter across a table link - reads 2.3x WORSE here
        # (0 of 6 children within 0.2 against 6 of 6), because a link
        # gives ONE choice per row and is rank one, while a set
        # rearrangement is a full permutation that sequential sorts
        # exploit once per child; k independent drivers cannot share
        # one axis. And capping the group refinement to keep later
        # children out of singleton groups is worse at every child
        # count (-0.10 mean) and drives the worst child NEGATIVE,
        # manufacturing the one thing this project calls an absolute
        # stop.
        if solve_token_targets and solve_r is None \
                and not child.endswith(_sets.SIZE):
            solve_r = float(min(lam, 0.99))
        jobs.append((np.sqrt(skill) * strength, child, sys_std, x,
                     lam, solve_r))
    if not jobs:
        return base, None

    # SIZE PLACES FIRST, whatever its skill. The freedoms are not
    # symmetric: token jobs keep most of their expressiveness inside
    # size groups (measured +0.53 on a planted token relationship
    # with sizes fixed exactly), while a size job inside token groups
    # is starved - alone it reaches 0.75 of its target association,
    # against two competing token jobs 0.48, and against the
    # extract's thirteen it read 0.01. Ordering coarse-to-fine spends
    # the degrees of freedom where they still exist.
    # AND THE LEAST-FREE TOKEN PLACES FIRST, which is the same
    # reasoning the size rule above already follows: spend the
    # degrees of freedom where they still exist. A token held by
    # three quarters of rows - or by a twentieth - has far fewer
    # arrangements available to it than one near a half, so placing
    # it late starves it. This is NOT cosmetic ordering: it is what
    # makes the solve above safe. Measured on a four-token fixture,
    # two seeds, target +0.548:
    #
    #   order      solve   achieved                          signs
    #   skill       off    +0.37 +0.32 +0.24 +0.13            4/4
    #   skill       ON     +0.55 +0.52 +0.35 -0.02            3/4
    #   least-free  off    +0.37 +0.21 +0.15 +0.34            4/4
    #   least-free  ON     +0.55 +0.30 +0.08 +0.55            4/4
    #
    # The sign loss the solve caused on its own is GONE, on both
    # seeds, and the mean absolute error falls 0.280 to 0.178. The
    # trade is visible and deliberate: the mid-share child places
    # last and does worse, while the two extreme-share children land
    # on target. A pair counted close is worth less than a pair
    # counted INVERTED, which this project calls an absolute stop,
    # so a count that trades one inversion for one close pair is a
    # count read the wrong way round.
    jobs.sort(key=lambda j: (not j[1].endswith(_sets.SIZE),
                             (-abs(float(j[3].mean()) - 0.5)
                              if solve_token_targets else 0.0),
                             -j[0]))
    arr = np.asarray(base, dtype=object)
    perm = np.arange(n)               # perm[i] = index into arr
    # When sizes are an IDENTITY with another column, every row's set
    # was drawn at that row's own size - so sets may only move
    # between rows of the SAME size, or the rearrangement breaks the
    # identity it was drawn to honor. Group by size from the start;
    # every later child then arranges within those groups.
    # AND A CARRIED COLUMN MAY ONLY MOVE A SET WITHIN ITS OWN
    # PATIENT, for the same reason a sized one may only move it
    # between rows of the same size: the rearrangement would
    # otherwise undo the thing the draw was just asked for.
    #
    # MEASURED, on a fixture planting a carry of 0.55 - four arms,
    # one seed, the dial and this restriction the only differences:
    #     carry off, rearranged      excess -0.0010
    #     carry off, not rearranged  excess -0.0020
    #     carry ON,  rearranged      excess -0.0050
    #     carry ON,  not rearranged  excess +0.3663
    # A GLOBAL permutation does not weaken the carry, it ERASES it,
    # and it costs nothing when there is no carry to erase - so
    # this is a restriction the carry needs rather than a defect
    # the rearrangement had.
    #
    # WITHIN the patient rather than whole patient BLOCKS, which is
    # the other arrangement this project has measured: a patient's
    # sets all share the carried core, so any order of them still
    # leaves consecutive visits overlapping, and keeping the
    # within-patient freedom is what lets the token relationships
    # still be served at all.
    _keys = []
    if patient is not None:
        _keys.append(np.asarray(patient, dtype=np.int64).reshape(-1))
    if fixed_sizes is not None:
        _keys.append(np.asarray(fixed_sizes,
                                dtype=np.int64).reshape(-1))
    if _keys:
        _stack = np.stack(_keys, axis=1)
        _, group = np.unique(_stack, axis=0, return_inverse=True)
        group = np.asarray(group, dtype=np.int64).reshape(-1)
    else:
        group = np.zeros(n, dtype=np.int64)   # rows agreeing so far

    # WHOLE PATIENT BLOCKS, where the driver's signal is BETWEEN
    # patients rather than within them. Confining the permutation
    # INSIDE each patient keeps half the carry and - measured -
    # serves a PATIENT-LEVEL driver at -0.0343, which is exactly
    # what not rearranging at all serves it at. So for that driver
    # the confinement pays the whole token cost and collects half
    # the carry: strictly dominated.
    #
    #     driver   arm              carry    driver rho
    #     patient  within-patient  +0.1870     -0.0343
    #     patient  none            +0.3765     -0.0343
    #     row      within-patient  +0.1496     +0.3541
    #     row      none            +0.3134     +0.0003
    #
    # A BLOCK MOVES A PATIENT'S WHOLE SEQUENCE OF SETS TO ANOTHER
    # PATIENT'S ROWS, IN ORDER, so every consecutive pair survives
    # intact and the carry is preserved EXACTLY rather than
    # approximately - the same device `--impose-correlations`
    # already rests on, where a global reorder took icc 0.83 to
    # 0.12 and a patient-block one preserved it exactly.
    #
    # Blocks are swapped only among patients the swap cannot
    # damage: the same visit COUNT, because a shorter sequence
    # cannot fill a longer patient's rows, and - where the sizes
    # are an identity with another column - the same SIZE SEQUENCE,
    # because a set drawn at one row's count may not land on a row
    # holding a different one. Patients with no partner are left
    # alone, which is a no-op for them and honest.
    _rows_of = None
    if patient is not None and patient_blocks:
        _rows_of, _bkey = block_groups(patient, fixed_sizes, n)

    def _place_blocks(sys_std, x, lam, noise, jit):
        target = lam * sys_std + np.sqrt(1.0 - lam * lam) * noise
        new_perm = perm.copy()
        for _pats in _bkey.values():
            if len(_pats) < 2:
                continue
            _t = np.asarray([float(target[_rows_of[p]].mean())
                             for p in _pats])
            _xk = np.asarray([float((x[perm[_rows_of[p]]]
                                     + jit[_rows_of[p]]).mean())
                              for p in _pats])
            _op = np.asarray(_pats)[np.argsort(_t, kind="stable")]
            _ox = np.asarray(_pats)[np.argsort(_xk, kind="stable")]
            for _a, _b in zip(_op, _ox):
                new_perm[_rows_of[int(_a)]] = perm[_rows_of[int(_b)]]
        return new_perm

    def _place(sys_std, x, lam, noise, jit):
        if _rows_of is not None:
            return _place_blocks(sys_std, x, lam, noise, jit)
        target = lam * sys_std + np.sqrt(1.0 - lam * lam) * noise
        order_rows = np.lexsort((target, group))
        order_sets = np.lexsort((x[perm] + jit, group))
        new_perm = np.empty(n, dtype=np.int64)
        new_perm[order_rows] = perm[order_sets]
        return new_perm

    # WHAT EACH CHILD WAS ASKED FOR AND WHAT IT GOT, so a tier
    # that silently stopped landing is visible from the run's own
    # report rather than from a fixture.
    _asked: Dict[str, Any] = {}
    for _w, _child, sys_std, x, lam, solve_r in jobs:
        # One noise realisation per child, held FIXED through the
        # bisection - bisecting a function that redraws its own noise
        # wanders instead of converging.
        noise = rng.standard_normal(n)
        jit = 1e-9 * rng.standard_normal(n)
        if solve_r is not None:
            ss = float(sys_std.std()) or 1.0
            xs = float(x.std()) or 1.0

            def corr_at(l_):
                xp = x[_place(sys_std, x, l_, noise, jit)]
                return float(np.cov(sys_std, xp)[0, 1]) / (ss * xs)

            lo_l, hi_l = 0.0, 0.999
            for _ in range(12):
                mid = (lo_l + hi_l) / 2.0
                if corr_at(mid) < solve_r:
                    lo_l = mid
                else:
                    hi_l = mid
            solved = (lo_l + hi_l) / 2.0
            # THE BISECTION MUST NOT LEAVE A CHILD WORSE THAN THE
            # PLAIN BLEND WOULD, AND ON THE FOURTH CHILD IT DID.
            # Raising lam makes the earlier placements more
            # deterministic, so the freedom left to a later child
            # shrinks - and measured on a four-token fixture at one
            # seed, one file apart:
            #
            #   token  share   plain     solved    target +0.548
            #     t0    0.17  +0.3745   +0.5493
            #     t1    0.34  +0.3236   +0.5196
            #     t2    0.53  +0.2395   +0.3525
            #     t3    0.75  +0.1273   -0.0219   <- SIGN LOST
            #
            # Three large gains and one pair crossing zero. A
            # generated relationship with the opposite sign to its
            # source is the one verdict this project calls an
            # absolute stop, so trading three fades for one
            # inversion is not a trade to take silently. Both
            # candidates are scored on the SAME fixed noise, so the
            # comparison is exact rather than a draw, and the one
            # closer to the target wins - with a sign that disagrees
            # with the target refused outright, however close its
            # magnitude.
            def _score(l_):
                # A SIGN-WRONG CANDIDATE IS PENALISED, NOT DISCARDED.
                # Returning inf made every wrong-signed option
                # identical - and on the fourth child of the fixture
                # BOTH candidates were negative, because the damage
                # is upstream: tightening the earlier children fixes
                # the groups and leaves the last one no freedom. With
                # a flat inf the comparison then picked arbitrarily.
                # A penalty keeps the ordering, so any correctly
                # signed option still beats every wrong one and the
                # LEAST inverted wrong one is taken when that is all
                # there is.
                got = corr_at(l_)
                bad = ((solve_r > 0 and got < 0)
                       or (solve_r < 0 and got > 0))
                return abs(got - solve_r) + (100.0 if bad else 0.0)

            lam = solved if _score(solved) <= _score(lam) else lam
            _asked[_child] = (round(float(solve_r), 4),
                              round(float(corr_at(lam)), 4),
                              round(float(lam), 4))
        perm = _place(sys_std, x, lam, noise, jit)
        # extend the groups by what this child now shows per ROW
        shown = x[perm]
        _, group = np.unique(
            np.stack([group, (shown * 8).astype(np.int64)]),
            axis=1, return_inverse=True)
    return arr[perm], {"column": cname,
                       "children": [j[1] for j in jobs],
                       "skills": [round(float(j[0]) ** 2, 4)
                                  for j in jobs],
                       # (asked, achieved-in-place, lam) per child
                       "asked": _asked}


def _pin_pass(obj, cols, order):
    """One pin over every eligible column. `obj` is the generation
    dict or the assembled frame - both index by column name."""
    pinned: Dict[str, int] = {}
    for c in order:
        spec = cols.get(c) or {}
        m2 = spec.get("marginal") or {}
        if spec.get("kind") != "numeric" or \
                m2.get("type") != "quantiles":
            continue
        d2 = spec.get("dials") or {}
        if d2.get("shift") not in (None, "n/a", 0, 0.0) or \
                d2.get("scale") not in (None, "n/a", 1, 1.0):
            continue
        vv = m2.get("v") or []
        if len(vv) < 2 or c not in obj:
            continue
        got2, n2 = _pin_to_bounds(obj[c], float(vv[0]),
                                  float(vv[-1]),
                                  bool(m2.get("integral")))
        if n2:
            obj[c] = got2
            pinned[c] = n2
        # INTEGRALITY IS RE-ASSERTED WITH THE BOUNDS. A constraint
        # swap donates values ACROSS columns, and a fractional value
        # from a non-integral partner landed in heart_rate_monitored
        # and mean_arterial_pressure_cuff - both declared whole
        # numbers - a handful of rows each, caught by the invariant
        # pass. The bound alternation pinned what the swaps produced
        # but never re-rounded it; same family, same cure.
        if m2.get("integral"):
            v3 = np.asarray(obj[c], dtype=float)
            ok3 = np.isfinite(v3)
            frac = ok3 & (np.abs(v3 - np.round(v3)) > 1e-9)
            if frac.any():
                # `.copy()` IS LOAD-BEARING: on pandas 3 - the data
                # machine's pandas - asarray over a frame column is a
                # READ-ONLY view and the write raises. FOURTH
                # instance of the class, in the very branch added to
                # fix the swap-fraction defect, caught by the
                # operator because the pandas-3 net was not re-run
                # after the branch was added. The bounds path never
                # hit this only because _pin_to_bounds copies
                # internally.
                v3 = v3.copy()
                v3[frac] = np.round(v3[frac])
                obj[c] = v3
                pinned[c] = pinned.get(c, 0) + int(frac.sum())
    return pinned


def _pin_to_bounds(vals, lo, hi, integral):
    """Bring values past the published bound back inside, in order.

    THE BOUND IS THE k RULE'S PROMISE - the mean of the k most extreme
    patients' own extremes - and three things stepped over it: the
    systematic parent term, which nothing ever pinned for a column
    outside a cycle; the noise added back after it; and integer
    rounding, which turns a draw of 18.21 into 18 against a floor of
    18.2. On the real extract that was five columns publishing what
    the rule said nobody's data would, one of them 25% past.

    NOT A CLAMP. Clamping piles every violator onto the bound and
    moves the center - the exact loss the swap-repair for constraints
    exists to avoid. The violators are the column's extreme ranks, so
    they are SQUEEZED, in rank order, into the headroom between the
    most extreme value already inside and the bound itself. Order is
    preserved exactly, so every relationship measured on ranks is
    untouched; the values move only as far as the promise requires.

    AN INTEGRAL COLUMN'S REAL BOUND IS THE NEAREST WHOLE NUMBER
    INSIDE. A whole-number column cannot publish 22.8, so its ceiling
    is 22 - rounding to 23 first and pinning to 22.8 after would leave
    the violation in place. For the handful of integral violators the
    squeeze collapses onto that whole number; at the counts involved
    (one to eleven values in fifty-five thousand rows) the pile is
    invisible to center and spread, and the count is reported either
    way.

    Returns `(values, n_pinned)`."""
    v = np.asarray(vals, dtype=float).copy()
    ok = np.isfinite(v)
    lo_eff = float(np.ceil(lo)) if integral else float(lo)
    hi_eff = float(np.floor(hi)) if integral else float(hi)
    if hi_eff < lo_eff:
        return v, 0
    n_pinned = 0
    for upper in (True, False):
        bad = ok & ((v > hi_eff) if upper else (v < lo_eff))
        nb = int(bad.sum())
        if not nb:
            continue
        n_pinned += nb
        inside = ok & ~bad & (v <= hi_eff) & (v >= lo_eff)
        if upper:
            base = float(v[inside].max()) if inside.any() else lo_eff
            span = hi_eff - base
            ranks = np.argsort(np.argsort(v[bad]))
            new = (base + span * (ranks + 1.0) / nb if span > 0
                   else np.full(nb, hi_eff))
        else:
            base = float(v[inside].min()) if inside.any() else hi_eff
            span = base - lo_eff
            ranks = np.argsort(np.argsort(v[bad]))
            new = (base - span * (nb - ranks) / nb if span > 0
                   else np.full(nb, lo_eff))
        if integral:
            new = np.clip(np.round(new), lo_eff, hi_eff)
        v[bad] = new
    return v, n_pinned


def _pair_index(counts):
    """Adjacent-visit row pairs - the SAME pairing `pooled_lag1` uses.

    Steadiness is measured on consecutive visits of one patient, so a
    solve that optimised anything else would be tuning against a
    statistic nobody reports."""
    n = int(counts.sum())
    if n < 2:
        return np.array([], dtype=int), np.array([], dtype=int)
    idx = np.arange(n - 1)
    starts = np.cumsum(counts) - counts
    same = ~np.isin(idx + 1, starts)
    return idx[same], idx[same] + 1


def _lag1_of(values, prev_i, cur_i):
    """Pooled uncentered lag-1, or None when there is too little to say."""
    if not len(prev_i):
        return None
    v = np.asarray(values, dtype=float)
    a, b = v[prev_i], v[cur_i]
    ok = np.isfinite(a) & np.isfinite(b)
    if int(ok.sum()) < 30:
        return None
    a, b = a[ok], b[ok]
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _solve_within(target, icc, within, counts, build, seed,
                  prev_i, cur_i):
    """The persistence to INJECT so the output measures back `target`.

    A STATISTIC FED BACK AS A GENERATIVE PARAMETER IS ATTENUATED
    TWICE, and this is the second time that rule has been paid for.
    `persistent_uniform` delivers the published lag-1 in the DRAW, and
    then `_apply_numeric` mixes it with the systematic parent term:

        mean + strength*(curve - curve_mean) + shrink*(draw - mean)

    The parent term carries whatever persistence the PARENTS have,
    which for a set-derived or categorical parent is none, and the
    draw's share is only sqrt(1 - skill). So the column's own
    steadiness is diluted in proportion to how well it is explained.
    Measured on a child asking for 0.70 whose parents have none:

        parent skill   0.00   0.20   0.40   0.60   0.80   0.93
        child lag-1   0.361  0.322  0.272  0.206  0.115  0.035

    On the 800-patient extract this was ten columns short of their
    source steadiness and NOT ONE over - a consistent direction across
    ten columns is a bias, not a draw.

    So the parameter is SOLVED against the output rather than assumed,
    the same shape `_informative_presence` already uses for clustering.
    The trial noise realisation is held FIXED by re-seeding per call:
    bisecting a function that redraws its own noise each time does not
    converge, it wanders.

    Returns (injected, achieved). `injected` is capped at 0.98, and
    when even that falls short the shortfall is REPORTED rather than
    hidden - a column whose parents explain almost all of it cannot be
    given back persistence that its own noise no longer carries."""
    def measure(w):
        u = persistent_uniform(counts, icc, float(w),
                               np.random.RandomState(seed))
        return _lag1_of(build(u), prev_i, cur_i)

    got = measure(within)
    # Already there, or nothing measurable: leave the draw alone. A
    # column with no relationship never enters here, so this is the
    # case where the parents happen to carry the persistence already.
    if got is None or got >= target - 0.01:
        return within, got
    hi_val = measure(CEIL)
    if hi_val is None or hi_val <= target:
        return CEIL, hi_val
    lo, hi = within, CEIL
    for _ in range(12):
        mid = (lo + hi) / 2.0
        m = measure(mid)
        if m is None:
            break
        if m < target:
            lo = mid
        else:
            hi = mid
    mid = (lo + hi) / 2.0
    return mid, measure(mid)


def _grid_density(m, x):
    """Piecewise density implied by a published quantile grid.

    Between two knots the inverse CDF is linear, so the density is
    the quantile step divided by the value step. A zero-width step
    is a POINT MASS and has no finite density - it is handled by
    the caller, which only ever takes a RATIO of two densities and
    can treat the shared mass directly.
    """
    q = np.asarray(m.get("q") or [], dtype=float)
    v = np.asarray(m.get("v") or [], dtype=float)
    if len(q) < 2 or len(q) != len(v):
        return None
    x = np.asarray(x, dtype=float)
    out = np.zeros(len(x), dtype=float)
    for i in range(len(v) - 1):
        lo, hi = v[i], v[i + 1]
        dq = q[i + 1] - q[i]
        if hi > lo:
            sel = (x >= lo) & (x <= hi)
            out[sel] += dq / (hi - lo)
        else:
            # a point mass: all of dq sits on this one value
            out[np.isclose(x, lo)] += dq
    return out


def sign_flips_under(vals, partners, keep_biased, keep_flat,
                    min_rows: int = 30):
    """Partners whose sign REVERSES under the biased mask.

    WHY THIS EXISTS. Choosing which rows a copied column is
    present on by the density ratio of two published grids is what
    lands that column's own marginal - and it makes presence
    depend on the VALUE, so every relationship the column takes
    part in is then measured on a value-biased subset. On the real
    extract at seed 11 that flipped `procedure_quantity` against
    `active_drug_count` from a source +0.497 to a generated
    -0.106: an own-column INVERTED, which this project calls the
    absolute stop and does not treat as a dial at any setting.

    The comparison needs no published correlation. A FLAT mask is
    the unbiased subset, so the question is whether the biased one
    says something with the opposite sign - and both masks are in
    hand here. Returns the partner names that reverse, so the
    caller can refuse and SAY which pair it refused for.
    """
    out = []
    v = np.asarray(vals, dtype=float)
    kb = np.asarray(keep_biased, dtype=bool)
    kf = np.asarray(keep_flat, dtype=bool)
    for name, pv in partners:
        p = np.asarray(pv, dtype=float)
        if len(p) != len(v):
            continue
        ok_b = kb & np.isfinite(v) & np.isfinite(p)
        ok_f = kf & np.isfinite(v) & np.isfinite(p)
        if int(ok_b.sum()) < min_rows or int(ok_f.sum()) < min_rows:
            continue
        rb = _spearman(v[ok_b], p[ok_b])
        rf = _spearman(v[ok_f], p[ok_f])
        if rb is None or rf is None:
            continue
        # A SIGN IS ONLY LOST IF THERE WAS ONE, AND ONLY FOUND IF
        # THERE IS ONE. A pair the unbiased subset barely relates
        # cannot be inverted by anything; and a biased reading of
        # -0.03 against a flat +0.18 is a relationship going
        # ABSENT, not one going the other way. Both sides have to
        # clear the gate's own 0.1 relate floor or this refuses
        # the tier on noise - measured: on the three-arm fixture
        # the raw reading is rb=-0.0288 against rf=+0.1765, and
        # the final output's correlation comes out +0.1614, so
        # screening only the flat side refused a tier that
        # inverted nothing. The real-extract case clears both:
        # source +0.497 against a generated -0.106.
        if abs(rf) < 0.1 or abs(rb) < 0.1:
            continue
        if (rb > 0) != (rf > 0):
            out.append(name)
    return out


def _spearman(a, b):
    if len(a) < 2:
        return None
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    sa, sb = ra.std(), rb.std()
    if sa <= 0 or sb <= 0:
        return None
    return float(((ra - ra.mean()) * (rb - rb.mean())).mean()
                 / (sa * sb))


def copy_presence_p(src_m, dst_m, vals, target_cov):
    """Per-row probability that a COPIED column is present.

    The ratio of the two published densities at the copied value,
    rescaled so the mean is exactly the coverage the blueprint
    published - informative missingness must not move the SHARE of
    rows present, only WHICH ones, which is the rule `_presence_p`
    already states.

    Returns None when either grid is unusable, so the caller falls
    back to the flat draw rather than inventing a mask.
    """
    fs = _grid_density(dst_m, vals)
    fd = _grid_density(src_m, vals)
    if fs is None or fd is None:
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(fd > 0, fs / np.maximum(fd, 1e-12), 0.0)
    r = np.where(np.isfinite(r), r, 0.0)
    if float(r.sum()) <= 0:
        return None
    # SCALE TO THE COVERAGE, then clip, then correct once - the
    # same two-pass shape `_presence_p` uses, and for the same
    # reason: clipping pulls the mean off target.
    p = r * (float(target_cov) * len(r) / float(r.sum()))
    p = np.clip(p, 0.0, 1.0)
    m2 = float(p.mean())
    if m2 > 0:
        p = np.clip(p * (float(target_cov) / m2), 0.0, 1.0)
    return p


def _presence_p(pm, parent_vals, target_cov):
    """Per-row probability that this column is measured.

    Rescaled so the mean is exactly the coverage the blueprint
    published: informative missingness must not move the share of
    rows that are present, only WHICH rows they are. The coverage
    dial keeps meaning what it says."""
    grid, resp = pm.get("grid") or [], pm.get("response") or []
    if not grid or len(grid) != len(resp):
        return None
    r = np.asarray(resp, dtype=float)
    if pm.get("parent_kind") == "categorical":
        table = dict(zip([str(x) for x in grid], r))
        p = np.asarray([table.get(str(v), float(r.mean()))
                        for v in parent_vals], dtype=float)
    else:
        pv = pd.to_numeric(pd.Series(parent_vals),
                           errors="coerce").to_numpy(dtype=float)
        p = np.interp(pv, np.asarray(grid, dtype=float), r,
                      left=r[0], right=r[-1])
        p = np.where(np.isnan(pv), float(r.mean()), p)
    m = float(p.mean())
    if m <= 0:
        return None
    p = np.clip(p * (float(target_cov) / m), 0.0, 1.0)
    # clipping can pull the mean off target; one correction pass is
    # enough at these magnitudes and it is checked in the report
    m2 = float(p.mean())
    if m2 > 0:
        p = np.clip(p * (float(target_cov) / m2), 0.0, 1.0)
    return p


def _informative_presence(pm, parent_vals, counts, cov, clus, rng):
    """Presence that depends on the row, keeping the coverage share
    and the run structure.

    A per-row probability alone would scatter the missing values at
    random and lose the clustering - a panel not drawn last visit is
    unlikely to be drawn now. So the threshold varies by row and the
    UNIFORMS carry the persistence, with the correlation solved so
    the excess measured in the source comes back out. Same shape as
    every other dial here: pick the parameter that reproduces the
    measured statistic, then let the report check it did."""
    p = _presence_p(pm, parent_vals, cov)
    if p is None:
        return None
    if clus <= 0.0:
        return rng.random_sample(len(p)) < p

    def excess(rho):
        u = persistent_uniform(counts, 0.0, rho, rng)
        keep = u < p
        idx = np.arange(len(keep) - 1)
        starts = np.cumsum(counts) - counts
        same = ~np.isin(idx + 1, starts)
        a, b = idx[same], idx[same] + 1
        prev, cur = keep[a], keep[b]
        if prev.sum() < 15 or (~prev).sum() < 15:
            return 0.0
        return float(cur[prev].mean() - cur[~prev].mean())

    lo, hi = 0.0, 0.97
    for _ in range(12):
        mid = (lo + hi) / 2.0
        if excess(mid) < clus:
            lo = mid
        else:
            hi = mid
    u = persistent_uniform(counts, 0.0, (lo + hi) / 2.0, rng)
    return u < p


def _enforce(df: pd.DataFrame, constraints, report=None):
    """Put back the orderings the source never broke.

    REPAIRED BY SWAPPING, not by clamping. Where `a <= b` is violated
    the two values are exchanged, which fixes the row and leaves both
    columns' marginals EXACTLY as they were - the same multiset of
    values, redistributed. Clamping would pile mass on a bound and
    move the very center and spread the rest of this file works to
    get right.

    Off by default. It changes the output, so a run meant to be
    compared against an earlier one should not have it on."""
    fixed = {}
    for con in (constraints or []):
        lhs, rhs = con.get("lhs"), con.get("rhs")
        if lhs not in df.columns or rhs not in df.columns:
            continue
        a = pd.to_numeric(df[lhs], errors="coerce")
        b = pd.to_numeric(df[rhs], errors="coerce")
        if con.get("op") == "==":
            # AN EQUALITY IS COPIED, NOT SWAPPED. Swapping two values
            # that are supposed to match just exchanges the mismatch.
            same = (a.notna() & b.notna()).to_numpy()
            n_bad = int((same & (a != b).to_numpy()).sum())
            if n_bad:
                col = df[rhs].to_numpy().copy()
                col[same] = df[lhs].to_numpy()[same]
                df[rhs] = col
                fixed["{} == {}".format(lhs, rhs)] = n_bad
            continue
        bad = (a.notna() & b.notna() & (a > b)).to_numpy()
        if not bad.any():
            continue
        av, bv = df[lhs].to_numpy().copy(), df[rhs].to_numpy().copy()
        av[bad], bv[bad] = bv[bad], av[bad]
        df[lhs], df[rhs] = av, bv
        fixed["{} <= {}".format(lhs, rhs)] = int(bad.sum())
    if report is not None and fixed:
        report["constraints_repaired"] = fixed
    return df


def generate(blueprint: Dict[str, Any],
             n_patients: Optional[int] = None,
             seed: int = 20260731,
             report: Optional[Dict[str, Any]] = None,
             enforce_constraints: bool = False,
             refine_sweeps: int = 2,
             reorder_dates: bool = True,
             visit_rhythm: Optional[bool] = None,
             carry_date_children: Optional[bool] = None,
             token_carry: Optional[bool] = None,
             carry_guard: Optional[bool] = None,
             enforce_identities: bool = True,
             use_cooccurrence: bool = True,
             # OFF BY DEFAULT, ON FIXTURE EVIDENCE ALONE. Three
             # fixture seeds read signs 4/4 on BOTH arms with the
             # within-0.2 count 1/4 -> 2/4 and the mean absolute
             # error 0.282 -> 0.179 - never worse, every seed. That
             # is not the standard for a default here: this file
             # records a fidelity "gain" that a real-extract control
             # arm later overturned, and the co-occurrence default
             # was earned on three seeds OF THE EXTRACT rather than
             # of a fixture. The paired real arms decide it.
             solve_token_targets: bool = False,
             presence_rerank: Optional[bool] = None,
             revalue_copied: Optional[bool] = None,
             rearrange_copied: Optional[bool] = None,
             impose_correlations: Optional[bool] = None,
             joint_residual: Optional[bool] = None
             ) -> pd.DataFrame:
    """Build a table from a blueprint. Nothing else is consulted."""
    bp = resolve(blueprint)
    # THE PUBLISHED TOKEN STRUCTURE. Absent on every blueprint
    # written before it existed, and an empty list reaches the
    # ordinary independent draw unchanged - an old artifact
    # must still generate, and absent is not a different fact
    # from empty here.
    # ON BY DEFAULT, ON THREE SEEDS OF THE REAL EXTRACT.
    #
    # Paired through the full CLI - same build, same source,
    # same seed, ONE FLAG apart, and the SAME denominator
    # each time so the numbers compare directly:
    #
    #   seed       pairs   direction        close
    #   20260731    125    118 -> 120   102 -> 106  (+4)
    #   11          130    119 -> 121   106 -> 113  (+7)
    #   37          122    115 -> 117    97 -> 102  (+5)
    #
    # Every seed gains, none degrades, and the absolute stop
    # holds at zero own-column inversions on all six arms.
    # Mean close 80.9% to 85.1%. This project reports the
    # RANGE and never a point, and the range here does not
    # cross zero - which is the standard a default has to
    # meet, and which the trajectory flag did not.
    #
    # The first arm read it as a TRADE (close 102 -> 99).
    # That arm carried a LIFT screen; switching the screen
    # to phi - the correlation the grader actually
    # computes - is what turned it over.
    _cooc = (bp.get("token_cooccurrence") or []) \
        if use_cooccurrence else []
    rng = np.random.RandomState(seed)
    cols = bp.get("columns") or {}
    pat = bp.get("patients") or {}
    _res = _order(bp, refine=int(refine_sweeps) > 0)
    # `pair_fidelity_sweep --against` swaps in an `_order` lifted from
    # an older revision, which returns six items; a run under it
    # simply has no routed set relationships.
    if len(_res) == 7:
        (order, parents, dropped, repaired, derived, cyclic,
         set_rels) = _res
    else:
        order, parents, dropped, repaired, derived, cyclic = _res
        set_rels = {}
    marg_draw: Dict[str, Any] = {}
    rel_order: Dict[str, Any] = {}
    # (biased mask, flat mask, copy source) per column the
    # copy-presence tier chose rows for, so the sign question can
    # be asked AFTER every later pass has moved the values.
    cp_pending: Dict[str, Any] = {}
    pp_pending: Dict[str, Any] = {}
    # Patient-level draws, kept so the collapse can be RE-RUN after
    # the refinement sweeps - see below.
    pat_draws: Dict[str, Any] = {}
    # Which rows each column will be MISSING on, collected during the
    # loop and applied only after every relationship has run.
    masks: Dict[str, Any] = {}
    # WHICH PASS DROPS A PUBLISHED CURVE. Off by default: with the
    # flag off this stays None and not one probe runs.
    _trace: Optional[Dict[str, Any]] = {} if TRACE_CURVES else None

    n_pat = int(n_patients or pat.get("target_count")
                or pat.get("count") or 100)
    gid = pat.get("id_column") or "person_id"

    vis = pat.get("visits")
    if vis:
        scale = float(pat.get("target_visits_scale") or 1.0)
        _u = rng.random_sample(n_pat)
        _q = np.asarray(vis["q"], dtype=float)
        _v = np.asarray(vis["v"], dtype=float)
        counts = np.interp(_u, _q, _v)
        # NO TAIL BEND HERE, and that was measured rather than
        # assumed. Numeric columns bend their top segment so it
        # averages the source's own tail mean, and the same treatment
        # was written for group sizes and then removed: `_shape_tail`
        # bends the segment between the 99th percentile and the
        # maximum, which for 400 entities is FOUR of them and for 800
        # is eight - always under the k floor, so the target can
        # never be published and the code never ran. Worse, forcing
        # it on a degenerate count (1,200 entities with one row, one
        # with 1,200) drove the exponent to 119 and pushed every
        # entity to a single row: -27% became -50%.
        #
        # What is left is honest: the bulk is reproduced, the row
        # total falls short by whatever the k bound removed, and the
        # run REPORTS that rather than hiding it.
        counts = np.maximum(1, np.round(counts * scale)).astype(int)
    else:
        counts = np.ones(n_pat, dtype=int)

    pids = np.array(["SYN{:06d}".format(i) for i in range(n_pat)])
    person = np.repeat(pids, counts)
    n_rows = len(person)
    # index of each row's patient, for expanding patient-level draws
    pidx = np.repeat(np.arange(n_pat), counts)
    visit_no = np.concatenate([np.arange(1, c + 1) for c in counts]) \
        if n_pat else np.array([], dtype=int)
    # THE PREVIOUS VISIT OF THE SAME PATIENT, as a row index, or -1
    # for a first visit. Rows are patient-blocked and in visit order
    # by construction, so the previous visit is the previous ROW as
    # long as it belongs to the same patient - the same fact the lag
    # parents already rest on, which is why no new machinery is
    # needed to find it. A first visit genuinely has no previous
    # value, and -1 says so rather than silently wrapping to the
    # patient before.
    _carry_run = (token_carry if token_carry is not None
                  else TOKEN_CARRY)
    prev_row = np.full(n_rows, -1, dtype=np.int64)
    if n_rows > 1:
        _same = pidx[1:] == pidx[:-1]
        prev_row[1:][_same] = np.arange(n_rows - 1)[_same]

    # Set columns whose SIZE the blueprint declares equal to a real
    # column - those sets are drawn at that column's row value.
    size_partners = _size_partners(bp)
    # Read ONCE from the contract rather than per column: the answer
    # is a property of the blueprint, and recomputing it per column
    # is how two reads of one artifact come to disagree.
    _guard_run = (carry_guard if carry_guard is not None
                  else CARRY_GUARD)
    _foreign_tok = (foreign_count_tokens(bp) if _guard_run else {})
    if report is not None:
        report["carry_guard"] = bool(_guard_run)
    # Plain columns the constraints declare EQUAL - the rhs is copied
    # from the lhs outright.
    copy_mismatch: Dict[str, Any] = {}
    copy_from = _copy_partners(bp, mismatched=copy_mismatch)

    # Adjacent-visit pairs, built once: the persistence solve
    # measures on exactly the pairing the fidelity report does.
    prev_i, cur_i = _pair_index(counts) if n_rows else (None, None)

    out: Dict[str, Any] = {}
    for c in order:
        spec = cols[c]
        m = spec.get("marginal") or {}
        numeric = spec.get("kind") == "numeric"
        per_patient = spec.get("level") == "patient"
        n_draw = n_pat if per_patient else n_rows

        # DERIVED, NOT DRAWN. The indicator is a fact about the set
        # that was already generated, so drawing it from its own
        # marginal would let a row say it contains a token that its
        # own `conditions` string does not - the two halves
        # disagreeing about the column's contents, which is the whole
        # defect this path exists to close.
        if c in derived and derived[c] in out:
            src = pd.Series(out[derived[c]])
            sep = ((cols[derived[c]].get("marginal") or {})
                   .get("separator") or ";")
            if c.endswith(_sets.SIZE):
                out[c] = _sets.sizes_of(src, sep).to_numpy(dtype=float)
            else:
                tok = c.split(_sets.HAS, 1)[1]
                out[c] = _sets.has_token(src, sep, tok).to_numpy(
                    dtype=float)
            continue

        if (m or {}).get("type") == "suppressed":
            # Too few patients to publish a distribution without
            # describing them. The column is emitted empty rather than
            # invented, and the blueprint says why.
            out[c] = np.array([None] * n_rows, dtype=object)
            continue
        icc = float(spec.get("target_icc") or 0.0)
        within = float(spec.get("target_within") or 0.0)
        stick = float(spec.get("target_stickiness") or 0.0)
        # Read BEFORE the draw now: whether this column has parents
        # decides whether its persistence needs solving, and the
        # solve has to happen before the uniforms are drawn.
        rels = parents.get(c) or []
        # AN IDENTICAL COLUMN IS COPIED, NOT MODELED. Its own
        # marginal, persistence and relationships are all
        # restatements of the partner's; drawing any of them
        # independently is how the identity broke on 78.6% of rows
        # before the constraint repair papered over what it could.
        _cp = copy_from.get(c)
        if _cp is not None and _cp in out and not per_patient:
            arr_cp = np.asarray(out[_cp]).copy()
            out[c] = arr_cp
            if report is not None:
                report.setdefault("copied_identities", []).append(
                    {"column": c, "from": _cp})
            cov = spec.get("target_coverage")
            if cov is not None and float(cov) < 1.0:
                clus = float(spec.get(
                    "target_missing_clustering") or 0.0)
                keep = None
                # THE COLUMN'S OWN PUBLISHED PRESENCE MODEL FIRST,
                # where it has one and its parent is drawn. This
                # is the source's measured rule rather than a
                # reconstruction from two grids.
                if COPY_PRESENCE_MODEL:
                    _pmc = spec.get("presence")
                    if (_pmc and not per_patient
                            and _pmc.get("parent") in out):
                        keep = _informative_presence(
                            _pmc, out[_pmc["parent"]], counts,
                            float(cov), clus, rng)
                        if keep is not None and report is not None:
                            report.setdefault(
                                "copy_presence_model_used",
                                []).append(
                                    {"column": c, "from": _cp,
                                     "parent": _pmc["parent"]})
                # WHICH ROWS, chosen from the two published grids.
                # A copied column is equal to its source wherever
                # it is present, so its own published marginal IS
                # the source's restricted to those rows - and a
                # FLAT mask reproduces the source's distribution
                # instead of its own. Choosing the rows by the
                # density ratio keeps the identity AND lands the
                # marginal, where refusing the copy keeps one at
                # the cost of the other.
                if keep is None and COPY_PRESENCE_FROM_SOURCE:
                    _sm = ((cols.get(_cp) or {}).get("marginal")
                           or {})
                    if (m.get("type") == "quantiles"
                            and _sm.get("type") == "quantiles"):
                        _p = copy_presence_p(
                            _sm, m, np.asarray(arr_cp, dtype=float),
                            float(cov))
                        if _p is not None:
                            _kb = rng.random_sample(len(_p)) < _p
                            # REFUSE WHERE IT WOULD INVERT. The
                            # bias that lands the marginal also
                            # makes presence depend on the value,
                            # and a relationship measured on that
                            # subset can come out with the
                            # opposite sign. A flat mask is the
                            # unbiased comparison and it is one
                            # draw away.
                            _kf = (rng.random_sample(len(_p))
                                   < float(cov))
                            _pt = []
                            for _r in (parents.get(c) or []):
                                for _pn in (_r.get("parents") or []):
                                    if _pn in out and _pn != c:
                                        _pt.append(
                                            (_pn, np.asarray(
                                                out[_pn],
                                                dtype=float)))
                            # REPORTED, NOT ACTED ON - and that
                            # distinction is measured rather than
                            # chosen. The reading here is on the
                            # COPIED VALUES at copy time, and the
                            # pin pass, the constraint repair and
                            # the refinement sweep all move them
                            # afterwards, so it is a PREDICTION of
                            # the final sign and not the sign. On
                            # two fixtures it predicted an
                            # inversion that did not happen: the
                            # written output read +0.1614 and
                            # +0.0881 against flat arms of +0.1765
                            # and +0.1211 - weakened, never
                            # reversed. A guard that fires where
                            # nothing inverts would silently
                            # remove the tier's whole benefit
                            # while an operator believed it was
                            # on, which is worse than no guard.
                            #
                            # So it WARNS. The real-extract case
                            # it was built for is louder than
                            # either fixture - source +0.497
                            # against a generated -0.106 - and an
                            # operator who turns this tier on is
                            # told which pair to read on the gate.
                            # Refusing properly means checking the
                            # FINAL values and redrawing the mask,
                            # which is a different change.
                            _bad = sign_flips_under(
                                arr_cp, _pt, _kb, _kf)
                            keep = _kb
                            # THE DECISION IS MADE LATER, ON THE
                            # FINAL VALUES. The reading here is on
                            # the copied values at copy time, and
                            # the pin pass, the constraint repair
                            # and the refinement sweep all move
                            # them - so this is a prediction, and
                            # it predicted an inversion that did
                            # not happen on two fixtures. Both
                            # masks are kept so the same question
                            # can be asked where the answer is
                            # knowable.
                            cp_pending[c] = (_kb, _kf, _cp)
                            if report is not None:
                                report.setdefault(
                                    "copy_presence_modeled",
                                    []).append(
                                        {"column": c, "from": _cp})
                                if _bad:
                                    report.setdefault(
                                        "copy_presence_warned",
                                        []).append(
                                            {"column": c,
                                             "from": _cp,
                                             "may_invert": _bad})
                # THE PARENT-VARYING TIER IS DEFERRED, because
                # the parent may not exist yet.
                #
                # The first cut decided here and silently did
                # nothing: on a fixture at the extract's own
                # coordinates the generation order came out
                # `cnt, qty, span`, so the parent `span` was drawn
                # AFTER the copy and `_pn not in out` skipped
                # every time. Both arms then produced byte-identical
                # output, which is this file's own two-arms-are-one
                # alarm. The pair is CYCLIC - the contract carries
                # `qty <- span` and `span <- qty` - so the order is
                # decided by the trim and cannot be relied on.
                #
                # Recording the request and resolving it where the
                # masks are already re-examined is the same shape
                # the density-ratio tier uses, and for the same
                # reason: the decision needs final values.
                if keep is None and COPY_PRESENCE_PARENT:
                    _enr = (spec.get("presence_enrichment") or {})
                    if _enr:
                        pp_pending[c] = (float(cov), _enr, _cp)
                if keep is not None:
                    pass
                elif clus <= 0.0:
                    keep = rng.random_sample(len(arr_cp)) < float(cov)
                else:
                    keep = clustered_presence(counts, float(cov),
                                              clus, rng)
                masks[c] = np.asarray(keep, dtype=bool)
            continue
        if numeric:
            if per_patient or (icc <= 0.0 and within <= 0.0):
                u = rng.random_sample(n_draw)
            else:
                # THE PUBLISHED PERSISTENCE IS A TARGET FOR THE
                # OUTPUT, NOT A SETTING FOR THE DRAW. With parents,
                # the systematic term dilutes it - so solve for what
                # to inject, then let the report check it arrived.
                inject = within
                if rels and prev_i is not None and len(prev_i):
                    tgt = icc + (1.0 - icc) * within

                    def build(uu, _c=c, _spec=spec, _m=m, _rels=rels):
                        b = _draw_numeric(_m, uu)
                        return np.asarray(
                            _apply_numeric(_c, _spec, _m, b, _rels,
                                           out, masks, pidx),
                            dtype=float)

                    inject, got = _solve_within(
                        tgt, icc, within, counts, build,
                        (seed + zlib.crc32(c.encode("utf-8")))
                        % (2 ** 31), prev_i, cur_i)
                    if report is not None and inject != within:
                        report.setdefault("persistence_solved",
                                          []).append(
                            {"column": c,
                             "requested_lag1": round(tgt, 4),
                             "injected_within": round(inject, 4),
                             "achieved_lag1": (None if got is None
                                               else round(got, 4)),
                             "capped": inject >= CEIL})
                # a patient level plus visit-to-visit drift, carried
                # as correlated uniforms so the marginal is untouched
                u = persistent_uniform(counts, icc, inject, rng)
            base = _draw_numeric(m, u)
        elif (not per_patient) and stick > 0.0 and \
                (m.get("levels") or []):
            # THE SAME VOCABULARY THE PLAIN DRAW USES. Reading
            # `m["levels"]` here directly is what left `note` at
            # 100% `__other__` while `code` generated correctly.
            lv, pr = effective_levels(m)
            base = sticky_pick(counts, lv, pr, stick, rng)
        elif m.get("type") == "list":
            # A SET WHOSE SIZE IS DECLARED EQUAL TO ANOTHER COLUMN
            # draws each row's set AT that row's value of it. The
            # identity `active_drug_count == active_drugs__n` holds
            # on every source row and generation broke it on 70.4%,
            # because the two were drawn independently - and the `==`
            # repair only patched the scaffolding column, which is
            # dropped before the file is written.
            # WHAT THIS COLUMN CARRIES ACROSS A VISIT. The
            # blueprint publishes the EXCESS over the coincidence
            # floor - the share of a visit's tokens that recur at
            # the same patient's next visit BEYOND what independent
            # draws already give - and that excess is what the draw
            # is asked for. Asking for the raw recurrence would
            # double-count the coincidence the vocabulary produces
            # on its own.
            _cq = 0.0
            if _carry_run and not per_patient \
                    and len(prev_row) == n_draw:
                _ce = (m.get("carry") or {}).get("excess")
                if _ce is not None and float(_ce) > 0.0:
                    _cq = min(1.0, float(_ce))
            _cprev = prev_row if _cq > 0.0 else None
            # REFUSE THE CARRY ON A TOKEN WHOSE PUBLISHED PARENT IS
            # ANOTHER COLUMN'S SIZE. The per-pair arm measured three
            # inversions on the real extract and every one is that
            # shape; see `foreign_count_tokens` for the table and for
            # the three candidates already refuted.
            _cskip = None
            if _cq > 0.0:
                _bad = _foreign_tok.get(c) or set()
                if _bad:
                    _names = [t.get("value") for t
                              in (m.get("tokens") or [])]
                    _cskip = {i for i, nm in enumerate(_names)
                              if nm in _bad}
                    if _cskip and report is not None:
                        report.setdefault(
                            "token_carry_refused", []).append(
                            {"column": c,
                             "tokens": sorted(
                                 nm for nm in _names if nm in _bad),
                             "why": "published parent is another "
                                    "column's size"})
            if _cq > 0.0 and report is not None:
                report.setdefault("token_carry_asked", []).append(
                    {"column": c, "asked": round(_cq, 6)})
            sized = None
            partner = size_partners.get(c)
            if partner and partner in out and not per_patient:
                pv = pd.to_numeric(pd.Series(out[partner]),
                                   errors="coerce")
                sized = [None if not np.isfinite(x) else x
                         for x in pv.to_numpy(dtype=float)]
                base = _draw_list_sized(
                    m, sized, rng, cooc=_cooc, col=c,
                    ctx_fn=_cooc_ctx(_cooc, c, m, out, bp),
                    prev=_cprev, carry_p=_cq, carry_skip=_cskip)
                if report is not None:
                    report.setdefault("set_size_identity",
                                      []).append(
                        {"column": c, "partner": partner})
            else:
                base = _draw_list(
                    m, n_draw, rng, cooc=_cooc, col=c,
                    ctx_fn=_cooc_ctx(_cooc, c, m, out, bp),
                    prev=_cprev, carry_p=_cq, carry_skip=_cskip)
            # TOKENS LAND WHERE THEIR PARENTS SAY. Relationships whose
            # child is a derived indicator were dropped for weeks -
            # the whole worst-pairs list on the real extract - and are
            # now routed here: the sets already drawn are rearranged
            # among rows, so the indicators derived from them carry
            # the dependence and the marginal cannot move.
            routed = set_rels.get(c) or []
            if routed and not per_patient:
                base, _note = _informative_sets(
                    c, m, base, routed, out, rng, masks,
                    fixed_sizes=(None if sized is None else
                                 [0 if x is None else int(round(x))
                                  for x in sized]),
                    solve_token_targets=solve_token_targets,
                    patient=(pidx if _cprev is not None else None),
                    patient_blocks=_cprev is not None)
                if _note is not None and report is not None:
                    report.setdefault("sets_informed",
                                      []).append(_note)
        else:
            base = _draw_categorical(m, n_draw, rng)
        # Keep the per-PATIENT draw: if this column is also a child,
        # the relationship has to be put back at the patient's level
        # rather than the visit's, and that needs the pre-expansion
        # values to re-rank onto.
        pat_draw = np.asarray(base).copy() if per_patient else None
        if per_patient:
            base = base[pidx]
            if pat_draw is not None:
                pat_draws[c] = pat_draw

        if numeric:
            # The MARGINAL draw, before any relationship touched it.
            # A refinement pass rebuilds from this, never from the
            # column's own previous output - iterating on your own
            # output is how a sweep runs away.
            marg_draw[c] = np.asarray(base, dtype=float).copy()
            # AND THE POOL CARRIES THE POINT MASS TOO. Without
            # this the correction above is made and then thrown
            # away: the cyclic sweep re-ranks onto this pool,
            # and a bare inverse-CDF draw interpolates straight
            # across a published zero mass.
            if POINT_MASS_IN_POOL:
                marg_draw[c] = _point_mass(marg_draw[c], m)
        if rels and len(base):
            if numeric:
                _pre = np.asarray(base, dtype=float).copy()
                base = _apply_numeric(c, spec, m, base, rels,
                                      out, masks, pidx)
                # EVERY NUMERIC CHILD IS RE-RANKED ONTO ITS OWN
                # MARGINAL DRAW - the device the cyclic refinement
                # has always used, now for the acyclic children too.
                # Breaking the identity island turned columns that
                # were ROOTS into children, and the child path's
                # mean + curve + sqrt(1-skill)*noise under-delivers
                # spread on heavy-tailed counts: active_drug_count
                # came out at 36% of its source spread with 1%
                # beyond the bound - not privacy - the shrunken
                # count fed the size identity, the sets compressed,
                # and every cross-set token pair died with them
                # (sodium chloride ~ Flush 0.88 -> 0.15).
                #
                # The re-rank keeps the ORDER the relationships
                # produced and takes the VALUES the marginal drew:
                # spread and center exact by construction, every
                # rank-based association untouched, and the k bound
                # respected because the marginal draw respects it.
                arr_rr = np.asarray(base, dtype=float)
                # THE ORDER THE RELATIONSHIP PRODUCED, kept before
                # the re-rank replaces it with the marginal's own
                # values. On a column with a point mass those are
                # mostly TIES, and a later pass re-ranking on them
                # must break the ties arbitrarily - which costs
                # exactly the association the relationship just
                # put in. This array has the ordering and no ties.
                rel_order[c] = arr_rr.copy()
                ok_rr = np.isfinite(arr_rr) & np.isfinite(_pre)
                # A CYCLIC column is the refinement's to re-rank -
                # it re-ranks onto the marginal draw after the
                # trimmed parents return. Re-ranking here TOO meant
                # two re-ranks onto two different pools, and the
                # sweeps went from tightening the ring's uniformity
                # to loosening it (pair spread 0.136 -> 0.188).
                if c not in cyclic and int(ok_rr.sum()) > 2:
                    pool_rr = np.sort(_pre[ok_rr])
                    idx_rr = np.argsort(np.argsort(arr_rr[ok_rr]))
                    arr_rr = arr_rr.copy()
                    arr_rr[ok_rr] = pool_rr[idx_rr]
                    base = arr_rr
            else:
                base = _apply_categorical(c, spec, m, base, rels,
                                          out, rng, masks)
            # A FACT ABOUT THE PERSON MUST NOT CHANGE BETWEEN THEIR
            # VISITS. The draw is per patient and correct; expanding
            # it to rows and THEN applying a relationship puts
            # visit-to-visit variation straight back into it, and
            # every parent varies by visit. Measured on a
            # patient-level child: constant on 100% of patients
            # without a relationship and 0% with one, four seeds.
            #
            # On the extract that is `year_of_birth`, which is a child
            # at 100% - so the file holds patients whose birth year
            # changes between their own visits. The report could not
            # say so either: `icc1` returns 0.0 when within-patient
            # variance is ZERO, which is perfect clustering reported
            # as none, and it read `icc_source 0.0` beside
            # `lag1_source 0.98` for that column.
            #
            # Collapsed to the patient by RE-RANKING onto the
            # patient-level draw, the same device the refinement
            # sweeps use: the person's rank comes from their parents,
            # the values are the ones the marginal already produced,
            # so the marginal cannot drift and the column is constant
            # by construction.
            if per_patient and pat_draw is not None and n_pat:
                base = _collapse_to_patient(base, pat_draw, pidx,
                                            n_pat, numeric)
                if report is not None:
                    report.setdefault("patient_level_collapsed",
                                      []).append(c)

        if numeric:
            # SCALE ABOUT THE CENTER, THEN SHIFT. The two dials sit
            # beside a measured center and a measured spread, so each
            # must move only its own one.
            #
            # `(x + shift) * scale` made them fight: the shift came
            # out multiplied by the scale, and the scale dragged the
            # mean along with it. Asking for shift 12 and scale 1.5 on
            # a column centered at 34.8 moved the center by 35.8, and
            # the smoke checks passed throughout because each set ONE
            # dial and neither asserted that a spread dial leaves the
            # center alone.
            sh = float(spec.get("target_shift") or 0.0)
            sc = float(spec.get("target_scale") or 1.0)
            if sh or sc != 1.0:
                arr = np.asarray(base, dtype=float)
                # The published center, not this draw's mean: the
                # draw's own mean carries sampling noise, so tuning
                # about it would make the dial's effect depend on the
                # seed.
                mid = float(m.get("mean", 0.0))
                base = (arr - mid) * sc + mid + sh
                # AND THE REFINEMENT POOL GETS THE SAME MOVE,
                # or the dial is discarded on every CYCLIC
                # column.
                #
                # A sweep re-ranks a cyclic column onto the
                # multiset the MARGINAL drew - that is what
                # makes it safe, because a permutation cannot
                # move a marginal or run away. The pool is
                # captured before the relationship and so
                # before this block, so it held the UNDIALED
                # values: the sweep took the relationship's
                # order and the marginal's unshifted values,
                # and the dial vanished with no error.
                # Measured on a fixture with a control column
                # in the same run - a column with no parents
                # moved +25.000 on an ask of +25 while a
                # cyclic child moved 0.000, and the same child
                # moved +25.000 at refine_sweeps=0, which is
                # what named the sweep rather than the
                # relationship.
                #
                # Moving the pool keeps the property the
                # re-rank rests on: it is still the exact
                # multiset the marginal produced, shifted and
                # scaled as a whole, so the sweep still cannot
                # drift or diverge - the dial moved the
                # marginal, which is what a marginal dial is.
                if c in marg_draw:
                    marg_draw[c] = ((marg_draw[c] - mid) * sc
                                    + mid + sh)
            else:
                base = np.asarray(base, dtype=float)
            if m.get("integral"):
                # A PLAIN .5 ROUND HERE, and that was measured
                # rather than assumed. Routing this through
                # `_to_integers` - the mean-informed cut the marginal
                # path uses - was built and reverted: on a
                # relationship child the values arrive from a curve
                # plus roughly symmetric noise, so plain rounding
                # already matches the published mean and the
                # bisection lands at exactly 0.5. Both arms came out
                # identical on every case tried, including a
                # mostly-zero count and a skewed one.
                #
                # What IS wrong here is not the cut. See
                # `zero_share` below: a continuous model cannot
                # reproduce a POINT MASS, so a zero-inflated count
                # keeps its mean and loses its zero share.
                base = np.round(base)
                # PUT THE POINT MASS BACK, BY RANK.
                #
                # The zeros are given to the LOWEST-predicted rows,
                # so the relationship the curve found is preserved -
                # the same device the refinement sweeps use. Taking
                # the values the draw already produced and changing
                # only which rows are zero means the column cannot
                # drift somewhere else while this is fixed.
                # THE FLOOR IS NOT ALWAYS ZERO. `zero_share` is
                # the special case of this where the published low
                # bound happens to be 0; a count whose mode is its
                # own minimum needs the same device aimed at that
                # value instead.
                if len(base):
                    base = _point_mass(base, m)

        cov = spec.get("target_coverage")
        if cov is not None and float(cov) < 1.0:
            clus = float(spec.get("target_missing_clustering") or 0.0)
            # WHETHER A COLUMN IS MEASURED CAN DEPEND ON THE ROW.
            # Only when the parent has already been drawn - the order
            # is fixed by the relationship graph and is not rearranged
            # for this. Otherwise the flat path below, unchanged.
            pm = spec.get("presence")
            keep = None
            if pm and not per_patient and pm.get("parent") in out:
                keep = _informative_presence(
                    pm, out[pm["parent"]], counts, float(cov), clus,
                    rng)
                if keep is not None and report is not None:
                    report.setdefault("presence_modeled", []).append(
                        {"column": c, "parent": pm["parent"],
                         "spread": pm.get("spread")})
            if keep is not None:
                pass
            elif per_patient or clus <= 0.0:
                keep = rng.random_sample(len(base)) < float(cov)
            else:
                # A two-state chain whose stationary share is exactly
                # the coverage, so runs of missing visits appear
                # without the overall share moving.
                keep = clustered_presence(counts, float(cov), clus,
                                          rng)
            # HELD BACK, NOT APPLIED YET. See the block after the
            # loop: a relationship must be able to read its parent's
            # value on every row, including the rows where that value
            # will not be published.
            masks[c] = np.asarray(keep, dtype=bool)
        out[c] = np.asarray(base, dtype=object) \
            if not numeric else np.asarray(base, dtype=float)

    # A DATE GOES BACK OUT AS A DATE, AND NOT ONE STEP SOONER.
    #
    # It is generated as days since an epoch, which is what lets it
    # carry a curve and take part in `end - start`; handing the
    # operator that number would be a different way of destroying the
    # column. But this runs AFTER the whole loop, because `out` is
    # also where a child reads its parents. Formatting a date inside
    # the loop left every later child reading text: `_curve_delta`
    # coerces a parent to numeric, text becomes NaN, NaN falls back to
    # the curve's center, and the relationship applies exactly nothing
    # while every column still looks right. A silent no-op is worse
    # than a crash.
    _curve_trace(out, bp, "after-draw", _trace)
    # ---- PUT THE CUT EDGES BACK ---------------------------------
    #
    # A cycle cannot be ORDERED, but it does not have to be. The first
    # pass needs an order to get any values at all; once every column
    # holds one, the trimmed parents can be applied without one.
    #
    # RE-RANKED ONTO THE COLUMN'S OWN MARGINAL DRAW after each sweep,
    # and that is what makes this safe rather than clever. The
    # systematic term adds parent effects, so on a ring each sweep
    # feeds its own output back in and the values would run away -
    # measured, they do. Re-ranking keeps the exact multiset the
    # marginal produced and changes only the ARRANGEMENT, which is
    # where the structure lives. The marginal therefore cannot drift
    # by construction, and the sweep cannot diverge.
    #
    # It is the same principle the TableSpec correlations already use:
    # imposed by reordering drawn values, so declared marginals
    # survive exactly.
    n_ref = 0
    # CYCLIC COLUMNS THE SWEEP COULD NOT REFINE. Its guard
    # needs EVERY parent of some record to be in `out`, and a
    # blueprint can name a parent the engine never modelled -
    # the token cap publishes more indicators than it draws.
    # Such a column gets no re-rank from the sweep and none
    # from the acyclic path either, which skips it for being
    # cyclic, so its marginal is whatever curve plus noise
    # produced. Measured on a ring fixture: share on the mode
    # 0.6479 with the parent available and 0.0000 without,
    # against a grid that says 0.6238.
    unrefined: set = set()
    # PER COLUMN, WITH A REASON. `refinements_applied` is a
    # count, and a count cannot answer a question about
    # WHICH - this file records that lesson for a dropped-edge
    # report and for a twelve-pair difference guessed at four
    # times before anybody looked at the names.
    ref_skip: Dict[str, str] = {}
    ref_done: set = set()
    # THE RESIDUAL A CYCLE LEAVES BEHIND, drawn once for every
    # cyclic numeric column at once.
    #
    # The sweep below orders each cyclic column by
    # `mean + systematic + shrink * noise`, and `noise` is that
    # column's own INDEPENDENT marginal draw. On a ring the trim
    # has already removed edges, so the dependence those edges
    # carried has nowhere left to live and is discarded rather
    # than weakened. A joint draw of the PUBLISHED rank structure
    # gives it somewhere: the residual is permuted to follow the
    # field, which leaves its multiset - and so the shrink factor
    # it was measured against, and so the marginal - untouched.
    _jr_on = bool(joint_residual if joint_residual is not None
                  else JOINT_RESIDUAL)
    _jfield = None
    if _jr_on and cyclic:
        _jcols = [c for c in order
                  if c in cyclic and c in marg_draw
                  and (cols.get(c) or {}).get("kind") == "numeric"]
        if len(_jcols) >= 2:
            from synthkit import joint as _JOINT
            _jicc = [float(((cols.get(c) or {}).get("dynamics") or {})
                           .get("icc") or 0.0) for c in _jcols]
            _jfield = dict(zip(_jcols, _JOINT.residual_field(
                _jcols, _JOINT.target_matrix(bp, _jcols),
                counts, _jicc, seed + 991, report).T))
        elif report is not None:
            # ABSENT IS NOT ZERO. Fewer than two cyclic numeric
            # columns means there is no joint to draw, which is a
            # different fact from a draw that found no structure.
            report["joint_residual"] = {
                "columns": _jcols, "note": "fewer than two cyclic "
                "numeric columns, so there is no joint to draw"}

    if cyclic and refine_sweeps > 0:
        for _sweep in range(int(refine_sweeps)):
            for c in order:
                rels = cyclic.get(c)
                if not rels:
                    continue
                if c not in marg_draw:
                    # THREE REASONS WEAR THE SAME SYMPTOM and only
                    # one of them is a fault. The sweep keeps a
                    # marginal draw for NUMERIC columns only, so a
                    # cyclic categorical always lands here by
                    # design; a COPIED column has no draw of its
                    # own because it is never drawn; anything else
                    # is unexplained. Reported as one sentence,
                    # `gender` read like a defect beside
                    # `procedure_quantity` and is not one.
                    if (cols.get(c) or {}).get("kind") != "numeric":
                        ref_skip[c] = (
                            "not numeric - the sweep refines "
                            "numeric columns only, BY DESIGN")
                    elif c in copy_from:
                        ref_skip[c] = (
                            "COPIED from {} by an `==` constraint, "
                            "so it is never drawn and has no "
                            "marginal of its own to re-rank onto"
                            .format(copy_from[c]))
                    else:
                        ref_skip[c] = "no marginal draw was kept for it"
                    continue
                spec = cols[c]
                m = spec.get("marginal") or {}
                usable = [r for r in rels
                          if all(p in out for p in r["parents"])]
                if not usable:
                    unrefined.add(c)
                    ref_skip[c] = (
                        "no record has all its parents drawn - "
                        "parents: " + "; ".join(
                            ",".join(r["parents"]) for r in rels[:3]))
                    continue
                draw = marg_draw[c]
                # THE RESIDUAL FOLLOWS THE JOINT FIELD. A
                # PERMUTATION of the column's own draw, so the
                # multiset `shrink` was measured against is
                # unchanged and the pool the sweep places below is
                # unchanged - `pool` is `np.sort(draw[ok])`, which
                # a permutation cannot move. Only which row gets
                # which residual changes.
                # THE RESIDUAL FOLLOWS THE JOINT FIELD, which is a
                # PERMUTATION of the column's own draw - `pool`
                # below is `np.sort(draw[ok])`, and a permutation
                # cannot move that, so the published marginal is
                # safe by construction. Only which row gets which
                # residual changes.
                #
                # BLENDING THE ORDERING SCORE INSTEAD WAS BUILT AND
                # REFUTED. Mixing the joint field into the score the
                # sweep sorts has leverage wherever the curve
                # dominates - which sounded like the fix, since a
                # ring member's published skill is 0.91 and its
                # residual carries under a third of the order.
                # Measured on an extract-shaped fixture with a
                # planted ring of eight, weights 0 / .25 / .5 /
                # .75 / 1, planted curves inside the 0.35 sd bar:
                #
                #   weight   all   ring in-bar   ring median
                #     0      24/34    13/16         0.210
                #     0.25   18/34     6/16         0.434
                #     1.0    11/34     0/16         1.151
                #
                # It destroys the thing it was aimed at. The field
                # is a FREE-STANDING draw, not one conditioned on
                # what the neighbours actually hold, so ordering a
                # column by it fights the systematic term rather
                # than completing it. A copula wins the ring
                # because every column comes FROM the field; here
                # the values come from the curve and only the order
                # would come from the field, and the two disagree.
                # Permuting the residual leaves the curve its full
                # say and is net positive; the blend is not.
                _ord_draw = draw
                if _jfield is not None and c in _jfield:
                    from synthkit import joint as _JOINT
                    _ord_draw = _JOINT.reorder_to(draw, _jfield[c])
                got = _apply_numeric(c, spec, m, _ord_draw, usable,
                                     out, masks, pidx)

                got = np.asarray(got, dtype=float)
                # A REFINED ROW MUST STILL BE A ROW THE COLUMN WAS
                # MEASURED ON. `draw` is the marginal draw taken
                # BEFORE the presence mask, so `got` is finite
                # everywhere - refining on that wrote a value into
                # every missing row and the column came back present
                # on all of them. Measured on a ring with a column at
                # coverage 0.20: 0.207 without sweeps, 1.000 with one,
                # every seed, and the acyclic control unmoved. On the
                # real 800-patient extract it read as lab columns
                # "present on +89% of rows against the source" - a
                # source coverage near 11% against a generated 1.000.
                # RE-RANK AMONG THE ROWS THAT WILL SURVIVE.
                #
                # Two things want opposite orderings here and both are
                # right. A relationship must be APPLIED against
                # complete values, or a child gets nothing from a
                # parent that happens not to be measured on its row.
                # But the refinement sweep imposes an ORDER, and an
                # order spread across every row is diluted by whatever
                # fraction is then discarded - on a lab panel at 13%
                # coverage, measured on the sweep's own fixture:
                #
                #   source +0.471   re-ranked on kept rows   +0.630
                #                   re-ranked on all rows    +0.242
                #
                # So the mask is still applied LAST, and the refinement
                # is told which rows are going to be blanked so it can
                # order the ones that are not. `held` covers a value
                # that is already absent for some other reason; the
                # pending mask covers one that is about to be.
                held = np.isfinite(np.asarray(out[c], dtype=float))
                pending = masks.get(c)
                if pending is not None and len(pending) == len(held):
                    held = held & pending
                ok = np.isfinite(got) & held
                if int(ok.sum()) < 2:
                    unrefined.add(c)
                    ref_skip[c] = (
                        "fewer than two rows survive finite and "
                        "present, so there is nothing to order")
                    continue
                # rank of each row within the refined values, then the
                # marginal's own sorted values placed at those ranks
                idx = np.argsort(np.argsort(got[ok]))
                pool = np.sort(draw[ok])
                fixed_vals = np.array(out[c], dtype=float).copy()
                fixed_vals[ok] = pool[idx]
                out[c] = fixed_vals
                ref_done.add(c)
                n_ref += 1

        # A FINAL SYNCHRONIZED PASS: every cyclic column computed
        # from the SAME frozen snapshot, then all committed at
        # once. The in-place sweeps are Gauss-Seidel - the
        # last-refined column sees every neighbour's final values
        # while the first goes stale underneath later updates, a
        # privilege handed out by order position, which is a seed
        # accident. Alternating the direction (measured first) made
        # it WORSE - flips 2/5 -> 3/5, drift 20 -> 27 points - so
        # the bias is total, not directional, and the cure is
        # simultaneity, not turn-taking. Cyclic children only:
        # acyclic blueprints never reach this line, so their
        # bit-identity is untouched.
        snap = {k: v for k, v in out.items()}
        staged = {}
        for c in order:
            rels = cyclic.get(c)
            if not rels or c not in marg_draw:
                continue
            spec = cols[c]
            m = spec.get("marginal") or {}
            usable = [r for r in rels
                      if all(p in snap for p in r["parents"])]
            if not usable:
                continue
            draw = marg_draw[c]
            got = np.asarray(_apply_numeric(
                c, spec, m, draw, usable, snap, masks, pidx),
                dtype=float)
            held = np.isfinite(np.asarray(out[c], dtype=float))
            pending = masks.get(c)
            if pending is not None and len(pending) == len(held):
                held = held & pending
            ok = np.isfinite(got) & held
            if int(ok.sum()) < 2:
                continue
            idx = np.argsort(np.argsort(got[ok]))
            pool = np.sort(draw[ok])
            fixed_vals = np.array(out[c], dtype=float).copy()
            fixed_vals[ok] = pool[idx]
            staged[c] = fixed_vals
        for c, v in staged.items():
            out[c] = v

    _curve_trace(out, bp, "after-sweeps", _trace)
    # ---- A FACT ABOUT THE PERSON, RE-ASSERTED AFTER THE SWEEPS --
    #
    # The collapse to one-value-per-patient runs inside the loop, and
    # the refinement sweeps run AFTER the loop, re-ranking a cyclic
    # column per ROW - so a patient-level column that sits in a cycle
    # lost its constancy all over again. The EIGHTH ordering bug in
    # this function, and the first one caught by the invariant pass
    # instead of by a person reading a report: on its very first full
    # run it flagged `year_of_birth` varying within 93.7% of patients
    # and `planted_simpson_g` within 27.7% - exactly the columns that
    # are both `level: patient` and cyclic.
    #
    # The repair is the collapse run again, on the refined values,
    # against the SAME patient-level draw - so the sweeps decide the
    # per-patient ORDER and the marginal still cannot drift.
    # A COPY IS RE-ASSERTED AFTER THE SWEEPS, exactly like the
    # patient-level collapse: the refinement may have re-ranked the
    # partner, and the identity must follow it.
    for c, src_c in copy_from.items():
        if c in out and src_c in out:
            out[c] = np.asarray(out[src_c]).copy()

    if cyclic and refine_sweeps > 0:
        for c in cyclic:
            if c in pat_draws and c in out:
                numeric_c = (cols.get(c) or {}).get("kind") == "numeric"
                out[c] = _collapse_to_patient(
                    out[c], pat_draws[c], pidx, n_pat, numeric_c)

    _curve_trace(out, bp, "after-final-pass-and-collapse", _trace)
    # ---- THE PUBLISHED BOUND IS RE-ASSERTED LAST ----------------
    #
    # After every relationship, sweep and collapse has run - the same
    # position the masks hold, and for the same reason: the promise
    # is about what gets PUBLISHED. Columns whose dials the operator
    # moved are exempt, exactly as the invariant pass exempts them:
    # they asked, and the dial report carries requested against
    # achieved.
    _curve_trace(out, bp, "after-bound-pin", _trace)
    # ---- THE SURVIVING ROWS CARRY THE PUBLISHED MARGINAL --------
    #
    # The acyclic re-rank inside the loop runs BEFORE this column's
    # presence mask exists, so it spreads the published marginal
    # across every row - and the mask then keeps a subset chosen by
    # a parent's value. Where that parent also drives the VALUE, the
    # rows that survive are not a fair sample of the column and the
    # output lands off its own grid.
    #
    # The cyclic sweep has solved this since it was written, with
    # the measurement in its comment; this is the same device for
    # the path that never got it. `marg_draw[ok]` is an iid sample
    # of the published grid, so any subset of it is too - the
    # surviving rows end up distributed as published, by
    # construction, and the ORDER the relationships produced is
    # kept.
    if presence_rerank if presence_rerank is not None \
            else PRESENCE_RERANK:
        _copied = set(copy_from) | set(copy_from.values())
        _rr = []
        for c in order:
            if c not in out or c not in marg_draw:
                continue
            # A cyclic column is the SWEEP's to refine - unless the
            # sweep could not, in which case nothing else will.
            if c in cyclic and c not in unrefined:
                continue
            if (cols.get(c) or {}).get("kind") != "numeric":
                continue
            # A patient-level column is constant within a person and
            # a per-ROW re-rank would break that, which is the
            # eighth ordering bug this function already records.
            # A copied column follows its source and must not be
            # re-ordered away from it.
            if c in pat_draws or c in _copied or not parents.get(c):
                continue
            pending = masks.get(c)
            # A FULLY COVERED column has no mask, and for the
            # acyclic case that means the surviving rows are every
            # row and the in-loop re-rank already held the
            # marginal. A column the SWEEP skipped had no re-rank
            # at all, so it needs one whether or not it has a mask.
            if pending is None and c not in unrefined:
                continue
            cur = np.asarray(out[c], dtype=float)
            draw = np.asarray(marg_draw[c], dtype=float)
            if len(draw) != len(cur):
                continue
            ok = np.isfinite(cur) & np.isfinite(draw)
            if pending is not None and len(pending) == len(cur):
                ok = ok & np.asarray(pending, dtype=bool)
            if int(ok.sum()) < 2:
                continue
            key = rel_order.get(c)
            if key is None or len(key) != len(cur):
                key = cur
            key = np.asarray(key, dtype=float)
            fixed = cur.copy()
            fixed[ok] = np.sort(draw[ok])[
                np.argsort(np.argsort(key[ok]))]
            out[c] = fixed
            _rr.append(c)
        if report is not None and _rr:
            report["presence_reranked"] = _rr

    # ---- A COPIED COLUMN CARRIES ITS OWN MARGINAL --------------
    #
    # Same device as the presence re-rank directly above, pointed
    # at the columns that block deliberately skips. `marg_draw[c]`
    # is an iid sample of THIS column's published grid, so placing
    # it at the ranks the copy produced keeps the order - and with
    # it the rank relationship to the column it was copied from -
    # while the values become the ones the contract published for
    # it. Restricted to the rows that will SURVIVE the presence
    # mask, so coverage is identical afterwards.
    if (revalue_copied if revalue_copied is not None
            else REVALUE_COPIED):
        _rv = []
        for c, src_c in copy_from.items():
            if c not in out:
                continue
            spec_c = cols.get(c) or {}
            if spec_c.get("kind") != "numeric":
                continue
            m_c = spec_c.get("marginal") or {}
            if m_c.get("type") != "quantiles":
                continue
            cur = np.asarray(out[c], dtype=float)
            # THERE IS NO MARGINAL DRAW TO REUSE, and that absence
            # IS the defect: the copy replaced the draw, so this
            # column was never sampled from its own published grid
            # at all. One is taken here, on its OWN random stream
            # so the rest of the run is untouched and the flag can
            # be A/B'd against the same seed.
            draw = marg_draw.get(c)
            if draw is None:
                _rv_rng = np.random.RandomState(
                    (int(seed) + 4409) % (2 ** 32))
                draw = _draw_numeric(m_c, _rv_rng.rand(len(cur)))
            draw = np.asarray(draw, dtype=float)
            if len(draw) != len(cur):
                continue
            ok = np.isfinite(cur) & np.isfinite(draw)
            pending = masks.get(c)
            if pending is not None and len(pending) == len(cur):
                ok = ok & np.asarray(pending, dtype=bool)
            if int(ok.sum()) < 2:
                continue
            fixed = cur.copy()
            fixed[ok] = np.sort(draw[ok])[
                np.argsort(np.argsort(cur[ok]))]
            out[c] = fixed
            _rv.append({"column": c, "copied_from": src_c,
                        "rows": int(ok.sum())})
        if report is not None and _rv:
            report["revalued_copied"] = _rv

    if (rearrange_copied if rearrange_copied is not None
            else REARRANGE_COPIED):
        # THE TARGETS ARE PUBLISHED, not re-derived. The blueprint
        # carries `correlations` - every numeric pair the SOURCE
        # relates at 0.1 or more - which is the same floor the
        # gate's own criteria use, so the pass aims at what the
        # criterion measures rather than at a near neighbour.
        from synthkit import rearrange as _RA
        _ra = []
        _corr = bp.get("correlations") or []
        _ra_rng = np.random.default_rng((int(seed) + 7717) % (2 ** 32))
        for c, src_c in copy_from.items():
            if c not in out:
                continue
            tg = []
            for o in _corr:
                a_, b_ = o.get("a"), o.get("b")
                par = b_ if a_ == c else (a_ if b_ == c else None)
                if par is None or par == c or par not in out:
                    continue
                # BELT AND BRACES, AND SAID AS SUCH RATHER THAN
                # LEFT TO IMPLY A PROTECTION IT IS NOT PROVIDING.
                # An ask of ~1.0 against one partner would consume
                # the whole variance budget and hand back the copy
                # order the pass exists to spend - so excluding
                # the copy source matters IF the pair is ever
                # published. It is not: `correlations` is built
                # from RELATIONSHIP parents and the copy is a
                # CONSTRAINT, so the two columns never appear as
                # a pair. Measured both ways - on this suite's
                # fixture the published list is `driver ~ dense`
                # and `driver ~ sparse` only, and the record has
                # the same for the extract ("PAIRS 0 between the
                # two columns in the gate's own per-pair
                # record"). A mutation removing this line
                # therefore breaks NOTHING, which is why the
                # check beside it pins where the targets COME
                # FROM rather than pretending to exercise this.
                if par == src_c:
                    continue
                r_ = o.get("spearman")
                if r_ is None:
                    continue
                tg.append((par, float(r_)))
            if not tg:
                continue
            cur = np.asarray(out[c], dtype=float)
            live = np.isfinite(cur)
            pending = masks.get(c)
            if pending is not None and len(pending) == len(cur):
                live = live & np.asarray(pending, dtype=bool)
            if int(live.sum()) < 20:
                continue
            rep_c = {}
            got = _RA.arrange(cur, [out[p] for p, _ in tg],
                              [r for _, r in tg], _ra_rng,
                              live=live, report=rep_c)
            if got is None:
                continue
            newv = np.asarray(got[0], dtype=float)
            # ASKED BESIDE ACHIEVED, always - a dial that reports
            # only what it was told is a number nobody can act on,
            # and the per-partner band says when an ask was never
            # reachable rather than letting a shortfall read as a
            # sampler miss.
            ach = []
            for i, (par, r_) in enumerate(tg):
                pv = pd.to_numeric(pd.Series(out[par]), errors="coerce")
                m_ = live & pv.notna().to_numpy()
                if int(m_.sum()) < 20:
                    ach.append(None)
                    continue
                ach.append(round(float(pd.Series(newv[m_]).corr(
                    pd.Series(pv.to_numpy()[m_]),
                    method="spearman")), 4))
            out[c] = newv
            _ra.append({"column": c, "copied_from": src_c,
                        "rows": int(live.sum()),
                        "partners": [p for p, _ in tg],
                        "asked": [round(r_, 4) for _, r_ in tg],
                        "achieved": ach,
                        "partner_bands": rep_c.get("partner_bands"),
                        "asks_outside_partner_band":
                            rep_c.get("asks_outside_partner_band"),
                        "identity_given_up": src_c})
        if report is not None and _ra:
            report["rearranged_copied"] = _ra

    if (impose_correlations if impose_correlations is not None
            else IMPOSE_CORRELATIONS):
        from synthkit import impose as _IM
        _ic = bp.get("correlations") or []
        _ach = {}
        for o in _ic:
            a_, b_ = o.get("a"), o.get("b")
            if a_ not in out or b_ not in out:
                continue
            x = pd.to_numeric(pd.Series(out[a_]), errors="coerce")
            y = pd.to_numeric(pd.Series(out[b_]), errors="coerce")
            m_ = x.notna() & y.notna()
            _ach[frozenset([a_, b_])] = (
                float(x[m_].corr(y[m_], method="spearman"))
                if int(m_.sum()) >= 20 else None)
        _miss, _ = _IM.select_pairs(_ic, _ach, IMPOSE_BAR)
        # EVERY COLUMN IN A PUBLISHED PAIR IS PERMUTED, not only
        # the ones in a missing pair. Permuting a and b while
        # leaving c alone randomises a~c and b~c - measured, close
        # 87.5% -> 50% on the first cut of this. The SELECTION
        # decides which pairs get the PUBLISHED target and which
        # keep the value the output already has; it does not
        # decide which columns move.
        _names = sorted({c for o in _ic
                         for c in (o.get("a"), o.get("b"))
                         if c in out})
        # THE SELECTION IS A GATE, NOT A TARGET. Measured: giving
        # satisfied pairs their CURRENT value as the target makes
        # things WORSE (close 87.5% -> 62.5%), because the block
        # permutation controls the BETWEEN-patient component while
        # the achieved figure is the overall one - so the ask and
        # the mechanism are about different quantities. Every pair
        # takes its PUBLISHED target; what the selection decides
        # is whether the pass runs at all.
        _R = (_IM.target_matrix(
                  _names, _ic, _ach,
                  [frozenset([o["a"], o["b"]]) for o in _ic])
              if _miss else None)
        if _R is not None and len(_names) >= 2:
            _im_rng = np.random.default_rng(
                (int(seed) + 9311) % (2 ** 32))
            _vals = {c: np.asarray(out[c], dtype=float)
                     for c in _names}
            _new = _IM.block_permute(_vals, pidx, _names, _R, _im_rng)
            for c, v in _new.items():
                out[c] = v
            if report is not None:
                report["imposed_correlations"] = {
                    "columns": _names,
                    "pairs_published": len(_ic),
                    "pairs_missing": len(_miss),
                    "missing": ["%s~%s" % (o["a"], o["b"])
                                for o in _miss],
                }
        elif report is not None:
            # NOTHING TO FIX IS ITS OWN ANSWER. A frame whose pairs
            # are already inside the bar is left alone, and saying
            # so is different from the pass not running.
            report["imposed_correlations"] = {
                "columns": [], "pairs_published": len(_ic),
                "pairs_missing": len(_miss), "missing": []}

    pinned = _pin_pass(out, cols, order)
    if report is not None and pinned:
        report["bounds_pinned"] = pinned

    _curve_trace(out, bp, "after-presence-rerank", _trace)
    # ---- NOW THE COLUMNS GO MISSING -----------------------------
    #
    # A MISSING MEASUREMENT IS NOT AN ABSENT FACT. The mask used to be
    # applied inside the loop, so a child read NaN for any parent that
    # happened not to be measured on that row - `_curve_delta` coerces
    # the parent to numeric, NaN falls back to the curve's own center,
    # and the relationship contributed exactly nothing. Silently: the
    # same no-op shape as formatting a date before its children were
    # drawn, and as the banned getattr.
    #
    # Measured on a blood-pressure fixture at the extract's coverage,
    # four seeds, splitting the generated rows by whether the PARENT
    # was measured:
    #
    #     parent present   r +0.69      parent missing   r -0.01
    #
    # The source keeps its +0.85 on both halves, because a patient has
    # a mean arterial pressure whether or not anybody wrote it down.
    # Absence of a measurement is a fact about the RECORD; the
    # physiology underneath it is unchanged, and a sampler that
    # deletes the relationship along with the value is modeling the
    # wrong thing.
    #
    # So every value is generated, every relationship is applied
    # against complete values, the refinement sweeps run, and only
    # then are the unmeasured rows blanked - the latent value existed,
    # it simply is not published.
    # REFUSE ON THE FINAL VALUES, WHICH IS THE ONLY PLACE THE
    # QUESTION HAS AN ANSWER.
    #
    # Choosing which rows a copied column is present on by the
    # density ratio is what lands that column's own marginal, and
    # it makes presence depend on the VALUE - so every
    # relationship the column takes part in is then measured on a
    # value-biased subset. On the real extract at seed 11 that
    # flipped `procedure_quantity` against `active_drug_count`
    # from a source +0.497 to a generated -0.106: an own-column
    # INVERTED, which this project calls the absolute stop.
    #
    # Asking at COPY TIME over-predicted: the pin pass, the
    # constraint repair and the refinement sweep all move the
    # values afterwards, and on two fixtures the written output
    # weakened the relationship without reversing it. Here the
    # values are final and the flat mask is the unbiased
    # comparison, so a reversal is MEASURED rather than guessed -
    # and a column that would invert falls back to the flat draw,
    # which costs that column its marginal and keeps the sign.
    #
    # ONE CAVEAT, CHECKED RATHER THAN ASSUMED. "Final" is final
    # for the DEFAULT path: `enforce_constraints` is False unless
    # an operator asks for it, and with it ON a repair pass runs
    # AFTER the masks and SWAPS values between columns - on an
    # `==` constraint that is exactly this pair. So under that
    # flag the sign checked here can still move, and the authority
    # is the gate's own INVERTED count on the written file, which
    # re-checks every constraint rather than trusting this pass.
    # Said here because a guard whose premise quietly stops
    # holding under a flag is the read-but-not-used fault wearing
    # a different hat.
    # RESOLVE THE PARENT-VARYING MASKS, now that every column
    # exists. Closed form: with f the share of rows whose parent
    # varies, t the published share on present rows and `cov` the
    # coverage, keeping a varying row with probability t*cov/f and
    # any other with cov*(1-t)/(1-f) delivers BOTH the coverage and
    # the enrichment. Either can leave [0,1] when the generated
    # frame has too few varying rows to carry the ask, which is an
    # unreachable band rather than a miss - so it is clamped and
    # REPORTED with both numbers beside each other.
    for _c, (_cov, _enr, _cpn) in sorted(pp_pending.items()):
        if _c not in out:
            continue
        _pick = None
        for _pn, _pr in _enr.items():
            if _pn not in out or _pn == _c:
                continue
            if (_pick is None
                    or abs(float(_pr.get("enrichment", 1.0)) - 1.0)
                    > abs(float(_pick[1].get("enrichment", 1.0)) - 1.0)):
                _pick = (_pn, _pr)
        if _pick is None:
            # ABSENT IS NOT ZERO: say the parent never arrived
            # rather than leaving a tier that reports nothing
            # indistinguishable from one nobody switched on.
            if report is not None:
                report.setdefault("copy_presence_parent", []).append(
                    {"column": _c, "from": _cpn,
                     "parent": None,
                     "note": "no published enrichment parent was "
                             "generated, so the flat mask stands"})
            continue
        _pn, _pr = _pick
        _pv = np.asarray(out[_pn], dtype=float)
        _fin = np.isfinite(_pv)
        if not _fin.any():
            continue
        _vals_u, _cnt_u = np.unique(_pv[_fin], return_counts=True)
        _mode = _vals_u[int(np.argmax(_cnt_u))]
        _var = _fin & (_pv != _mode)
        _f = float(_var.mean())
        _t = float(_pr.get("share_present", 0.0))
        if not (0.0 < _f < 1.0):
            continue
        _a = _t * _cov / _f
        _b = _cov * (1.0 - _t) / (1.0 - _f)
        _clamped = (_a > 1.0) or (_b > 1.0)
        _a = min(1.0, max(0.0, _a))
        _b = min(1.0, max(0.0, _b))
        _pp = np.where(_var, _a, _b)
        _keep2 = rng.random_sample(len(_pp)) < _pp
        masks[_c] = np.asarray(_keep2, dtype=bool)
        if report is not None:
            _got = float(_var[_keep2].mean()) if _keep2.any() else None
            report.setdefault("copy_presence_parent", []).append({
                "column": _c, "from": _cpn, "parent": _pn,
                "asked_share": round(_t, 6),
                "achieved_share": (round(_got, 6)
                                   if _got is not None else None),
                "source_enrichment": _pr.get("enrichment"),
                "varying_rows_available": round(_f, 6),
                "coverage_asked": round(float(_cov), 6),
                "coverage_got": round(float(_keep2.mean()), 6),
                "ask_outside_band": bool(_clamped),
            })

    for _c, (_kb, _kf, _cpn) in sorted(cp_pending.items()):
        if _c not in out:
            continue
        _vals = np.asarray(out[_c], dtype=float)
        # THE OPERATOR'S OWN COLUMNS ONLY. A `__has__` indicator
        # or a set size exists inside the search and is DROPPED
        # before the file is written, so refusing this tier to
        # protect the sign of a pair nobody receives would cost a
        # real column its marginal for nothing - and the gate's
        # absolute stop judges the own-column count for exactly
        # that reason. The predicate lives in `sets` and both
        # halves call it rather than each deciding what counts as
        # scaffolding.
        from synthkit.sets import is_scaffolding as _is_scaf
        _pt = []
        for _r in (parents.get(_c) or []):
            for _pn in (_r.get("parents") or []):
                if _pn in out and _pn != _c and not _is_scaf(_pn):
                    _pt.append((_pn, np.asarray(out[_pn],
                                                dtype=float)))
        _flip = ([] if _is_scaf(_c)
                 else sign_flips_under(_vals, _pt, _kb, _kf))
        if not _flip:
            continue
        masks[_c] = np.asarray(_kf, dtype=bool)
        if report is not None:
            report.setdefault("copy_presence_refused", []).append(
                {"column": _c, "from": _cpn,
                 "would_invert": _flip})
            _mod = report.get("copy_presence_modeled") or []
            report["copy_presence_modeled"] = [
                r for r in _mod if r.get("column") != _c]

    for c, keep in masks.items():
        col = out.get(c)
        if col is None or not len(keep):
            continue
        arr = np.asarray(col, dtype=object).copy()
        arr[~keep] = None
        out[c] = (arr if (cols.get(c) or {}).get("kind") != "numeric"
                  else pd.to_numeric(pd.Series(arr),
                                     errors="coerce").to_numpy(
                                         dtype=float))
    _curve_trace(out, bp, "after-masks", _trace)
    if report is not None and masks:
        report["masked_after_relationships"] = len(masks)

    # A COLUMN THE OPERATOR NEVER SUPPLIED, ONLY WHEN IT MEANS
    # SOMETHING.
    #
    # `visit_number` was written into EVERY generated file - including
    # cross-sectional data, where one row per entity makes a visit
    # number meaningless, and including tables that have nothing to
    # do with visits. Measured across 23 dataset shapes: all 23 came
    # back with a column nobody handed in. On a flat table with no
    # grouping column at all, the output carried TWO invented columns.
    #
    # It is genuinely useful when the source has repeated measures -
    # it is the within-entity order - so it stays there and is
    # reported. When every entity has exactly one row it says
    # nothing, and a column of 1s in somebody's deliverable is a
    # question they have to ask.
    # FLAT DATA COMES BACK FLAT.
    #
    # `gid` defaults to "person_id" so the sampler always has an
    # entity to group by, and that default was being written into the
    # OUTPUT - so a source with no grouping column at all came back
    # carrying one, on top of the invented `visit_number`. A table of
    # transactions is not a table of patients, and inventing an
    # identity for each row implies a structure the data never had.
    #
    # The blueprint says which it is: `patients.id_column` is the
    # operator's own column when there was one, and absent when there
    # was not. Absent means the entity structure was scaffolding, so
    # it stays inside the sampler.
    _pat = bp.get("patients") or {}
    # ABSENT KEY MEANS AN OLDER BLUEPRINT, and those get the old
    # behavior. Only an explicit None says the source had no
    # grouping column.
    _real_gid = (_pat.get("id_column") if "id_column" in _pat
                 else gid)
    _repeated = bool(len(counts) and int(np.max(counts)) > 1)
    frame = {}
    if _real_gid:
        frame[_real_gid] = person
        if _repeated:
            frame["visit_number"] = visit_no
    if report is not None:
        report["invented_columns"] = (
            ["visit_number"] if (_real_gid and _repeated) else [])
    frame.update(out)
    df = pd.DataFrame(frame)
    _curve_trace(df, bp, "frame-assembled", _trace)

    # A DECLARED SIZE IDENTITY IS ENFORCED BY COPYING, NOT BY
    # DRAWING TWICE.
    #
    # `med_count == meds__n` holds on every source row because the
    # count IS the length - one causal direction. Generation had it
    # backwards whenever the count was a relationship CHILD of the
    # set's own token indicators: the count is then drawn AFTER the
    # set, the set falls back to its published size distribution, and
    # two independent draws of the same marginal agree by chance -
    # the identity held on 23% of generated rows, and every
    # token <- count relationship read ~0.00 against source values
    # of +0.32 to +0.48. Refinement sweeps were the first suspect and
    # were measured innocent: sweeps off moved it 23% -> 25%.
    #
    # So after every column exists, the partner is OVERWRITTEN with
    # the set's actual size - the same rule the constraint repair
    # follows: copying enforces an equality, a second draw only
    # exchanges the mismatch. The count's own marginal loses nothing:
    # the set's sizes came from the same published distribution.
    for _setc, _partner in (_size_partners(bp) or {}).items():
        if _setc in df.columns and _partner in df.columns:
            _sz = df[_setc].map(
                lambda t: float(len([x for x in str(t).split(
                    (bp["columns"][_setc]["marginal"] or {}).get(
                        "separator", ";")) if x.strip()]))
                if t is not None and str(t) == str(t) else None)
            # THE PARTNER'S OWN COVERAGE IS A PUBLISHED
            # NUMBER, AND COPYING EVERYWHERE OVERWROTE IT.
            #
            # The identity is DETECTED on rows where both
            # columns are present and was ENFORCED wherever the
            # SET is present - and a set column cannot be
            # missing at all (its blanks encode to `sets.EMPTY`,
            # because an empty set is a fact about the visit).
            # So the copy ran on every row and wrote a size into
            # rows whose partner the blueprint says should be
            # ABSENT. Measured on a procedures-shaped fixture:
            # the blueprint publishes `procedure_count` coverage
            # 0.9375, the source holds the identity on 100% of
            # both-present rows and 93.75% of all rows, and the
            # output came back present on 100% - coverage delta
            # +0.0625 against a 0.05 bar, so the gate could see
            # it.
            #
            # That turns "nobody recorded whether there were
            # procedures" into "there were zero", which is the
            # empty-versus-missing conflation this file treats
            # as a first-class fault - committed here by the
            # enforcement written to fix a different one. The
            # identity is enforced where the partner is PRESENT,
            # which reproduces the source's own coverage and
            # still holds the identity everywhere it is
            # meaningful. Verified BIT-IDENTICAL on a fixture
            # whose partner is present on every row, so the
            # change acts only where its mechanism lives.
            _pres = df[_setc].notna() & df[_partner].notna()
            df.loc[_pres, _partner] = _sz[_pres]
            if report is not None:
                report.setdefault("size_identities_enforced",
                                  []).append(
                    "{} := len({})".format(_partner, _setc))

    # ORDER MATTERS HERE, AND GOT IT WRONG ONCE ALREADY. Constraints
    # are arithmetic on the columns, so they have to be repaired while
    # those columns are still NUMBERS. Rendering dates first turned
    # `visit_start <= visit_end` into a comparison of two strings,
    # `to_numeric` gave NaN, nothing looked violated, and the flag
    # repaired nothing while reporting success - the same fault as
    # formatting a date before its children were drawn.
    _curve_trace(df, bp, "after-size-identity", _trace)
    if enforce_constraints:
        df = _enforce(df, bp.get("constraints"), report)
        # A SWAP DONATES ACROSS COLUMNS, so repair can undo the
        # promise: a value legal inside its donor's bound lands in a
        # column whose bound it breaks. On the real extract a
        # 142.172 arrived in mean_arterial_pressure_invasive, whose
        # ceiling is 114.2, from exactly this - the pin had already
        # run, and the column's own values never leaked. Measured on
        # the reproduction, one repair pass put 768 values past the
        # receiving bound.
        #
        # So repair and promise ALTERNATE, and the promise goes LAST:
        # pin what the swaps produced, let one more repair pass fix
        # what the pin re-ordered, pin again. Bounds are the k rule's
        # promise and are guaranteed by construction at the end;
        # whatever ordering residue survives is measured and reported
        # by the fidelity comparison, which re-checks every
        # constraint on the output rather than trusting this loop.
        again = _pin_pass(df, cols, order)
        if again:
            df = _enforce(df, bp.get("constraints"), None)
            more = _pin_pass(df, cols, order)
            for k, v in more.items():
                again[k] = again.get(k, 0) + v
            if report is not None:
                report["bounds_pinned_after_repair"] = again

    # A PATIENT'S DATES GO IN VISIT ORDER - see
    # `_dates_in_visit_order`. After constraint repair, because a
    # swap moves values between columns, and BEFORE rendering,
    # because the sort is numeric.
    _dcols = [c for c in order
              if (cols.get(c) or {}).get("date")
              and (cols.get(c) or {}).get("kind") == "numeric"]
    # A COST NOBODY CAN TURN OFF IS A COST NOBODY CAN MEASURE.
    #
    # The within-patient date reorder moves a date column's values
    # against every non-date column, measured on a fixture as
    # 0.061 of rank correlation on a date-driven numeric. On the
    # real extract tonight's output lost TWELVE close pairs of
    # 135 against the deliverable, and the reorder could not be
    # attributed because it could not be switched off. It can
    # now, which makes a paired control arm possible - the only
    # thing that has ever overturned a fidelity claim here.
    # THE RHYTHM, BEFORE THE REORDER. A patient holds a random
    # sample of the global date pool, so a date shared by twelve
    # rows lands on twelve different people and NO patient gets a
    # same-day pair: measured at 3.5% of gaps against a source
    # 13.0%. The span and the mean gap already land, so what is
    # wrong is the SPACING and nothing else.
    #
    # This REALLOCATES which patient holds which drawn date. It
    # does not redraw one, so the multiset is untouched and the
    # published marginal cannot move - the instrument the
    # repairs, the dials and the cyclic sweep all rest on.
    if ((visit_rhythm if visit_rhythm is not None
         else VISIT_RHYTHM)
            and _real_gid and _repeated and _dcols
            and (bp.get('patients') or {}).get('visit_rhythm')):
        df = _visit_rhythm_pass(
            df, _real_gid, _dcols,
            (bp.get('patients') or {}).get('time_column'),
            (bp.get('patients') or {}).get('visit_rhythm'),
            seed, report)

    if reorder_dates and _real_gid and _repeated and _dcols:
        _carry_on = (carry_date_children
                     if carry_date_children is not None
                     else CARRY_DATE_CHILDREN)
        # THE DECLINED LIST IS REPORTED EITHER WAY, because a
        # reader who leaves the flag off is entitled to know what
        # it would have reached - and because a blueprint where
        # the safe rule reaches NOTHING is the measurement that
        # sends the next person to the joint re-rank instead.
        _decl = declined_date_children(bp, _dcols)
        df = _dates_in_visit_order(
            df, _real_gid, _dcols,
            (bp.get("patients") or {}).get("time_column"), report,
            carry=(date_driven_children(bp, _dcols)
                   if _carry_on else []),
            declined=_decl)

    # ARITHMETIC IDENTITIES ARE ENFORCED BY COMPUTING, which is
    # the copy-not-redraw rule the size identity already follows.
    # AFTER the date reorder, because the reorder moves the dates
    # TOGETHER so their per-row difference is untouched and a
    # child computed from them is then correct - and the
    # blueprint deliberately never makes a DATE the child, so
    # this cannot overwrite the order the file numbers its visits
    # by. Two repairs that each own one of the same columns is
    # how `a <= b` and `b <= a` came to undo each other.
    # THE OTHER HALF OF THE SAME ARGUMENT. Enforcement OVERWRITES
    # a column - on the real extract `visit_start_date`, computed
    # from the end date minus the span - so it moves that column's
    # values against every other one, exactly as the reorder does,
    # and it survives `--no-reorder-dates` because it is a
    # separate step. Tonight's output lost twelve close pairs of
    # 135 against the deliverable; the identity DETECTOR cost one
    # and the reorder cost ZERO, both measured on paired arms, so
    # this is the remaining untested change and it needs its own
    # off switch to be measurable at all.
    _ids = (bp.get("arithmetic_identities") or []
            if enforce_identities else [])
    _curve_trace(df, bp, "after-date-reorder", _trace)
    if _ids:
        _idrep = []
        df = _identities.apply(
            df, _ids, _idrep,
            integral=[c for c in cols
                      if ((cols.get(c) or {}).get("marginal")
                          or {}).get("integral")])
        if report is not None and _idrep:
            report["arithmetic_identities_enforced"] = _idrep

    for c in order:
        qspec = (cols[c] or {}).get("quantity")
        if qspec and cols[c].get("kind") == "numeric":
            df[c] = from_number(
                df[c].to_numpy(dtype=float), qspec).to_numpy(
                    dtype=object)
        dspec = (cols[c] or {}).get("date")
        if dspec and cols[c].get("kind") == "numeric":
            df[c] = from_ordinal(
                df[c].to_numpy(dtype=float),
                dspec.get("format") or "%Y-%m-%d",
                dspec.get("origin") or DATE_ORIGIN).to_numpy(
                    dtype=object)
    # SCAFFOLDING DOES NOT REACH THE FILE. An indicator is a fact
    # about a column the output already carries; written out it would
    # read as twenty-four columns the extract never had, and anyone
    # opening it would take them for data.
    scaffold = [c for c in df.columns
                if (cols.get(c) or {}).get("derived_from")]
    _curve_trace(df, bp, "after-identities", _trace)
    if _trace is not None and report is not None:
        # EVERY PROBE, IN ORDER, so the trajectory names the pass
        # rather than a count naming nothing.
        report["curve_trace"] = _trace
        # AND THE FRAME THE PROBES READ, which is this one and NOT
        # the returned one.
        #
        # WHY IT MATTERS. Scaffolding is dropped on the next line,
        # so a reader asking a follow-up question of the returned
        # frame asks it of a different surface: the first real read
        # could measure a co-parent correlation for only 7 of 131
        # curves, because most co-parents are `__has__` indicators
        # the probe HAD and the caller did not. Two halves asking
        # about different frames is the same fault as two halves
        # deciding what a set column is, and it reads as a thin
        # sample rather than as a mismatch.
        #
        # NOT A COPY, AND THAT IS MEASURED RATHER THAN ASSUMED.
        # The first version copied it defensively; the mutation
        # that removed the copy broke NO check, because the drop
        # on the next line REBINDS `df` to a new frame rather than
        # mutating this one - so nothing can reach back through
        # the stash into what was generated, and the copy was
        # protecting nothing. A guard no mutation can break is
        # dead code implying a protection that lives somewhere
        # else, which is why this project deleted a redundant
        # campaign guard rather than leaving it as a comment.
        # Trace-only either way: the flag is off by default.
        report["curve_trace_frame"] = df
    if scaffold:
        df = df.drop(columns=scaffold)

    if report is not None:
        report.update({
            "set_indicators_derived": len(scaffold),
            "cyclic_columns": len(cyclic),
            "refinements_applied": n_ref,
            # REPORTED WHETHER OR NOT THE GUARD ACTED, because a
            # copy that quietly replaces a column's marginal is
            # exactly the kind of thing nobody looks for.
            "copies_coverage_mismatch": copy_mismatch,
            "copy_coverage_guard": bool(COPY_COVERAGE_GUARD),
            "refinement_refined": sorted(ref_done),
            # A COLUMN THE SWEEP SKIPPED gets no re-rank from the
            # acyclic path either, which skips it for being cyclic -
            # so its marginal is whatever curve plus noise produced.
            # Named with the reason, because the three skips take
            # three different fixes.
            "refinement_skipped": dict(
                (k, v) for k, v in sorted(ref_skip.items())
                if k not in ref_done),
            "patients": n_pat,
            "rows": int(n_rows),
            "columns": len(order),
            "relationships_applied": sum(len(v) for v in
                                         parents.values()),
            "edges_dropped": dropped,
            "pairs_reconnected": repaired,
            "not_modeled": [
                "a relationship between two columns is applied "
                "within a visit; a lagged cross-column effect is "
                "carried only if a lag feature was present at "
                "discovery",
            ],
        })
    return df


def surface_pair(rel, available):
    """The two columns a published surface will be applied to, or
    None where it cannot be applied at all.

    EXTRACTED SO BOTH HALVES ASK ONE QUESTION. `_apply_numeric`
    applies the surface and then marks both pair members `done`,
    so their INDIVIDUAL published curves are never applied - by
    design, because a joint surface is the better object where one
    exists. A diagnostic that did not know this reports such a
    curve as never applied, which is misleading in the worst
    direction: the dependence IS being carried, by a different and
    coarser object, and the published curve is simply not the one
    generation used.

    Measured on the real extract: TWO of the nine own-column
    curves the trace called never-applied are surface pair
    members, `height <- year_of_birth` among them - the curve this
    project spent five refuted mechanisms on.

    A second copy of this predicate is how the engine and the
    diagnostic would come to disagree about what generation did,
    which is the fault this project records for token screening,
    the scaffolding predicate and both categorical draw paths.
    """
    ev = rel.get("evidence") or {}
    it = ev.get("interaction") or None
    pair = [x for x in ((it or {}).get("pair") or [])]
    if not it or not it.get("grid_a") or len(pair) != 2:
        return None
    ps = rel.get("parents") or []
    if not all(x in ps and x in available for x in pair):
        return None
    return pair


def _apply_numeric(c, spec, m, base, rels, out, masks=None,
                   pidx=None):
    """mean + strength*(curve - curve_mean) + shrink*(draw - mean)."""
    mean = float(m.get("mean", 0.0))
    systematic = np.zeros(len(base), dtype=float)
    explained = 0.0
    profile = None
    for r in rels:
        s = float(r.get("target_strength", 1.0))
        if s == 0.0:
            continue
        ev = r.get("evidence") or {}
        eff = ev.get("effect") or {}
        it = ev.get("interaction")
        es = r.get("target_edge_strength") or {}
        done = set()
        # THE SURFACE NAMES ITS OWN TWO COLUMNS. Read them; do not
        # assume they are the first two parents.
        #
        # `pair` is the top two by IMPORTANCE, and `parents` is the
        # blueprint's own order after it has filtered out anything it
        # does not model - so the two disagree whenever a parent is
        # dropped or ranked differently. Positionally, a surface
        # measured on (conditions__n, conditions__has__t18) was applied
        # to (conditions__has__t03, conditions__n): a 0/1 indicator
        # read against a grid of [1..5] floors onto one row, the
        # response comes out nearly constant, and the surface
        # contributes nothing - while STILL marking both columns done,
        # so the 24.5-point curve on the real driver never fired.
        # Severity separated on its token by -0.3 where the source
        # separated by +25.1, on one seed in five, with every other
        # check green.
        #
        # No pair, or a pair this relationship does not have, means
        # the surface cannot be placed - and an individual curve is
        # better than a surface applied to the wrong columns.
        pair = surface_pair(r, out)
        if pair:
            a, b = pair[0], pair[1]
            s_surf = s * float(es.get(a, 1.0)) * float(
                es.get(b, 1.0))
            if s_surf:
                systematic += s_surf * _surface_delta(
                    it, out[a], out[b])
            done.update([a, b])
        # WHICH CURVE. A conditional curve is only meaningful when
        # the parents it was conditioned on are all present. Where a
        # cycle trimmed them away, the parent must use the curve
        # measured on its own - otherwise a relationship generates
        # with the wrong SIGN, which is what happened to systolic
        # against diastolic through mean arterial pressure.
        full = len(r["parents"]) >= len(
            (r.get("_original_parents") or r["parents"]))
        used_sk = None
        # A PARENT READ FROM THE PREVIOUS VISIT. Absent or empty
        # means every parent is same-visit, which is every
        # blueprint built before the field existed - so this
        # cannot fire on one of them and an older artifact
        # generates byte-identically.
        _lagp = set(ev.get("lag_parents") or ())
        for p in r["parents"]:
            if p in done or p not in out or p not in eff:
                continue
            e = eff[p]
            if (not full or len(r["parents"]) == 1) and e.get("alone"):
                e = e["alone"]
                # the skill of the model that produced THIS curve, not
                # of the claim it came from
                if e.get("skill") is not None:
                    used_sk = max(used_sk or 0.0, float(e["skill"]))
            _pv = (_prev_within(out[p], pidx)
                   if (p in _lagp and pidx is not None)
                   else out[p])
            systematic += s * float(es.get(p, 1.0)) \
                * _curve_delta(e, _pv, (masks or {}).get(p))
        sk = (used_sk if used_sk is not None
              else float(ev.get("skill_out_of_sample") or 0.0))
        share = min(max(sk, 0.0), 0.99) * min(s, 1.0)
        if share >= explained:
            # The profile belongs to whichever relationship is
            # setting the shrink, so the two come from the same model
            # - the rule the effect curves already follow.
            explained = share
            profile = ev.get("residual_spread")
    shrink = float(np.sqrt(max(0.0, 1.0 - explained)))

    # NOISE THAT VARIES WITH THE PREDICTION.
    #
    # A single shrink factor makes every row equally noisy. Measured
    # on a fixture whose noise sd grows 4x across the range, over six
    # seeds: the source's conditional spread grows 3.7x and the
    # generated grows 2.3x, with the top slice understated 25% every
    # time - while the MARGINAL spread reads 1.03 and passes, because
    # marginal spread is all anything checked.
    #
    # NORMALIZED so the total noise variance is unchanged. The
    # multiplier redistributes spread across the range; it must not
    # add or remove any, or this would fix the conditional spread by
    # breaking the marginal one - which is the neighboring property
    # this codebase already has a rule about.
    arr = np.asarray(base, dtype=float)
    noise = arr - mean
    if profile and profile.get("at") and profile.get("multiplier"):
        at = np.asarray(profile["at"], dtype=float)
        mult = np.asarray(profile["multiplier"], dtype=float)
        order = np.argsort(at)
        m = np.interp(mean + systematic, at[order], mult[order])
        rms = float(np.sqrt(np.mean(m ** 2)))
        if np.isfinite(rms) and rms > 0:
            noise = noise * (m / rms)
    return mean + systematic + shrink * noise


def _apply_categorical(c, spec, m, base, rels, out, rng,
                       masks=None):
    """Shift the probability of the class the curve tracks.

    A curve for a categorical child follows ONE class - the one whose
    probability moves most - so that is the probability the parents
    adjust, with the remainder rescaled to keep the total at one."""
    levels = [l["value"] for l in (m.get("levels") or [])]
    if len(levels) < 2:
        return base
    p0 = np.asarray([float(l["p"]) for l in m["levels"]])
    p0 = p0 / p0.sum() if p0.sum() > 0 else p0
    delta = np.zeros(len(base), dtype=float)
    target = None
    for r in rels:
        s = float(r.get("target_strength", 1.0))
        if s == 0.0:
            continue
        eff = (r.get("evidence") or {}).get("effect") or {}
        es_c = r.get("target_edge_strength") or {}
        for p in r["parents"]:
            if p not in out or p not in eff:
                continue
            s_edge = s * float(es_c.get(p, 1.0))
            if s_edge == 0.0:
                continue
            of = eff[p].get("of_class")
            if of is None:
                continue
            if target is None:
                target = of
            if of != target:
                continue
            delta += s_edge * _curve_delta(eff[p], out[p],
                                           (masks or {}).get(p))
    if target is None or target not in levels:
        return base
    j = levels.index(target)
    drawn = np.array(base, dtype=object)
    pj = np.clip(p0[j] + delta, 0.001, 0.999)
    # redraw only where the shift is material, so the untouched rows
    # keep the exact marginal
    move = np.abs(delta) > 1e-9
    if not move.any():
        return base
    rest = np.delete(p0, j)
    rest = rest / rest.sum() if rest.sum() > 0 else rest
    others = [v for i, v in enumerate(levels) if i != j]
    u = rng.random_sample(len(base))
    pick_target = u < pj
    alt = rng.choice(others, size=len(base),
                     p=rest) if others else drawn
    drawn = np.where(move, np.where(pick_target, target, alt), drawn)
    return drawn
