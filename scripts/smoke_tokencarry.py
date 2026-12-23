"""The cross-visit token carry: does a patient come back with what
they had?

WHAT THIS GUARDS. Measured on the real extract, a quarter of a
visit's condition tokens also appeared at that patient's PREVIOUS
visit and this engine reproduced 1.7% - about what independent
draws give by coincidence, so the structure was ABSENT rather than
weakened. `lag_parents` is read ONLY inside `_apply_numeric`, so
cross-visit structure was numeric-only and never reached a set
column at all.

THE LOAD-BEARING CHECKS ARE NOT "THE CARRY WENT UP". A carry
bought by pushing the token shares past what the contract publishes
is not a gain, and nor is one bought by changing the set sizes -
both are measured here BESIDE the carry, because this project has
recorded a fidelity tier landing its own target while wrecking a
neighbouring property more than once. The budget that bounds the
marginal damage is the forcing tier's own, reused rather than
rebuilt, and the mutation removing it must turn these red.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))

from synthkit import blueprint as B          # noqa: E402
from synthkit import discover as D           # noqa: E402
from synthkit import generate as G           # noqa: E402
from synthkit import persistence as PERS     # noqa: E402
from synthkit import sets as S               # noqa: E402

FAIL = 0
N = 0


def check(name, ok, detail=""):
    global FAIL, N
    N += 1
    if ok:
        print("ok   {}".format(name))
    else:
        FAIL += 1
        print("FAIL: {}  {}".format(name, detail))


def fixture(seed=11, n_pat=260, visits=6, carry=0.55, vocab=36):
    """Patients who come back with what they had.

    The planted carry is the thing every check below is about, so
    the fixture asserts it exists before anything depends on it -
    a check that cannot reach its own condition is this project's
    most expensive recurring fault.
    """
    r = np.random.RandomState(seed)
    rows = []
    for p in range(n_pat):
        held = set(r.choice(vocab, size=r.randint(2, 5),
                            replace=False))
        # DRAWN AND NOT USED, ON PURPOSE. The shape this fixture
        # has to reach is one where discovery routes
        # `conditions__has__acute` to the set column - without
        # that, `_informative_sets` never runs and every check
        # about restraining it passes while testing nothing. Which
        # way discovery orients these columns moves with the
        # random stream, so this draw is kept to hold the stream
        # at the arrangement that was SEARCHED FOR and found to
        # route. The suite asserts the routing happened rather
        # than trusting it.
        base = float(r.normal(0, 1))
        del base
        for v in range(visits):
            # IN PLACE, DELIBERATELY. `held |= fresh` and
            # `held = keep | fresh` hold the same tokens and do
            # NOT iterate in the same order: a Python set's order
            # follows its insertion history, so the per-token
            # `rand()` draws below diverge and discovery orients
            # the columns differently. The routing this suite
            # needs depends on that orientation, so the form is
            # pinned rather than tidied.
            held = {t for t in held if r.rand() < carry}
            n_new = int(max(0, r.poisson(1.2)))
            if n_new:
                held |= set(r.choice(vocab, size=n_new,
                                     replace=False))
            if not held:
                held = {int(r.randint(vocab))}
            # AN ACUTE TOKEN, WHICH NEVER RECURS, beside the
            # chronic core that does. It is what the share checks
            # below are about: the carry offers every
            # previously-held token at one rate, so a token that
            # genuinely does not come back is offered just as
            # often as one that does, and its share inflates. A
            # fixture of chronic tokens alone cannot reach that -
            # it was built that way first and the mutation hiding
            # the carry from the weight solve broke nothing.
            trig = float(r.normal(0, 1))
            toks = sorted("c{:02d}".format(int(t)) for t in held)
            if trig > 0.6:
                toks = sorted(toks + ["acute"])
            rows.append({
                "person_id": "P{:04d}".format(p),
                "visit_number": v + 1,
                "conditions": ";".join(toks),
                "trig": trig,
                "age": 40.0 + 10.0 * p / n_pat + v,
            })
    return pd.DataFrame(rows)


def tok_stats(frame, col="conditions"):
    txt = frame[col].astype(str)
    sep = S._separator(txt[txt.str.len() > 0], declared=True)
    cells = S.split_cells(frame[col], sep)
    n = float(len(cells)) or 1.0
    cnt = {}
    for cc in cells:
        for t in set(cc):
            cnt[t] = cnt.get(t, 0) + 1
    sizes = [len(c) for c in cells]
    return ({t: v / n for t, v in cnt.items()},
            float(np.mean(sizes)),
            float(np.mean([1.0 if s == 0 else 0.0 for s in sizes])))


def excess_of(frame, col="conditions"):
    m = PERS.measure(frame, "person_id", None, columns=[col])
    row = (m.get("columns") or {}).get(col) or {}
    return row.get("excess"), row.get("readable")


def run(bp, n_pat, seed, on):
    G.TOKEN_CARRY = bool(on)
    try:
        rep = {}
        g = G.generate(bp, n_patients=n_pat, seed=seed, report=rep)
    finally:
        G.TOKEN_CARRY = False
    return g, rep


def _generate_arg(PLN, ns):
    """`token_carry` as `_generate_args` would record it.

    Read through the real function rather than asserted from a
    list beside it: a parameter added to the engine and left out
    of the record is exactly what the provenance guard exists to
    catch, and a second list here would be the same hole again.
    """
    for key in ("patients", "enforce_constraints", "refine_sweeps",
                "no_reorder_dates", "no_identities"):
        if not hasattr(ns, key):
            setattr(ns, key, 0 if key == "refine_sweeps" else False)
    ns.patients = None
    return PLN._generate_args(ns).get("token_carry")


def main():
    df = fixture()
    col = "conditions"

    # ---- the fixture must contain the thing the checks are about
    src_ex, src_ok = excess_of(df)
    check("the fixture PLANTS a carry-over",
          bool(src_ok) and src_ex is not None and src_ex > 0.20,
          "source excess {}".format(src_ex))

    cat = D.discover(df, group_by="person_id")
    bp = B.build(df, cat, group_by="person_id", k=10)

    # ---- the contract carries it ------------------------------
    mg = ((bp.get("columns") or {}).get(col) or {}).get("marginal") or {}
    carry = mg.get("carry")
    check("the blueprint PUBLISHES the carry rate",
          isinstance(carry, dict) and carry.get("excess") is not None,
          "carry={}".format(carry))
    if isinstance(carry, dict):
        check("it publishes the COINCIDENCE FLOOR beside the rate",
              carry.get("coincidence_floor") is not None,
              "a recurrence means nothing without the floor")
        check("the published excess is the measured one",
              abs(float(carry.get("excess") or 0.0)
                  - float(src_ex or 0.0)) < 1e-6,
              "{} vs {}".format(carry.get("excess"), src_ex))
        check("nothing per-token or per-patient is published",
              set(carry) <= {"recurrence", "coincidence_floor",
                             "excess", "pairs"},
              "keys {}".format(sorted(carry)))

    n_pat = df["person_id"].nunique()
    off, rep_off = run(bp, n_pat, 11, False)
    on, rep_on = run(bp, n_pat, 11, True)

    # ---- OFF is untouched -------------------------------------
    check("OFF records no carry",
          not rep_off.get("token_carry_asked"),
          "a dial that is off must leave no trace")
    check("ON records what it ASKED for",
          bool(rep_on.get("token_carry_asked")),
          "an unrecorded ask cannot be told from a dead dial")

    ex_off, _ = excess_of(off)
    ex_on, _ = excess_of(on)
    check("OFF loses the carry-over",
          (ex_off or 0.0) < 0.5 * float(src_ex),
          "off excess {} against source {}".format(ex_off, src_ex))
    check("ON carries MORE than OFF",
          (ex_on or 0.0) > (ex_off or 0.0) + 0.02,
          "off {} on {}".format(ex_off, ex_on))

    # ---- and it does not buy that by wrecking the neighbours ---
    ssh, ssz, sem = tok_stats(df, col)
    drift = {}
    for tag, frame in (("OFF", off), ("ON", on)):
        gsh, gsz, gem = tok_stats(frame, col)
        drift[tag] = max((abs(gsh.get(t, 0.0) - v)
                          for t, v in ssh.items()), default=0.0)
        check("{}: the published size grid still decides the size"
              .format(tag),
              abs(gsz - ssz) <= 0.35,
              "mean size {:.3f} against source {:.3f}".format(gsz, ssz))
        check("{}: the empty share is unmoved".format(tag),
              abs(gem - sem) <= 0.05,
              "empty {:.3f} against source {:.3f}".format(gem, sem))
    check("OFF: token shares stay inside 0.05",
          drift["OFF"] <= 0.05,
          "worst drift {:.4f}".format(drift["OFF"]))
    # THE CARRY COSTS THE SHARES, AND THE COST IS PINNED RATHER
    # THAN HIDDEN. An acute token is offered as often as a chronic
    # one and does not come back, so its share rises - measured at
    # 0.284 in the source against 0.376 generated with the solve
    # blind to the carry. This is the price the flag is OFF for.
    check("ON: the carry costs the shares, and it is bounded",
          drift["ON"] <= 0.08,
          "worst drift {:.4f} against {:.4f} with the dial off"
          .format(drift["ON"], drift["OFF"]))
    check("ON: the carry is what moved them",
          drift["ON"] > drift["OFF"],
          "a cost nobody can see is a cost nobody priced")

    # ---- THE WEIGHT SOLVE MUST SEE THE CARRY, which is what
    # halves that cost. The solve exists so the drawn shares
    # measure back, and it can only do that by measuring the draw
    # generation will actually make - a sample with no previous
    # visit in it calibrates a draw that never happens.
    _tw = G._token_weights

    def _blind(mm, sizes, seed, within=None, ctx_fn=None,
               cross=None, prev=None, carry_p=0.0):
        return _tw(mm, sizes, seed, within=within, ctx_fn=ctx_fn,
                   cross=cross, prev=None, carry_p=0.0)

    G._token_weights = _blind
    try:
        blind_g, _ = run(bp, n_pat, 11, True)
    finally:
        G._token_weights = _tw
    bsh, _bz, _be = tok_stats(blind_g, col)
    bworst = max((abs(bsh.get(t, 0.0) - v)
                  for t, v in ssh.items()), default=0.0)
    check("a solve blind to the carry costs MORE of the shares",
          bworst > drift["ON"] + 0.02,
          "blind {:.4f} against {:.4f}".format(bworst, drift["ON"]))

    # ---- SUPPLYING THE PREVIOUS VISIT MUST CHANGE NOTHING ON
    # ITS OWN. The dial is `carry_p > 0`, not the presence of a
    # previous row, so a blueprint that publishes a carry while the
    # dial is off has to generate exactly what it always did. This
    # is the in-suite half of the claim; the whole of it was
    # checked against a HEAD worktree, where the patched sampler
    # with the dial off produced a byte-identical frame.
    mg2 = dict(mg)
    toks = mg2.get("tokens") or []
    if toks:
        ks = [2] * 200
        prev = np.arange(-1, 199, dtype=np.int64)
        a = G._draw_list_sized(mg2, ks, np.random.RandomState(5),
                               prev=prev, carry_p=0.0)
        b = G._draw_list_sized(mg2, ks, np.random.RandomState(5),
                               prev=None, carry_p=0.0)
        check("a previous visit with carry_p 0 consumes no draw",
              list(a) == list(b),
              "the dial is the probability, not the row map")

    # ---- THE PATIENT RESTRICTION IS WHAT MAKES THE CARRY
    # SURVIVE, and without it the carry is not weakened but
    # ERASED. `_informative_sets` rearranges which row holds which
    # set AFTER the draw, so a GLOBAL permutation moves a
    # patient's set onto another patient entirely.
    _real_inf = G._informative_sets

    def _global(cn, mm, base, routed, outd, r, masks=None,
                fixed_sizes=None, solve_token_targets=True,
                patient=None, patient_blocks=False):
        return _real_inf(cn, mm, base, routed, outd, r, masks,
                         fixed_sizes=fixed_sizes,
                         solve_token_targets=solve_token_targets,
                         patient=None, patient_blocks=False)

    def _confined(cn, mm, base, routed, outd, r, masks=None,
                  fixed_sizes=None, solve_token_targets=True,
                  patient=None, patient_blocks=False):
        return _real_inf(cn, mm, base, routed, outd, r, masks,
                         fixed_sizes=fixed_sizes,
                         solve_token_targets=solve_token_targets,
                         patient=patient, patient_blocks=False)

    def _none(cn, mm, base, routed, outd, r, masks=None,
              fixed_sizes=None, solve_token_targets=True,
              patient=None, patient_blocks=False):
        return base, None

    G._informative_sets = _none
    try:
        norear, _ = run(bp, n_pat, 11, True)
    finally:
        G._informative_sets = _real_inf
    ex_nr, _ = excess_of(norear)

    G._informative_sets = _global
    try:
        unres, _ = run(bp, n_pat, 11, True)
    finally:
        G._informative_sets = _real_inf
    ex_un, _ = excess_of(unres)
    check("the patient restriction is LOAD-BEARING",
          (ex_on or 0.0) > (ex_un or 0.0) + 0.05,
          "blocks {} against unrestricted {}".format(ex_on, ex_un))
    check("unrestricted, the carry is ERASED rather than weakened",
          abs(ex_un or 0.0) < 0.05,
          "unrestricted excess {}".format(ex_un))

    # ---- AND BLOCKS RATHER THAN CONFINING WITHIN THE PATIENT,
    # which is a correction to the first version of this pass.
    # Confining the permutation INSIDE each patient keeps only
    # half the carry, and against a PATIENT-LEVEL driver it serves
    # the token relationship at exactly what not rearranging at
    # all serves it - so it paid the whole cost for half the
    # benefit. A block moves a patient's whole SEQUENCE of sets to
    # another patient's rows in order, so every consecutive pair
    # survives and the carry is kept essentially intact.
    G._informative_sets = _confined
    try:
        conf, _ = run(bp, n_pat, 11, True)
    finally:
        G._informative_sets = _real_inf
    ex_cf, _ = excess_of(conf)
    check("BLOCKS keep more of the carry than confining within one",
          (ex_on or 0.0) > (ex_cf or 0.0) + 0.05,
          "blocks {} against within-patient {}".format(ex_on, ex_cf))
    check("and blocks keep essentially ALL of it",
          (ex_on or 0.0) > 0.9 * (ex_nr or 0.0),
          "blocks {} against no rearrangement {}".format(
              ex_on, ex_nr))

    # ---- AND WHAT THE RESTRICTION COSTS STAYS VISIBLE. The
    # rearrangement reports what each routed child was asked for
    # and what it got; confining it to the patient lowers those,
    # and a tier that stopped reporting them would hide its own
    # price. A fidelity gain whose cost is unreported is the one
    # shape this project refuses outright.
    check("the rearrangement RAN at all",
          bool(rep_on.get("sets_informed")),
          "without routing, every check about restraining the "
          "rearrangement passes while testing nothing")
    _si = (rep_on.get("sets_informed") or [{}])[0]
    check("and it ran on a STRONG routed child",
          max(_si.get("skills") or [0.0]) > 0.5,
          "skills {} - a weak child cannot price the restriction"
          .format(_si.get("skills")))

    # ---- THE SOLVE'S SAMPLE, AT THE SCALE WHERE IT ENGAGES.
    # Below 4,000 rows the solve already uses every row in order,
    # so the ordered-sample branch is UNREACHABLE on the fixture
    # above - the mutation making the sample unordered broke
    # nothing there, which is a statement about the fixture rather
    # than about the branch. Above the cap the solve samples, and
    # an unordered sample has no previous visit in it, so the
    # carry can never fire inside the solve and the weights come
    # back exactly as a blind solve's.
    if toks:
        big = [2] * 5200
        bprev = np.arange(-1, 5199, dtype=np.int64)
        _t1, w_carry = G._token_weights(mg2, big, 7,
                                       prev=bprev, carry_p=0.6)
        _t2, w_blind = G._token_weights(mg2, big, 7,
                                       prev=None, carry_p=0.0)
        moved = (0.0 if (w_carry is None or w_blind is None)
                 else float(np.max(np.abs(
                     np.asarray(w_carry) - np.asarray(w_blind)))))
        # THE BAR SITS BETWEEN TWO MEASURED VALUES, not at zero.
        # An unordered sample is not inert: a random draw of 4,000
        # of 5,200 rows still happens to contain adjacent pairs, so
        # the carry fires occasionally and the weights move a
        # little. Measured ON THIS MARGINAL - ordered 0.034367
        # against unordered 0.007684, a 4.5x separation.
        #
        # TWO EARLIER BARS WERE BELOW BOTH VALUES AND PASSED THE
        # MUTATION: 1e-6, and then 0.006 taken from a DIFFERENT
        # fixture's marginal. A bar quoted from the wrong column is
        # the same fault as a number quoted from the wrong file.
        check("above the sampling cap the solve SEES the carry",
              moved > 0.02,
              "weights moved {:.6f}; ordered reads 0.034367 and an "
              "unordered sample 0.007684".format(moved))

    # ---- THE ROUTE THE CLI ACTUALLY TAKES. Everything above
    # sets the module CONSTANT; `run_discovery` passes a
    # PARAMETER, and those are different code. This project
    # already records sixteen checks staying green over a dial
    # that did nothing because every one of them set the constant
    # directly, so the parameter is exercised here and the
    # recording is asserted beside it - a dial the run cannot say
    # it was called with is one a control arm cannot be built
    # from.
    G.TOKEN_CARRY = False
    try:
        p_on = G.generate(bp, n_patients=n_pat, seed=11,
                          token_carry=True)
        p_off = G.generate(bp, n_patients=n_pat, seed=11,
                           token_carry=False)
    finally:
        G.TOKEN_CARRY = False
    ex_pon, _ = excess_of(p_on)
    ex_poff, _ = excess_of(p_off)
    check("the PARAMETER carries, not just the module constant",
          (ex_pon or 0.0) > (ex_poff or 0.0) + 0.02,
          "parameter on {} against off {}".format(ex_pon, ex_poff))
    check("and it agrees with the constant",
          abs((ex_pon or 0.0) - (ex_on or 0.0)) < 1e-9,
          "parameter {} against constant {}".format(ex_pon, ex_on))

    from synthkit import pipeline as PLN
    import argparse as _ap
    _ns = _ap.Namespace(token_carry=True)
    check("the run RECORDS that it was called with the carry",
          PLN._generate_args.__doc__ is not None
          and bool(_generate_arg(PLN, _ns)),
          "an unrecorded dial makes a control arm unbuildable")

    # ---- WHICH PATIENTS MAY EXCHANGE A BLOCK, on planted input.
    # The fixture above gives every patient the same visit count,
    # so grouping by count is vacuous there and a mutation keying
    # them all into ONE group broke nothing. Ragged counts are
    # what the guard is about, and a ragged swap does not degrade
    # quietly - numpy raises on the assignment.
    _pat = np.array([0, 0, 0, 1, 1, 2, 2, 2], dtype=np.int64)
    _ro, _bk = G.block_groups(_pat, None, len(_pat))
    check("a block group holds only patients of equal visit count",
          all(len({len(_ro[p]) for p in ps}) == 1
              for ps in _bk.values()),
          "groups {}".format({k: v for k, v in _bk.items()}))
    check("and patients of DIFFERENT counts are kept apart",
          sorted(len(v) for v in _bk.values()) == [1, 2],
          "two 3-visit patients may swap, the 2-visit one may not: "
          "{}".format({k: v for k, v in _bk.items()}))
    # THE TWO 3-VISIT PATIENTS MUST DIFFER IN THEIR SIZE SEQUENCE
    # or this check cannot reach the guard: with (1,2,1) and
    # (1,2,1) they share a group whether or not the sizes are
    # consulted, and the mutation that drops the size term passed.
    _sz = [1, 2, 1, 1, 1, 2, 1, 1]
    _ro2, _bk2 = G.block_groups(_pat, _sz, len(_pat))
    check("a declared size identity splits them further",
          len(_bk2) == 3 and all(len(v) == 1 for v in _bk2.values()),
          "a set drawn at one row's count may not land on a row "
          "holding a different one: {}".format(
              {k: v for k, v in _bk2.items()}))
    check("and the rows of a patient come back IN ORDER",
          all(list(v) == sorted(v) for v in _ro.values()),
          "a block carries the patient's sequence, so its order is "
          "the thing being preserved")

    # ---- a column with no readable carry publishes NOTHING ----
    flat = df.copy()
    flat = flat[flat["visit_number"] == 1].reset_index(drop=True)
    m2 = PERS.measure(flat, "person_id", None, columns=[col])
    check("one visit each: the measure REFUSES rather than reads 0",
          not m2.get("published"),
          "absent is not the same fact as zero: {}".format(
              m2.get("why")))

    print("")
    if FAIL:
        print("{} of {} checks failed.".format(FAIL, N))
        sys.exit(1)
    print("All {} checks passed.".format(N))


main()
