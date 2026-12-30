"""The sign-off page - one roll-up a decision-maker signs.

    python scripts/signoff.py RUNDIR -o SIGNOFF.html

Everything a release decision needs, on one page, from artifacts
the run already wrote - fidelity.json, blueprint.json,
provenance.json - never recomputed, so this page and the Verdict
station cannot disagree (the gate verdicts come from synthkit.gate,
the ONE place they are defined). The privacy posture is stated in
the non-overclaiming words, with the measured counts beside it, and
the signature block says exactly what signing accepts.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

INK = "#1d1d1f"
GRAY = "#6e6e73"
RED = "#8c1515"
GREEN = "#2e7d55"
RULE = "#e3e3e6"

CSS = """
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',
  Helvetica,Arial,sans-serif;color:%(ink)s;background:#fff;
  margin:0;font-size:14px;line-height:1.55}
.wrap{max-width:880px;margin:0 auto;padding:48px 32px}
h1{font-size:26px;font-weight:700;letter-spacing:-.02em;margin:0}
h2{font-size:17px;font-weight:700;margin:32px 0 6px;
  padding-top:18px;border-top:1px solid %(rule)s}
.sub{color:%(gray)s;margin:4px 0 0}
.gate{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}
.chip{font-size:11.5px;font-weight:700;padding:4px 10px;
  border-radius:6px}
.chip.ok{background:#f2f2f4;color:%(ink)s}
.chip.bad{background:%(red)s;color:#fff}
.met{font-size:15px;font-weight:750;margin:8px 0}
.met.ok{color:%(green)s}.met.bad{color:%(red)s}
table{border-collapse:collapse;font-size:13px;margin:10px 0}
th{font-weight:600;text-align:left;color:%(gray)s;
  border-bottom:1px solid %(rule)s;padding:5px 18px 5px 0}
td{padding:5px 18px 5px 0;border-bottom:1px solid #f0f0f2;
  font-variant-numeric:tabular-nums}
.note{color:%(gray)s;font-size:12.5px;margin:6px 0}
.sig{margin-top:28px;padding:16px 20px;border:1px solid
  %(rule)s;border-radius:12px}
.sig .line{margin:22px 0 4px;border-bottom:1px solid %(ink)s;
  width:320px;height:18px}
.sig .lbl{color:%(gray)s;font-size:11.5px}
.footer{margin-top:36px;padding-top:14px;border-top:1px solid
  %(rule)s;color:%(gray)s;font-size:12px}
""" % {"ink": INK, "gray": GRAY, "red": RED, "green": GREEN,
       "rule": RULE}


def esc(x):
    return html.escape(str(x))


def _read_json(path):
    """A supplied artifact, or None. Never raises: a sign-off
    page that dies on a missing optional file is worse than one
    that says the file is missing."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:                               # noqa: BLE001
        return None


def _atk_result(d):
    """The headline an attack battery writes, in its own words."""
    # THE NAMES ARE THE BATTERIES' OWN, READ FROM THEM RATHER
    # THAN REMEMBERED. `attribute_disclosure.py` writes
    # `excess_mean`, not `excess` - so this page rendered "no
    # headline field this page recognises" on a run that HAD the
    # measurement, which is the wrong-key fault this file records
    # for the determination package reading `fidelity.nn_ratio`
    # when a real run writes `fidelity.reconstruction`. A page
    # somebody signs is the worst place for it.
    for k in ("worst_auc_max", "worst_auc", "excess_mean",
              "excess", "share_of_control"):
        if isinstance(d, dict) and d.get(k) is not None:
            v = d[k]
            return "{} {}".format(
                k.replace("_", " "),
                "{:+.4f}".format(v) if isinstance(v, float) else v)
    return "no headline field this page recognises"


def _atk_control(d):
    """The control, and ABSENT is its own answer - a battery that
    recorded no control did not prove its attack can fail."""
    if not isinstance(d, dict):
        return "not recorded"
    # AND A LIST IS NOT A CONTROL. `positive_control` in the
    # attribute battery is the PER-SEED detail, so naming it
    # first dumped three dicts into a table cell where a reader
    # needs one number and whether it cleared its bar. The
    # battery already decides that at its own site and travels
    # the flag as `control_fired`; it is READ here, never
    # re-derived, because two halves computing one privacy
    # threshold is a fault this project has already paid for.
    if d.get("control_mean_excess") is not None:
        fired = d.get("control_fired")
        bar = d.get("control_bar")
        return "excess {:+.4f}{}{}".format(
            float(d["control_mean_excess"]),
            "" if bar is None else " against a bar of "
            "{:+.4f}".format(float(bar)),
            "" if fired is None else
            (" - FIRED" if fired else
             " - DID NOT FIRE, so the result is not evidence"))
    for k in ("control_caught", "control", "positive_control"):
        if d.get(k) is not None:
            v = d[k]
            if isinstance(v, list):
                return "{} recorded over {} seed(s)".format(
                    k.replace("_", " "), len(v))
            return "{} {}".format(k.replace("_", " "), v)
    return "NOT RECORDED - so this result is not evidence"


def build_signoff(run_dir, membership=None, attribute=None,
                  linkage=None):
    """Return (html, meta) from the run's own artifacts.

    THE ATTACK RESULTS ARE PASSED IN, not discovered. They are
    produced by separate batteries against separate adversaries
    and the determination package takes them the same way, so
    this page takes them the same way too rather than inventing
    a second convention. Absent, the page SAYS the numbers are
    not here - see below for why that matters.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from synthkit import gate as _gate
    run = Path(run_dir)
    fid = json.loads((run / "fidelity.json").read_text(
        encoding="utf-8"))
    bp = json.loads((run / "blueprint.json").read_text(
        encoding="utf-8"))
    prov = {}
    if (run / "provenance.json").exists():
        prov = json.loads((run / "provenance.json").read_text(
            encoding="utf-8"))
    verdict = _gate.assess(fid)
    s = fid.get("summary") or {}
    contradictions = len(fid.get("contradictions") or [])
    disobedience = len(fid.get("disobedience") or [])

    # privacy counts, straight off the contract
    k = 10
    invented, suppressed, unpub = [], [], []
    knotcost = []
    for c, spec in (bp.get("columns") or {}).items():
        m = (spec or {}).get("marginal") or {}
        k = int(m.get("bounds_are_k_anonymous") or k)
        if m.get("invented_labels"):
            invented.append(c)
        if m.get("suppressed_levels"):
            suppressed.append(c)
        v = m.get("unpublishable_row_share")
        if v:
            unpub.append((c, float(v)))
        # WHAT THE INTERIOR-KNOT SCREEN COST THIS COLUMN. An
        # interior quantile is an order statistic, so on a thin
        # column it is one person's recorded value - the same
        # argument the published bounds already rest on. The knot
        # published instead is the mean of a window backed by k
        # distinct patients, and this is how far that moved the
        # grid, in units of the column's own spread. It belongs on
        # the page somebody signs because it is a price PAID for
        # privacy rather than a fidelity defect.
        _ks = m.get("knot_screen_worst_sd")
        if _ks:
            knotcost.append((c, float(_ks)))

    build = prov.get("build")
    build_id = (build.get("id", "unknown")
                if isinstance(build, dict) else str(build or "?"))
    src = prov.get("source") or {}

    body = []
    body.append("<h1>Release sign-off</h1>")
    body.append('<p class="sub">run `{}` &middot; build {} '
                "&middot; source: {} row(s), {} patient(s) "
                "&middot; this page is assembled from the run's "
                "own artifacts and recomputes nothing.</p>".format(
                    esc(run.name), esc(build_id),
                    esc(src.get("rows_read", "?")),
                    esc(src.get("patients", "?"))))

    # the gate
    body.append("<h2>The gate</h2>")
    body.append('<p class="met {}">{}</p>'.format(
        "ok" if verdict["met"] else "bad",
        "MET on all {} criteria".format(len(verdict["criteria"]))
        if verdict["met"] else
        "NOT MET &mdash; " + ", ".join(
            c["name"] for c in verdict["criteria"]
            if not c["ok"])))
    body.append('<div class="gate">' + "".join(
        '<span class="chip {}">{} {}</span>'.format(
            "ok" if c["ok"] else "bad",
            "PASS" if c["ok"] else "FAIL", esc(c["name"]))
        for c in verdict["criteria"]) + "</div>")
    # THE DISTANCE, BESIDE THE VERDICTS AND MARKED AS NOT ONE.
    # Every criterion here is a pass/fail on the pairs the
    # SOURCE relates; this is a continuous distance over EVERY
    # pair, and it is the form the commercial tools publish, so
    # a reader comparing vendors has the same number on both
    # sides. Printed only when the run carries it - absent is
    # not the same fact as zero.
    _tv = verdict.get("tvd") or {}
    if _tv.get("accuracy") is not None:
        body.append(
            '<p class="note"><b>Distance (not a criterion):</b> '
            'accuracy {:.4f} &mdash; univariate {:.4f}, '
            'bivariate {:.4f} over {} pair(s). Total '
            'variation distance on discretised '
            'distributions over EVERY pair, not only the '
            'related ones; 1.0 is identical. This is the '
            'form MOSTLY AI and SDV publish, so it can be '
            'compared directly.</p>'.format(
                _tv["accuracy"], _tv.get("univariate") or 0.0,
                _tv.get("bivariate") or 0.0,
                _tv.get("pairs_measured")))

    # SHAPE, which no criterion above asks about. The per-column
    # criteria are PRESENCE, CENTRE and SPREAD; the pair criteria
    # are rank correlations. A column can pass all of them with
    # most of its rows on one value - which is what
    # `procedure_quantity` did for months - and this is the page
    # somebody signs.
    # HOW SEVERAL COLUMNS MOVE TOGETHER ACROSS VISITS, which no
    # criterion above asks either. `dynamics tracked` grades each
    # column's own course and the pair criteria are correlations
    # WITHIN a visit, so a relationship that acts only ACROSS
    # visits is invisible to both - and a file with the coupling
    # destroyed passes every criterion on this page. Reported here
    # because this is the page somebody signs.
    # HOW A PATIENT'S VISITS ARE SPACED, which no criterion above
    # asks either and which a clinician reading charts sees
    # immediately. A paired arm on the whole extract moved the
    # drift from 0.0918 to zero and left all NINE criteria
    # identical, on two files differing by 5,220 rows - so the
    # blindness is measured rather than assumed, and this is the
    # page somebody signs.
    _vsp = verdict.get("visit_spacing") or {}
    _sd = _vsp.get("same_day_drift")
    if _sd is not None:
        _vg = (_vsp.get("generated") or {}).get("same_day_share")
        _vs = (_vsp.get("source") or {}).get("same_day_share")
        body.append(
            '<p class="note"><b>Visit spacing (not a '
            'criterion):</b> the share of a patient\'s '
            'consecutive visits falling on the SAME DAY is {} '
            'here against {} in the source &mdash; episodes '
            'rather than an even spread. No criterion above asks '
            'this, so a file whose visits are spaced wrongly '
            'passes them all.</p>'.format(
                "n/a" if _vg is None else "{:.1%}".format(_vg),
                "n/a" if _vs is None else "{:.1%}".format(_vs)))
    elif _vsp.get("note") or _vsp:
        body.append(
            '<p class="note"><b>Visit spacing (not a '
            'criterion):</b> NOT READABLE on this run &mdash; '
            'spacing needs a time axis on both tables, and an '
            'absent reading is not a clean one.</p>')

    _cl = verdict.get("cross_lag") or {}
    if _cl.get("off_compared"):
        _ot, _oc = _cl["off_tracked"], _cl["off_compared"]
        _nr = _cl.get("not_readable") or 0
        body.append(
            '<p class="note"><b>Cross-column course (not a '
            'criterion):</b> {} of {} cross-column lagged '
            'effect(s) THE SOURCE ACTUALLY CARRIES survived '
            '&mdash; one column at the '
            'previous visit acting on ANOTHER at this one, '
            'holding the rest fixed. No criterion above asks '
            'this: shuffling a column within each patient leaves '
            'its marginal byte-identical and passes them all.{}'
            '</p>'.format(
                _ot, _oc,
                (' {} entry/entries were NOT READABLE &mdash; '
                 'their own sampling noise reaches the bar, which '
                 'is a statement about the cohort rather than the '
                 'synthetic data.').format(_nr) if _nr else ''))
    elif _cl.get("why"):
        body.append(
            '<p class="note"><b>Cross-column course (not a '
            'criterion):</b> not measured on this run &mdash; '
            '{}.</p>'.format(_cl["why"]))

    _mv = verdict.get("marginals") or {}
    if not _mv.get("columns_measured") and _mv.get("no_power"):
        body.append(
            '<p class="note"><b>Marginal shape (not a '
            'criterion):</b> NOT READABLE on this run &mdash; all '
            '{} numeric column(s) have too few recorded values '
            'for the share bar to mean anything, so any number '
            'here would be sampling noise. That is a statement '
            'about the size of the cohort rather than about the '
            'synthetic data, and an unread column is not a clean '
            'one.</p>'.format(len(_mv.get("no_power") or [])))
    if _mv.get("columns_measured"):
        _off = _mv.get("off_source") or []
        if _off:
            body.append(
                '<p class="note"><b>Marginal shape (not a '
                'criterion):</b> {} of {} numeric column(s) '
                'have more than the share bar of their rows in '
                'the wrong band against the ORIGINAL, worst '
                '{:.4f} &mdash; {}. Of those, the ones '
                'the generator is responsible for are: {}. A '
                'generator that copied the original verbatim '
                'would score perfectly here, so this speaks to '
                'shape and not at all to privacy.</p>'.format(
                    len(_off), _mv.get("columns_measured"),
                    _mv.get("worst_source_vs_output") or 0.0,
                    ", ".join(_off[:8]),
                    ", ".join(_mv.get("sampler_faults") or [])
                    or "none; every gap here is the published "
                       "summary rather than the draw"))
        else:
            body.append(
                '<p class="note"><b>Marginal shape (not a '
                'criterion):</b> all {} numeric column(s) track '
                'both their own published summary and the '
                'original.</p>'.format(_mv["columns_measured"]))
    body.append("<table><tr><th>criterion</th><th>reading</th>"
                "</tr>" + "".join(
                    "<tr><td>{}</td><td>{}</td></tr>".format(
                        esc(c["name"]), esc(c["detail"]))
                    for c in verdict["criteria"]) + "</table>")
    body.append('<p class="note">{} contradiction(s) among '
                "published numbers; {} disobeyed declaration(s). "
                "The same criteria, from the same module, drive "
                "the Verdict station and scripts/m0_gate.py - the "
                "three cannot disagree.</p>".format(
                    contradictions, disobedience))

    # THE GOVERNANCE CONTRACT - what the run did, signed. Read
    # from provenance, never recomputed; every field was written
    # off the fitted engine itself. For a neural run this block
    # CANNOT be silently absent: a run that will not state its
    # rules is a finding on this page, not a blank.
    gen_name = str(prov.get("generator", ""))
    contract = prov.get("contract")
    if contract:
        t = contract.get("tiers", {})
        body.append("<h2>What this run did, signed</h2>")
        rows_c = []
        rows_c.append("privacy floor k = {}; k-aware blur {}; "
                      "denoising sd {}".format(
                          contract.get("k"),
                          "on" if contract.get("k_blur")
                          else "off",
                          contract.get("denoise_sd")))
        rows_c.append("training split {}/{} (held-out patients "
                      "feed the memorization tripwire); token "
                      "cap {} per set column".format(
                          contract.get("split", {}).get(
                              "train_share"),
                          contract.get("split", {}).get(
                              "holdout_share"),
                          contract.get("token_cap")))
        rows_c.append("tiers enforced from the source: {} size "
                      "identit(ies), {} arithmetic, {} "
                      "near-twin(s), {} sparse coupling(s), {} "
                      "conditional quota(s)".format(
                          t.get("size_identities", 0),
                          t.get("linear_identities", 0),
                          t.get("near_identities", 0),
                          t.get("sparse_couplings", 0),
                          t.get("conditional_quotas", 0)))
        ca = t.get("clusters_adopted", [])
        cr = t.get("clusters_rejected", [])
        if ca or cr:
            rows_c.append("joint clusters: {} adopted as "
                          "published pattern objects{}; {} "
                          "REJECTED because their k-cleared "
                          "patterns cover too little of their "
                          "own co-presence ({}) - the k rule "
                          "declining to publish a joint is "
                          "privacy by design".format(
                              len(ca),
                              " (" + ", ".join(
                                  "{} m{} p{}".format(
                                      esc(c["column"]),
                                      c["members"],
                                      c["patterns"])
                                  for c in ca[:4]) + ")"
                              if ca else "",
                              len(cr),
                              ", ".join(
                                  "{} {:.0%}".format(
                                      esc(c["column"]),
                                      c["coverage"])
                                  for c in cr[:4])))
        for rc in rows_c:
            body.append('<p class="note">' + rc + "</p>")
        rel = contract.get("release")
        if rel:
            req = rel.get("strength_requested")
            ach = rel.get("strength_achieved")
            parts_r = []
            if req is not None and req < 1.0:
                parts_r.append(
                    "Release-fidelity dial set to {:.0%}: learned "
                    "relationship strength was deliberately "
                    "diluted for sharing{}. Column distributions "
                    "are UNCHANGED - only the strength of "
                    "relationships between columns is reduced."
                    .format(req,
                            " - generated relationships measured "
                            "at {:.0%} of source strength".format(
                                ach) if ach is not None else ""))
            for sr in rel.get("suppressed", []):
                ac = sr.get("achieved_corr")
                parts_r.append(
                    "Relationship {} SUPPRESSED - it does not "
                    "exist in this file{}.".format(
                        esc(sr.get("pair", "")),
                        " (measured correlation {:+.3f})".format(
                            ac) if ac is not None else ""))
            for pz in rel.get("poisoned", []):
                parts_r.append(
                    "Relationship {} POISONED - deliberately set "
                    "to {:+.2f} (its true value is different). A "
                    "model trained on this file learns the "
                    "planted value, not the real one; the true "
                    "and planted values are both on record, so "
                    "this remains a gradeable test.".format(
                        esc(pz.get("pair", "")),
                        pz.get("achieved",
                               pz.get("requested", 0.0))))
            auto = rel.get("auto_suppressed_top", [])
            if auto:
                parts_r.append(
                    "MINIMUM-SHAREABLE release: the {} strongest "
                    "relationship(s) in the source were "
                    "auto-detected and removed - {}. The most "
                    "extractable patterns are gone; the "
                    "clinically ordinary ones remain.".format(
                        len(auto),
                        ", ".join("{} (source {:+.2f})".format(
                            esc(a.get("pair", "")),
                            a.get("source_corr", 0.0))
                            for a in auto)))
            if parts_r:
                body.append("<h2>Release controls (value "
                            "extraction)</h2>")
                for pr in parts_r:
                    body.append('<p class="note">' + pr + "</p>")
                body.append('<p class="note">These controls '
                            "reduce what a recipient can learn "
                            "from shared patterns. What survives "
                            "the strongest dilution is arithmetic "
                            "that must hold for the file to be "
                            "valid (for example, a count equal to "
                            "a list's length), never "
                            "institution-specific pattern.</p>")
        body.append('<p class="note"><b>'
                    + esc(contract.get("posture", ""))
                    + "</b></p>")
    elif "neural" in gen_name:
        body.append("<h2>What this run did, signed</h2>")
        body.append('<p class="note"><b>No governance contract '
                    "found in this neural run's provenance.</b> "
                    "A run that does not state its rules "
                    "predates the contract or lost it - that is "
                    "a finding, and this page will not pretend "
                    "otherwise.</p>")

    # privacy posture - the non-overclaiming words, with counts
    body.append("<h2>Privacy posture</h2>")
    parts = []
    parts.append("Every number the contract publishes describes at "
                 "least {} patients; stored extremes are averages "
                 "over the {} most extreme patients, never one "
                 "person's value.".format(k, k))
    if suppressed:
        parts.append("{} column(s) had sub-{} levels suppressed "
                     "({}).".format(len(suppressed), k,
                                    esc(", ".join(suppressed[:4]))))
    if invented:
        parts.append("{} column(s) publish INVENTED labels because "
                     "no real label cleared the floor ({}).".format(
                         len(invented),
                         esc(", ".join(invented[:4]))))
    if unpub:
        parts.append("List columns carry rows whose every token "
                     "sits below the floor: " + ", ".join(
                         "{} {:.0%}".format(esc(c), v)
                         for c, v in unpub[:4]) + ".")
    body.append('<p class="note">' + " ".join(parts) + "</p>")
    if knotcost:
        knotcost.sort(key=lambda t: -t[1])
        body.append(
            '<p class="note"><b>What the interior-knot screen '
            'cost:</b> a published quantile is an order '
            'statistic, so on a thin column it is one person\'s '
            'recorded value &mdash; the same argument the '
            'published minimum and maximum already rest on. Each '
            'interior knot here is the mean of a window backed by '
            'at least {} distinct patients instead. The furthest '
            'any column\'s grid moved as a result is <b>{:.4f}</b> '
            'of that column\'s own spread ({}); {} of {} numeric '
            'columns record a cost at all. This is a price paid '
            'FOR privacy, not a fidelity defect.</p>'.format(
                k, knotcost[0][1], esc(knotcost[0][0]),
                len(knotcost), len(bp.get("columns") or {})))
    body.append('<p class="note"><b>k-anonymous publication is '
                "NOT differential privacy.</b> Membership and "
                "attribute-disclosure attacks are run with "
                "positive controls - an attack that cannot catch a "
                "cheating generator proves nothing - and their "
                "results are a floor measured on one cohort, not a "
                "certificate. Effect curves, interaction surfaces "
                "and dynamics have not been audited to the same "
                "standard as the published marginals.</p>")

    # THE ATTACK NUMBERS, OR A PLAIN STATEMENT THAT THEY ARE NOT
    # HERE. The paragraph above describes the attack posture in
    # prose, and for a long time that was ALL this page carried -
    # so somebody signing it could reasonably believe the
    # measured results were accounted for. They were not: this
    # page reads blueprint.json, fidelity.json and
    # provenance.json and nothing else. An omission that reads
    # as reassurance is the fault this project refuses
    # everywhere, and it was sitting on the one page a person
    # puts their name to.
    _atk = [("membership inference", membership),
            ("attribute disclosure", attribute),
            ("linkage", linkage)]
    _have = [(nm, _read_json(p)) for nm, p in _atk if p]
    _have = [(nm, d) for nm, d in _have if d]
    if _have:
        body.append("<h3>Attack results, as supplied</h3>")
        rows = ["<table><tr><th>attack</th><th>result</th>"
                "<th>positive control</th></tr>"]
        for nm, d in _have:
            rows.append(
                "<tr><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                    esc(nm), esc(_atk_result(d)),
                    esc(_atk_control(d))))
        rows.append("</table>")
        body.append("".join(rows))
        body.append('<p class="note">A result without its control '
                    'is not evidence - a clean number from an '
                    'attack that cannot fail is the worst kind of '
                    'clean, so both columns are shown or the row '
                    'says the control is missing.</p>')
    else:
        body.append(
            '<p class="note"><b>THIS PAGE CARRIES NO MEASURED '
            'ATTACK NUMBERS.</b> None were supplied to it. The '
            'paragraph above describes the posture, not a result '
            'on this run - so do not read it as one. The '
            'measurements exist and are produced by the attack '
            'batteries; pass them to <code>synthkit signoff</code> '
            'or read them in the determination package '
            '(<code>synthkit determination</code>), which takes '
            'the same three files.</p>')

    # fidelity summary
    body.append("<h2>Fidelity, summarized</h2>")

    def frac(a, b):
        return "{} / {}".format(a if a is not None else "?",
                                b if b is not None else "?")
    rows = [
        ("columns present at the source rate",
         frac(s.get("coverage_ok"), s.get("columns"))),
        ("numeric centers within a tenth of spread",
         frac(s.get("centre_ok"), s.get("numeric"))),
        ("relationships keeping direction",
         frac(s.get("pairs_sign_ok"), s.get("pairs"))),
        ("relationships within 0.2",
         frac(s.get("pairs_close"), s.get("pairs"))),
        ("inverted relationships",
         str(s.get("pairs_inverted"))),
        # THE DENOMINATOR IS NOT THE CONTRACT, and a sign-off page
        # is the last place to imply it is: this read 6/9 on an
        # extract publishing 281 curves.
        ("effect-curve shapes tracked",
         frac(s.get("shapes_ok"), s.get("shapes_compared"))
         + ("  (graded {} of the {} curves the contract "
            "publishes{})".format(
                s.get("shapes_compared"), s.get("shapes_published"),
                "; {} NOT READABLE - their own sampling noise "
                "reaches the bar".format(
                    s.get("shapes_not_readable"))
                if s.get("shapes_not_readable") else "")
            if s.get("shapes_published") else "")),
        # THE DENOMINATOR MOVES WHEN A SURFACE IS NOT READABLE, so
        # the count has to travel with the fraction. This project
        # has three times drawn a conclusion from a percentage
        # whose denominator moved, and a sign-off page is the last
        # place to hand somebody one.
        ("interaction surfaces tracked",
         frac(s.get("surfaces_ok"), s.get("surfaces_compared"))
         + ("  ({} further surface(s) NOT READABLE - their own "
            "sampling noise reaches the bar, which is about how "
            "many rows fill their cells rather than about the "
            "synthetic data)".format(s.get("surfaces_not_readable"))
            if s.get("surfaces_not_readable") else "")),
        ("set token shares at source frequency",
         frac(s.get("set_tokens_ok"),
              s.get("set_tokens_compared"))),
        ("set EMPTY rates matched",
         frac(s.get("set_empty_ok"), s.get("set_empty_compared"))),
    ]
    body.append("<table><tr><th>measure</th><th>reading</th></tr>"
                + "".join("<tr><td>{}</td><td>{}</td></tr>".format(
                    esc(a), esc(b)) for a, b in rows)
                + "</table>")

    # limitations - restated, not hidden
    body.append("<h2>Limitations, stated</h2>")
    lims = ["One cohort, one seed: every number above is a floor, "
            "not a certificate, and moves with the seed."]
    for c in verdict["criteria"]:
        if not c["ok"]:
            lims.append("`{}` did not meet its bar ({}); the "
                        "dashboard enumerates the misses by "
                        "name.".format(c["name"], c["detail"]))
    body.append('<p class="note">' + " ".join(
        esc(x) for x in lims) + "</p>")

    # the signature block
    body.append('<div class="sig"><b>What signing accepts.</b> '
                "The release of the GENERATED file and this page. "
                "No record from the source travels with either; "
                "the contract behind them publishes aggregates "
                "over at least {} patients. The reviewer has read "
                "the gate, the privacy posture and the "
                "limitations above."
                '<div class="line"></div>'
                '<div class="lbl">reviewed by</div>'
                '<div class="line"></div>'
                '<div class="lbl">date</div></div>'.format(k))
    body.append('<div class="footer">Assembled from '
                "fidelity.json, blueprint.json and provenance.json "
                "in `{}` - the numbers are the run's own, never "
                "recomputed here.</div>".format(esc(run.name)))

    doc = ("<!DOCTYPE html><html><head><meta charset='utf-8'>"
           "<title>Release sign-off</title><style>" + CSS
           + "</style></head><body><div class='wrap'>"
           + "".join(body) + "</div></body></html>")
    return doc, {"met": verdict["met"],
                 "criteria": len(verdict["criteria"])}


def main():
    ap = argparse.ArgumentParser(
        description="One sign-off page from a finished run.")
    ap.add_argument("rundir")
    ap.add_argument("-o", "--out", required=True)
    # THE ATTACK RESULTS, OPTIONAL AND NAMED. The determination
    # package takes the same three files the same way; a second
    # convention here is how two halves come to disagree about
    # what evidence a run has.
    ap.add_argument("--membership", default=None, help=(
        "membership-inference result json, as the attack battery "
        "writes it. Absent, the page SAYS it carries no measured "
        "attack numbers rather than leaving a reader to assume "
        "the prose covers them."))
    ap.add_argument("--attribute", default=None,
                    help="attribute-disclosure result json")
    ap.add_argument("--linkage", default=None,
                    help="linkage result json")
    a = ap.parse_args()
    run = Path(a.rundir)
    for name in ("fidelity.json", "blueprint.json"):
        if not (run / name).exists():
            sys.exit("STOPPED: no {} in {} - run `synthkit fit` "
                     "with --generate first".format(name, run))
    try:
        doc, meta = build_signoff(
            run, membership=a.membership, attribute=a.attribute,
            linkage=a.linkage)
    except ValueError as e:
        sys.exit("STOPPED: {}".format(e))
    Path(a.out).write_text(doc, encoding="utf-8")
    print("wrote {} - gate {} on {} criteria".format(
        a.out, "MET" if meta["met"] else "NOT MET",
        meta["criteria"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
