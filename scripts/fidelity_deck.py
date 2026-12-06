"""The roadshow artifact: original vs synthetic, column by column.

    python scripts/fidelity_deck.py --src REAL.csv --run RUNDIR \\
        -o deck.html [--group-by person_id] \\
        [--compare "5x=OTHER_RUNDIR" ...]

One self-contained HTML - no dependencies, works from disk on a
locked-down machine. For every column the operator gave us: a
statistics table (original beside synthetic), an overlaid
distribution, and for the numeric set a pair of correlation heatmaps.
Ends with the gate, and with a scale-comparison table when --compare
runs are given (the "does 5x degrade it" question).

WHY IT EXISTS. Every number in it already existed - in fidelity.json,
findings.txt and the blueprint - and the person who asked for it is a
statistician who said, correctly, that nobody reads JSON. This is the
same information drawn the way the field draws it (original vs
synthetic profiling), in the house palette: near-black text, gray for
the original series, cardinal red for the synthetic one, white
everywhere else.

ONE THING NO VENDOR PAGE SHOWS: this report is itself k-screened.
A histogram of real data is a set of bin counts, and a bin holding
fewer than k patients describes a group small enough to gossip about.
Source bins backed by fewer than k patients are suppressed and the
suppression is printed. The synthetic side needs no screening -
nothing in it belongs to anyone.

Reads the source the way the pipeline does (blank stays "", never
NaN) and takes column kinds from the BLUEPRINT, not from re-typing -
the report describes the contract that was actually used.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

# AFTER the path inserts above, not before them: this file has
# no install to rely on and a script's sys.path[0] is its own
# directory. Placed above them, `smoke_packaging`'s AST guard
# correctly refused it.
from synthkit.measured import measured  # noqa: E402
try:
    from _console import console_safe
    console_safe()
except Exception:
    pass

INK = "#2f3a44"          # deep slate, NOT black - asked
                         # for directly: "take the black
                         # out of those damn plots"
GRAY = "#6e6e73"         # the ORIGINAL series
RED = "#8c1515"          # cardinal - the SYNTHETIC series
RULE = "#d2d2d7"
# HOW MANY COMBINATION EFFECTS THE DASHBOARD MINES. Eight was
# the neural page's number and it is what a reader saw beside
# the gate's '0/8' - two different eights meaning two
# different things. Raised, and named here so the cap is a
# choice somebody made rather than a constant nobody can find.
MINED_TOP_N = 24
# ...and the same for the SHAP attribution cards, which were
# capped at five silently. Five is usually more than
# qualifies - the real extract's top patterns live on
# token indicators that exist only inside the search - but a
# cap nobody can see reads as the whole story.
SHAP_TOP_N = 8
# A model needs rows, not a presence SHARE. The old screen asked
# for a column present on half the rows, which on a clinical
# extract rejects precisely the sparse columns worth attributing -
# the wrong-type-by-sparsity fault, a fourth time. 200 present
# rows is enough to fit the compact tree used here.
SHAP_MIN_ROWS = 200
# HOW MANY CHILDREN THE MINING VISITS. Each one trains a model and
# runs permutation importance, so this is the cost dial, and
# `/api/deck` is a SYNCHRONOUS await - the Dashboard is the one
# station an operator presses casually. The duel's own mining over
# every numeric child was MEASURED at 7-9 minutes on the real
# extract, which as a blocking request is a hung browser; this
# file already records that lesson against the duel endpoint.
# Bounded here, and the bound is REPORTED, because a cap nobody
# can see reads as "this is all the data holds".
#
# MEASURED on an extract-shaped frame - 55,428 rows, 34 numeric
# columns, uncontended: 14 children 30.4s, 34 children 73.5s.
# 14 is the conservative pick for a BLOCKING press; the result is
# cached beside the run, so raising it costs once per run and not
# once per view. The numbers are here so the next person can move
# it knowing what it buys.
MINE_CHILDREN = 14
GOLD = "#B3995D"         # the LATENT challenger series (duel view)
NEG = "#44546a"          # heatmap negative pole

CSS = """
.viewbar{display:flex;justify-content:flex-end;margin:6px 0 2px}
.viewtoggle{font:inherit;font-size:12.5px;cursor:pointer;
  border:1px solid #d2d2d7;background:#fff;color:#2f3a44;
  border-radius:999px;padding:5px 14px}
.viewtoggle:hover{background:#f6f7f9}

body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',
  Helvetica,Arial,sans-serif;color:%(ink)s;background:#fff;
  margin:0;font-size:14px;line-height:1.5}
.wrap,main{max-width:1400px;margin:0 auto;
  padding:48px 44px}
h1{font-size:28px;font-weight:700;letter-spacing:-.02em;margin:0}
h2{font-size:19px;font-weight:700;margin:40px 0 6px;
  padding-top:22px;border-top:1px solid %(rule)s}
h3{font-size:15px;font-weight:700;margin:18px 0 4px}
.sub{color:%(gray)s;margin:4px 0 0}
.legend{margin:10px 0 0;color:%(gray)s;font-size:12.5px}
.legend b{font-weight:700}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;
  vertical-align:-1px;margin-right:4px}
table{border-collapse:collapse;font-size:12.5px;margin:8px 0}
.jt td,.jt th{padding:3px 12px 3px 0;text-align:right;white-space:nowrap}
.jt td:first-child,.jt th:first-child{text-align:left}
.jt tr.warn td{background:#faf2f3;font-weight:600}
th{font-weight:600;text-align:left;color:%(gray)s;
  border-bottom:1px solid %(rule)s;padding:4px 14px 4px 0}
td{padding:3px 14px 3px 0;border-bottom:1px solid #f0f0f2;
  font-variant-numeric:tabular-nums}
td.num{text-align:right}
.card{display:grid;grid-template-columns:330px 1fr;gap:26px;
  align-items:start;padding:14px 0 6px}
.gate{display:flex;gap:8px;flex-wrap:wrap;margin:14px 0}
.chip{font-size:11.5px;font-weight:700;padding:4px 10px;
  border-radius:6px;letter-spacing:.02em}
.chip.ok{background:#f2f2f4;color:%(ink)s}
.chip.bad{background:%(red)s;color:#fff}
.note{color:%(gray)s;font-size:12px;margin:6px 0}
.small{font-size:11.5px;color:%(gray)s}
svg text{font-family:inherit}
.footer{margin-top:44px;padding-top:16px;border-top:1px solid
  %(rule)s;color:%(gray)s;font-size:12px}

/* ---- the charts are ALIVE ----
   Every chart reveals itself as it scrolls into view, and press-
   and-hold pulls the original and the synthetic apart so the eye
   can hold each shape alone - release, and they glide back into
   overlap, which IS the fidelity claim, performed. One long
   ease-out everywhere: nothing snaps, nothing bounces twice. */
svg.live{cursor:grab;touch-action:pan-y}
/* RESPONSIVE PLOTS: the width attribute on each svg is a
   natural size, not a commitment. With viewBox set, these
   two lines make every plot scale to its container instead
   of forcing the page to scroll horizontally. */
svg.live,svg.hm,svg.hm-gap{width:100%%;height:auto;max-width:100%%;display:block}
/* a narrow pane should spend its pixels on the plot, not on
   margins - 44px each side is a quarter of a 700px frame */
@media (max-width:820px){.wrap,main{padding:28px 16px}}
svg.live:active{cursor:grabbing}
.ser{transition:transform .85s cubic-bezier(.22,1,.36,1),
  opacity .85s cubic-bezier(.22,1,.36,1)}
svg.live:not(.on) .ser.src{opacity:0;transform:translateY(-10px)}
svg.live:not(.on) .ser.syn{opacity:0;transform:translateY(10px)}
svg.live:not(.on) .ser.pub{opacity:0}
svg.live.apart .ser.src{transform:translateY(-16px)}
svg.live.apart .ser.syn{transform:translateY(16px)}
svg.live:not(.on) .ser.lat{opacity:0;transform:translateY(18px)}
svg.live.apart .ser.lat{transform:translateY(34px)}
svg.live.apart .ser.pub{opacity:.25}
svg.live.apart:not(.hm) > text,
svg.live.apart:not(.hm) > line{opacity:.15;
  transition:opacity .5s}
svg.live:not(.hm) > text,svg.live:not(.hm) > line{
  transition:opacity .5s}
svg.hm .hm-self,svg.hm .hm-other{
  transition:opacity .7s cubic-bezier(.22,1,.36,1)}
svg.hm .hm-other{opacity:0}
svg.hm.apart .hm-self{opacity:0}
svg.hm.apart .hm-other{opacity:1}
path.draw{transition:stroke-dashoffset 1.4s
  cubic-bezier(.4,0,.2,1)}
.hold-hint{color:%(gray)s;font-size:12px;margin:8px 0 0;
  font-style:italic}
.gissue{margin:14px 0;padding:12px 18px;background:#FDFAFA;
  border:1px solid #efd9d9;border-left:5px solid %(red)s;
  border-radius:0 12px 12px 0}
.gissue h3{margin:2px 0 4px;color:%(red)s}
@media (prefers-reduced-motion:reduce){
  .ser,path.draw{transition:none}
  svg.live:not(.on) .ser{opacity:1;transform:none}}
""" % {"ink": INK, "gray": GRAY, "red": RED, "rule": RULE}

# The deck's only script: reveal-on-scroll and press-and-hold.
# Inline and dependency-free, because this file must animate
# identically as a shared artifact on a machine with no network.
MOTION_JS = """<script>
(function(){
var mq=window.matchMedia&&window.matchMedia(
  '(prefers-reduced-motion: reduce)').matches;
var lives=[].slice.call(document.querySelectorAll('svg.live'));
/* curves draw themselves on: length-based dash, offset to zero */
lives.forEach(function(sv){
  [].slice.call(sv.querySelectorAll('path.draw')).forEach(
    function(pa){
      try{var L=pa.getTotalLength();
        pa.style.strokeDasharray=L;
        pa.style.strokeDashoffset=mq?0:L;}catch(e){}});});
function on(sv){
  sv.classList.add('on');
  [].slice.call(sv.querySelectorAll('path.draw')).forEach(
    function(pa){pa.style.strokeDashoffset=0;});}
if(mq||!window.IntersectionObserver){lives.forEach(on);}
else{var io=new IntersectionObserver(function(es){
    es.forEach(function(e){if(e.isIntersecting){
      on(e.target);io.unobserve(e.target);}});},
  {threshold:.25});
  lives.forEach(function(sv){io.observe(sv);});}
/* press-and-hold: apart while held; a quick click performs the
   separation once and lets it settle back on its own */
lives.forEach(function(sv){
  var t0=0,timer=null;
  sv.addEventListener('pointerdown',function(ev){
    ev.preventDefault();t0=Date.now();
    if(timer){clearTimeout(timer);timer=null;}
    sv.classList.add('apart');});
  function release(){
    if(!sv.classList.contains('apart'))return;
    var held=Date.now()-t0;
    if(held<250){timer=setTimeout(function(){
      sv.classList.remove('apart');},900);}
    else{sv.classList.remove('apart');}}
  sv.addEventListener('pointerup',release);
  sv.addEventListener('pointercancel',release);
  sv.addEventListener('pointerleave',release);});
})();
(function(){
  var sheet=document.querySelector('.sheet')||document.body;
  var heads=[].slice.call(sheet.querySelectorAll('h2'));
  if(heads.length<4) return;
  /* the sections a first-time reader does not need in order to
     know whether the data is usable */
  var DETAIL=['every column','whole table','combination effects',
              'drivers, attributed','patterns, drawn',
              'each engine goes wrong','drawn three ways',
              'memorizing'];
  var groups=[];
  heads.forEach(function(h){
    var txt=(h.textContent||'').toLowerCase();
    var det=DETAIL.some(function(k){return txt.indexOf(k)>=0;});
    var nodes=[h], n=h.nextElementSibling;
    while(n && n.tagName!=='H2'){nodes.push(n); n=n.nextElementSibling;}
    groups.push({detail:det, nodes:nodes});
  });
  var nDetail=groups.filter(function(g){return g.detail;}).length;
  if(!nDetail) return;
  function apply(full){
    groups.forEach(function(g){
      g.nodes.forEach(function(n){
        if(n.style) n.style.display=(g.detail&&!full)?'none':'';});});
    btn.textContent=full
      ? 'Show the summary only'
      : 'Show everything ('+nDetail+' more section'
        +(nDetail===1?'':'s')+')';
  }
  var bar=document.createElement('div');
  bar.className='viewbar';
  var btn=document.createElement('button');
  btn.type='button'; btn.className='viewtoggle';
  var full=false;
  btn.onclick=function(){full=!full; apply(full);};
  bar.appendChild(btn);
  var first=heads[0];
  first.parentNode.insertBefore(bar, first);
  apply(false);
})();
</script>"""


def esc(x):
    return html.escape(str(x))


def fnum(x, nd=2):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    if isinstance(x, float):
        if abs(x) >= 1000:
            return "{:,.0f}".format(x)
        return "{:.{}f}".format(x, nd).rstrip("0").rstrip(".")
    return "{:,}".format(x) if isinstance(x, int) else str(x)


def read_frame(path):
    import pandas as pd
    return pd.read_csv(path, dtype=str, keep_default_na=False,
                       encoding="utf-8-sig", low_memory=False)


def numeric(series):
    import pandas as pd
    s = series.replace("", None)
    return pd.to_numeric(s, errors="coerce")


def stats_rows(vs, vg):
    import numpy as np

    def one(v):
        ok = v.dropna()
        if not len(ok):
            return {}
        a = ok.to_numpy(dtype=float)
        return {
            "rows": int(v.shape[0]),
            "missing": float(v.isna().mean()),
            "distinct": int(ok.nunique()),
            "mean": float(a.mean()), "sd": float(a.std()),
            "p5": float(np.percentile(a, 5)),
            "p25": float(np.percentile(a, 25)),
            "median": float(np.percentile(a, 50)),
            "p75": float(np.percentile(a, 75)),
            "p95": float(np.percentile(a, 95)),
            "skew": (float(((a - a.mean()) ** 3).mean()
                     / (a.std() ** 3)) if a.std() else 0.0),
        }
    s, g = one(vs), one(vg)
    order = [("rows", 0), ("missing", 3), ("distinct", 0),
             ("mean", 3), ("sd", 3), ("p5", 2), ("p25", 2),
             ("median", 2), ("p75", 2), ("p95", 2), ("skew", 2)]
    out = []
    for k, nd in order:
        a, b = s.get(k), g.get(k)
        if k == "missing":
            a = None if a is None else round(100 * a, 2)
            b = None if b is None else round(100 * b, 2)
            k = "missing %"
        out.append((k, fnum(a, nd), fnum(b, nd)))
    return out


def hist_svg(vs, vg, pat_counts, k, date_labels=None):
    """Overlaid histogram: original gray, synthetic cardinal.
    Source bins with fewer than k patients are dropped and counted."""
    import numpy as np
    a = vs.dropna().to_numpy(dtype=float)
    b = vg.dropna().to_numpy(dtype=float)
    if not len(a) and not len(b):
        return "", 0
    lo = min(a.min() if len(a) else b.min(),
             b.min() if len(b) else a.min())
    hi = max(a.max() if len(a) else b.max(),
             b.max() if len(b) else a.max())
    if hi <= lo:
        hi = lo + 1.0
    nb = 24
    edges = np.linspace(lo, hi, nb + 1)
    ca, _ = np.histogram(a, bins=edges)
    cb, _ = np.histogram(b, bins=edges)
    # k-screen the SOURCE bins by patients
    suppressed = 0
    if pat_counts is not None:
        for i in range(nb):
            if 0 < ca[i] and pat_counts[i] < k:
                ca[i] = 0
                suppressed += 1
    fa = ca / max(ca.sum(), 1)
    fb = cb / max(cb.sum(), 1)
    top = max(float(fa.max()), float(fb.max()), 1e-9)
    W, H, PAD = 620, 170, 26
    bw = (W - 2 * PAD) / nb
    # Each series lives in ONE <g>, so the whole distribution can
    # move as a body: press-and-hold pulls original and synthetic
    # apart, release lets them settle back into overlap. Interleaved
    # rects cannot do that.
    parts = ['<svg class="live" viewBox="0 0 {} {}" width="{}" '
             'height="{}">'.format(W, H + 34, W, H + 34)]
    parts.append('<line x1="{0}" y1="{1}" x2="{2}" y2="{1}" '
                 'stroke="{3}"/>'.format(PAD, H, W - PAD, RULE))
    src_r, syn_r = [], []
    for i in range(nb):
        x = PAD + i * bw
        ha = fa[i] / top * (H - 14)
        hb = fb[i] / top * (H - 14)
        if ha > 0:
            src_r.append(
                '<rect x="{:.1f}" y="{:.1f}" width="{:.1f}" '
                'height="{:.1f}" fill="{}"/>'.format(
                    x + 1, H - ha, bw - 2, ha, GRAY))
        if hb > 0:
            syn_r.append(
                '<rect x="{:.1f}" y="{:.1f}" width="{:.1f}" '
                'height="{:.1f}" fill="{}" fill-opacity="0.55"/>'
                .format(x + 1, H - hb, bw - 2, hb, RED))
    parts.append('<g class="ser src">' + "".join(src_r) + "</g>")
    parts.append('<g class="ser syn">' + "".join(syn_r) + "</g>")
    for t, frac, anch in ((lo, 0.0, "start"),
                          ((lo + hi) / 2, 0.5, "middle"),
                          (hi, 1.0, "end")):
        label = (date_labels(t) if date_labels else fnum(float(t)))
        parts.append(
            '<text x="{:.1f}" y="{}" font-size="10.5" fill="{}" '
            'text-anchor="{}">{}</text>'.format(
                PAD + frac * (W - 2 * PAD), H + 16, GRAY, anch,
                esc(label)))
    parts.append("</svg>")
    return "".join(parts), suppressed


def bar_pairs_svg(rows):
    """Horizontal paired bars: (label, orig_share, syn_share)."""
    W, RH = 620, 21
    H = RH * len(rows) + 8
    top = max([max(o, s) for _, o, s in rows] + [1e-9])
    parts = ['<svg class="live" viewBox="0 0 {} {}" width="{}" '
             'height="{}">'.format(W, H, W, H)]
    LAB = 170
    src_r, syn_r = [], []
    for i, (label, o, s) in enumerate(rows):
        y = i * RH + 4
        parts.append('<text x="{}" y="{}" font-size="11" fill="{}" '
                     'text-anchor="end">{}</text>'.format(
                         LAB - 8, y + 12, INK, esc(label[:24])))
        wo = o / top * (W - LAB - 96)
        ws = s / top * (W - LAB - 96)
        src_r.append('<rect x="{}" y="{}" width="{:.1f}" height="6" '
                     'fill="{}"/>'.format(LAB, y + 2, wo, GRAY))
        syn_r.append('<rect x="{}" y="{}" width="{:.1f}" height="6" '
                     'fill="{}"/>'.format(LAB, y + 9, ws, RED))
        parts.append('<text x="{:.1f}" y="{}" font-size="10" '
                     'fill="{}">{:.1%} / {:.1%}</text>'.format(
                         LAB + max(wo, ws) + 6, y + 12, GRAY, o, s))
    parts.append('<g class="ser src">' + "".join(src_r) + "</g>")
    parts.append('<g class="ser syn">' + "".join(syn_r) + "</g>")
    parts.append("</svg>")
    return "".join(parts)


def heatmap_pair(names, ms, mg):
    """Two Spearman heatmaps side by side, shared scale."""
    n = len(names)
    cell = max(9, min(20, int(360 / max(n, 1))))
    lab = 110
    w1 = lab + n * cell + 8

    def color(v):
        if v is None or not math.isfinite(v):
            return "#ffffff"
        t = max(-1.0, min(1.0, v))
        if t >= 0:
            # white -> cardinal
            r1, g1, b1 = 0x8c, 0x15, 0x15
        else:
            r1, g1, b1 = 0x44, 0x54, 0x6a
            t = -t
        r = int(255 + (r1 - 255) * t)
        g = int(255 + (g1 - 255) * t)
        b = int(255 + (b1 - 255) * t)
        return "#{:02x}{:02x}{:02x}".format(r, g, b)

    def cells(m, ox):
        out = []
        for i in range(n):
            for j in range(n):
                out.append(
                    '<rect x="{}" y="{}" width="{}" height="{}" '
                    'fill="{}"/>'.format(
                        ox + lab + j * cell, 22 + i * cell,
                        cell - 1, cell - 1, color(m[i][j])))
        return "".join(out)

    def one(m, other, title, other_title, ox):
        # Press-and-hold crossfades the OTHER matrix over this one,
        # in place, so any pair that differs blinks into view. The
        # title rides inside each layer - during the fade the half
        # must be labeled by what it is SHOWING, not by what it
        # usually shows.
        t = ('<text x="{}" y="12" font-size="12" font-weight="700" '
             'fill="{}">{}</text>')
        parts = []
        for i, nm in enumerate(names):
            parts.append(
                '<text x="{}" y="{}" font-size="9" fill="{}" '
                'text-anchor="end">{}</text>'.format(
                    ox + lab - 4, 22 + i * cell + cell * 0.7, GRAY,
                    esc(nm[:16])))
        parts.append('<g class="hm-self">'
                     + t.format(ox + lab, INK, esc(title))
                     + cells(m, ox) + '</g>')
        parts.append('<g class="hm-other">'
                     + t.format(ox + lab, INK, esc(other_title))
                     + cells(other, ox) + '</g>')
        return "".join(parts)

    H = 30 + n * cell
    return ('<svg class="live hm" viewBox="0 0 {w} {h}" '
            'width="{w}" height="{h}">'
            .format(w=2 * w1 + 30, h=H)
            + one(ms, mg, "Original", "Synthetic", 0)
            + one(mg, ms, "Synthetic", "Original", w1 + 30)
            + "</svg>")


def _n_num(col):
    """How many rows carry a NUMBER - a count, so sparsity cannot
    be mistaken for the wrong type."""
    return int(numeric(col).notna().sum())


def shap_candidates(claims, src, gen):
    """Which claims can carry SHAP attribution: a non-scaffolding
    child present in both written files, with at least TWO drivers
    that are also present, numeric and non-scaffolding.

    On the real extract the top patterns are token-indicator pairs
    whose columns live only inside the search, plus date-driven
    children - so the first version, which screened only the top-8
    drawn cards, found nothing and rendered NOTHING, the exact
    silent absence the omission note exists to prevent. This walks
    EVERY claim by skill instead, and the caller states the empty
    case out loud."""
    from synthkit import sets as _sets
    from collections import Counter
    out, seen = [], set()
    _why = Counter()
    for cl in sorted(claims or [],
                     key=lambda c: -(c.get("skill") or 0)):
        child = cl.get("child")
        if not child or child in seen:
            continue
        if _sets.is_scaffolding(child):
            _why["child is search-only scaffolding"] += 1
            continue
        if child not in src.columns or child not in gen.columns:
            _why["child not in the written files"] += 1
            continue
        if _n_num(src[child]) < SHAP_MIN_ROWS:
            _why["child too few present rows"] += 1
            continue
        parents = []
        for pr in (cl.get("predictors") or []):
            c = pr.get("column")
            if (not c or c == child or c in parents
                    or _sets.is_scaffolding(c)
                    or c not in src.columns
                    or c not in gen.columns):
                continue
            if _n_num(src[c]) < SHAP_MIN_ROWS:
                continue
            parents.append(c)
        if len(parents) >= 2:
            seen.add(child)
            out.append((float(cl.get("skill") or 0), child,
                        parents[:6]))
        else:
            _why["fewer than 2 eligible numeric drivers"] += 1
    return out, dict(_why)


def gate_issues_html(fid, verdict, bp=None):
    """Every failed gate criterion, highlighted and ENUMERATED.

    The gate chips said FAIL and stopped; the operator asked,
    rightly, where the misses were and how large. For the
    relationship criteria the offenders are named one by one with
    their magnitudes, because fidelity.json carries every pair; the
    column and set criteria point at the exact charts below that
    draw them. Returns "" when the gate is met - highlighting under
    a green gate is noise."""
    failed = [c for c in (verdict.get("criteria") or [])
              if not c.get("ok")]
    if not failed:
        return ""
    rel = fid.get("relationships") or {}
    rows = [r for r in (rel.get("pairs") or [])
            if r.get("kind") == "numeric"
            and abs(r.get("source") or 0) >= 0.1]

    # WHICH COLUMNS LOSE MAGNITUDE TO THE k BOUND - so a drifted
    # pair on such a column is MARKED as partly the privacy rule
    # working by design, not a fault to chase. The operator asked
    # for exactly this: the k-rule information beside the drift,
    # not a note telling them to go look for it.
    kclip = {}
    for cname, spec in ((bp or {}).get("columns") or {}).items():
        m = (spec or {}).get("marginal") or {}
        v = m.get("share_of_magnitude_outside_bounds")
        if v and v > 0.1:
            kclip[cname] = float(v)

    def krule(r):
        hits = [(c, kclip[c]) for c in (r["child"], r["parent"])
                if c in kclip]
        if not hits:
            return ""
        return " &middot; ".join(
            "{} loses {:.0%} of its magnitude to the k bound - "
            "by design".format(esc(c), v) for c, v in hits)

    def pair_table(rs, note_fn):
        out = ['<table><tr><th>relationship</th><th>original</th>'
               '<th>synthetic</th><th>drift</th><th></th>'
               '<th>k-rule?</th></tr>']
        for r in rs:
            out.append(
                '<tr><td>{} &larr; {}</td><td class="num">{}</td>'
                '<td class="num">{}</td><td class="num">{:+.2f}</td>'
                '<td>{}</td><td>{}</td></tr>'.format(
                    esc(r["child"]), esc(r["parent"]),
                    fnum(r["source"]), fnum(r["generated"]),
                    r["delta"], note_fn(r), krule(r)))
        out.append("</table>")
        return "".join(out)

    parts = ['<h2>The gate, enumerated &mdash; what missed, '
             'and by how much</h2>']
    for c in failed:
        name = c["name"]
        parts.append('<div class="gissue"><h3>FAIL &middot; {} '
                     '&mdash; {}</h3>'.format(
                         esc(name), esc(c.get("detail") or "")))
        if name == "close":
            # A PAIR NOBODY COULD MEASURE IS NEITHER DRIFTED
            # NOR FINE, and this table is titled "Every drifted
            # pair" - a claim of completeness. `abs(nan) > 0.2`
            # is False, so such a pair was dropped SILENTLY and
            # a reader saw fewer issues than the run had. The
            # same shape put 33 false INVERTED verdicts into the
            # receipts and made the close headline wrong by a
            # factor of two; here it is on the page a
            # stakeholder reads.
            bad = sorted([r for r in rows
                          if measured(r.get("delta"))
                          and abs(r["delta"]) > 0.2],
                         key=lambda r: -abs(r["delta"]))
            nomeas = [r for r in rows
                      if not measured(r.get("delta"))]
            parts.append(
                '<p class="note">Every drifted pair, largest '
                'first. These are exactly the cells that blink '
                'when you press and hold the correlation heatmaps '
                'below; the strongest also have pattern cards '
                'drawing the drift as two curves.</p>')
            parts.append(pair_table(
                bad, lambda r: ("direction lost"
                                if r["source"] * r["generated"] <= 0
                                else ("faded" if abs(r["generated"])
                                      < abs(r["source"])
                                      else "overshot"))))
            if nomeas:
                parts.append(
                    '<p class="note"><b>And {} pair(s) could not '
                    'be measured at all</b> &mdash; the generated '
                    'side has no variation to correlate, so the '
                    'pair is neither close nor a miss. They are '
                    'named here rather than dropped, because a '
                    'table called &ldquo;every drifted pair&rdquo; '
                    'that quietly omits them reads as those pairs '
                    'being fine: {}</p>'.format(
                        len(nomeas),
                        esc(", ".join("{} \u2190 {}".format(
                            r.get("child"), r.get("parent"))
                            for r in nomeas[:12]))))
        elif name == "direction kept":
            bad = sorted([r for r in rows
                          if r["source"] * r["generated"] <= 0],
                         key=lambda r: -abs(r["source"]))
            parts.append(
                '<p class="note">Pairs whose direction did not '
                'survive, strongest source relationship first.</p>')
            parts.append(pair_table(bad, lambda r: "sign lost"))
        elif name == "inverted":
            parts.append(
                '<p class="note">STOP: these generated '
                'relationships run OPPOSITE to the source and '
                'would read as findings. Do not circulate this '
                'file.</p>')
            parts.append(pair_table(
                rel.get("inverted") or [], lambda r: "INVERTED"))
        elif name == "shapes tracked":
            bad = sorted([r for r in (fid.get("shapes") or {})
                          .get("claims") or []
                          if not r.get("tracks")],
                         key=lambda r: -(r.get("gap_sd") or 0))
            _shb = (fid.get("shapes") or {})
            _shu = sorted(_shb.get("unreadable") or [],
                          key=lambda r: -(r.get("noise_floor_sd")
                                          or 0))
            parts.append(
                '<p class="note">Curves whose SHAPE departed by '
                'more than 0.35 of the child\'s own spread - or '
                'by more than twice that curve\'s own sampling '
                'noise where its bins are thin, whichever is '
                'larger - drift the rank correlation cannot see. '
                'The pattern cards below draw the strongest of '
                'these as gray-vs-cardinal curves.</p>')
            if _shb.get("published"):
                parts.append(
                    '<p class="note">This criterion GRADED '
                    '<b>{}</b> of the <b>{}</b> effect curves the '
                    'contract publishes. The rest are counted by '
                    'reason in the run\'s own fidelity.json - '
                    'scaffolding the reader never receives, too '
                    'few rows to bin, too few bins on one side - '
                    'because a criterion that reports a '
                    'proportion of what it happened to look at '
                    'reads as a proportion of the contract.</p>'
                    .format(_shb.get("compared"),
                            _shb.get("published")))
            if _shu:
                parts.append(
                    '<p class="note"><b>{} curve(s) are NOT '
                    'READABLE</b> and are counted in neither side '
                    'of that criterion: splitting the SOURCE by '
                    'patient and comparing it against itself '
                    'already reads a gap at or above the bar, so '
                    'a faithful generator would fail them too. '
                    'That is a statement about how many rows fill '
                    'their bins, NOT about the synthetic '
                    'data.</p>'.format(len(_shu)))
                parts.append(
                    '<table><tr><th>relationship</th>'
                    '<th>shape</th><th>rows</th>'
                    '<th>noise floor (sd)</th></tr>'
                    + "".join(
                        '<tr><td>{} &larr; {}</td><td>{}</td>'
                        '<td class="num">{}</td>'
                        '<td class="num">{}</td></tr>'.format(
                            esc(r["child"]), esc(r["parent"]),
                            esc(r.get("shape") or ""),
                            r.get("rows"),
                            "-" if r.get("noise_floor_sd") is None
                            else "{:.2f}".format(
                                r["noise_floor_sd"]))
                        for r in _shu) + "</table>")
            parts.append(
                '<table><tr><th>relationship</th><th>shape</th>'
                '<th>gap (sd)</th></tr>'
                + "".join(
                    '<tr><td>{} &larr; {}</td><td>{}</td>'
                    '<td class="num">{:.2f}</td></tr>'.format(
                        esc(r["child"]), esc(r["parent"]),
                        esc(r.get("shape") or ""), r["gap_sd"])
                    for r in bad) + "</table>")
        elif name == "interaction surfaces":
            bad = sorted([r for r in (fid.get("surfaces") or {})
                          .get("surfaces") or []
                          if not r.get("tracks")],
                         key=lambda r: -(r.get("gap_sd") or 0))
            # THE BAR IS PER SURFACE NOW, and the page has to say
            # so: a surface whose own sampling noise reaches 0.35
            # is NOT READABLE and is absent from this table
            # entirely, so a reader shown only the drifted rows
            # would see a short list and no reason for it.
            _un = sorted((fid.get("surfaces") or {})
                         .get("unreadable") or [],
                         key=lambda r: -(r.get("noise_floor_sd")
                                         or 0))
            parts.append(
                '<p class="note">Two-variable interactions whose '
                'joint response drifted by more than 0.35 sd over '
                'the cells both tables can measure - or by more '
                'than twice that surface\'s own sampling noise '
                'where its cells are thin, whichever is larger. '
                'The worst of nine cell means is the metric, so a '
                'surface backed by few rows disagrees with itself '
                'by that much on the draw alone.</p>')
            parts.append(
                '<table><tr><th>child</th><th>pair</th>'
                '<th>cells</th><th>gap (sd)</th></tr>'
                + "".join(
                    '<tr><td>{}</td><td>{} &times; {}</td>'
                    '<td class="num">{}</td>'
                    '<td class="num">{:.2f}</td></tr>'.format(
                        esc(r["child"]), esc(r["pair"][0]),
                        esc(r["pair"][1]), r["cells_compared"],
                        r["gap_sd"])
                    for r in bad) + "</table>")
            if _un:
                # A SECTION THAT VANISHES ON A THIN COHORT reads as
                # every surface being fine. These are counted in
                # NEITHER side of the criterion, and the page says
                # the reason is the cohort rather than the data.
                parts.append(
                    '<p class="note"><b>{} surface(s) are NOT '
                    'READABLE</b> on this run and are counted in '
                    'neither side of that criterion: their own '
                    'sampling noise reaches the 0.35 bar, so a '
                    'faithful generator would fail them too. That '
                    'is a statement about how many rows fill their '
                    'cells, NOT about the synthetic data. The '
                    'per-cell row counts are not published - a '
                    'cell is a small group of patients.</p>'
                    .format(len(_un)))
                parts.append(
                    '<table><tr><th>child</th><th>pair</th>'
                    '<th>cells</th><th>noise floor (sd)</th></tr>'
                    + "".join(
                        '<tr><td>{}</td><td>{} &times; {}</td>'
                        '<td class="num">{}</td>'
                        '<td class="num">{:.2f}</td></tr>'.format(
                            esc(r["child"]), esc(r["pair"][0]),
                            esc(r["pair"][1]),
                            r.get("cells_compared"),
                            r.get("noise_floor_sd") or 0.0)
                        for r in _un) + "</table>")
        elif name == "coverage":
            parts.append(
                '<p class="note">A column is present at the wrong '
                'rate. Scan the per-column stats tables below: the '
                'missing % row shows original beside synthetic, '
                'and the offenders are the rows where the two '
                'disagree by more than 5 points. A miss here '
                'usually means a column was read as the wrong '
                'type.</p>')
        elif name == "set token shares":
            parts.append(
                '<p class="note">A published token generates at '
                'the wrong frequency. The paired bars on each set '
                'column below draw original beside synthetic share '
                'per token - the offenders are the visibly '
                'unequal bar pairs.</p>')
        elif name == "set EMPTY rate":
            parts.append(
                '<p class="note">Rows that hold an empty list in '
                'the source are not empty at the same rate in the '
                'synthetic file - the set column sections below '
                'state both rates side by side.</p>')
        parts.append("</div>")
    return "".join(parts)


# THE CURVE MEASUREMENT IS SHARED. synthkit.curvecheck is the one
# implementation; the pipeline records the gaps for the gate and
# this deck draws from the identical functions - a second copy here
# is how the two would come to disagree.
from synthkit.curvecheck import cond_curve, shape_gap  # noqa: E402


def curve_svg(pub, src_pts, gen_pts):
    """Published curve (dashed ink), source (gray), synthetic
    (cardinal) - three tellings of one relationship."""
    xs = ([p[0] for p in pub] + [p[0] for p in src_pts]
          + [p[0] for p in gen_pts])
    ys = ([p[1] for p in pub] + [p[1] for p in src_pts]
          + [p[1] for p in gen_pts])
    if not xs:
        return ""
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    if x1 <= x0:
        x1 = x0 + 1
    if y1 <= y0:
        y1 = y0 + 1
    W, H, PAD = 620, 190, 34

    def X(v):
        return PAD + (v - x0) / (x1 - x0) * (W - 2 * PAD)

    def Y(v):
        return H - 18 - (v - y0) / (y1 - y0) * (H - 40)

    def path(pts):
        return "M" + " L".join("{:.1f} {:.1f}".format(X(a), Y(b))
                               for a, b in pts)
    parts = ['<svg class="live" viewBox="0 0 {} {}" width="{}" '
             'height="{}">'.format(W, H + 6, W, H + 6)]
    parts.append('<line x1="{0}" y1="{1}" x2="{2}" y2="{1}" '
                 'stroke="{3}"/>'.format(PAD, H - 18, W - PAD, RULE))
    if pub:
        parts.append('<g class="ser pub"><path d="{}" fill="none" '
                     'stroke="{}" stroke-width="1.3" '
                     'stroke-dasharray="5 4" opacity="0.75"/></g>'
                     .format(path(pub), INK))
    if src_pts:
        g = ['<path class="draw" d="{}" fill="none" stroke="{}" '
             'stroke-width="2.2"/>'.format(path(src_pts), GRAY)]
        for a, b in src_pts:
            g.append('<circle cx="{:.1f}" cy="{:.1f}" r="2.6" '
                     'fill="{}"/>'.format(X(a), Y(b), GRAY))
        parts.append('<g class="ser src">' + "".join(g) + "</g>")
    if gen_pts:
        g = ['<path class="draw" d="{}" fill="none" stroke="{}" '
             'stroke-width="2.2" opacity="0.85"/>'.format(
                 path(gen_pts), RED)]
        for a, b in gen_pts:
            g.append('<circle cx="{:.1f}" cy="{:.1f}" r="2.6" '
                     'fill="{}" opacity="0.85"/>'.format(
                         X(a), Y(b), RED))
        parts.append('<g class="ser syn">' + "".join(g) + "</g>")
    for v, anch in ((x0, "start"), (x1, "end")):
        parts.append('<text x="{:.1f}" y="{}" font-size="10.5" '
                     'fill="{}" text-anchor="{}">{}</text>'.format(
                         X(v), H + 2, GRAY, anch, fnum(float(v))))
    for v in (y0, y1):
        parts.append('<text x="{}" y="{:.1f}" font-size="10.5" '
                     'fill="{}">{}</text>'.format(
                         2, Y(v) + 4, GRAY, fnum(float(v))))
    parts.append("</svg>")
    return "".join(parts)


def spearman_matrix(df, cols):
    import numpy as np
    vals = {c: numeric(df[c]) for c in cols}
    n = len(cols)
    m = [[None] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if j < i:
                m[i][j] = m[j][i]
                continue
            a, b = vals[cols[i]], vals[cols[j]]
            ok = a.notna() & b.notna()
            if int(ok.sum()) < 30:
                m[i][j] = None
                continue
            ar = a[ok].rank()
            br = b[ok].rank()
            with np.errstate(all="ignore"):
                r = float(np.corrcoef(ar, br)[0, 1])
            m[i][j] = r if math.isfinite(r) else None
    return m


class _A(object):
    """A tiny args stand-in so build_deck can be called in-process
    (the bench) with the fields argparse fills at the CLI."""

    def __init__(self, src, run, group_by, compare):
        self.src = src
        self.run = run
        self.group_by = group_by
        self.compare = list(compare or [])


def hist3_svg(vs, vb, vl, pat_counts, k):
    """The duel histogram: original gray, blueprint cardinal,
    latent gold - three bodies on one axis, k-screened source
    bins dropped and counted exactly as everywhere else."""
    import numpy as np
    series = [v.dropna().to_numpy(dtype=float)
              for v in (vs, vb, vl)]
    allv = np.concatenate([x for x in series if len(x)] or
                          [np.array([0.0])])
    lo, hi = float(allv.min()), float(allv.max())
    if hi <= lo:
        hi = lo + 1.0
    nb = 24
    edges = np.linspace(lo, hi, nb + 1)
    counts = [np.histogram(x, bins=edges)[0] for x in series]
    suppressed = 0
    if pat_counts is not None:
        for i in range(nb):
            if 0 < counts[0][i] and pat_counts[i] < k:
                counts[0][i] = 0
                suppressed += 1
    fracs = [c / max(c.sum(), 1) for c in counts]
    top = max(max(float(f.max()) for f in fracs), 1e-9)
    W, H, PAD = 620, 170, 26
    bw = (W - 2 * PAD) / nb
    parts = ['<svg class="live" viewBox="0 0 {} {}" width="{}" '
             'height="{}">'.format(W, H + 34, W, H + 34)]
    parts.append('<line x1="{0}" y1="{1}" x2="{2}" y2="{1}" '
                 'stroke="{3}"/>'.format(PAD, H, W - PAD, RULE))
    styles = [("src", GRAY, None), ("syn", RED, 0.55),
              ("lat", GOLD, 0.55)]
    for f, (cls, color, opac) in zip(fracs, styles):
        rects = []
        for i in range(nb):
            h = f[i] / top * (H - 14)
            if h <= 0:
                continue
            rects.append(
                '<rect x="{:.1f}" y="{:.1f}" width="{:.1f}" '
                'height="{:.1f}" fill="{}"{}/>'.format(
                    PAD + i * bw + 1, H - h, bw - 2, h, color,
                    ' fill-opacity="{}"'.format(opac)
                    if opac else ""))
        parts.append('<g class="ser {}">'.format(cls)
                     + "".join(rects) + "</g>")
    for t, frac, anch in ((lo, 0.0, "start"),
                          ((lo + hi) / 2, 0.5, "middle"),
                          (hi, 1.0, "end")):
        parts.append(
            '<text x="{:.1f}" y="{}" font-size="10.5" fill="{}" '
            'text-anchor="{}">{}</text>'.format(
                PAD + frac * (W - 2 * PAD), H + 16, GRAY, anch,
                esc(fnum(float(t)))))
    parts.append("</svg>")
    return "".join(parts), suppressed


def gap_heatmap(names, ms, mb, ml):
    """THE GAP, drawn: one cell per pair, colored by WHICH engine
    drifts further from the source's correlation there. Cardinal
    cells: the blueprint drifts more. Gold cells: the latent
    drifts more. White: they miss by the same amount - including
    both hitting it. Depth is the size of the difference."""
    import numpy as np
    n = len(names)
    cell = max(10, min(26, 520 // max(n, 1)))
    W = H = n * cell + 130
    parts = ['<svg class="hm-gap" viewBox="0 0 {} {}" '
             'width="{}" height="{}">'.format(W, H, W, H)]

    def hexmix(base, frac):
        br, bg, bb = (int(base[i:i + 2], 16) for i in (1, 3, 5))
        r = int(255 + (br - 255) * frac)
        g = int(255 + (bg - 255) * frac)
        b = int(255 + (bb - 255) * frac)
        return "#{:02x}{:02x}{:02x}".format(r, g, b)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            key = (names[i], names[j]) if i < j else (names[j],
                                                      names[i])
            rs, rb, rl = ms.get(key), mb.get(key), ml.get(key)
            if rs is None or rb is None or rl is None:
                fill = "#f4f4f6"
            else:
                d = abs(rb - rs) - abs(rl - rs)
                frac = min(abs(d) / 0.4, 1.0)
                fill = hexmix(RED if d > 0 else GOLD, frac)
            parts.append(
                '<rect x="{}" y="{}" width="{}" height="{}" '
                'fill="{}"/>'.format(120 + j * cell,
                                     10 + i * cell,
                                     cell - 1, cell - 1, fill))
        parts.append(
            '<text x="114" y="{}" font-size="9" fill="{}" '
            'text-anchor="end">{}</text>'.format(
                10 + i * cell + cell * 0.7, GRAY,
                esc(names[i][:18])))
    parts.append("</svg>")
    return "".join(parts)


def hist2_svg(vs, vg, pat_counts, k):
    """Original gray, neural gold - the single-engine histogram."""
    import numpy as np
    a = vs.dropna().to_numpy(dtype=float)
    b = vg.dropna().to_numpy(dtype=float)
    if not len(a) and not len(b):
        return "", 0
    allv = np.concatenate([x for x in (a, b) if len(x)])
    lo, hi = float(allv.min()), float(allv.max())
    if hi <= lo:
        hi = lo + 1.0
    nb = 24
    edges = np.linspace(lo, hi, nb + 1)
    ca = np.histogram(a, bins=edges)[0]
    cb = np.histogram(b, bins=edges)[0]
    suppressed = 0
    if pat_counts is not None:
        for i in range(nb):
            if 0 < ca[i] and pat_counts[i] < k:
                ca[i] = 0
                suppressed += 1
    fa = ca / max(ca.sum(), 1)
    fb = cb / max(cb.sum(), 1)
    top = max(float(fa.max()), float(fb.max()), 1e-9)
    W, H, PAD = 620, 170, 26
    bw = (W - 2 * PAD) / nb
    parts = ['<svg class="live" viewBox="0 0 {} {}" width="{}" '
             'height="{}">'.format(W, H + 34, W, H + 34)]
    parts.append('<line x1="{0}" y1="{1}" x2="{2}" y2="{1}" '
                 'stroke="{3}"/>'.format(PAD, H, W - PAD, RULE))
    for f, cls, col, op in ((fa, "src", GRAY, None),
                            (fb, "lat", GOLD, 0.6)):
        r = []
        for i in range(nb):
            h = f[i] / top * (H - 14)
            if h <= 0:
                continue
            r.append('<rect x="{:.1f}" y="{:.1f}" width="{:.1f}" '
                     'height="{:.1f}" fill="{}"{}/>'.format(
                         PAD + i * bw + 1, H - h, bw - 2, h, col,
                         ' fill-opacity="{}"'.format(op)
                         if op else ""))
        parts.append('<g class="ser {}">'.format(cls)
                     + "".join(r) + "</g>")
    for t, frac, anch in ((lo, 0.0, "start"),
                          ((lo + hi) / 2, 0.5, "middle"),
                          (hi, 1.0, "end")):
        parts.append('<text x="{:.1f}" y="{}" font-size="10.5" '
                     'fill="{}" text-anchor="{}">{}</text>'.format(
                         PAD + frac * (W - 2 * PAD), H + 16, GRAY,
                         anch, esc(fnum(float(t)))))
    parts.append("</svg>")
    return "".join(parts), suppressed


def build_neural(src_path, latent_csv, group_by="person_id",
                 k=10):
    """THE NEURAL ENGINE ON ITS OWN. Everything the duel measures,
    minus the comparison - so a reader who has already accepted
    which engine to use can run it and read it without going
    through a contest. Same functions underneath, so this page
    and the duel cannot disagree about the same output."""
    import numpy as np
    import pandas as pd
    _sd = str(Path(__file__).resolve().parent)
    if _sd not in sys.path:
        sys.path.insert(0, _sd)
    from latent_challenger import (_interaction_r2,
                                   _mine_interactions, _pair_score,
                                   _pairs, between_share)
    if not Path(latent_csv).exists():
        raise ValueError("no generated file at {} - press "
                         "Generate first".format(latent_csv))
    src = read_frame(src_path)
    gen = read_frame(latent_csv)
    common = [c for c in src.columns
              if c in gen.columns and c != group_by]
    missing = [c for c in src.columns
               if c not in gen.columns and c != group_by]
    num_cols = [c for c in common
                if numeric(src[c]).notna().mean() >= 0.5
                and numeric(src[c]).nunique() >= 3]
    ps, pg = _pairs(src, common), _pairs(gen, common)
    sign, close, inv, n = _pair_score(ps, pg)

    # THE OVERFITTING QUESTION, DRAWN. The number has lived in
    # the terminal and fidelity.json since it was measured; the
    # operator asked to SEE how reconstruction error compares
    # between the people the network trained on and the people it
    # never saw, which is the honest form of "is it memorizing".
    recon = None
    try:
        import json as _json
        _fj = Path(latent_csv).parent / "fidelity.json"
        if _fj.exists():
            recon = _json.loads(_fj.read_text(
                encoding="utf-8")).get("reconstruction")
    except Exception:
        recon = None

    out = ["<h1>The neural engine, measured</h1>",
           '<p class="sub">Synthetic records built by the '
           'autoencoder, compared against the real data they were '
           'learned from.</p>',
           '<div class="mcards">'
           '<div class="mcard"><div class="n">{}/{}</div>'
           '<div class="l">relationships pointing the same way'
           '</div></div>'
           '<div class="mcard"><div class="n">{}/{}</div>'
           '<div class="l">and at about the same strength'
           '</div></div>'
           '<div class="mcard"><div class="n">{}</div>'
           '<div class="l">BACKWARDS &mdash; must be zero'
           '</div></div>'
           '<div class="mcard"><div class="n">{}</div>'
           '<div class="l">synthetic rows</div></div>'
           '</div>'.format(sign, n, close, n, inv, len(gen))]
    if missing:
        out.append('<p class="note">In the real data but not in '
                   'this output, so not measured here: {}</p>'
                   .format(esc(", ".join(missing[:10])
                               + (", ..." if len(missing) > 10
                                  else ""))))

    # PATIENTS FIRST: the question that decides whether a
    # longitudinal table has people in it at all.
    if recon:
        rr = float(recon.get("ratio") or 0)
        out.append(
            '<h2>Is it memorizing? Reconstruction error, '
            'training vs held-out patients</h2>'
            '<p class="note">15% of patients never trained the '
            'network. Both groups are pushed through it and '
            'rebuilt; a network that learned the SHAPE of the '
            'data rebuilds a stranger about as well as a member '
            '(ratio near 1.0), while a memorizing one rebuilds '
            'its own rows far better and the ratio climbs - the '
            'same signal a membership adversary reads. On a '
            'frame with nothing to learn, an undefended '
            'wide-bottleneck network reads 9.7 where this '
            'configuration reads 1.8.</p>'
            '<div class="mcards">'
            '<div class="mcard"><div class="n">{:.5f}</div>'
            '<div class="l">error on the {} training rows</div>'
            '</div>'
            '<div class="mcard"><div class="n">{:.5f}</div>'
            '<div class="l">error on the {} held-out rows</div>'
            '</div>'
            '<div class="mcard"><div class="n">{:.2f}</div>'
            '<div class="l">ratio - near 1.0 is generalizing'
            '</div></div></div>'.format(
                float(recon.get("train") or 0),
                recon.get("rows_train"),
                float(recon.get("holdout") or 0),
                recon.get("rows_holdout"), rr))
        rcols = sorted(recon.get("columns") or [],
                       key=lambda c: -max(c["train"],
                                          c["holdout"]))[:24]
        if rcols:
            mx = max(max(c["train"], c["holdout"])
                     for c in rcols) or 1.0
            bars = []
            for c in rcols:
                wt_ = max(1.5, c["train"] / mx * 260)
                wh_ = max(1.5, c["holdout"] / mx * 260)
                gap_flag = (' <b style="color:{}">holdout '
                            '{:+.0%}</b>'.format(
                                CARDINAL, c["holdout"]
                                / (c["train"] or 1e-12) - 1)
                            if c["holdout"]
                            > 1.5 * (c["train"] or 1e-12)
                            and c["holdout"] > 0.02 * mx else "")
                bars.append(
                    '<div style="margin:3px 0"><span '
                    'style="display:inline-block;width:230px;'
                    'text-align:right;padding-right:9px;'
                    'font-size:12px">{}</span>'
                    '<span style="display:inline-block;'
                    'background:{};width:{:.0f}px;height:8px;'
                    'border-radius:2px"></span><br>'
                    '<span style="display:inline-block;'
                    'width:230px"></span>'
                    '<span style="display:inline-block;'
                    'background:{};width:{:.0f}px;height:8px;'
                    'border-radius:2px"></span>{}</div>'.format(
                        esc(str(c["column"])), GRAY, wt_,
                        GOLD, wh_, gap_flag))
            out.append(
                '<div class="card"><h3>Per column - gray is '
                'training error, gold is held-out error</h3>'
                '<p class="note">Matched bar pairs mean the '
                'network treats strangers like members - '
                'learning, not memorizing. A gold bar far '
                'longer than its gray partner is where '
                'memorization would show first, and is flagged. '
                'The largest errors sit at the top.</p>'
                + "".join(bars) + '</div>')

    out.append("<h2>Does a patient look like a person?</h2>"
               '<p class="note">These records follow people over '
               'repeated visits. Some things belong to the '
               '<i>person</i> and barely move between their own '
               'visits; others belong to the <i>visit</i>. The '
               'number is the share that belongs to the person - '
               'the engine should land near the real value in '
               'both directions.</p>')
    rows = []
    for c in num_cols[:18]:
        vs = between_share(src, c, group_by)
        vg = between_share(gen, c, group_by)
        if np.isfinite(vs) and np.isfinite(vg):
            rows.append((c, vs, vg))
    if not rows:
        out.append('<p class="note">Not measurable: this output '
                   'carries no patient column.</p>')
    else:
        out.append('<table><tr><th>column</th>'
                   '<th class="num">real data</th>'
                   '<th class="num">neural engine</th>'
                   '<th class="num">off by</th></tr>')
        for c, vs, vg in rows:
            out.append('<tr><td>{}</td><td class="num">{:.2f}</td>'
                       '<td class="num">{:.2f}</td>'
                       '<td class="num">{:.2f}</td></tr>'.format(
                           esc(c), vs, vg, abs(vg - vs)))
        out.append("</table>")
        out.append('<p class="note">Average distance from the '
                   'real value: <b>{:.3f}</b>.</p>'.format(
                       float(np.mean([abs(b - a) for _, a, b
                                      in rows]))))

    out.append("<h2>The combination effects</h2>"
               '<p class="note">Effects that exist only when two '
               'columns act together. These are the strongest '
               'ones found in the real data, and how much of '
               'each survived. A bar much longer than the gray '
               'one means the engine exaggerated it.</p>')
    mined = _mine_interactions(src, common, top_n=8)
    if not mined:
        out.append('<p class="note">None cleared the gain floor '
                   '- stated, not silent.</p>')
    for gv, child, pa, pb in mined:
        gg = _interaction_r2(gen, child, pa, pb)
        mx = max(gv, gg or 0, 1e-9)

        def bar(v, col):
            w = 0 if v is None or not np.isfinite(v) \
                else max(0.0, v) / mx * 280
            return ('<div style="background:{};width:{:.0f}px;'
                    'height:12px;border-radius:3px;margin:2px 0">'
                    '</div>').format(col, w)
        out.append('<div class="card"><h3>{} depends on {} '
                   '<i>combined with</i> {}</h3>'
                   '<div class="note">real data {:.3f} &middot; '
                   'neural engine {}</div>{}{}</div>'.format(
                       esc(child), esc(pa), esc(pb), gv,
                       fnum(gg, 3) if gg is not None else "n/a",
                       bar(gv, GRAY), bar(gg, GOLD)))

    gids = src[group_by].astype(str) if group_by in src.columns \
        else None
    total_sup = 0
    out.append("<h2>Every column, drawn twice</h2>"
               '<p class="note">The real distribution in gray, '
               'what the engine produced in gold. Press and hold '
               'any chart to pull them apart; let go and they '
               'settle back.</p>')
    for c in num_cols[:36]:
        vs = numeric(src[c])
        pat_counts = None
        if gids is not None:
            a = vs.dropna()
            if len(a):
                edges = np.linspace(float(a.min()),
                                    float(a.max()) or 1.0, 25)
                idx = np.clip(np.digitize(
                    a.to_numpy(dtype=float), edges[1:-1]), 0, 23)
                gsub = gids[a.index]
                pat_counts = [gsub[idx == i].nunique()
                              for i in range(24)]
        svg, sup = hist2_svg(vs, numeric(gen[c]), pat_counts, k)
        total_sup += sup
        out.append('<div class="card"><h3>{}</h3>{}</div>'.format(
            esc(c), svg))
    out.append('<p class="note">{} source bin(s) suppressed by '
               'the k rule across this page - a chart of real '
               'data is itself a release, so bins standing on '
               'fewer than {} patients are removed before '
               'drawing.</p>'.format(total_sup, k))

    # THE JOINT MEASURES. Everything above names a pattern first
    # and asks whether it survived; these ask the reverse and
    # need nothing enumerated to find what differs.
    try:
        from synthkit import jointcheck as _jc
        J = _jc.run_all(src, gen, group_by)
    except Exception as _e:
        J = {"error": str(_e)}
    out.append("<h2>The whole table at once</h2>"
               '<p class="note">Every measure above names a '
               'pattern first and asks whether it survived. '
               'These ask the reverse: whatever structure exists '
               'in the real data, do the two tables behave the '
               'same way? Nothing has to be listed in advance '
               'for them to find it.</p>')
    _d = J.get("distinguishability") or {}
    if _d.get("error"):
        out.append('<p class="note">Not measured: {}</p>'.format(
            esc(_d["error"])))
    elif _d:
        out.append(
            '<div class="mcards">'
            '<div class="mcard"><div class="n">{}/{}</div>'
            '<div class="l">columns a model CANNOT tell apart'
            '</div></div>'
            '<div class="mcard"><div class="n">{:.2f}</div>'
            '<div class="l">whole-table separability (saturates)'
            '</div></div></div>'.format(
                _d.get("columns_indistinguishable", 0),
                _d.get("columns_measured", 0),
                _d.get("auc_within_published_range")
                or _d.get("auc", 0.5)))
        out.append('<p class="note">A classifier was trained to '
                   'tell real rows from synthetic ones; 0.50 '
                   'means it could not. Judged with each column '
                   'clipped into the published range, because '
                   'the privacy rule alone makes the tables '
                   'separable and that is by design rather than '
                   'a fidelity fault ({} column(s) clipped). The '
                   'whole-table number saturates once there are '
                   'many columns, so the per-column list below '
                   'is the one to act on.</p>'.format(
                       _d.get("columns_clipped_to_range", 0)))
        if _d.get("per_column_auc"):
            out.append('<table><tr><th>column</th>'
                       '<th class="num">separability alone</th>'
                       '</tr>')
            for _c, _a in _d["per_column_auc"][:10]:
                out.append('<tr><td>{}</td>'
                           '<td class="num">{:.2f}</td></tr>'
                           .format(esc(_c), _a))
            out.append("</table>")
    _pr = J.get("predictability") or {}
    if _pr.get("columns"):
        out.append("<h3>Is each column as learnable, and do the "
                   "same things drive it?</h3>"
                   '<p class="note">For each column a model was '
                   'trained to predict it from all the others, '
                   'separately on each table. Skill is how '
                   'predictable it is; agreement is whether the '
                   'same drivers do the driving, in the same '
                   'proportions - 1.00 is identical.</p>'
                   '<table><tr><th>column</th>'
                   '<th class="num">real</th>'
                   '<th class="num">synthetic</th>'
                   '<th class="num">driver agreement</th></tr>')
        for _r in _pr["columns"][:12]:
            out.append('<tr><td>{}</td><td class="num">{:.2f}</td>'
                       '<td class="num">{:.2f}</td>'
                       '<td class="num">{:.2f}</td></tr>'.format(
                           esc(_r["column"]), _r["skill_real"],
                           _r["skill_syn"],
                           _r["driver_agreement"]))
        out.append("</table>")
        out.append('<p class="note">Across {} column(s): average '
                   'skill gap <b>{}</b>, average driver '
                   'agreement <b>{}</b>.</p>'.format(
                       _pr["scored"], _pr["mean_skill_gap"],
                       _pr["mean_driver_agreement"]))
    _mf = J.get("manifold") or {}
    if _mf.get("precision") is not None:
        out.append("<h3>Does it cover the real space?</h3>"
                   '<p class="note"><b>{:.0%}</b> of synthetic '
                   'rows sit as close to a real row as real rows '
                   'sit to each other - the rest are records '
                   'unlike anything real. <b>{:.0%}</b> of real '
                   'rows have a synthetic row that close - the '
                   'rest are regions of the real data with no '
                   'synthetic counterpart at all. Neither number '
                   'says anything about privacy: a verbatim copy '
                   'scores 1.00 on both.</p>'.format(
                       _mf["precision"], _mf["recall"]))
    _tw = J.get("three_way") or {}
    if _tw.get("trios"):
        out.append("<h3>Three columns acting together</h3>"
                   '<p class="note">The gap every other measure '
                   'here states it cannot reach: effects needing '
                   'all THREE columns, beyond every pair among '
                   'them. Nothing above three is measured.</p>'
                   '<table><tr><th>effect</th>'
                   '<th class="num">real</th>'
                   '<th class="num">synthetic</th></tr>')
        for _t in _tw["trios"]:
            out.append('<tr><td>{} &larr; {}</td>'
                       '<td class="num">{:.3f}</td>'
                       '<td class="num">{}</td></tr>'.format(
                           esc(_t["child"]),
                           esc(" x ".join(_t["trio"])),
                           _t["source"],
                           fnum(_t["synthetic"], 3)))
        out.append("</table>")
    elif _tw and not _tw.get("error"):
        out.append("<h3>Three columns acting together</h3>"
                   '<p class="note">None cleared the gain floor '
                   'in the real data - stated, not skipped.</p>')

    out.append("<h2>What this page does not say</h2>"
               '<p class="note">This measures how closely the '
               'engine copies the shape of the data. It does not '
               'measure safety. The neural engine learns from the '
               'records themselves: an attacker who only sees its '
               'output does no better than a coin flip, but an '
               'attacker who obtains the trained network can tell '
               'who it was trained on, and the output-side attack '
               'we have does not yet survive this many columns. '
               'Treat the output as a measurement until that is '
               'closed.</p>')
    from synthkit import explain as _explain
    out.append(_explain.embed_html("main > *"))
    body = "".join(out)
    return ("<!doctype html><html><head><meta charset='utf-8'>"
            "<title>The neural engine</title><style>" + CSS
            + ".mcards{display:flex;gap:14px;flex-wrap:wrap}"
              ".mcard{border:1px solid " + RULE + ";"
              "border-radius:12px;padding:10px 16px}"
              ".mcard .n{font-size:20px;font-weight:700}"
              ".mcard .l{font-size:11px;color:" + GRAY + "}"
              ".card{margin:14px 0}"
            + "</style></head><body><main>" + body + "</main>"
            + MOTION_JS + "</body></html>")


def build_duel(src_path, run_dir, latent_csv,
               group_by="person_id"):
    """THE DUEL PAGE: both engines against the same source, per
    column and per pair, with the gap drawn as its own exhibit.
    Reuses the challenger's own pair and interaction measures -
    one implementation - and carries both privacy postures in the
    footer, because fidelity is one column of that table."""
    import numpy as np
    import pandas as pd
    _scripts = str(Path(__file__).resolve().parent)
    if _scripts not in sys.path:
        sys.path.insert(0, _scripts)
    from latent_challenger import (_interaction_r2,
                                   _mine_interactions, _pair_score,
                                   _pairs, between_share)

    run = Path(run_dir)
    if not (run / "generated.csv").exists():
        raise ValueError("no generated.csv in {} - the blueprint "
                         "side needs a finished `synthkit fit "
                         "--generate` run".format(run))
    if not Path(latent_csv).exists():
        raise ValueError("no latent output at {} - generate it "
                         "first (the Duel station's own button, "
                         "or latent_challenger.py csv --out)"
                         .format(latent_csv))
    bp = json.loads((run / "blueprint.json").read_text(
        encoding="utf-8"))
    k = 10
    for spec in (bp.get("columns") or {}).values():
        m = (spec or {}).get("marginal") or {}
        k = int(m.get("bounds_are_k_anonymous") or k)
    src = read_frame(src_path)
    gen_b = read_frame(run / "generated.csv")
    gen_l = read_frame(latent_csv)
    common = [c for c in src.columns
              if c in gen_b.columns and c in gen_l.columns
              and c != group_by]
    dropped = [c for c in src.columns
               if c not in common and c != group_by]
    num_cols = []
    for c in common:
        v = numeric(src[c])
        if v.notna().mean() >= 0.5 and v.nunique() >= 3:
            num_cols.append(c)

    ps = _pairs(src, common)
    pb = _pairs(gen_b, common)
    pl = _pairs(gen_l, common)
    sb = _pair_score(ps, pb)
    sl = _pair_score(ps, pl)

    # columns the latent path visibly degrades - a constant where
    # the source varies - are NAMED, not averaged away
    flat = [c for c in common
            if gen_l[c].nunique() <= 1 and src[c].nunique() > 1]

    out = ["<h1>Two ways to make synthetic data, "
           "side by side</h1>",
           '<p class="sub">The same real dataset, rebuilt twice '
           '&mdash; and measured against the original.</p>',
           '<div class="whois">'
           '<div><span class="sw" style="background:{}"></span>'
           '<b>The original data</b><br>the real records, in '
           'gray. Any bar standing on fewer than {} patients is '
           'removed before drawing, so nothing here describes a '
           'group too small to hide in.</div>'
           '<div><span class="sw" style="background:{}"></span>'
           '<b>The RULES engine</b> <span class="codename">'
           '(&ldquo;blueprint&rdquo; in the logs)</span><br>'
           'studies the real data, writes down what it found as '
           'published rules and distributions, then builds new '
           'records from that written recipe alone - it never '
           'touches a real record while generating.</div>'
           '<div><span class="sw" style="background:{}"></span>'
           '<b>The NEURAL engine</b> <span class="codename">'
           '(&ldquo;latent&rdquo; in the logs)</span><br>'
           'trains a small neural network to squeeze each record '
           'down to a handful of numbers and expand it back, '
           'then invents new records by sampling that squeezed '
           'space. It learns from the records themselves.</div>'
           '</div>'
           '<p class="note">Press and hold any chart to fan the '
           'three apart; let go and they settle back into '
           'overlap.</p>'.format(GRAY, k, RED, GOLD)]
    out.append(
        '<div class="mcards">'
        '<div class="mcard"><div class="n">{}/{} &middot; {}/{}'
        '</div><div class="l">RULES engine: kept direction &middot; kept strength'
        '</div></div>'
        '<div class="mcard"><div class="n">{}</div>'
        '<div class="l">RULES engine: BACKWARDS</div></div>'
        '<div class="mcard"><div class="n">{}/{} &middot; {}/{}'
        '</div><div class="l">NEURAL engine: kept direction &middot; kept strength'
        '</div></div>'
        '<div class="mcard"><div class="n">{}</div>'
        '<div class="l">NEURAL engine: BACKWARDS</div></div></div>'.format(
            sb[0], sb[3], sb[1], sb[3], sb[2],
            sl[0], sl[3], sl[1], sl[3], sl[2]))
    if dropped:
        out.append('<p class="note">Not in both outputs, so not '
                   'in this page: {}</p>'.format(
                       esc(", ".join(dropped[:10])
                           + (", ..." if len(dropped) > 10
                              else ""))))

    gids = src[group_by].astype(str) if group_by in src.columns         else None
    total_sup = 0
    out.append("<h2>Every column, drawn three ways</h2>"
        + '<p class="note">Each chart is one column of the data: the real distribution in gray, and what each engine produced for it.</p>')
    for c in num_cols[:36]:
        vs = numeric(src[c])
        pat_counts = None
        if gids is not None:
            a = vs.dropna()
            if len(a):
                edges = np.linspace(float(a.min()),
                                    float(a.max()) or 1.0, 25)
                idx = np.clip(np.digitize(
                    a.to_numpy(dtype=float), edges[1:-1]), 0, 23)
                gsub = gids[a.index]
                pat_counts = [gsub[idx == i].nunique()
                              for i in range(24)]
        svg, sup = hist3_svg(vs, numeric(gen_b[c]),
                             numeric(gen_l[c]), pat_counts, k)
        total_sup += sup
        out.append('<div class="card"><h3>{}</h3>{}</div>'.format(
            esc(c), svg))
    out.append('<p class="note">{} source bin(s) suppressed by '
               'the k rule across this page.</p>'.format(
                   total_sup))

    gap_cols = num_cols[:28]
    out.append("<h2>Where each engine goes wrong</h2>"
               '<p class="note">Every pair of columns in the '
               'real data has a relationship. This grid asks, '
               'for each pair, WHICH ENGINE GOT IT MORE WRONG: '
               '<b style="color:{}">red</b> means the rules '
               'engine missed by more there, <b style="color:'
               '{}">gold</b> means the neural engine did, white '
               'means they missed by the same amount (including '
               'both getting it right). Darker means a bigger '
               'difference between them.</p>'.format(RED, GOLD))
    out.append(gap_heatmap(
        gap_cols,
        dict((k_, v) for k_, v in ps.items()
             if k_[0] in gap_cols and k_[1] in gap_cols),
        dict((k_, v) for k_, v in pb.items()
             if k_[0] in gap_cols and k_[1] in gap_cols),
        dict((k_, v) for k_, v in pl.items()
             if k_[0] in gap_cols and k_[1] in gap_cols)))

    # DOES A PATIENT LOOK LIKE A PERSON? The honest counterweight
    # to every cross-sectional number above: a longitudinal table
    # is about people seen repeatedly, and a generator that
    # returns unlinked rows loses that entirely. Measured as the
    # share of each column's variance that sits BETWEEN patients.
    out.append("<h2>Does a patient still look like a person?</h2>"
               '<p class="note">These records follow people over '
               'repeated visits. Some things belong to the '
               '<i>person</i> and barely move between their own '
               'visits (a year of birth); others belong to the '
               '<i>visit</i> and change every time. The number '
               'below is the share of each column that belongs '
               'to the person. An engine that gets this wrong '
               'has produced rows that do not add up to '
               'patients, however well each row reads on its '
               'own.</p>')
    dyn_rows = []
    for c in num_cols[:18]:
        vs = between_share(src, c, group_by)
        if not np.isfinite(vs):
            continue
        vb = between_share(gen_b, c, group_by)
        vl = between_share(gen_l, c, group_by)
        dyn_rows.append((c, vs, vb, vl))
    if not dyn_rows:
        out.append('<p class="note">Neither output carries a '
                   'patient column, so this cannot be measured '
                   '- stated rather than skipped.</p>')
    else:
        out.append('<table><tr><th>column</th>'
                   '<th class="num">real data</th>'
                   '<th class="num">rules engine</th>'
                   '<th class="num">neural engine</th></tr>')
        eb, el = [], []
        for c, vs, vb, vl in dyn_rows:
            if np.isfinite(vb):
                eb.append(abs(vb - vs))
            if np.isfinite(vl):
                el.append(abs(vl - vs))
            out.append(
                '<tr><td>{}</td><td class="num">{:.2f}</td>'
                '<td class="num">{}</td>'
                '<td class="num">{}</td></tr>'.format(
                    esc(c), vs,
                    "{:.2f}".format(vb) if np.isfinite(vb)
                    else "no patients",
                    "{:.2f}".format(vl) if np.isfinite(vl)
                    else "no patients"))
        out.append("</table>")
        out.append('<p class="note">Average distance from the '
                   'real value: rules engine {}, neural engine '
                   '{}. Smaller is better; "no patients" means '
                   'that engine\'s output carries no patient '
                   'identity at all.</p>'.format(
                       "{:.3f}".format(np.mean(eb)) if eb
                       else "not measurable",
                       "{:.3f}".format(np.mean(el)) if el
                       else "not measurable"))

    out.append("<h2>The combination effects</h2>"
               '<p class="note">Some effects only appear when '
               'two columns act TOGETHER - the combination '
               'matters beyond either column on its own. These '
               'are the strongest such combinations found in the '
               'real data, and how much of each one survived in '
               'each engine\'s output. A short bar against a '
               'long gray one means that combined effect was '
               'lost; a bar LONGER than gray means the engine '
               'exaggerated it. (Two-column combinations only; '
               'three-way and higher are not measured here.)'
               '</p>')
    mined = _mine_interactions(src, common, top_n=8)
    if not mined:
        out.append('<p class="note">None cleared the 0.005 gain '
                   'floor - stated, not silent.</p>')
    for gv, child, pa2, pb2 in mined:
        gb = _interaction_r2(gen_b, child, pa2, pb2)
        gl = _interaction_r2(gen_l, child, pa2, pb2)
        mx = max(gv, gb or 0, gl or 0, 1e-9)

        def bar(val, color):
            w = 0 if val is None or not np.isfinite(val)                 else max(0.0, val) / mx * 260
            return ('<div style="background:{};width:{:.0f}px;'
                    'height:12px;border-radius:3px;'
                    'margin:2px 0"></div>').format(color, w)
        out.append(
            '<div class="card"><h3>{} depends on {} '
            '<i>combined with</i> {}</h3>'
            '<div class="note">real data {:.3f} &middot; rules '
            'engine {} &middot; neural engine {}</div>'
            '{}{}{}</div>'.format(
                esc(child), esc(pa2), esc(pb2), gv,
                fnum(gb, 3) if gb is not None else "n/a",
                fnum(gl, 3) if gl is not None else "n/a",
                bar(gv, GRAY), bar(gb, RED), bar(gl, GOLD)))

    out.append("<h2>What this page does not say</h2>"
               '<p class="note"><b>This page compares how '
               'closely each engine copies the shape of the '
               'data. It does not compare how safe they are, '
               'and they are not equally safe.</b> The RULES '
               'engine only ever publishes summary numbers that '
               'already stand on at least {} patients, and has '
               'been attacked - an adversary trying to tell who '
               'was in the real cohort does no better than a '
               'coin flip, while the same attack catches a '
               'deliberately cheating generator every time. The '
               'NEURAL engine learns from the records '
               'themselves: an attacker who only sees its '
               'output rows does no better than a coin flip - '
               'and that attack catches a generator that copies '
               'its members outright, which is what makes the '
               'coin flip worth quoting - while an attacker who '
               'gets hold of the trained network itself reads '
               'slightly better than chance (0.37-0.62 across '
               'seeds on the real extract, where 0.5 is a coin '
               'flip and the passing band ends at 0.60 - one '
               'seed touched 0.62). The network is '
               'never part of any release; only generated rows '
               'leave. <b>Generated visits are linked under an '
               'INVENTED patient identity - person-level '
               'patterns come through at 0.90-0.96 of their '
               'source strength - but a patient\'s course over '
               'time (ordering, trends, trajectories) is still '
               'not modeled.</b> Every number on this page is '
               'about one row compared to another; none of it '
               'measures a patient\'s history, which is a large '
               'part of what this data is.{}'
               '</p>'.format(k, 
                   " Columns the neural engine flattened to a "
                   "single value, losing them entirely: "
                   + esc(", ".join(flat[:8])) + "."
                   if flat else ""))
    body = "".join(out)
    from synthkit import explain as _explain_mod
    html = ("<!doctype html><html><head><meta charset='utf-8'>"
            "<title>The duel</title><style>" + CSS
            + ".whois{display:grid;"
              "grid-template-columns:repeat(auto-fit,minmax("
              "270px,1fr));gap:18px;margin:22px 0 18px;"
              "font-size:13px;line-height:1.55}"
              ".whois>div{border:1px solid " + RULE + ";"
              "border-radius:12px;padding:14px 16px}"
              ".codename{color:" + GRAY + ";font-size:11.5px}"
              ".mcards{display:flex;gap:14px;flex-wrap:wrap}"
              ".mcard{border:1px solid " + RULE + ";"
              "border-radius:12px;padding:10px 16px}"
              ".mcard .n{font-size:20px;font-weight:700}"
              ".mcard .l{font-size:11px;color:" + GRAY + "}"
              ".card{margin:14px 0}"
            + "</style></head><body><main>" + body
            + _explain_mod.embed_html("main > *") + "</main>"
            + MOTION_JS + "</body></html>")
    return html


def _num_deck(v):
    """Three decimals, or an em dash when the measure declined to
    produce a number - a blank cell reads as a bug."""
    try:
        if v is None:
            return "&mdash;"
        f = float(v)
        if f != f:
            return "&mdash;"
        return "{:.3f}".format(f)
    except Exception:
        return "&mdash;"


def joint_section_html(src, gen, group_by, seed=0):
    """THE MEASURES THAT NAME NO PATTERN FIRST, drawn into the
    deck.

    Every other section here starts from something the contract
    PUBLISHED - a claim, a curve, a surface - so it can only show
    what somebody thought to look for. These ask the reverse:
    is each column as learnable from the synthetic data as from
    the real, do the SAME drivers drive it, and does a model
    trained on synthetic survive contact with real rows.

    The measurement comes from `synthkit.jointcheck`, the same
    functions the standalone relationship page calls, so the two
    cannot report different numbers. The RENDERING differs
    because the hosts differ - the same split the explanation
    registry already uses: one measurement, two renderers.
    """
    from synthkit import jointcheck as _jc
    out = []
    try:
        pr = _jc.predictability(src, gen, group_by=group_by,
                                seed=seed)
    except Exception as _e:
        return ('<h2>The same things doing the driving?</h2>'
                '<p class="note">The joint measures could not run '
                'on this pair ({}). Nothing else on this page '
                'depends on them.</p>'.format(esc(str(_e)[:120])))
    rows = [r for r in (pr.get("columns") or [])]
    if not rows:
        return ('<h2>The same things doing the driving?</h2>'
                '<p class="note">No column cleared the floor for a '
                'predictability model, so there is nothing to '
                'compare. A stated limit, not an empty result.</p>')
    out.append('<h2>The same things doing the driving?</h2>')
    out.append(
        '<p class="sub">For each column in turn a model is trained '
        'to predict it from all the others &mdash; once on the '
        'original, once on the synthetic &mdash; and each is scored '
        'on held-out rows of its OWN table. Two questions at once: '
        'is the column as <b>learnable</b>, and do the <b>same '
        'drivers</b> drive it, in the same proportions. This names '
        'no pattern in advance, so it can see structure nobody '
        'published.</p>')
    out.append('<table class="jt"><tr><th>column</th>'
               '<th>skill on original</th><th>skill on synthetic</th>'
               '<th>kept</th><th>drivers agree</th></tr>')
    for r in rows[:24]:
        sr = r.get("skill_real")
        sy = r.get("skill_syn")
        ag = r.get("driver_agreement")
        kept = (sy / sr) if (sr and sr > 0.05 and sy is not None) \
            else None
        flag = ' class="warn"' if (ag is not None and ag < 0.80) \
            else ''
        out.append(
            '<tr{}><td>{}</td><td>{}</td><td>{}</td><td>{}</td>'
            '<td>{}</td></tr>'.format(
                flag, esc(str(r.get("column"))),
                _num_deck(sr), _num_deck(sy),
                ('&mdash;' if kept is None
                 else '{:.0f}%'.format(100 * kept)),
                _num_deck(ag)))
    out.append('</table>')
    # TRAIN ON SYNTHETIC, TEST ON REAL - the question a customer
    # actually asks, and the ONE fidelity number the thin-cohort
    # trap cannot reverse. `close` is scored only on the pairs
    # that cleared the privacy screen, so a thinner source grades
    # a smaller and stronger surviving set and posts a HIGHER
    # percentage while publishing less. TSTR scores both arms on
    # the SAME held-out real rows, so it cannot be flattered that
    # way. Targets come from the standalone page's own chooser,
    # so the two cannot disagree about what is worth asking.
    try:
        sys.path.insert(
            0, str(Path(__file__).resolve().parent))
        from relationship_report import pick_targets as _pt
        _targets = _pt(src, group_by, n=4)
    except Exception:
        _targets = []
    _ut = []
    for _t in _targets:
        try:
            _u = _jc.utility(src, gen, _t, group_by=group_by,
                             seed=seed)
        except Exception:
            continue
        if _u and _u.get("train_real_test_real") is not None:
            _ut.append((_t, _u))
    if _ut:
        out.append('<h3>Train on synthetic, test on real</h3>')
        out.append(
            '<p class="sub">A model trained on the SYNTHETIC rows, '
            'scored on REAL rows it never saw, beside the same '
            'model trained on real data. The gap is what using '
            'synthetic data costs for that target. This is the one '
            'fidelity number a thin cohort cannot flatter: both '
            'arms are scored on the same held-out real rows, where '
            '<i>close</i> is scored only on pairs that cleared the '
            'privacy screen and so reads higher on a source that '
            'publishes less.</p>')
        out.append('<table class="jt"><tr><th>target</th>'
                   '<th>trained on real</th>'
                   '<th>trained on synthetic</th>'
                   '<th>kept</th></tr>')
        for _t, _u in _ut:
            _rr = _u.get("train_real_test_real")
            _sy = _u.get("train_synthetic_test_real")
            _kp = (_u.get("retained")
                   if (_rr is not None and _rr > 0.10) else None)
            out.append(
                '<tr><td>{}</td><td>{}</td><td>{}</td>'
                '<td>{}</td></tr>'.format(
                    esc(str(_t)), _num_deck(_rr), _num_deck(_sy),
                    ('&mdash;' if _kp is None
                     else '{:.0f}%'.format(100 * _kp))))
        out.append('</table>')
        out.append(
            '<p class="note">A target the REAL data cannot predict '
            'either (skill at or below 0.10) shows a dash rather '
            'than a ratio: "75% kept" of nothing is not a '
            'result.</p>')
    ma = pr.get("mean_driver_agreement")
    if ma is not None:
        out.append(
            '<p class="note">Mean driver agreement <b>{}</b> across '
            '{} column(s). A column highlighted below 0.80 is one '
            'the synthetic data predicts about as well while '
            'leaning on DIFFERENT drivers &mdash; which every '
            'pairwise check on this page is blind to, because a '
            'pair can survive as "faded" while who drives whom is '
            'reassigned.</p>'.format(_num_deck(ma), len(rows)))
    return "".join(out)


def build_deck(src_path, run_dir, group_by="person_id",
               compares=None, joint=False):
    """Return `(html, stats)`. The CLI writes the html to a
    file; the bench serves it into an iframe - one code path, so
    the picture the roadshow ships and the picture the UI shows
    cannot drift. Raises ValueError with a plain message rather
    than exiting, because inside the bench server sys.exit would
    take the whole process down.

    `stats` carries `columns` and `suppressed` - the count of
    source bins held back for standing behind fewer than k
    patients, which the caller PRINTS, because a suppression
    nobody is told about reads as data that was not there.

    THE FIRST LINE OF THIS DOCSTRING USED TO SAY "the deck HTML
    as a string", and it has returned a TUPLE for as long as the
    stats existed. A new caller read the docstring, took the
    result as html, and got `len(...) == 2` - two bytes by its
    own reckoning - with no error, because `len` works on a
    tuple. A stale return contract is the same fault as a
    wrong field name, and this repo has eight of those."""
    a = _A(src_path, run_dir, group_by, compares)

    import numpy as np
    import pandas as pd
    from synthkit import gate as _gate
    from synthkit import sets as _sets

    run = Path(a.run)
    bp = json.loads((run / "blueprint.json").read_text(
        encoding="utf-8"))
    fid = json.loads((run / "fidelity.json").read_text(
        encoding="utf-8"))
    src = read_frame(a.src)
    gen = read_frame(run / "generated.csv")
    k = 10
    for spec in (bp.get("columns") or {}).values():
        m = (spec or {}).get("marginal") or {}
        k = int(m.get("bounds_are_k_anonymous") or k)
        break

    gid = a.group_by if a.group_by in src.columns else None
    prov = {}
    if (run / "provenance.json").exists():
        prov = json.loads((run / "provenance.json").read_text(
            encoding="utf-8"))
    build = prov.get("build")
    build = (build.get("id") if isinstance(build, dict) else build) \
        or "unknown"

    cols = []
    for c, spec in (bp.get("columns") or {}).items():
        if _sets.is_scaffolding(c) or c == gid:
            continue
        m = (spec or {}).get("marginal") or {}
        if m.get("type") in ("quantiles", "levels", "list") \
                and c in src.columns and c in gen.columns:
            cols.append((c, m))

    body = []
    npat_s = src[gid].nunique() if gid else len(src)
    npat_g = gen[gid].nunique() if gid and gid in gen.columns \
        else len(gen)
    body.append('<h1>Original vs synthetic</h1>')
    body.append('<p class="sub">{} &middot; {} rows / {} patients '
                'original &middot; {} rows / {} patients synthetic '
                '&middot; build {}</p>'.format(
                    esc(Path(a.src).name), fnum(len(src)),
                    fnum(npat_s), fnum(len(gen)), fnum(npat_g),
                    esc(build)))
    body.append('<p class="legend"><span class="sw" style='
                '"background:{}"></span><b>original</b> &nbsp; '
                '<span class="sw" style="background:{}"></span>'
                '<b>synthetic</b> &nbsp;&mdash;&nbsp; every '
                'published extreme is an average over at least {} '
                'patients, and source histogram bins backed by '
                'fewer than {} patients are suppressed from this '
                'report.</p>'.format(GRAY, RED, k, k))
    body.append('<p class="hold-hint">Press and hold any chart: '
                'the original and the synthetic pull apart so you '
                'can read each shape alone - release, and watch '
                'them settle back into overlap. On the correlation '
                'heatmaps, holding crossfades each side into the '
                'other, so any pair that differs blinks into '
                'view.</p>')

    # the gate
    try:
        verdict = _gate.assess(fid)
        chips = "".join(
            '<span class="chip {}">{} {}</span>'.format(
                "ok" if c["ok"] else "bad",
                "PASS" if c["ok"] else "FAIL", esc(c["name"]))
            for c in verdict["criteria"])
        body.append('<div class="gate">{}</div>'.format(chips))
        body.append(gate_issues_html(fid, verdict, bp))
    except Exception:
        pass

    # ---- SHAPE, WHICH NO CRITERION ABOVE ASKS ABOUT -------------
    #
    # Every per-column criterion is about PRESENCE, CENTRE or
    # SPREAD; the pair criteria are rank correlations. So a column
    # could put most of its rows on one value, pass all of them,
    # and the chips above would be green - which is what
    # `procedure_quantity` did for months. A measurement that
    # never reaches a page might as well not exist for the person
    # deciding, and this is that page.
    _mg = fid.get("marginals") or {}
    # A COHORT TOO THIN TO READ MUST SAY SO ON THE PAGE. Measured:
    # two independent draws of ONE distribution score 0.0504 at a
    # thousand rows against a 0.05 bar, so a column that thin
    # cannot be read either way - and without this branch the
    # section simply vanished, which on a page a reader trusts is
    # indistinguishable from every column being fine.
    if not _mg.get("columns_measured") and _mg.get("no_power"):
        body.append('<h2>Does each column keep its own shape?</h2>')
        body.append(
            '<p><b>Not readable on this run.</b> All {} numeric '
            'columns have too few recorded values for the '
            'comparison to mean anything: two samples of the SAME '
            'distribution differ by more than the bar at this row '
            'count, so any number here would be sampling noise '
            'rather than a finding. This is a statement about the '
            'size of the cohort, not about the synthetic '
            'data.</p>'.format(len(_mg.get("no_power") or [])))
    if _mg.get("columns_measured"):
        _off = _mg.get("off_source") or []
        _rows = [r for r in (_mg.get("columns") or [])
                 if r.get("column") in set(_off)]
        body.append('<h2>Does each column keep its own shape?</h2>')
        if not _off:
            body.append(
                '<p>Every one of the {} numeric columns tracks '
                'both its own published summary and the original '
                'data, with under {:.0%} of its rows landing in '
                'the wrong band.</p>'
                .format(_mg["columns_measured"],
                        _mg.get("tolerance") or 0.05))
        else:
            body.append(
                '<p><b>{} of {}</b> numeric columns differ from '
                'the ORIGINAL in more than {:.0%} of their rows, '
                'which land in the wrong band. That is what a '
                'reader of this file holds; the two columns beside '
                'it split the blame, and <i>worst band</i> says '
                'where to look - a column can be wrong across '
                'many bands and in no single one by much.</p>'
                .format(len(_off), _mg["columns_measured"],
                        _mg.get("tolerance") or 0.05))
            body.append(
                '<table><tr><th>column</th>'
                '<th>summary vs original</th>'
                '<th>summary vs synthetic</th>'
                '<th>ORIGINAL vs synthetic</th>'
                '<th>worst band</th>'
                '<th>where</th></tr>')
            for r in _rows[:12]:
                _w = {"CONTRACT": "the published summary cannot "
                                  "carry the shape",
                      "GENERATION": "the generator left the summary",
                      "BOTH": "both",
                      "CLEAR": "-"}.get(r.get("verdict"), "-")
                body.append(
                    '<tr><td>{}</td><td>{:.4f}</td>'
                    '<td>{:.4f}</td><td><b>{:.4f}</b></td>'
                    '<td>{:.4f}</td><td>{}</td></tr>'.format(
                        esc(r["column"]), r["grid_vs_source"],
                        r["grid_vs_output"], r["source_vs_output"],
                        r.get("worst_band") or 0.0, esc(_w)))
            body.append('</table>')
        if _mg.get("no_power"):
            body.append(
                '<p class="note">{} further column(s) were NOT '
                'read at all, because at their row count two '
                'samples of the same distribution would differ by '
                'more than the bar: {}. An unread column is not a '
                'clean one.</p>'.format(
                    len(_mg["no_power"]),
                    esc(", ".join(
                        r["column"] for r in _mg["no_power"][:8]))))
        body.append(
            '<p class="note">Reported, not gated. And a generator '
            'that copied the original VERBATIM would score a '
            'perfect zero here - so a good number on this table '
            'says the shape is right, and says nothing whatever '
            'about privacy.</p>')

    total_suppressed = 0
    numeric_cols = []
    for c, m in cols:
        kind = m.get("type")
        body.append('<h2>{}</h2>'.format(esc(c)))
        if kind == "quantiles":
            vs, vg = numeric(src[c]), numeric(gen[c])
            date_fmt = None
            if vs.notna().mean() < 0.5:
                ds = pd.to_datetime(src[c].replace("", None),
                                    errors="coerce",
                                    format="%Y-%m-%d")
                if ds.notna().mean() > 0.5:
                    vs = pd.Series(ds.map(
                        lambda d: d.toordinal()
                        if d == d else None), dtype=float)
                    dg = pd.to_datetime(gen[c].replace("", None),
                                        errors="coerce",
                                        format="%Y-%m-%d")
                    vg = pd.Series(dg.map(
                        lambda d: d.toordinal()
                        if d == d else None), dtype=float)
                    import datetime as _dt

                    def date_fmt(o):
                        try:
                            return _dt.date.fromordinal(
                                int(o)).isoformat()
                        except Exception:
                            return "-"
            else:
                numeric_cols.append(c)
            pat = None
            if gid:
                okv = vs.dropna()
                if len(okv):
                    edges = np.linspace(
                        min(float(okv.min()),
                            float(vg.dropna().min())
                            if vg.notna().any() else float(okv.min())),
                        max(float(okv.max()),
                            float(vg.dropna().max())
                            if vg.notna().any() else float(okv.max())),
                        25)
                    binidx = np.digitize(okv.to_numpy(dtype=float),
                                         edges[1:-1])
                    gg = src.loc[okv.index, gid]
                    pat = [gg[binidx == i].nunique()
                           for i in range(24)]
            svg, sup = hist_svg(vs, vg, pat, k,
                                date_labels=date_fmt)
            total_suppressed += sup
            rows = stats_rows(vs, vg)
            tbl = ('<table><tr><th></th><th>original</th>'
                   '<th>synthetic</th></tr>'
                   + "".join('<tr><td>{}</td><td class="num">{}'
                             '</td><td class="num">{}</td></tr>'
                             .format(esc(r[0]), r[1], r[2])
                             for r in rows) + "</table>")
            note = ('<div class="note">{} source bin(s) suppressed '
                    '(fewer than {} patients)</div>'.format(sup, k)
                    if sup else "")
            body.append('<div class="card"><div>{}</div>'
                        '<div>{}{}</div></div>'.format(
                            tbl, svg, note))
        elif kind == "levels":
            def shares(series):
                v = series.replace("", None).dropna()
                return v.value_counts(normalize=True)
            ss, sg = shares(src[c]), shares(gen[c])
            levels = list(ss.index[:12])
            rows = [(lv, float(ss.get(lv, 0.0)),
                     float(sg.get(lv, 0.0))) for lv in levels]
            supp = (m.get("suppressed_levels") or {}).get("count")
            note = ('<div class="note">{} level(s) suppressed by '
                    'the k rule and never published</div>'
                    .format(supp) if supp else "")
            body.append(bar_pairs_svg(rows) + note)
        elif kind == "list":
            toks = m.get("tokens") or []
            sep = m.get("separator") or ";"

            def tok_share(series, t):
                v = series.fillna("").astype(str)
                return float(v.apply(
                    lambda cell: t in [x.strip() for x in
                                       cell.split(sep)]).mean())
            top = toks[:12]
            rows = [(t["value"], tok_share(src[c], t["value"]),
                     tok_share(gen[c], t["value"])) for t in top]
            body.append('<h3>most common items (share of all '
                        'rows)</h3>')
            body.append(bar_pairs_svg(rows))
            es = float((src[c].fillna("").astype(str).str.strip()
                        == "").mean())
            eg = float((gen[c].fillna("").astype(str).str.strip()
                        == "").mean())
            unpub = m.get("tokens_found", 0) - len(toks)
            body.append(
                '<div class="note">empty on {:.1%} of original '
                'rows, {:.1%} of synthetic &middot; {} rarer '
                'item(s) fall below the k floor and are never '
                'published</div>'.format(
                    es, eg, max(unpub, 0)))

    # THE PATTERNS THEMSELVES - the section no vendor page has.
    #
    # Profiling tools compare CORRELATIONS: one number per pair,
    # which a threshold, a saturation and a straight line can all
    # share. Discovery measured the SHAPE of every relationship on
    # held-out patients, so this draws each one three times: the
    # published curve from the contract (dashed ink), the shape
    # measured on the original (gray), and the same measurement on
    # the synthetic (cardinal). If generation kept the pattern, the
    # cardinal line sits on the gray one - including the bends no
    # correlation can see. Source bins under k patients are
    # suppressed here exactly as in the histograms.
    cat_path = run / "catalogue.json"
    if cat_path.exists():
        cat = json.loads(cat_path.read_text(encoding="utf-8"))
        cards = []
        for cl in sorted(cat.get("claims") or [],
                         key=lambda c: -(c.get("skill") or 0)):
            child = cl.get("child")
            if not child or _sets.is_scaffolding(child)                     or child not in src.columns:
                continue
            vs_c = numeric(src[child])
            vg_c = numeric(gen[child])
            if vs_c.notna().mean() < 0.5:
                continue
            for pr in (cl.get("predictors") or [])[:2]:
                par = pr.get("column")
                eff = pr.get("effect") or {}
                if not par or par not in src.columns                         or _sets.is_scaffolding(par):
                    continue
                if (eff.get("grid_kind") or "numeric") != "numeric":
                    continue
                vs_p = numeric(src[par])
                vg_p = numeric(gen[par])
                if vs_p.notna().mean() < 0.5:
                    continue
                pub = list(zip(eff.get("grid") or [],
                               eff.get("response") or []))
                r = shape_gap(vs_p, vs_c, vg_p, vg_c,
                              src[gid] if gid else None, k)
                if r is None:
                    continue
                gap, sp, gp = r
                svg = curve_svg(pub, sp, gp)
                shape = eff.get("shape") or "association"
                desc = eff.get("description") or ""
                skill = float(cl.get("skill") or 0)
                cards.append((skill, child, par, shape, desc, svg,
                              gap, cl.get("predictors") or [],
                              cl.get("interaction")))
        if cards:
            body.append('<h2>The patterns, drawn</h2>')
            body.append('<p class="note">Each relationship three '
                        'times: the published curve from the '
                        'contract (dashed), the shape measured on '
                        'the original (gray), and the same '
                        'measurement on the synthetic (cardinal). '
                        'A faithful pattern is a cardinal line on a '
                        'gray one - including the bends a '
                        'correlation cannot see.</p>')
        for (skill, child, par, shape, desc, svg, gap, preds,
                _cit) in cards[:8]:
            body.append('<h3>{} &larr; {}</h3>'.format(
                esc(child), esc(par)))
            verdict = ("the synthetic curve tracks the original "
                       "within {:.2f} of a standard deviation"
                       .format(gap) if gap < 0.35 else
                       "the synthetic curve DEPARTS from the "
                       "original by up to {:.2f} standard "
                       "deviations - read this one closely"
                       .format(gap))
            body.append('<p class="note">A {} relationship; '
                        'confirmed on held-out patients (skill '
                        '{:.0%}). {} {}</p>'.format(
                            esc(shape), skill,
                            esc(desc[:160]), verdict))
            imps = [(q.get("column"), float(q.get("importance")
                                            or 0))
                    for q in preds if q.get("column")
                    and not _sets.is_scaffolding(q.get("column"))]
            tot = sum(i for _, i in imps) or 1.0
            if len(imps) > 1:
                body.append('<div class="small">what drives it: '
                            + " &middot; ".join(
                                "{} {:.0%}".format(esc(nm), i / tot)
                                for nm, i in imps[:4]) + "</div>")
            # SAY THE MULTIVARIATE POSITION OUT LOUD, per pattern.
            # The operator looked for it and could not find it:
            # how many variables act jointly, whether a two-way
            # surface is published, and that higher-order is not
            # modeled - stated, not implied by absence.
            n_drv = len(imps)
            if n_drv > 1:
                _pr = list((_cit or {}).get("pair") or [])
                if len(_pr) == 2:
                    body.append(
                        '<div class="small">this is a '
                        'MULTI-VARIABLE pattern: {} variables act '
                        'jointly (the model is non-linear), and '
                        'the contract publishes a two-way '
                        'interaction surface for <b>{} &times; '
                        '{}</b> - its survival is gated. '
                        'Interactions above two-way are not '
                        'modeled.</div>'.format(
                            n_drv, esc(_pr[0]), esc(_pr[1])))
                else:
                    body.append(
                        '<div class="small">this is a '
                        'MULTI-VARIABLE pattern: {} variables act '
                        'jointly through a non-linear model, '
                        'combined additively per variable - no '
                        'two-way surface cleared the interaction '
                        'bar for this child. Interactions above '
                        'two-way are not modeled.</div>'.format(
                            n_drv))
            body.append(svg)


    # THE DRIVERS, ATTRIBUTED - SHAP on BOTH tables. Importance
    # said which parents matter; SHAP says how much of each row's
    # prediction each parent carries, and its interaction values
    # rank which PAIRS act jointly - the question the operator
    # asked ("what about interactions across more than two
    # variables, non-linear?"). Attribution is computed on each
    # table separately, so the paired bars answer a fidelity
    # question too: does the synthetic data distribute the driving
    # the same way the original does? Optional dependency, stated
    # when absent - a silently missing section reads as "nothing
    # to show".
    # THE JOINT MEASURES, when asked for. They fit a model per
    # column, so they are minutes rather than seconds on a real
    # extract - the deck is served into the bench synchronously
    # and a page that takes minutes is a hung browser, which this
    # repository has already learned once. Off by default, and
    # the flag is echoed in the run so a reader knows whether the
    # section is absent or merely not requested.
    if joint:
        body.append(joint_section_html(src, gen, a.group_by))
    else:
        body.append(
            '<h2>The same things doing the driving?</h2>'
            '<p class="note">Not computed for this page: the joint '
            'measures fit a model per column and take minutes on a '
            'full extract, so they are opt-in '
            '(<code>--joint</code>). They are the only measures '
            'here that name no pattern in advance.</p>')
    try:
        import shap as _shap
        _HAS_SHAP = True
    except Exception:
        _HAS_SHAP = False
    if not _HAS_SHAP:
        body.append(
            '<h2>The drivers, attributed</h2>'
            '<p class="note">The optional <code>shap</code> package '
            'is not installed on this machine, so driver '
            'attribution and interaction ranking are omitted - '
            'run <code>pip install shap</code> and rebuild this '
            'report to see them. Nothing else on this page '
            'depends on it.</p>')
    else:
        from sklearn.ensemble import HistGradientBoostingRegressor
        _cands, _why = shap_candidates(cat.get("claims"),
                                        src, gen)
        _seen_children = [(c, ps) for _sk, c, ps in _cands]
        if not _seen_children:
            _tot = sum(_why.values())
            _lines = ''.join(
                '<li>{}: <b>{}</b></li>'.format(_k, _v)
                for _k, _v in sorted(_why.items(),
                                     key=lambda kv: -kv[1]))
            body.append(
                '<h2>The drivers, attributed</h2>'
                '<p class="note">No pattern in this run has two or '
                'more numeric drivers present in the written '
                'files, so there is nothing to attribute. '
                '{} claim(s) were examined and rejected for these '
                'reasons:</p><ul class="note">{}</ul>'
                '<p class="note">This is a stated limit with its '
                'own count beside it, not an empty result - and '
                'not a guess at the cause.</p>'.format(
                    _tot, _lines or '<li>no claims at all</li>'))
        if _seen_children:
            body.append('<h2>The drivers, attributed &mdash; '
                        'SHAP, on both tables</h2>')
            body.append(
                '<p class="sub">For each pattern, a compact model '
                'is trained on each table and every prediction is '
                'split among the drivers (mean |SHAP|). Matching '
                'bars mean the synthetic data distributes the '
                'driving the way the original does. The strongest '
                'jointly-acting pair comes from SHAP interaction '
                'values - and whether the contract publishes a '
                'surface for that pair is stated, because an '
                'unmodeled interaction is a limitation to name, '
                'not to hide.</p>')
        _shown = _seen_children[:SHAP_TOP_N]
        if len(_seen_children) > len(_shown):
            body.append(
                '<p class="note">{} patterns qualify for '
                'attribution; the {} with the highest skill are '
                'drawn. A cap that is not reported reads as '
                '"this is all there was".</p>'.format(
                    len(_seen_children), len(_shown)))
        for child, parents in _shown:
            def _shares(frame):
                import numpy as _n
                cols = [numeric(frame[p]) for p in parents]
                yv = numeric(frame[child])
                ok = yv.notna()
                for c in cols:
                    ok &= c.notna()
                if int(ok.sum()) < 120:
                    return None, None
                X = _n.column_stack(
                    [c[ok].to_numpy(dtype=float)
                     for c in cols])[:4000]
                y = yv[ok].to_numpy(dtype=float)[:4000]
                m = HistGradientBoostingRegressor(
                    max_iter=60, random_state=0).fit(X, y)
                ex = _shap.TreeExplainer(m)
                sv = _n.abs(ex.shap_values(X[:1000])).mean(0)
                tot = float(sv.sum()) or 1.0
                return [float(v) / tot for v in sv], (ex, X)
            ss, sx = _shares(src)
            gs, _ = _shares(gen)
            if ss is None or gs is None:
                continue
            rows_b = list(zip(parents, ss, gs))
            rows_b.sort(key=lambda r: -r[1])
            body.append('<h3>{} &mdash; who drives it</h3>'.format(
                esc(child)))
            body.append(bar_pairs_svg(rows_b))
            # the strongest jointly-acting pair, on the original
            try:
                import numpy as _n
                ex, X = sx
                iv = _n.abs(ex.shap_interaction_values(
                    X[:300])).mean(0)
                best, bv = None, 0.0
                for i in range(len(parents)):
                    for j in range(i + 1, len(parents)):
                        if iv[i, j] > bv:
                            best, bv = (i, j), float(iv[i, j])
                if best and bv > 0:
                    pa, pb = parents[best[0]], parents[best[1]]
                    pub_pairs = set()
                    for rel in (bp.get("relationships") or []):
                        if rel.get("child") != child:
                            continue
                        it = (rel.get("evidence") or {}).get(
                            "interaction") or {}
                        pr = it.get("pair") or []
                        if len(pr) == 2:
                            pub_pairs.add(frozenset(pr))
                    modeled = frozenset((pa, pb)) in pub_pairs
                    body.append(
                        '<p class="note">Strongest jointly-acting '
                        'pair (SHAP interaction, original): '
                        '<b>{} &times; {}</b> &mdash; {}</p>'
                        .format(esc(pa), esc(pb),
                                'the contract publishes a surface '
                                'for this pair, and its survival '
                                'is gated above.' if modeled else
                                'the contract does NOT publish a '
                                'surface for this pair - a joint '
                                'effect the generator will not '
                                'reproduce. A limitation, '
                                'stated.'))
            except Exception:
                pass

    # COMBINATION EFFECTS, MINED - not only the ones PUBLISHED.
    #
    # The gate reads `interaction surfaces`, which counts the
    # surfaces the CONTRACT published: 8 on the real extract, and
    # a reader looking at "0/8" reasonably asks why eight. Eight
    # is what discovery chose to publish, not what the data
    # holds. `_mine_interactions` screens parents by MODEL
    # IMPORTANCE and measures the product term's R2 beyond the
    # two mains, so it finds joint effects nobody published - and
    # it existed for a year on the Neural and Duel pages only,
    # never on the Dashboard, which is where anyone actually
    # looks.
    #
    # The unpublished ones are the interesting half: SHAP already
    # ranked the two strongest jointly-acting pairs on the real
    # extract and NEITHER had a published surface. A joint effect
    # the contract cannot express is a limitation to NAME, and it
    # cannot be named while it is not measured.
    if len(numeric_cols) >= 3:
        # MINED ONCE PER RUN, THEN CACHED BESIDE IT. Each child
        # costs a fitted model plus permutation importance, and
        # `/api/deck` is a blocking request - so the first
        # Dashboard press on a run pays, and every press after it
        # is free. The cache is keyed to the run directory, which
        # is what the mining is ABOUT: the source's own structure
        # does not change between two views of the same run.
        _mcache = Path(run_dir) / "mined_interactions.json"
        _mined = []
        try:
            if _mcache.exists():
                _mined = [(float(d["source"]), d["child"],
                           d["pair"][0], d["pair"][1])
                          for d in json.loads(
                              _mcache.read_text(encoding="utf-8"))]
        except Exception:
            _mined = []
        if not _mined:
            try:
                from latent_challenger import _mine_interactions
                _mined = _mine_interactions(
                    src, numeric_cols, top_n=MINED_TOP_N,
                    max_children=MINE_CHILDREN)
                _mcache.write_text(json.dumps(
                    [{"child": c, "pair": [a, b], "source": g}
                     for g, c, a, b in _mined], indent=1),
                    encoding="utf-8")
            except Exception:
                _mined = []
        try:
            from latent_challenger import _interaction_r2
        except Exception:
            _interaction_r2 = None
        if _mined:
            _pub = set()
            for _cl in (cat.get("claims") or []):
                _ix = _cl.get("interaction") or {}
                _pr = _ix.get("pair") or []
                if len(_pr) == 2:
                    _pub.add((str(_cl.get("child")),
                              frozenset(str(x) for x in _pr)))
            body.append(
                '<h2>Combination effects, mined from the '
                'data</h2><p class="note">Effects that exist '
                'only when two columns act TOGETHER, found by '
                'screening parents on model importance rather '
                'than correlation - an XOR\'s parents have rank '
                'correlation near zero with their child, which '
                'is exactly why they matter. Measured on both '
                'tables; the gray bar is the real data. This is '
                'what the data HOLDS, which is a larger set than '
                'what the contract PUBLISHES - the gate\'s '
                '<i>interaction surfaces</i> line counts only '
                'the published ones. Two-way only: higher orders '
                'are not mined and are not modeled. Searched '
                'the first {} numeric columns of {} as children, '
                'in file order - each child costs a fitted model '
                'and this page is drawn on demand, so the bound '
                'is a cost limit, not a judgement about which '
                'columns matter.</p>'.format(
                    min(MINE_CHILDREN, len(numeric_cols)),
                    len(numeric_cols)))
            _rows = ['<tr><th>column</th><th>acting together</th>'
                     '<th>original</th><th>synthetic</th>'
                     '<th>published?</th></tr>']
            _nopub = 0
            for _gv, _ch, _pa, _pb in _mined:
                try:
                    _gg = (_interaction_r2(gen, _ch, _pa, _pb)
                           if _interaction_r2 else None)
                except Exception:
                    _gg = None
                _has = (str(_ch), frozenset([str(_pa),
                                             str(_pb)])) in _pub
                if not _has:
                    _nopub += 1
                _rows.append(
                    '<tr><td>{}</td><td>{} &times; {}</td>'
                    '<td>{:.3f}</td><td>{}</td>'
                    '<td>{}</td></tr>'.format(
                        esc(str(_ch)), esc(str(_pa)),
                        esc(str(_pb)), _gv,
                        fnum(_gg, 3) if _gg is not None else "n/a",
                        "yes" if _has else
                        "<b>no surface</b>"))
            body.append('<table>' + "".join(_rows)
                        + '</table>')
            body.append(
                '<p class="note">{} of the {} strongest '
                'combination effects in this data have NO '
                'published surface, so the engine has no '
                'vocabulary for them and the gate cannot count '
                'them. Stated rather than absent.</p>'.format(
                    _nopub, len(_mined)))

    # correlations
    if len(numeric_cols) >= 3:
        body.append('<h2>Correlation, original vs synthetic</h2>')
        ms = spearman_matrix(src, numeric_cols)
        mg = spearman_matrix(gen, numeric_cols)
        deltas = [abs((ms[i][j] or 0) - (mg[i][j] or 0))
                  for i in range(len(numeric_cols))
                  for j in range(i + 1, len(numeric_cols))
                  if ms[i][j] is not None and mg[i][j] is not None]
        body.append(heatmap_pair(numeric_cols, ms, mg))
        if deltas:
            body.append('<p class="note">rank correlation, all '
                        'numeric pairs - largest difference '
                        '{:.2f}, mean difference {:.3f} across {} '
                        'pairs</p>'.format(
                            max(deltas),
                            sum(deltas) / len(deltas),
                            len(deltas)))

    # scale comparison
    if a.compare:
        body.append('<h2>Does scale degrade it?</h2>')
        rows = ['<tr><th>run</th><th>rows</th><th>patients</th>'
                '<th>direction kept</th><th>close</th>'
                '<th>inverted</th><th>coverage</th>'
                '<th>gate</th></tr>']

        def one_row(label, rdir):
            # A MISSING COMPARE RUN GETS A SENTENCE, NOT A STACK.
            # The operator hit a raw FileNotFoundError here because
            # the 5x directory had not been generated yet - the
            # refusal now says what to do, and the 1x deck they
            # already wrote is not held hostage to it.
            fp2 = Path(rdir) / "fidelity.json"
            if not fp2.exists():
                raise ValueError(
                    "no fidelity.json in {} - the '{}' run does not "
                    "exist yet. Generate it first (synthkit fit ... "
                    "--out {} --generate), or drop this compare; the "
                    "deck without it already built."
                    .format(rdir, label, rdir))
            f2 = json.loads(fp2.read_text(encoding="utf-8"))
            s2 = f2.get("summary") or {}
            g2 = read_frame(Path(rdir) / "generated.csv")
            np2 = (g2[a.group_by].nunique()
                   if a.group_by in g2.columns else len(g2))
            try:
                met = _gate.assess(f2)["met"]
            except Exception:
                met = False
            pairs = s2.get("pairs") or 0
            return ('<tr><td>{}</td><td class="num">{}</td>'
                    '<td class="num">{}</td><td class="num">{}/{}'
                    '</td><td class="num">{}/{}</td>'
                    '<td class="num">{}</td><td class="num">{}/{}'
                    '</td><td>{}</td></tr>'.format(
                        esc(label), fnum(len(g2)), fnum(np2),
                        s2.get("pairs_sign_ok"), pairs,
                        s2.get("pairs_close"), pairs,
                        s2.get("pairs_inverted"),
                        s2.get("coverage_ok"), s2.get("columns"),
                        "MET" if met else "NOT MET"))
        rows.append(one_row("1x (this report)", run))
        # SAY WHICH COMPARISON THIS IS. The caption claimed "same
        # blueprint" unconditionally, and the operator's first real
        # compare paired two INDEPENDENT fits - the denominators
        # (129 against 117 pairs) contradicted the caption on the
        # exhibit itself. Hash the blueprints and state what is
        # actually being compared; independent fits agreeing across
        # seed AND scale is the stronger claim, and it should be
        # claimed as itself.
        import hashlib as _hl

        def _bp_hash(d):
            fp3 = Path(d) / "blueprint.json"
            return (_hl.sha256(fp3.read_bytes()).hexdigest()
                    if fp3.exists() else None)
        base_hash = _bp_hash(run)
        same_bp = True
        for spec2 in a.compare:
            label, _, rdir = spec2.partition("=")
            rows.append(one_row(label, rdir))
            if _bp_hash(rdir) != base_hash or base_hash is None:
                same_bp = False
        body.append("<table>{}</table>".format("".join(rows)))
        if same_bp:
            body.append('<p class="note">same blueprint, '
                        'different patient counts - the metrics '
                        'that matter are proportions, so a stable '
                        'row means no degradation.</p>')
        else:
            body.append('<p class="note">independent fits - each '
                        'row learned its own blueprint, so the '
                        'comparison spans seed AND scale at once. '
                        'The metrics that matter are proportions; '
                        'a stable row across independent fits is '
                        'the STRONGER form of no-degradation.</p>')

    body.append('<div class="footer">Every published number in the '
                'contract behind this data describes at least {} '
                'patients; the stored extremes are averages over '
                'the {} most extreme patients, never one '
                "person's value. {} histogram bin(s) in this "
                'report were suppressed for the same reason. '
                'k-anonymous publication is not differential '
                'privacy; attack results are a floor, not a '
                'certificate.</div>'.format(k, k, total_suppressed))

    # EVERY TERM ON THIS PAGE IS A DOOR, and it has to be one
    # HERE rather than in the bench: the Dashboard is served
    # into a sandboxed iframe, where the bench's own panel
    # cannot be reached, and the same HTML is a file people send
    # to each other. The registry is shared - `synthkit.explain`
    # - so the bench and this page cannot come to say different
    # things about drift, or faded, or what INVERTED means.
    from synthkit import explain as _explain
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'>"
            "<title>Original vs synthetic</title><style>" + CSS
            + "</style></head><body><div class='wrap'>"
            + "".join(body) + "</div>"
            + '<p class="note" style="margin-top:34px">Words with '
              'a dotted underline and a <b>?</b> open an '
              'explanation, and the explanations link on to each '
              'other - click until you reach the level you '
              'wanted.</p>'
            + _explain.embed_html("div.wrap > *") + MOTION_JS
            + "</body></html>"), {
        "columns": len(cols), "suppressed": total_suppressed}


def main():
    ap = argparse.ArgumentParser(
        description="Original vs synthetic, drawn.")
    ap.add_argument("--src", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--group-by", default="person_id")
    ap.add_argument("--joint", action="store_true",
                    help="also compute the joint measures - per "
                         "column predictability and driver "
                         "agreement. Fits a model per column, so "
                         "minutes on a full extract; off by "
                         "default because the bench serves this "
                         "page synchronously.")
    ap.add_argument("--latent", default=None,
                    help="a latent_challenger output CSV - "
                         "builds the DUEL page (both engines "
                         "against the source) instead of the "
                         "single-engine deck")
    ap.add_argument("--compare", action="append", default=[],
                    help='LABEL=RUNDIR, repeatable')
    a = ap.parse_args()
    try:
        if a.latent:
            doc = build_duel(a.src, a.run, a.latent, a.group_by)
            meta = {"columns": "duel", "suppressed": "in-page"}
        else:
            doc, meta = build_deck(a.src, a.run, a.group_by,
                                   a.compare, joint=a.joint)
    except ValueError as e:
        sys.exit("STOPPED: {}".format(e))
    out = Path(a.out)
    out.write_text(doc, encoding="utf-8")
    print("wrote {} ({} KB, {} columns, {} source bins suppressed "
          "by the k rule)".format(out, out.stat().st_size // 1024,
                                  meta["columns"], meta["suppressed"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
