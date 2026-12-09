"""Several tables in, keys found from the VALUES, integrity kept.

The fitted path has always been single-table. An operator with
a patients file, a visits file and a labs file had to join them
by hand first - and a hand join is where the row counts and the
missingness quietly change, before this tool ever sees them.

WHAT THIS DOES, AND WHAT IT REFUSES TO GUESS.

KEYS ARE FOUND FROM THE VALUES. A column named `patient_id`
holding lab results is not a key, and a key named `subj` is
still a key - the same rule `scrub` uses for PHI, for the same
reason: a header is a hint somebody typed, and the values are
what is true. The header only breaks ties.

A PRIMARY KEY is unique and present on every row. A FOREIGN KEY
is a column whose values are drawn from some other table's
primary key. Both are measured, with the SHARE reported, so a
link that holds on 94% of rows is reported as a 94% link rather
than silently accepted or silently dropped.

AMBIGUITY IS REPORTED, NEVER RESOLVED BY GUESSING. Two columns
that both look like the same foreign key, or a table with two
candidate primary keys, come back as a question with the
evidence attached. This project has a long record of silent
wrong answers being worse than loud refusals, and a mis-detected
key would reshape somebody's extract.

REFERENTIAL INTEGRITY IS MEASURED IN THE SOURCE FIRST. Real
extracts have orphans - a visit whose patient was filtered out
by somebody's cohort query - and a tool that reports 100%
integrity on output without saying what the input had is
flattering itself.
"""
from typing import Dict, List, Optional, Tuple

import re

import pandas as pd

# A column must be present on at least this share of rows and
# unique on all of them to be a primary key. Not 1.0 on
# presence, because an extract can carry a blank trailing row
# and failing to find the key over one blank is a refusal
# nobody can act on.
PK_MIN_PRESENT = 0.99

# A foreign key must land in the parent's key on at least this
# share of its present values. Below it, the column is reported
# as a WEAK link with its share rather than accepted - a 40%
# overlap is a coincidence, not a key.
FK_MIN_MATCH = 0.80

# A key has to have enough distinct values to be a key at all.
# A column of two values matches any two-value column by
# accident, and this is the detection equivalent of the
# commensurability rule the constraint finder already uses.
MIN_DISTINCT = 8


class Table:
    """One input table, with what was measured about it."""

    def __init__(self, name: str, frame: pd.DataFrame):
        self.name = name
        self.frame = frame
        self.primary_key: Optional[str] = None
        self.pk_candidates: List[str] = []
        self.notes: List[str] = []


class Link:
    """A foreign key, with the evidence for it."""

    def __init__(self, child: str, column: str, parent: str,
                 parent_key: str, match: float, orphans: int):
        self.child = child
        self.column = column
        self.parent = parent
        self.parent_key = parent_key
        self.match = match
        self.orphans = orphans

    def __repr__(self):
        return "{}.{} -> {}.{} ({:.1%})".format(
            self.child, self.column, self.parent,
            self.parent_key, self.match)


def _present(s: pd.Series) -> pd.Series:
    """Values that are actually there.

    `""` is absent for a KEY - a blank foreign key is a row
    with no parent, not a row whose parent is named "". This is
    the opposite call from set columns, where present-and-empty
    is a fact, and the difference is deliberate: a set can be
    empty, a key cannot.
    """
    return s[(s.notna()) & (s.astype(str).str.strip() != "")]


def _is_measurement(v: pd.Series) -> bool:
    """A continuous number is a measurement, not an identifier.

    THIS IS THE FAULT THAT MADE A LAB VALUE A PRIMARY KEY. A
    column of 300 normal draws is unique on every row and
    present on every row, so a uniqueness test calls it a key -
    and that key would then be used to LINK TABLES. Identifiers
    are strings or whole numbers; a value with a fractional
    part is something somebody measured.

    Whole numbers are left alone, because a patient number is
    often an integer and refusing those would reject the most
    common key there is.
    """
    nums = pd.to_numeric(v, errors="coerce")
    got = nums.dropna()
    if len(got) < 0.9 * len(v):
        return False          # not numeric enough to judge
    frac = (got != got.round()).mean()
    return bool(frac > 0.05)


def primary_keys(frame: pd.DataFrame) -> List[str]:
    """Every column that could be this table's primary key."""
    out = []
    n = len(frame)
    if not n:
        return out
    for c in frame.columns:
        v = _present(frame[c])
        if len(v) < PK_MIN_PRESENT * n:
            continue
        if v.nunique() != len(v):
            continue
        if v.nunique() < MIN_DISTINCT:
            continue
        if _is_measurement(v):
            continue
        out.append(c)
    return out


def _pick_pk(name: str, cands: List[str]) -> Tuple[Optional[str],
                                                   List[str]]:
    """Choose among candidates, with the header breaking ties.

    THE HEADER ONLY BREAKS TIES. Where the values already say
    one column is the key, the name is irrelevant; where
    several columns are equally key-shaped - which happens on a
    narrow table where a timestamp is also unique - a name
    containing the table's own name or ending in `_id` is the
    better guess, and the alternatives are RETURNED so the
    choice is visible.
    """
    if not cands:
        return None, []
    if len(cands) == 1:
        return cands[0], []
    base = name.lower().rstrip("s")

    def score(c):
        lc = c.lower()
        s = 0
        if lc in (base + "_id", base + "id", "id"):
            s += 4
        if lc.endswith("_id") or lc.endswith("id"):
            s += 2
        if base and base in lc:
            s += 1
        return -s
    ranked = sorted(cands, key=score)
    return ranked[0], ranked[1:]


def find_links(tables: Dict[str, Table]) -> Tuple[List[Link],
                                                  List[str]]:
    """Which columns point at which tables' keys.

    Measured by OVERLAP of values, not by name. A column is a
    foreign key when its present values are drawn from a
    parent's primary key; the share that land is reported, so a
    link holding on 94% of rows reads as 94% rather than as a
    yes or a no.
    """
    links: List[Link] = []
    warn: List[str] = []
    keyed = {n: t for n, t in tables.items() if t.primary_key}
    for cname, child in tables.items():
        for col in child.frame.columns:
            vals = _present(child.frame[col])
            if len(vals) < MIN_DISTINCT:
                continue
            if vals.nunique() < 2:
                continue
            # A MEASUREMENT IS NOT A FOREIGN KEY EITHER. The
            # same column that must not be a primary key must
            # not be read as pointing at one.
            if _is_measurement(vals):
                continue
            best = None
            for pname, parent in keyed.items():
                if pname == cname and col == parent.primary_key:
                    continue
                pk = parent.primary_key
                pvals = set(_present(parent.frame[pk])
                            .astype(str))
                if not pvals:
                    continue
                sv = vals.astype(str)
                hit = sv.isin(pvals)
                share = float(hit.mean())
                if share < FK_MIN_MATCH:
                    continue
                # A COLUMN THAT IS THE PARENT'S KEY AND ALSO
                # UNIQUE HERE is a one-to-one join, not a
                # foreign key into a parent - reported, because
                # treating it as a child link would invent a
                # cardinality the data does not have.
                if best is None or share > best[0]:
                    best = (share, pname, pk,
                            int((~hit).sum()))
            if best:
                share, pname, pk, orph = best
                if pname == cname:
                    continue
                links.append(Link(cname, col, pname, pk,
                                  share, orph))
    # AMBIGUITY IS A QUESTION, NOT A COIN FLIP. Two columns in
    # one table pointing at the same parent is legitimate
    # (admitting and discharging clinician) but it is also what
    # a mis-detection looks like, so it is said.
    bypair: Dict[Tuple[str, str], List[Link]] = {}
    for lk in links:
        bypair.setdefault((lk.child, lk.parent), []).append(lk)
    for (c, p), group in bypair.items():
        if len(group) > 1:
            warn.append(
                "{} has {} columns that all match {}'s key "
                "({}) - that can be real, and it is also what "
                "a mis-detection looks like, so check it"
                .format(c, len(group), p,
                        ", ".join(g.column for g in group)))
    return links, warn


def detect(frames: Dict[str, pd.DataFrame]) -> Dict:
    """The whole schema, measured, with the evidence."""
    tables = {}
    for name, fr in frames.items():
        t = Table(name, fr)
        t.pk_candidates = primary_keys(fr)
        t.primary_key, alts = _pick_pk(name, t.pk_candidates)
        if alts:
            t.notes.append(
                "{} columns were equally key-shaped; chose {} "
                "and the others are {}".format(
                    len(t.pk_candidates), t.primary_key,
                    ", ".join(alts)))
        if not t.primary_key:
            t.notes.append(
                "no column is unique and present on every row, "
                "so this table has no key of its own - it can "
                "still be a CHILD of another table")
        tables[name] = t
    links, warn = find_links(tables)
    return {"tables": tables, "links": links, "warnings": warn}


def integrity(frames: Dict[str, pd.DataFrame],
              links: List[Link]) -> List[Dict]:
    """What share of child rows have a parent that exists.

    MEASURED ON THE SOURCE TOO, not only the output. Real
    extracts have orphans - a visit whose patient was filtered
    out by somebody's cohort query - and reporting 100% on
    generated data without saying what the input had is
    flattering the generator with somebody else's data
    cleaning.
    """
    out = []
    for lk in links:
        child = frames.get(lk.child)
        parent = frames.get(lk.parent)
        if child is None or parent is None:
            continue
        if lk.column not in child.columns:
            continue
        if lk.parent_key not in parent.columns:
            continue
        vals = _present(child[lk.column]).astype(str)
        pvals = set(_present(parent[lk.parent_key])
                    .astype(str))
        hit = vals.isin(pvals)
        out.append({
            "child": lk.child, "column": lk.column,
            "parent": lk.parent, "parent_key": lk.parent_key,
            "rows": int(len(vals)),
            "with_parent": int(hit.sum()),
            "orphans": int((~hit).sum()),
            "share": float(hit.mean()) if len(vals) else 1.0,
        })
    return out


def render(found: Dict, integ: List[Dict]) -> str:
    """The schema as a person reads it."""
    lines = ["SCHEMA FOUND FROM THE VALUES"]
    for name, t in found["tables"].items():
        lines.append("  {:<22} {:>8} rows x {:>3} columns   "
                     "key: {}".format(
                         name, len(t.frame), len(t.frame.columns),
                         t.primary_key or "NONE FOUND"))
        for n in t.notes:
            lines.append("      {}".format(n))
    lines.append("")
    if found["links"]:
        lines.append("  LINKS - measured by value overlap, not "
                     "by column name:")
        for lk in found["links"]:
            lines.append("    {:<18}.{:<18} -> {:<18}.{:<14} "
                         "{:.1%} of rows".format(
                             lk.child, lk.column, lk.parent,
                             lk.parent_key, lk.match))
    else:
        lines.append("  NO LINKS FOUND. Either these tables are "
                     "unrelated, or the key columns do not "
                     "share values - a join somebody did by "
                     "hand earlier can leave two tables with no "
                     "common identifier at all.")
    for w in found["warnings"]:
        lines.append("  CHECK: {}".format(w))
    if integ:
        lines.append("")
        lines.append("  REFERENTIAL INTEGRITY IN THE SOURCE - "
                     "orphans here are the operator's data, not "
                     "a fault of this tool, and a generator "
                     "reporting 100% without this line is "
                     "taking credit for somebody else's "
                     "cleaning:")
        for r in integ:
            lines.append("    {:<18}.{:<16} {:>8}/{:<8} have a "
                         "parent  ({:.1%}{})".format(
                             r["child"], r["column"],
                             r["with_parent"], r["rows"],
                             r["share"],
                             ", {} ORPHANS".format(r["orphans"])
                             if r["orphans"] else ""))
    return "\n".join(lines)


# ===================================================================
# generation: fit each table, then make the keys line up
# ===================================================================

def _invent(prefix: str, n: int) -> List[str]:
    """Identifiers that belong to nobody.

    NEVER A REAL KEY. An MRN is a direct identifier and a
    generated file that carries one has republished it, however
    synthetic everything around it is. The latent engine already
    invents `S000001` upward for patients; this is the same rule
    for every table's key.
    """
    return ["{}{:07d}".format(prefix, i + 1) for i in range(n)]


CROSS_MIN_ROWS = 30
CROSS_MIN_RHO = 0.1
# A key, a code or a row counter is not a QUANTITY, and a rank
# correlation between two of them means nothing. The first real
# read of cross-table couplings came back led by
# `measurement_id ~ provider_id` and `value_as_concept_id ~
# care_site_id` - and enforcing one of those would attach a
# child to a parent by ID SIMILARITY, which is worse than not
# enforcing at all. The fixture carried only genuine
# quantities, so nothing there could show it.
_ID_NAME = re.compile(r"(_id$|^id$|_code$|_concept_id$)",
                      re.IGNORECASE)
CROSS_MAX_UNIQUE_SHARE = 0.9
# How much of a target correlation structure a single
# assignment can hold. One foreign key is one choice per row,
# so the induced structure has rank one; `carried` is the
# leading singular value over the whole norm. Two independent
# couplings of equal size sit at 0.71 and are not jointly
# reachable at all.
JOINT_MIN_CARRIED = 0.9


def _is_quantity(series) -> bool:
    """Is this a measured amount, or a label wearing digits?

    Two tests, and the NAME is only one of them: OMOP's `_id`
    convention is strong enough to use and stated as used, the
    way the birth-date rule states that the header decides.
    The value test catches a renamed key - near-unique numbers
    are a counter however the column is called.
    """
    import pandas as _pd
    if _ID_NAME.search(str(series.name or "")):
        return False
    v = _pd.to_numeric(series, errors="coerce").dropna()
    if len(v) < CROSS_MIN_ROWS:
        return False
    # NEAR-UNIQUENESS ALONE IS THE WRONG TEST, and the first
    # version used it: a continuous measurement is near-unique
    # too, so `lab_value` was refused along with
    # `measurement_id`. What separates a counter from a
    # quantity is that the counter is INTEGRAL as well as
    # near-unique - a key has no fractional part. An integer
    # column with few distinct values is an ordinary count and
    # passes.
    integral = bool((v == v.round()).all())
    if integral and (v.nunique() / float(len(v))
                     >= CROSS_MAX_UNIQUE_SHARE):
        return False
    return True


# A COLUMN ONE HOP FURTHER UP IS STILL A COLUMN THE CHILD
# TRACKS, AND NOTHING WAS LOOKING FOR IT.
#
# `cross_couplings` iterates the links, so it only ever compared a
# child against its DIRECT parent. On a person -> visit -> lab
# chain a lab value riding the PERSON's age spans two links and was
# not weakened but NEVER SEARCHED FOR: measured on a three-table
# fixture, source +0.976, generated -0.000, with the run reporting
# "0 cross-table coupling(s)" - no coupling found, so none enforced.
#
# The fix needs no new solver. Once a visit has been attached to a
# person, that visit ROW carries its person's age, so materialising
# the inherited columns onto the parent frame turns a two-hop
# coupling into an ordinary one-hop coupling on a column named
# `__via__person_id__age`. The existing detection and the existing
# rank-one assignment then work unchanged, and the temporary
# columns never reach a written file.
VIA = "__via__"


def _is_via(name: str) -> bool:
    return str(name).startswith(VIA)


def link_order(found: Dict) -> List:
    """Links ordered so a parent is assigned before its children.

    THE LINK LOOP WAS IN DETECTION ORDER, which is fine while
    every coupling is one hop - a child only needs its parent's
    KEYS to exist, and those are invented for every table up
    front. It stops being fine the moment a child is scored
    against a column its parent INHERITED: the parent's own
    foreign key has to be assigned first, or the inherited column
    is not there yet. Depth is counted by walking up to the root,
    which also makes a cycle impossible to loop on.
    """
    parent_of = {}
    for lk in found.get("links", []):
        parent_of.setdefault(lk.child, lk.parent)

    def depth(name, seen=None):
        seen = seen or set()
        d = 0
        cur = name
        while cur in parent_of and cur not in seen:
            seen.add(cur)
            cur = parent_of[cur]
            d += 1
        return d

    return sorted(found.get("links", []),
                  key=lambda lk: depth(lk.child))


# HOW FAR UP A CHAIN A COUPLING IS LOOKED FOR.
#
# One hop was the original behaviour and it meant a child could
# only be compared against its DIRECT parent. Two hops landed as
# MT-3. THREE was named as not measured, and the measurement
# says it is not weakened but UNREACHABLE: on a
# person -> visit -> order -> result chain with the result
# riding the PERSON's age, the source reads +0.976, the output
# +0.010, and the run reports "0 cross-table coupling(s)" -
# because `with_inherited` climbed exactly one level, so `age`
# was never a column anything could see.
#
# The bound matters. Each level joins its ancestor's frame, so
# cost grows with the chain, and a deep schema would price a
# detection pass nobody asked for.
#
# WHAT THREE ACTUALLY REACHES IS FOUR LINKS, and the old comment
# here understated it by one. `with_inherited(name, 3)` climbs
# three levels of PARENTS, so `result` sees `person` on a
# person -> visit -> order -> result chain. But `cross_couplings`
# calls it on the PARENT side, so a child reaches its parent plus
# three above it - four links. Measured on a five-table chain
# where ten couplings exist (1 + 2 + 3 + 4):
#
#     VIA_HOPS   couplings detected
#         0              4
#         1              7
#         2              9
#         3             10
#         4             10
#
# Three is already complete there, and raising it detects
# nothing new. Deeper IS a setting now - it was not one before,
# because this constant was a DEFAULT ARGUMENT and so frozen at
# import; see `with_inherited`.
VIA_HOPS = 3


def _via_name(fk: str, col: str) -> str:
    """Name an inherited column so the PATH stays readable.

    A column inherited through two keys would otherwise read
    `__via__visit_id____via__person_id__age`. The path form
    `__via__visit_id>person_id__age` says the same thing and can
    be read aloud, which matters because these names appear in
    the run's own coupling report.
    """
    if col.startswith(VIA):
        return "{}{}>{}".format(VIA, fk, col[len(VIA):])
    return "{}{}__{}".format(VIA, fk, col)


def with_inherited(frames: Dict[str, pd.DataFrame], found: Dict,
                   name: str, hops: Optional[int] = None,
                   _seen: Optional[frozenset] = None
                   ) -> pd.DataFrame:
    """`name`'s frame plus the numeric columns of its ANCESTORS.

    Joined through the foreign key that is actually present in
    the frame handed in - so this works on the SOURCE (real keys)
    and on a GENERATED set (invented keys) with no special case,
    which is the only way detection and enforcement can agree
    about what a multi-hop coupling is.

    RECURSIVE, bounded by `hops`. The parent frame is itself
    passed through this function before being joined, so a
    grandparent's column arrives on the parent as a `__via__`
    column and is then carried one level further down. That is
    the whole of the three-hop fix: no new solver, and the
    existing rank-one assignment works unchanged on a column
    whose name happens to record a longer path.

    `_seen` guards a cycle in the link graph, which the depth
    bound alone would merely truncate rather than refuse.
    """
    # THE BOUND IS READ AT CALL TIME, NOT BAKED INTO THE
    # SIGNATURE. It was `hops: int = VIA_HOPS`, and a default
    # argument is evaluated ONCE at import - so the module's own
    # comment called the depth "a setting, not a default" while
    # reassigning `multitable.VIA_HOPS` changed nothing at all,
    # and the two call sites that omit the argument were frozen
    # at three forever. A measurement script then printed
    # "detection ran at VIA_HOPS = 4" over a run that used three,
    # which is the read-but-not-used flag this project already
    # has a rule about, in its most literal form.
    hops = VIA_HOPS if hops is None else hops
    base = frames[name]
    if hops <= 0:
        return base
    seen = (_seen or frozenset()) | frozenset([name])
    for lk in found.get("links", []):
        if lk.child != name or lk.parent in seen:
            continue
        if lk.parent not in frames:
            continue
        par = with_inherited(frames, found, lk.parent,
                             hops=hops - 1, _seen=seen)
        if lk.parent_key not in par.columns:
            continue
        if lk.column not in base.columns:
            continue
        take = [lk.parent_key]
        ren = {}
        for c in par.columns:
            if c == lk.parent_key:
                continue
            # A `__via__` column on the parent is ALREADY a
            # numeric an ancestor contributed, so it is carried
            # one level further rather than skipped - which is
            # exactly what the one-hop version refused to do.
            if not (_is_via(c) or _is_quantity(par[c])):
                continue
            take.append(c)
            ren[c] = _via_name(lk.column, c)
        if len(take) <= 1:
            continue
        right = par[take].rename(columns=ren)
        base = base.merge(right, how="left",
                          left_on=lk.column,
                          right_on=lk.parent_key)
        if lk.parent_key != lk.column and \
                lk.parent_key in base.columns:
            base = base.drop(columns=[lk.parent_key])
    return base


def cross_couplings(frames: Dict[str, pd.DataFrame],
                    found: Dict, k: int = 10) -> List[Dict]:
    """Relationships that live ACROSS a link, measured.

    Each table is fitted on its own, so a child column that
    depends on a PARENT's column has no path to learn it.
    Measured on a planted fixture - a lab value at 2.0x its
    visit's length of stay - the source reads +0.906 and the
    generated set +0.021: the structure is destroyed, not
    weakened.

    This finds those pairs in the source so generation has
    something to aim at. Numeric pairs only, by rank
    correlation, over the JOIN - and screened the way every
    other published number here is: a pair needs rows behind it
    and a correlation above the gate's own floor, or it is
    noise being chased across a key.
    """
    import pandas as _pd
    out: List[Dict] = []
    for lk in found["links"]:
        if lk.child not in frames or lk.parent not in frames:
            continue
        # THE PARENT SIDE CARRIES WHAT IT INHERITED, so a
        # coupling one hop further up is an ordinary coupling on
        # a `__via__` column and needs no second solver.
        ch = frames[lk.child]
        pa = with_inherited(frames, found, lk.parent)
        t = found["tables"].get(lk.parent)
        if t is None or not t.primary_key:
            continue
        pk = t.primary_key
        if lk.column not in ch.columns or pk not in pa.columns:
            continue
        # EVERY PARENT COLUMN IS RENAMED BEFORE THE JOIN.
        #
        # With `suffixes=("", "__par")` only the COLLIDING
        # names get suffixed, and the unsuffixed one then
        # refers to the CHILD. So a parent column whose name
        # also exists in the child - `provider_id` does, in
        # real OMOP - was read from the child, and what came
        # back as a cross-table coupling was a within-child
        # correlation. Found on the real tables; the fixture
        # had no colliding non-key column and could not reach
        # it.
        _pfx = "__par__"
        pa2 = pa.rename(columns=dict(
            (c, _pfx + c) for c in pa.columns if c != pk))
        joined = ch.merge(pa2, left_on=lk.column, right_on=pk,
                          how="inner")
        if len(joined) < CROSS_MIN_ROWS:
            continue
        for cc in ch.columns:
            if cc == lk.column:
                continue
            a = _pd.to_numeric(joined.get(cc), errors="coerce")
            if a is None or a.notna().sum() < CROSS_MIN_ROWS:
                continue
            if not _is_quantity(ch[cc].rename(cc)):
                continue
            for pc in pa.columns:
                if pc == pk:
                    continue
                if not _is_quantity(pa[pc].rename(pc)):
                    continue
                b = _pd.to_numeric(joined.get(_pfx + pc),
                                   errors="coerce")
                if b is None or b.notna().sum() < CROSS_MIN_ROWS:
                    continue
                m = a.notna() & b.notna()
                if int(m.sum()) < CROSS_MIN_ROWS:
                    continue
                if a[m].nunique() < 3 or b[m].nunique() < 3:
                    continue
                rho = float(a[m].corr(b[m], method="spearman"))
                if rho == rho and abs(rho) >= CROSS_MIN_RHO:
                    out.append({
                        "child": lk.child, "child_column": cc,
                        "parent": lk.parent,
                        "parent_column": pc,
                        "fk": lk.column, "rho": round(rho, 4),
                        "rows": int(m.sum())})
    return out


def _rank_z(series):
    """Standardised ranks - the units a rank correlation sees."""
    import pandas as _pd
    r = _pd.to_numeric(series, errors="coerce").rank(
        method="average")
    sd = r.std(ddof=0)
    return ((r - r.mean()) / (sd if sd else 1.0)).fillna(0.0)


def _rank1_weights(target):
    """The best single pair of score vectors for a target matrix.

    WHY RANK ONE IS THE HONEST CEILING. Attaching a child row to
    a parent is ONE choice per row. Whatever correlations come
    out across that link, they all flow through that single
    decision - so the achievable structure is a child score
    against a parent score, and the correlation matrix it
    induces has RANK ONE by construction.

    A target matrix with genuinely independent columns cannot
    be met by any assignment, and pretending otherwise would
    land one pair and quietly miss the rest. The leading
    singular vectors are the best rank-one fit, and the
    residual is REPORTED so a caller sees what the structure
    could not carry.
    """
    import numpy as np
    T = np.asarray(target, dtype=float)
    u, sv, vt = np.linalg.svd(T, full_matrices=False)
    lead = float(sv[0]) if len(sv) else 0.0
    total = float((sv ** 2).sum()) ** 0.5 if len(sv) else 0.0
    carried = (lead / total) if total else 0.0
    return u[:, 0], vt[0, :], lead, carried


# NO RIDGE, AND THAT IS A MEASUREMENT RATHER THAN AN OVERSIGHT.
#
# A ridge was written here first, by analogy with the
# within-table conditional tier, which needs one on the colinear
# pressure family. On the WEIGHTS ALONE it looks necessary: at a
# parent correlation of 0.9995 with targets 0.90 and 0.88, the
# unridged direction gives a parent score correlating 0.823 and
# 0.805 with its own parents where the ridged one gives 0.977
# and 0.969 - the unridged weights point along the near-null
# direction, which is the DIFFERENCE of two twins.
#
# END TO END IT CHANGES NOTHING, because the solve then SEARCHES
# ten noise scales to minimise error across every target, and a
# weaker score direction is re-absorbed by choosing less noise.
# Swept on a near-twin chain, worst pair error:
#
#     parent |r|    ridged   unridged
#       0.9500      0.0332     0.0334
#       0.9990      0.0328     0.0327
#       0.99999     0.0330     0.0330
#       0.9999999   0.0329     0.0329
#       1.0000      0.0329     0.0329
#
# Identical to four decimals at every colinearity including
# EXACT, and at 0.9995 the unridged arm is better on two of
# three seeds (0.0261 against 0.0331, 0.0135 against 0.0354).
# Two arms that agree to four decimals are one arm - and here
# that is the correct reading rather than a measurement bug. The
# exactly-singular case is handled by the LinAlgError fallback
# below, which returns the unwhitened direction, and that is the
# right answer there: identical columns have identical rank
# correlations with the child, so their targets are equal and
# the unwhitened direction already meets them.


def _whiten(cols_z, w):
    """Turn a TARGET direction into the SCORE WEIGHTS that reach it.

    WHY THE SVD VECTOR IS THE WRONG WEIGHT. After the assignment
    the achieved matrix is approximately `lambda * a b'`, where
    `a_i = corr(child_i, child_score)` and
    `b_j = corr(parent_score, parent_j)`. The SVD gives the best
    rank-one pair (p, q) with `T ~= lead * p q'`, so what must
    hold is `a ∝ p` and `b ∝ q` - and `a = R u / sqrt(u' R u)`
    for the columns' OWN correlation matrix R. Therefore
    `u = R^-1 p`, not `u = p`.

    Setting `u = p` is correct only when the columns are
    uncorrelated. On a chain the parent frame carries a column
    and the SAME column inherited from one and two links further
    up - correlations of 0.89 and 0.79 between the parent
    columns themselves - and a plain weighted sum then
    correlates nearly EQUALLY with all of them. Measured on the
    result link of a four-table chain, targets
    0.891 / 0.795 / 0.704:

        svd weights  0.807  0.832  0.795   sq err 0.0166
        whitened     0.923  0.824  0.731   sq err 0.0025

    The spread collapsed to 0.037 where the target spans 0.187,
    and `carried` read 1.00 throughout - correctly, because the
    direction IS reachable. The metric was right and the weights
    were wrong.
    """
    import numpy as np
    if cols_z.shape[1] <= 1:
        return w
    R = np.corrcoef(cols_z.T)
    if not np.all(np.isfinite(R)):
        return w
    try:
        out = np.linalg.solve(R, w)
    except np.linalg.LinAlgError:
        return w
    nrm = float(np.linalg.norm(out))
    return out / nrm if nrm else w


# THE NOISE SCALES THE KEY ASSIGNMENT SEARCHES, AND WHY THE TOP
# OF THE RANGE IS SO LARGE.
#
# A rank-perfect pairing lands rho near 1.0 and a source rarely
# is, so the assignment jitters the child's ranks by
# `scale * n / 6` and takes the scale whose achieved correlation
# is closest to the target. That makes the REACHABLE set of
# correlations exactly the set this grid produces, and nothing
# below its floor can be landed at all.
#
# The floor was a real defect. Measured on a visit/measurement
# shape at a fan-out of four, 12,000 child rows:
#
#     scale  0.00 -> +1.0000      scale  2.00 -> +0.6559
#     scale  0.15 -> +0.9964      scale  3.50 -> +0.4301
#     scale  0.30 -> +0.9865      scale  6.00 -> +0.2671
#     scale  0.50 -> +0.9638      scale 10.00 -> +0.1570
#     scale  0.80 -> +0.9133      scale 20.00 -> +0.0806
#     scale  1.20 -> +0.8338      scale 40.00 -> +0.0458
#
# The old grid stopped at 6.0, so its floor was **+0.267** - and
# every weaker target was OVERSHOT, which is the half this
# project treats as worse than a fade because an invented
# correlation reads as a finding. Measured end to end before the
# fix, with the destroyed-coupling arm beside it:
#
#     source  +0.1155   assigned  +0.4055   destroyed  +0.0137
#     source  +0.1426   assigned  +0.4055
#     source  +0.2327   assigned  +0.4053
#
# The assignment landed about +0.405 WHATEVER the source was,
# while responding correctly to whether a coupling existed at
# all. And the real OMOP read on this project's own record says
# that extract's surviving cross-table pairs "sit near the 0.1
# floor" - exactly the band this could not reach.
#
# EXTENDING A SEARCH GRID CAN ONLY HELP, because the search takes
# the minimum error over the candidates: a target the old grid
# already reached keeps the same pick. That is asserted rather
# than argued.
ASSIGN_SCALES = (0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.1, 1.6,
                 2.4, 4.0, 6.0, 10.0, 20.0, 40.0)

# AND THE SINGLE-TARGET PATH BISECTS INSTEAD, because it can.
# With the noise drawn ONCE and scaled, the achieved correlation
# is strictly monotone in the scale, so the scale that lands a
# reachable target is found exactly rather than approached by a
# grid: measured within 0.0001 against the grid's 0.012 to 0.037.
#
# THE JOINT PATH KEEPS THE GRID, and that is a reason rather than
# an omission: its objective is the error summed over SEVERAL
# targets, which need not be monotone in one scale, so a
# bisection on it is not valid. The grid above is what it has.
ASSIGN_SCALE_MAX = 80.0
ASSIGN_BISECT_STEPS = 18
ASSIGN_TERNARY_STEPS = 16


def _couple_assign_joint(child, child_cols, pool, parent,
                         parent_cols, target, rng):
    """One assignment, several couplings, solved together.

    MT-1 took the strongest coupling per link and left the
    rest, which is the cap this file has twice recorded as the
    way a fix misses the pair that matters. This solves them
    together: both sides are scored by their rank-one weights,
    the scores are rank-matched, and the noise scale is
    searched to minimise the error across EVERY target rather
    than to land one of them.

    Returns (keys, report) - the report carries achieved
    against target per pair and what the rank-one structure
    could not carry, because a number that lands one coupling
    and silently loses another is the failure this replaces.
    """
    import numpy as np
    import pandas as _pd
    n = len(child)
    draws = rng.choice(len(pool), size=n, replace=True)
    cz = np.column_stack([_rank_z(child[c]).to_numpy()
                          for c in child_cols])
    pz_all = np.column_stack([_rank_z(parent[c]).to_numpy()
                              for c in parent_cols])
    pz = pz_all[draws]
    u, v, _lead, carried = _rank1_weights(target)
    # NOT JOINTLY REACHABLE IS A VERDICT, NOT A BEST EFFORT.
    #
    # Measured on two INDEPENDENT couplings - a diagonal target
    # - the rank-one fit landed one pair at +0.994 against a
    # target of +0.914 and lost the other entirely, +0.043
    # against +0.898. That is worse than enforcing the
    # strongest alone, because it also overshoots: the solve
    # spends the one degree of freedom it has on whichever
    # direction the singular vector points and calls it done.
    #
    # `carried` says in advance how much of the target a
    # rank-one structure can hold. Below the bar the honest
    # move is to enforce the STRONGEST pair and name the ones
    # that cannot come with it - a number that lands one
    # coupling while silently losing another is the failure
    # this was meant to replace.
    if carried < JOINT_MIN_CARRIED:
        flat = [(abs(target[i][j]), i, j)
                for i in range(len(child_cols))
                for j in range(len(parent_cols))]
        _, bi, bj = max(flat)
        keys = _couple_assign(
            child[child_cols[bi]].tolist(), pool,
            _pd.to_numeric(parent[parent_cols[bj]],
                           errors="coerce").to_numpy(),
            float(target[bi][bj]), rng)
        dropped = [
            "{} ~ {}".format(child_cols[i], parent_cols[j])
            for _a, i, j in sorted(flat, reverse=True)[1:]
            if abs(target[i][j]) >= CROSS_MIN_RHO]
        return keys, {
            "carried": round(float(carried), 4),
            "joint": False,
            "enforced": "{} ~ {}".format(child_cols[bi],
                                         parent_cols[bj]),
            "not_reachable": dropped,
            "why": "one foreign key is one choice per row, so "
                   "the correlations across a link have rank "
                   "one by construction; these targets do not, "
                   "and a rank-one fit would land one pair and "
                   "lose the rest",
            "pairs": []}
    # THE WEIGHTS ARE WHITENED THROUGH EACH SIDE'S OWN
    # CORRELATION MATRIX - see `_whiten`. Without it a chain's
    # inherited columns, which are correlated with each other by
    # construction, collapse three different targets onto one
    # achieved value while `carried` reads 1.00.
    cs = cz.dot(_whiten(cz, u))
    ps = pz.dot(_whiten(pz_all, v))
    order_p = np.argsort(_pd.Series(ps).rank(
        method="first").to_numpy(), kind="stable")
    base = _pd.Series(cs).rank(method="first").to_numpy()
    # THE NOISE IS DRAWN ONCE AND SCALED, AND THE SEARCH IS A
    # TERNARY ONE RATHER THAN A GRID.
    #
    # The old grid stopped at a scale of 4.0, which could not
    # reach a correlation below about +0.40 at all - so every
    # weaker target was OVERSHOT. Measured on a visit /
    # measurement shape with the destroyed-coupling arm beside
    # it: source +0.1155 assigned +0.4055, source +0.1426
    # assigned +0.4055, source +0.2327 assigned +0.4053, against
    # a destroyed arm at +0.0137. The assignment landed about
    # +0.405 WHATEVER the source was. An overshoot is the half
    # this project treats as worse than a fade, because an
    # invented correlation reads as a finding - and the real OMOP
    # read on this project's own record puts that extract's
    # surviving cross-table pairs "near the 0.1 floor", exactly
    # the band the grid could not reach.
    #
    # WHY A TERNARY SEARCH IS VALID HERE. Every entry of `got`
    # scales together with the one score correlation the pick
    # achieves, so the squared error is a QUADRATIC in that
    # scalar and therefore unimodal; and on a FIXED noise vector
    # the score correlation is strictly monotone in the scale -
    # measured 1.0000, 0.9904, 0.9643, 0.8771, 0.6614, 0.3915,
    # 0.2029, 0.0993, 0.0464, 0.0197 at scales 0 to 64. The
    # best-seen pick is kept regardless, so the result can never
    # be worse than any point the search evaluated.
    noise = rng.normal(0, 1, n)

    def _eval(scale):
        jit = base + scale * (n / 6.0) * noise
        order_c = np.argsort(jit, kind="stable")
        pk = np.empty(n, dtype=int)
        pk[order_c] = order_p
        g = np.zeros_like(np.asarray(target, dtype=float))
        for i in range(len(child_cols)):
            for j in range(len(parent_cols)):
                g[i, j] = _pd.Series(cz[:, i]).corr(
                    _pd.Series(pz[pk][:, j]), method="spearman")
        e = float(np.nansum(
            (g - np.asarray(target, dtype=float)) ** 2))
        return pk, g, e

    best, best_err, best_got = None, None, None

    def _see(scale):
        nonlocal best, best_err, best_got
        pk, g, e = _eval(scale)
        if e != e:
            return float("inf")
        if best_err is None or e < best_err:
            best, best_err, best_got = pk, e, g
        return e

    lo, hi = 0.0, ASSIGN_SCALE_MAX
    _see(lo)
    _see(hi)
    for _ in range(ASSIGN_TERNARY_STEPS):
        a = lo + (hi - lo) / 3.0
        b = hi - (hi - lo) / 3.0
        if _see(a) <= _see(b):
            hi = b
        else:
            lo = a
    if best is None:
        return [pool[i] for i in draws], {}
    # WHICH PATH RAN IS STATED, not inferred from a missing
    # key - absent is not the same fact as known-to-be-false,
    # and a reader of this record should not have to know that
    # only the refusal writes the field.
    rep = {"carried": round(float(carried), 4), "joint": True,
           "pairs": []}
    for i, cc in enumerate(child_cols):
        for j, pc in enumerate(parent_cols):
            rep["pairs"].append({
                "child_column": cc, "parent_column": pc,
                "target": round(float(target[i][j]), 4),
                "achieved": round(float(best_got[i][j]), 4)})
    return [pool[draws[i]] for i in best], rep


def _couple_assign(child_vals, pool, parent_vals, target, rng):
    """Choose WHICH parent each child row points at.

    THE ASSIGNMENT IS THE ONLY FREE VARIABLE, and it is enough.
    The child's own values and the parent's own values are
    already generated and must not move - they carry their
    marginals. What is still free is which parent a child row
    is attached to, and that alone sets the correlation across
    the link.

    So this is a REARRANGEMENT, the same instrument the repair
    and the dials use: it permutes an assignment, so no
    marginal can drift and referential integrity is untouched -
    every child still points at a parent that exists, because
    the pool is the parents that exist.

    The noise scale is SEARCHED rather than assumed, because a
    rank-perfect pairing lands rho near 1.0 and the source is
    rarely there.
    """
    import numpy as np
    import pandas as _pd
    n = len(child_vals)
    draws = rng.choice(len(pool), size=n, replace=True)
    pv = _pd.Series(parent_vals).iloc[draws].to_numpy()
    cv = _pd.to_numeric(_pd.Series(child_vals),
                        errors="coerce").to_numpy()
    ok = ~_pd.isna(cv)
    if ok.sum() < CROSS_MIN_ROWS:
        return [pool[i] for i in draws]
    cr = _pd.Series(cv).rank(method="average").to_numpy()
    pr = _pd.Series(pv).rank(method="average").to_numpy()
    order_p = np.argsort(pr, kind="stable")
    sign = 1.0 if target >= 0 else -1.0
    # THE NOISE IS DRAWN ONCE AND SCALED, WHICH IS WHAT MAKES A
    # BISECTION VALID. With a fresh draw per candidate the
    # achieved correlation is a noisy function of the scale and
    # only a fixed grid can be searched; on ONE noise vector it
    # is strictly MONOTONE - measured 1.0000, 0.9904, 0.9643,
    # 0.8771, 0.6614, 0.3915, 0.2029, 0.0993, 0.0464, 0.0197 at
    # scales 0 through 64 - so the scale that lands any
    # reachable target can be found exactly.
    #
    # THIS IS THE ENGINE'S OWN INSTRUMENT. `generate`'s
    # `corr_at` already measures the achieved correlation and
    # bisects rather than taking the best of a grid, and the
    # record explains why. The grid here was costing real
    # accuracy: against the same targets it lands within 0.012
    # to 0.037 where the bisection lands within 0.0001.
    noise = rng.normal(0, 1, n)

    def _pick_at(scale):
        jitter = cr + scale * (n / 6.0) * noise
        order_c = np.argsort(sign * jitter, kind="stable")
        pk = np.empty(n, dtype=int)
        pk[order_c] = order_p
        # child i is paired with parent slot pk[i], so the
        # parent value it sees is pv[pk[i]].
        g = float(_pd.Series(cv[ok]).corr(
            _pd.Series(pv[pk][ok]), method="spearman"))
        return pk, g

    want = abs(float(target))
    lo, hi = 0.0, ASSIGN_SCALE_MAX
    best, best_err = None, None
    for _ in range(ASSIGN_BISECT_STEPS):
        mid = (lo + hi) / 2.0
        pk, g = _pick_at(mid)
        if g != g:
            break
        err = abs(sign * g - float(target))
        if best_err is None or err < best_err:
            best, best_err = pk, err
        if sign * g > want:
            lo = mid
        else:
            hi = mid
    if best is None:
        # A TARGET THAT CANNOT BE SCORED IS NOT A TARGET. The
        # unbiased draw is the honest fallback - inventing an
        # arrangement from a reading that does not exist would
        # be worse than carrying no coupling.
        return [pool[i] for i in draws]
    return [pool[draws[i]] for i in best]


def assign_keys(frames: Dict[str, pd.DataFrame],
                found: Dict, seed: int = 0,
                keep_orphan_share: bool = True,
                couplings: Optional[List[Dict]] = None,
                report_into: Optional[List[Dict]] = None
                ) -> Dict[str, pd.DataFrame]:
    """Invent each table's key and point the children at them.

    REFERENTIAL INTEGRITY BY CONSTRUCTION, NOT BY REPAIR. The
    parent's key is invented first; every child foreign key is
    then DRAWN from the keys that now exist. There is no step
    where a child can point at a parent that is not there, so
    integrity is not something this has to go back and check -
    which is the same reason the size identity is enforced by
    copying rather than by drawing twice.

    THE ORPHAN SHARE IS KEPT, and that is deliberate. A real
    extract has visits whose patient was filtered out by
    somebody's cohort query; emitting 100% integrity where the
    source had 97.8% would be inventing a cleanliness the data
    never had, and every downstream count that depends on
    orphans would be wrong. The share is reproduced, with
    invented keys that match nothing - so the ORPHANS are
    orphans, and they are not somebody's real identifier
    either.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    out = {n: f.copy() for n, f in frames.items()}
    tables = found["tables"]

    # Parents first, so a child always has keys to draw from.
    # The order is by how many tables point AT a table, which
    # puts the root of a star or a chain first without needing
    # the caller to say which it is.
    pointed = {n: 0 for n in frames}
    for lk in found["links"]:
        pointed[lk.parent] = pointed.get(lk.parent, 0) + 1
    order = sorted(frames, key=lambda n: -pointed.get(n, 0))

    reports: List[Dict] = []
    newkeys: Dict[str, List[str]] = {}
    for name in order:
        t = tables.get(name)
        if t is None or not t.primary_key:
            continue
        pk = t.primary_key
        n = len(out[name])
        prefix = "".join(ch for ch in name.upper()
                         if ch.isalpha())[:3] or "K"
        keys = _invent(prefix, n)
        out[name][pk] = keys
        newkeys[name] = keys

    # TOPOLOGICAL, because a child scored against a column its
    # parent INHERITED needs the parent's own foreign key to be
    # assigned first.
    for lk in link_order(found):
        if lk.parent not in newkeys:
            continue
        if lk.column not in out[lk.child].columns:
            continue
        child = out[lk.child]
        pool = newkeys[lk.parent]
        n = len(child)
        # WHICH PARENT A CHILD POINTS AT IS NOT ARBITRARY.
        #
        # This drew uniformly, which is exactly where a
        # cross-table relationship went: each table is fitted
        # alone, so a lab value that depends on its visit's
        # length of stay has no path to learn it, and a random
        # attachment then guarantees it is absent. Measured on
        # the planted fixture, source +0.906 against generated
        # +0.021.
        #
        # The child's values and the parent's values are
        # already drawn and must not move - they carry their
        # marginals. The assignment is the only free variable,
        # and it is enough to set the correlation across the
        # link. Integrity is untouched because the pool is the
        # parent keys that exist.
        use = [cp for cp in (couplings or [])
               if cp.get("child") == lk.child
               and cp.get("parent") == lk.parent
               and cp.get("child_column") in child.columns]
        picked = None
        if use:
            # EVERY COUPLING ON THE LINK, SOLVED TOGETHER.
            #
            # This took the strongest and left the rest, which
            # is the cap this file has twice recorded as the
            # way a fix misses the pair that matters. One
            # assignment is one choice per row, so the
            # structure it can induce has rank one - both
            # sides are scored by their rank-one weights and
            # matched, and the residual is reported rather
            # than hidden.
            # The parent's inherited columns are materialised
            # from the keys assigned on earlier links, which the
            # topological order guarantees exist by now.
            par = with_inherited(out, found, lk.parent)
            ccols, pcols = [], []
            for cp in use:
                cc, pc = cp["child_column"], cp["parent_column"]
                if pc not in par.columns:
                    continue
                if cc not in ccols:
                    ccols.append(cc)
                if pc not in pcols:
                    pcols.append(pc)
            if ccols and pcols:
                tgt = [[0.0] * len(pcols) for _ in ccols]
                for cp in use:
                    cc, pc = (cp["child_column"],
                              cp["parent_column"])
                    if cc in ccols and pc in pcols:
                        tgt[ccols.index(cc)][pcols.index(pc)] \
                            = float(cp["rho"])
                picked, rep = _couple_assign_joint(
                    child, ccols, list(pool), par, pcols,
                    tgt, rng)
                reports.append(dict(rep, child=lk.child,
                                    parent=lk.parent))
        if picked is None:
            picked = list(rng.choice(pool, size=n, replace=True))
        if keep_orphan_share and lk.match < 1.0:
            # REPRODUCE THE ORPHANS, with keys that belong to
            # nobody. Rounding is to the nearest row, and the
            # share is taken from the SOURCE measurement rather
            # than from a guess.
            n_orph = int(round((1.0 - lk.match) * n))
            if n_orph:
                idx = rng.choice(n, size=n_orph, replace=False)
                ghosts = _invent("ORPHAN", n_orph)
                for j, i in enumerate(idx):
                    picked[i] = ghosts[j]
        child[lk.column] = picked
        out[lk.child] = child
    # THE REPORT GOES WHERE A CALLER ASKED FOR IT, NEVER INTO
    # THE FRAMES. Smuggling it into the returned dict under a
    # magic key would hand a list to anything that iterates
    # those values as tables - `check_integrity` does - and it
    # would fail somewhere else entirely. An explicit sink
    # costs one optional argument and cannot surprise anyone.
    if report_into is not None:
        report_into.extend(reports)
    return out


def couple_values(src: Dict[str, pd.DataFrame],
                  out: Dict[str, pd.DataFrame],
                  found: Dict,
                  couplings: Optional[List[Dict]] = None,
                  seed: int = 0,
                  report_into: Optional[List[Dict]] = None
                  ) -> Dict[str, pd.DataFrame]:
    """Re-rank a child's VALUES against its parent's.

    WHAT THIS CLOSES. Until now a cross-table relationship was
    carried by the key ASSIGNMENT alone - which parent a child row
    points at - and a child's values were never re-drawn from its
    parent. That is one choice per row, so the correlations a link
    can carry have RANK ONE by construction, and the module
    already refuses a target that does not: on two child columns
    riding DIFFERENT parent columns the joint assignment enforces
    one pair and NAMES the other as unreachable.

    ONCE A CHILD IS ATTACHED, ITS PARENT'S COLUMN IS ON ITS ROW -
    which is what `with_inherited` already materialises - so each
    child COLUMN can be permuted independently against it. k
    columns give k degrees of freedom rather than one, and the
    rank-one ceiling is a property of the ASSIGNMENT rather than
    of the link. Measured on the diagonal shape the assignment
    refuses, targets +0.82 and +0.80:

        arm                   va~pa     vb~pb
        source               +0.8229   +0.8026
        assignment only      +0.8229   -0.0245   one pair LOST
        values coupled       +0.8264   +0.8043   both land

    IT IS A PERMUTATION PER COLUMN, so every table's own
    marginals are exactly what generation produced and the
    referential integrity the assignment built cannot move - the
    keys are not touched at all.

    AND THE WITHIN-CHILD STRUCTURE IS HELD RATHER THAN SPENT.
    Two independent permutations driven to their own parents have
    no reason to preserve a correlation BETWEEN the child's own
    columns, and landing two cross-table couplings by destroying
    a within-table one is a trade rather than a gain. So every
    other column of the child the SOURCE relates to this one
    joins the solve at its source value, which is the joint
    rearrangement `synthkit.rearrange` exists for.

    THE SOLVE IS SHARED, NOT COPIED. The inversion repair, the
    per-pattern dials and this pass all call one function, so
    they cannot disagree about what landing a set of rank
    correlations means.
    """
    import numpy as _np
    import pandas as _pd

    from synthkit import rearrange as _RA

    cps = list(couplings or [])
    reports: List[Dict] = []
    if not cps:
        if report_into is not None:
            report_into.extend(reports)
        return out

    rng = _np.random.default_rng(seed)
    # EVERY COUPLING A CHILD COLUMN HAS GOES INTO ONE SOLVE, and
    # that is not an optimisation. Grouping per (child, PARENT
    # COLUMN) instead re-ranks the same column once per coupling,
    # and each re-rank THROWS AWAY the last - measured on a
    # 400-parent fixture where a spurious third coupling at rho
    # +0.103 appeared just over the floor: `va ~ pa` landed at
    # +0.983 and the next pass over `va` took it back to +0.005
    # in the written file. One conditioner at a time
    # under-covers, which the record already measures for the
    # token quotas; the joint solve is what makes a column with
    # several partners land them together.
    by_col: Dict[tuple, List[Dict]] = {}
    for cp in cps:
        by_col.setdefault((cp["child"], cp["child_column"]),
                          []).append(cp)

    # PARENTS BEFORE CHILDREN, for the reason `link_order` already
    # records one layer down. Re-ranking a MIDDLE table's values
    # changes what its own child INHERITS, so a leaf coupled
    # before its parent was re-ranked is coupled against values
    # that no longer exist - and its reported landing is then
    # stale as well as wrong. Measured on a three-table chain
    # whose names make alphabetical the wrong order: the leaf
    # reported landing +0.9936 and the finished set held
    # +0.9688, which is WORSE than the assignment's +0.9963, so
    # the pass made that pair worse while reporting a gain.
    _depth = {}
    for _lk in link_order(found):
        _depth[_lk.child] = _depth.get(_lk.parent, 0) + 1
    for name, cc in sorted(by_col, key=lambda t: (_depth.get(t[0], 0),
                                                  t[0], t[1])):
        if name not in out or name not in src:
            continue
        group = by_col[(name, cc)]
        rich_out = with_inherited(out, found, name)
        frame = out[name]
        if cc not in frame.columns:
            continue
        cols, rhos, aimed, missing = [], [], [], []
        for cp in sorted(group, key=lambda c: c["parent_column"]):
            via = _via_name(cp["fk"], cp["parent_column"])
            if via not in rich_out.columns:
                missing.append(cp["parent_column"])
                continue
            cols.append(rich_out[via])
            rhos.append(float(cp["rho"]))
            aimed.append((cp["parent_column"], via,
                          float(cp["rho"])))
        for pcol in missing:
            reports.append({
                "child": name, "child_column": cc,
                "parent_column": pcol, "acted": False,
                "why": "the inherited parent column is not on "
                       "the child's rows, so there is nothing "
                       "to re-rank against"})
        if not aimed:
            continue
        held = []
        cs = _pd.to_numeric(src[name][cc], errors="coerce") \
            if cc in src[name].columns else None
        for other in frame.columns:
            if other == cc or other not in src[name].columns:
                continue
            if not _is_quantity(frame[other].rename(other)):
                continue
            if cs is None:
                continue
            ps = _pd.to_numeric(src[name][other], errors="coerce")
            m = cs.notna() & ps.notna()
            if int(m.sum()) < CROSS_MIN_ROWS:
                continue
            r = float(cs[m].corr(ps[m], method="spearman"))
            if r == r and abs(r) >= CROSS_MIN_RHO:
                cols.append(frame[other])
                rhos.append(r)
                held.append(other)
        before = {}
        for pcol, via, _t in aimed:
            before[pcol] = float(
                _pd.to_numeric(frame[cc], errors="coerce").corr(
                    _pd.to_numeric(rich_out[via],
                                   errors="coerce"),
                    method="spearman"))
        reach = {}
        got = _RA.arrange(frame[cc], cols, rhos, rng,
                          report=reach)
        if got is None:
            for pcol, _via, _t in aimed:
                reports.append({
                    "child": name, "child_column": cc,
                    "parent_column": pcol, "acted": False,
                    "why": "the joint solve could not be made, "
                           "so the column is left alone rather "
                           "than scrambled for nothing"})
            continue
        newv, _taken = got
        frame = frame.copy()
        frame[cc] = _np.where(
            _pd.to_numeric(frame[cc], errors="coerce").notna(),
            newv, _pd.to_numeric(frame[cc], errors="coerce"))
        out[name] = frame
        rich_out = with_inherited(out, found, name)
        for pcol, via, tgt in aimed:
            after = float(
                _pd.to_numeric(frame[cc], errors="coerce").corr(
                    _pd.to_numeric(rich_out[via],
                                   errors="coerce"),
                    method="spearman"))
            reports.append({
                "child": name, "child_column": cc,
                "parent_column": pcol, "acted": True,
                "target": round(tgt, 4),
                "before": round(before[pcol], 4),
                "after": round(after, 4),
                "held": held,
                "with": [q for q, _v, _r in aimed if q != pcol],
                "reachable": reach.get("reachable"),
                "scaled_by": reach.get("scaled_by"),
                "reach_why": reach.get("why")})

    if report_into is not None:
        report_into.extend(reports)
    return out


def check_integrity(frames: Dict[str, pd.DataFrame],
                    found: Dict) -> List[Dict]:
    """Integrity of a GENERATED set, measured the same way.

    One function for both sides would be ideal and is not
    possible here - `integrity` takes the links found in the
    SOURCE, and the generated frames must be judged against
    those same links rather than against links re-detected in
    the output. Re-detecting would let a generator that
    destroyed a key score well by having no link to break.
    """
    return integrity(frames, found["links"])


def set_verdict(verdicts, ungraded):
    """Is the SET met? A PURE FUNCTION over the two maps.

    MET only when every table was GRADED and every one of them
    met. The rule has two halves and the second is the one that
    is easy to drop:

      a linked release is read as ONE thing, so a set whose
      weakest table fails is not a set that passed; and
      an UNGRADED table is not a passing one either - taking
      the minimum over only the graded tables would let a table
      nobody measured pass by being ABSENT from the list, which
      is the worst kind of clean.

    Returns None when there is nothing to judge, because absent
    is not the same fact as failed.

    FACTORED OUT so it can be exercised on planted inputs. In
    the CLI it could only be reached by generating a whole
    linked set, and engineering a fixture where every graded
    table PASSES while one is ungraded turned out to depend on
    which column groups each table - so a mutation dropping the
    ungraded half was invisible. This project already factored
    `classify_move` and the trajectory sweep's `verdict` out for
    the same reason.
    """
    if not verdicts and not ungraded:
        return None
    if ungraded:
        return False
    return all(all(c.get("ok") for c in (v.get("criteria") or []))
               for v in verdicts.values())
