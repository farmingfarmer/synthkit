"""The bench explains itself to somebody who has not seen it before.

WHY THIS EXISTS. Reviewed with the team on 2026-11-19 and the ask was
explicit: "rather than just saying [the k rule] let's just explicitly
put that out there", and "the users may extend beyond just our team to
the larger analytics team". The criterion names a clinician meets --
`set token shares`, `interaction surfaces`, `dynamics tracked` -- are
internal vocabulary presented as though it were plain English.

"Plainer" is not a property a test can assert on its own, so this
asserts the three things that CAN be checked: every criterion has a
reader-facing name and a reason, the names reach the caller rather
than living in a renderer, and the internal keys are untouched --
they are the on-disk contract and renaming one is a format break
wearing a copy-edit's clothes.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PASS = FAIL = 0


def check(label, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("ok  {:2d}  {}".format(PASS + FAIL, label))
    else:
        FAIL += 1
        print("FAIL: {}".format(label))


def main():
    from synthkit import gate, explain

    # ---- every criterion is named for a reader ----
    missing = [k for k in gate.EXPLAIN if k not in gate.PLAIN_NAME]
    check("every criterion the gate explains also has a plain-English "
          "name - a reader meeting `set token shares` cannot act on "
          "it: {}".format(", ".join(sorted(missing)) or "none missing"),
          not missing)
    no_why = [k for k in gate.PLAIN_NAME if not gate.plain_why(k)]
    check("...and each says what it is FOR in one line: {}".format(
        ", ".join(sorted(no_why)) or "all have one"),
          not no_why)

    # THE PLAIN NAME MUST NOT BE THE INTERNAL ONE. A map that returns
    # its own key for everything would pass a presence check while
    # changing nothing a reader sees.
    same = [k for k, v in gate.PLAIN_NAME.items() if v.strip() == k]
    check("...and the plain name DIFFERS from the internal one, so "
          "this is a translation rather than a lookup that echoes "
          "its key: {}".format(", ".join(same) or "all differ"),
          not same)

    # ---- the names reach the caller ----
    fid = {"summary": {"pairs": 10, "sign_kept": 9, "close": 8,
                       "inverted": 0, "own_inverted": 0,
                       "coverage_ok": 5, "coverage": 5}}
    crit = gate.assess(fid)["criteria"]
    check("the criteria come back from `assess` CARRYING their plain "
          "name, so the bench, the sign-off page and the terminal "
          "cannot each describe one differently",
          bool(crit) and all(c.get("plain") for c in crit))
    check("...and their reason too", all("why" in c for c in crit))

    # ---- the contract is untouched ----
    check("the INTERNAL names are unchanged - they are the on-disk "
          "contract, and a renamed field would make every existing "
          "run unreadable",
          {"direction kept", "close", "inverted"} <=
          {c["name"] for c in crit})

    # ---- plain() is still the station renderer ----
    # A SECOND `plain` SILENTLY REPLACED IT while this work was being
    # done, and the terminal gate started printing raw [[station]]
    # markup. Nothing but calling it would have caught that.
    rendered = gate.plain("see [[dashboard]] for this")
    check("`gate.plain` still expands station tokens - defining a "
          "second function of that name replaced it once already: "
          "{}".format(rendered[:46]),
          "[[" not in rendered and "Visualize" in rendered)

    # ---- the k rule is stated in words ----
    terms = explain.as_json()
    terms = terms.get("terms", terms)
    kr = str(terms.get("k-rule", {}))
    check("the k rule is stated in WORDS rather than as a letter - "
          "asked for directly in review",
          "ten different" in kr and "patients, never visits" in kr)
    check("...and it states the cost, so a reader is not surprised "
          "later by what cannot be published",
          "rare" in kr.lower())

    # ---- the eighteen categories are enumerated in the bench ----
    page = (ROOT / "synthkit" / "gui.py").read_text(encoding="utf-8")
    for want in ("Social Security numbers", "Full-face photographs",
                 "Device identifiers", "Network (IP) addresses"):
        check("the De-identify station NAMES what it scans for, "
              "category by category: {}".format(want), want in page)
    check("...and says that finding something does not mean deleting "
          "it - dates keep their year, ages become a 90-or-above "
          "group, notes are reported and not touched",
          "does not mean deleting it" in page)

    # ---- the dial deck ----
    # THE PATTERN DIAL'S OWN CONTROL, not any slider on the page.
    # Two other stations already use a range input, so a bare
    # `type="range"` check passed while the pattern dial had been
    # reverted to a text box - green for the wrong reason.
    check("the patterns station renders a CONTROL rather than a "
          "five-character text box - a typed number cannot say what "
          "an ask means",
          '<input type="range" id="pt_\'+p.id+\'' in page
          and "function dCard(p)" in page)
    check("...and each dial states where the real data sits, where "
          "the released file sits now, and what the pair can reach "
          "at all",
          "real data <b>" in page and "released file now <b>" in page
          and "can only reach <b>" in page)
    check("...and every pattern kind has a plain description, so the "
          "card does not print an internal kind name",
          "var DKIND=" in page
          and "Things that move together" in page
          and "A particular code, and which visits carry it" in page)

    # ---- THE WORDS BEHIND THE DOORS, not just the names ----
    #
    # The checks above assert that every criterion HAS a reader's
    # name and that the name reaches the caller. They say nothing
    # about the PROSE a reader meets once they open the door, and
    # that was the half the sprint item actually named: 147
    # reader-facing strings, 35,000 characters, written in this
    # project's own vocabulary.
    #
    # "Plainer" is not a property a test can assert. Three things
    # are, and all three were MEASURED before being fixed rather
    # than guessed:
    #
    #   A  a term from the banned list may appear only if it
    #      RESOLVES to a door, or sits on the allow list with a
    #      stated reason - the `[[slug]]` rule extended to bare
    #      words, and the author-chooses-out-loud pattern
    #      `smoke_effectkeys` already uses for a dropped field.
    #   B  a sentence cap. Measured on the prose as it stood:
    #      p50 18 words, p75 25, p90 33, p99 49, max 60. The cap
    #      sits just above p90, so it catches the tail and not
    #      the body.
    #   C  every criterion name resolves to a door, because the
    #      name is the one string a reader cannot avoid.
    #
    # AND THE BANNED LIST IS MEASURED. A single-word frequency
    # pass over all 147 strings put "relationship" and
    # "published" on top, which is not what a clinician trips on.
    # The jargon is in phrases, so the list is phrases and the
    # LONGEST match wins - a naive count had "correlation" first
    # at 12 hits, almost every one of them inside "rank
    # correlation", which has a door.
    import re

    BANNED = sorted({
        "rank correlation", "spearman", "pearson", "point mass",
        "icc", "auroc", "quantile", "marginal", "residual",
        "monotone", "partial dependence", "covariate", "multiset",
        "permutation", "standard deviation", "variance",
        "set token shares", "set token", "token share",
        "interaction surface", "dynamics tracked",
        "shapes tracked", "direction kept", "set empty rate",
        "own-column", "scaffolding", "effect curve",
        "presence mask", "relate floor", "k-anonymous",
        "nn-ratio", "suppressed bins", "latent space",
        "bottleneck", "denoising", "reconstruction gap",
        "holdout", "refinement sweep", "cyclic", "seed sweep",
    }, key=len, reverse=True)

    ALLOW = {
        "variance": "ordinary English in 'how much it varies'",
        "permutation": "only ever appears beside the words that "
                       "define it",
        "residual": "'residual risk' is the statutory phrase in "
                    "an expert determination - a governance "
                    "reader expects it, and renaming it would "
                    "make the page harder to match against the "
                    "rule it answers",
    }
    CAP = 35

    def _plain(s):
        s = re.sub(r"<[^>]+>", " ", s)
        s = re.sub(r"\[\[([a-z0-9-]+)\]\]", " ", s)
        s = (s.replace("&ldquo;", '"').replace("&rdquo;", '"')
              .replace("&mdash;", " - ").replace("&nbsp;", " ")
              .replace("&amp;", "&"))
        return re.sub(r"\s+", " ", s)

    def _doors():
        out = set()
        for slug, phrases in explain.PHRASES.items():
            if slug in explain.TERMS:
                for ph in phrases:
                    out.add(ph.lower())
        for slug in explain.TERMS:
            out.add(slug.replace("-", " ").lower())
        return out

    def _strings():
        out = []
        for nm, v in gate.EXPLAIN.items():
            for kk in ("explain", "inspect"):
                if v.get(kk):
                    out.append(("EXPLAIN[%s].%s" % (nm, kk), v[kk]))
        for nm, v in (getattr(gate, "NEXT_STEPS", {}) or {}).items():
            if not isinstance(v, dict):
                continue
            for kk, vv in v.items():
                if isinstance(vv, str):
                    out.append(("NEXT_STEPS[%s].%s" % (nm, kk), vv))
                elif isinstance(vv, (list, tuple)):
                    for i, x in enumerate(vv):
                        if isinstance(x, str):
                            out.append(("NEXT_STEPS[%s].%s[%d]"
                                        % (nm, kk, i), x))
        for slug, v in explain.TERMS.items():
            for kk in ("title", "body"):
                if v.get(kk):
                    out.append(("TERMS[%s].%s" % (slug, kk), v[kk]))
        return out

    def ungated(text, doors):
        """Banned phrases with no door and no allowance.

        LONGEST MATCH WINS, so a bare word inside a registered
        phrase is the door working rather than a violation.
        """
        low = _plain(text).lower()
        taken = [False] * len(low)
        found = []
        for ph in BANNED:
            start = 0
            while True:
                i = low.find(ph, start)
                if i < 0:
                    break
                start = i + 1
                if any(taken[i:i + len(ph)]):
                    continue
                for j in range(i, i + len(ph)):
                    taken[j] = True
                if ph not in doors and ph not in ALLOW:
                    found.append(ph)
        return found

    doors = _doors()
    strings = _strings()

    # A scan that matched nothing would pass every rule below.
    check("the prose scan sees the text at all - {} string(s), {} "
          "door phrase(s)".format(len(strings), len(doors)),
          len(strings) >= 100 and len(doors) >= 40)

    check("the banned list is longest-first, so a bare word inside "
          "a registered phrase is not counted twice",
          all(len(a) >= len(b)
              for a, b in zip(BANNED, BANNED[1:])))

    # IT MUST BE ABLE TO FIRE, or the two rules below are
    # decoration. Asserted on planted text, both directions.
    check("the rule FIRES on undoored jargon",
          set(ungated("The icc and the point mass moved.", doors))
          >= {"icc", "point mass"})
    check("...and does NOT fire where a door exists - "
          "'correlation' inside 'rank correlation' is the door "
          "working, and a naive count had it top of the list",
          not ungated("The rank correlation held.", doors))

    bad = [(w, p) for w, s in strings for p in ungated(s, doors)]
    check("A: no reader-facing string uses a banned term with no "
          "door and no stated reason: {}".format(
              "; ".join("{} :: {}".format(w, p)
                        for w, p in bad[:5]) or "none"),
          not bad)

    longs = sorted(
        ((len(sent.split()), w)
         for w, s in strings
         for sent in re.split(r"(?<=[.!?])\s+", _plain(s))
         if len(sent.split()) > CAP), reverse=True)
    check("B: no reader-facing sentence runs past {} words - "
          "measured p90 was 33 and max was 60: {}".format(
              CAP,
              "{} over, longest {} in {}".format(
                  len(longs), longs[0][0], longs[0][1])
              if longs else "none"),
          not longs)

    nodoor = [c for c in gate.EXPLAIN if c.lower() not in doors]
    check("C: every criterion resolves to a door, so a reader who "
          "meets the name on their own report can open it: "
          "{}".format(", ".join(nodoor) or "all resolve"),
          not nodoor)

    jargony = [c for c, v in gate.PLAIN_NAME.items()
               if ungated(v, doors)]
    check("...and no reader's NAME is itself jargon - the fault "
          "this exists to fix, committed inside the fix: "
          "{}".format(", ".join(jargony) or "none"),
          not jargony)

    print()
    if FAIL:
        print("{} FAILED".format(FAIL))
        sys.exit(1)
    print("All {} checks passed.".format(PASS))


if __name__ == "__main__":
    main()
