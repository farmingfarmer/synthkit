# SynthKit — handoff

## What this is

SynthKit generates synthetic clinical datasets that keep the statistical shape
of a real hospital extract while containing none of its records, and it measures
how well it did rather than asserting it. Core rule: **real data teaches
parameters; generation never touches a record.** Built at Keck Medicine of USC by one
engineer with an AI pair. Two engines exist — a rules
engine (`synthkit/generate.py`, the one that ships) and an experimental neural
one (`scripts/latent_challenger.py`, used as a measuring stick).

## Numbers and constants that matter

Verified by reading the file on 2026-12-17.

| what | value | lives in |
|---|---|---|
| privacy floor (counts **patients**, never rows) | `k = 10` default | `synthkit/blueprint.py` (param on `build` etc.) |
| gate: relationships keeping direction | `DIRECTION_MIN = 0.939` | `synthkit/gate.py:28` |
| gate: relationships staying close | `CLOSE_MIN = 0.879` | `synthkit/gate.py:29` |
| categorical levels kept | `MAX_LEVELS_KEPT = 60` | `synthkit/blueprint.py:94` |
| set tokens expanded for search | `EXPAND_CAP = 24` | `synthkit/sets.py:91` |
| separator detection share | `SEP_SHARE = 0.30` | `synthkit/sets.py:79` |
| cross-table reach | `VIA_HOPS = 3` | `synthkit/multitable.py:509` |

Generate-time dials, all **off** by default (`synthkit/generate.py`).
Re-read 2026-12-22 — the two line numbers below the joint block had
moved and `JOINT_RESIDUAL` was missing, which is the staleness this
page exists to avoid:
`REARRANGE_COPIED=False` (195), `IMPOSE_CORRELATIONS=False` (209),
`JOINT_RESIDUAL=False` (231), `IMPOSE_BAR=0.2` (274),
`VISIT_RHYTHM=False` (282).
Blueprint dials (`synthkit/blueprint.py`): `EXTRA_KNOTS=0` (90),
`K_SCREEN_KNOTS=True` (178), `TAIL_BAND_KNOTS=0` (339).

The check net: **153 suites, 5,225 checks, ALL GREEN**, measured 2026-12-22 on
Python 3.14 / pandas 3 (`.venv314`). Run it with
`OMP_NUM_THREADS=1 python scripts/run_all_smokes.py`. Off a zipball extract with
no git the count is **12 lower** and that is expected, not a failure.

## Where it stands

Gate on the real 800-patient extract, three seeds, unrepaired (recorded in
`CONVENTIONS.md` around line 2412):

```
seed        close            direction        own-column INVERTED
11       128/151  84.8%    137/151  90.7%       0
37       117/141  83.0%    129/141  91.5%       0
20260731 122/148  82.4%    135/148  91.2%       0
bar               87.9%             93.9%   absolute
```

`INVERTED` is the one criterion treated as a hard stop and it **passes on all
three seeds**. `close` and `direction` both fail; the close gap is 5, 7 and 9
pairs respectively.

## Who is who, and what each owes

- **The operator** — the engineer on this project. Works on the DEVELOPMENT
  MACHINE, which holds no PHI. The real extract lives only on the DATA
  MACHINE, a Windows laptop driven over a bridge called HANDS.
- **Yesha** — manager. Owes: the billing-side data pull for the Prente pilot.
  Has a drafted data request on the data machine's clipboard.
- **Dr. D (Darren)** — the clinician evaluating a DRG/CDI tool against our data.
  Complained the data is too sparse. Owes nothing; will review results.
- **Garen / Prente Health** — the vendor. Their scoping document (13 Nov 2026,
  nine capabilities) is the source of truth for what the pilot tests.
- **Brittney** — AWS/platform. Owes three repo variables so the ECR push can
  run: `AWS_ECR_ROLE_ARN`, `AWS_ECR_REGISTRY`, `AWS_ECR_REPOSITORY`. Also owes
  an SSL cert ticket, which may not be needed (see below).

## In flight on the data machine (2026-12-22)

A paired real arm for `--joint-residual` is running there, launched from
`~/dev/jr_arms.bat` against `phase2_800/tidy_visits.csv` at the tree in
`~/dev/skjr` (a zipball of commit `9c7f09b`, fetched BY SHA and size-verified).
Four arms, sequential, one flag apart:

```
jr_off_s11  jr_on_s11  jr_off_s37  jr_on_s37
```

Each writes `jr_<arm>.log` with an `ARMDONE-HAVEN` marker appended at the end,
and `jr_arms.done` appears when all four finish. **~95 min per arm when the
machine is quiet and about twice that when it is not** — the blueprint build and
generate dominate, not the 16-minute search.

Read a pair with `python armread.py DIR_A DIR_B` (already on the machine; it
spells every number, because digits do not survive that screen). The control
`jr_off_s11` is **confirmed to reproduce `gf_s11` on six figures** — pairs 151,
close 128, direction 140, own-column INVERTED 0, shapes 31/42, surfaces 16/60 —
so the treatment arm is a comparison rather than a second reading.

What decides the flag: `shapes tracked` is what it targets and the criterion the
engine fails worst; `close` is what a rearrangement inside a cycle can take
away; own-column `INVERTED` is the absolute stop. The default stays **off**
unless the range across both seeds is clean — one seed is not a range.

## Open work

**Genuinely outstanding:**

1. **The copied-column family** — 4 of the 5 researcher-facing close misses are
   `procedure_count` / `procedure_quantity`. Leverage is on the **dense count**;
   the copy follows through a monotone rank map. Two of those pairs have **no
   tie ceiling** (parents vary on 81.7% and 96.51% of rows) and are generated at
   **+0.038 and +0.002** against published +0.497 and +0.342.
2. **The presence mask picks the wrong rows** — the source's present rows are
   enriched **4.58×** in the parent's variability (7.41% vs 1.62%); ours are
   enriched **1.01×**, i.e. not at all.
3. **Diagnoses do not persist across visits.** Structural: `lag_parents` is read
   only inside `_apply_numeric`, so set columns get no cross-visit structure at
   all. **Now measured properly** (`synthkit/persistence.py`, reported in every
   run's `fidelity.json` as `token_persistence`), with a COINCIDENCE FLOOR —
   a next visit re-draws from the same vocabulary, so some tokens repeat by
   chance and the raw rate is not readable on its own:

   | column | source excess | generated excess | kept |
   |---|---|---|---|
   | `active_drugs` | **+0.5805** | +0.0636 | 11.0% |
   | `conditions` | **+0.1950** | +0.0051 | **2.6%** |
   | `procedures` | +0.0707 | +0.0104 | 14.7% |
   | `drug_routes` | +0.5218 | +0.1330 | 25.5% |

   The old 25.2%/1.7% were RAW rates; the generated 1.7% turns out to be
   mostly chance (raw 0.0168 against a floor of 0.0117). Read it on any past
   run with `scripts/persistence_check.py SRC RUNDIR` — no fit needed.
   **`active_drugs` is the biggest single temporal gap on the file.**

   **The mechanism is now BUILT, OFF, behind `--token-carry`** — a token the
   patient held last visit is offered to this one at the published excess,
   through the forcing tier's own `owed` set, so it takes the broad-token cap
   and the displacement rule unchanged. **The dial off is byte-identical to
   HEAD** (same digest from a detached worktree). It is a **TRADE** and all
   three costs are measured on a fixture planting a carry of 0.4512 excess
   and a routed child at +0.781:

   | arm | carry excess | routed child | worst share drift |
   |---|---|---|---|
   | dial off | +0.0011 | +0.7870 | 0.0186 |
   | ON, rearrangement global | −0.0081 | +0.7624 | — |
   | ON, confined within the patient | +0.1496 | +0.3541 | 0.0564 |
   | **ON, whole patient BLOCKS** (shipped) | **+0.3158** | +0.1839 | 0.0564 |
   | ON, no rearrangement | +0.3134 | +0.0003 | — |

   Confinement was shipped first and is the WRONG restriction: against a
   **patient-level** driver it serves the token relationship at −0.0343, which
   is exactly what not rearranging serves it at, so it paid the whole cost for
   half the carry. Blocks move a patient's whole sequence of sets onto another
   patient's rows in order, so every consecutive pair survives — **+0.3158
   against the +0.3134 no rearrangement achieves**, at the same share cost, with
   mean set size and empty share unmoved.

   `_informative_sets` rearranges which ROW holds which set after the draw, so
   a global permutation does not weaken the carry — it **erases** it. Confining
   that pass to the patient is what lets any of it survive, and it spends
   token-relationship fidelity to do so. The share cost is a third thing: an
   ACUTE token that never recurs is offered as often as a chronic one, and the
   weight solve seeing the carry halves that (0.0923 → 0.0564) without removing
   it — 0.0564 is over this project's own 0.05 bar. **Every number here is a
   fixture whose trigger is purely row-level, the worst case for a
   patient-confined permutation; the paired real arm decides the dial.**
4. **`--lags` was never switched on for the deliverable** — and it is NOT the
   free improvement this line used to call it. Read off `jr_off_s11`'s own
   fidelity: of the 7 cross-lag entries the source carries, the engine
   reproduces 1, and **all six misses are DIAGONAL** — own-column course, which
   `dynamics` already grades. The five OFF-diagonal misses are the engine
   **inventing** a coupling the source does not have (+0.018 to +0.048 source
   against +0.229 to +0.361 generated), every one onto a set-token indicator.
   `--lags` helps a coupling be FOUND; finding more is not the fix for
   inventing. It also changes the FIT, so its arm moves every denominator and
   is not the clean one-flag-apart shape the generate-time flags get.
5. **DRG answer-key coherence** — if billing data arrives, the synthetic DRG must
   match the diagnoses on its own row or the pilot measures us, not the vendor.
   **The check is BUILT** (`synthkit/coherence.py`, driven by
   `scripts/answer_key_check.py SRC GEN --pair LABEL=CODE`): it reports the share
   of released rows whose (label, code) pairing occurs in the SOURCE at all.
   Measured 100.0% against 22.5% on two fixtures with the SAME MARGINALS, so it
   separates a coherent key from an independently drawn one by 77 points where
   every per-column measure reads them as identical. Reported, never gated, and
   a FLOOR on a grouper rather than a substitute. What remains is running it on
   the first real file, which needs the billing pull.

**Closed, do not re-attempt without new evidence:** rearrangement routes to the
set-token pairs. Both `--impose-correlations` (column permutation) and the
via-sets route are **measured harmful on the real extract**. The close bar is not
reachable by rearrangement; the work is in the draw. Two independent routes agree.

## Driving the data machine

`docs/HANDS.md` is the operating guide for the bridge — the command
surface, the verified text-transfer recipe, what each refusal means, and
the stop conditions. Read it before touching that machine. The hard-won
detail behind it is in `CONVENTIONS.md` under **"Talking to the data
machine"** (around line 18,514), and `scripts/send_clip.py` encodes the
clipboard traps as functions with checks.

Two things that cost real time this week and are easy to repeat: never use
`hands run --no-clear` for anything that types (it suppresses the focus
guard's clearest report, and has put text into an open document), and
never read a number off that screen — digits do not survive OCR, so have
the machine spell them or compare digests machine-side.

## A note on CLAUDE.md <!-- noqa: bundle-scan -->

`CLAUDE.md` is **git-ignored** — it is loaded at session start on <!-- noqa: bundle-scan -->
this machine but does **not** travel to a clone or to the team bundle. HANDOFF.md
does travel. If a session elsewhere lacks it, HANDOFF.md is the entry <!-- noqa: bundle-scan -->
point and should be read first.

## Rules specific to this project

- **k counts patients, never rows.** One person seen 200 times must not set a
  published bound alone.
- **No published number may be an individual's value.** Bounds are the mean of
  the k most extreme patients.
- **Never state a number as measured unless you ran it.** `CONVENTIONS.md` is the
  lab notebook; it is long (23,000 lines) and newest-first.
- **A new check must be watched failing before it is trusted.** Mutate the code,
  see red, restore, see green.
- **Fidelity changes need a paired real arm** — same source, same seed, one flag
  apart — before any default changes.
- Commit messages must not name the assistant (`smoke_no_personal` enforces it).
- The staging repo's owner handle and any 12-digit AWS account ID are banned
  from tracked files. `smoke_no_personal` holds the patterns; do not repeat
  them in prose, which is how this rule gets broken.

## Things learned the hard way

- **Five fidelity features have been built, passed their fixtures, and been
  refuted by the real extract.** Fixture evidence is not sufficient for a default.
- **A crashed suite emits no `FAIL:` line.** Judge a run by the success marker
  (`All N checks passed.`), never by the absence of failures.
- **A check can be satisfied by its own explanatory comment.** Strip comments
  before matching.
- **The data machine's screen is read by OCR and digits do not survive it** — zero
  reads as 6, 8 or @. Have the machine spell anything that decides something, and
  compare digests machine-side rather than reading them.
- **Grep for `HANDS refused` before slicing bridge output**, or refusals vanish.
- **One driver at a time on the data machine**, and never a global window key — the
  machine is shared.
