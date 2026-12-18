# Sprint plan: 2026-10-08 to 2026-10-22

## 2026-12-17 - proposed items for the next sprint

Grounded in what the last sprint established: rearrangement is
exhausted. Two independent routes to the set-token pairs are both
measured harmful, and the curve trace independently puts 158 of
164 curve misses inside the DRAW. So these aim at the draw.

**1. Carry the dense count column's relationships - 5 Sp.**
Four of the five researcher-facing close misses are the
procedure_count / procedure_quantity family. The leverage is on
the DENSE column; the copy follows through a monotone rank map.
Two of those pairs have NO tie ceiling - their parents vary on
81.70% and 96.51% of rows - and are generated at +0.038 and
+0.002 against published +0.497 and +0.342.

**2. Presence mask selects parent-varying rows - 3 Sp.**
The source's present rows are enriched 4.58x in the parent's own
variability (7.41% against 1.62%); ours are enriched 1.01x. A
mask reproducing that enrichment interpolates to about +0.43
against a +0.459 ask, which is inside the bar. NOTE this is a
THIRD mechanism: --copy-presence-model and the child-residual
solve are both already refuted, so select on the PARENT.

**3. `--lags` paired real arm - 1 Sp.**
The flag works (89% of source on a fixture) and was never
switched on for the deliverable. An arm rather than a flip
because it may cost close or shapes.

**4. Diagnosis persistence across visits - 3 Sp, HIGHER RISK.**
Source 25.2% of diagnoses recur at the next visit; generated
1.7%. Competes with `_informative_sets` for the same permutation,
which is the shape four earlier token tiers came out near
zero-sum on. Even odds it survives its arm, on the record.

**5. Answer-key coherence check - 2 Sp, build BEFORE the data.**
If billing fields arrive, the synthetic DRG must be right for the
diagnoses on its own row, or the vendor's grouper disagrees with
our key and the pilot measures US. Checkable without a grouper:
does each generated row's (DRG, principal diagnosis) pairing
occur in the source at all?

**6. Deliver the Prente dataset - 3 Sp.** **7. Finish the AWS
deployment - 2 Sp.** Both externally committed and both NEW TO
THE BOARD on purpose: about half of the last sprint was work of
this kind and none of it was visible, which is part of why the
planned points read as mostly unfinished.

**Process note.** Two items last sprint were sized as "build X"
and became "establish whether X is possible". Both returned
negatives worth having. A half-point PRICE THE GAP item in front
of each build item would surface that sooner - the enrichment
read cost one command and redirected a whole chapter, where
--impose-correlations cost a day and a real arm to reach the same
kind of answer.



## 2026-12-11 - `--impose-correlations`: built, and refuted by its paired real arm

The fitted path publishes a joint `correlations` matrix and never
consumed it. `--impose-correlations` imposes it by block
permutation (Iman-Conover on whole patient blocks, so icc is
preserved exactly and every marginal survives). Six fixture arms
took close to full marks and were never worse.

The paired real arm on the 800-patient extract - same seed, same
build, one flag apart, denominator unmoved at 151 pairs - says no:

| criterion | OFF | ON |
|---|---|---|
| pairs related | 151 | 151 |
| close | **128** | **123** |
| INVERTED | 1 | **0** |
| own-column INVERTED | 0 | 0 |
| shapes | 31/42 | 23/42 |
| surfaces | 16/60 | 12/50 |
| dynamics | 40/92 | 39/92 |

The arm reached the mechanism (151 published pairs, 26 missing,
94 columns permuted) and the control reproduces the recorded
128/151 exactly, so the negative is a measurement rather than a
no-op.

Decomposed off the two artifacts: of the 30 pairs it targeted,
**22 are set-token scaffolding and 18 of the 20 immovable ones
are scaffolding** - an indicator is derived from its set, so
permuting it cannot persist. On the 8 plain-column targets the
result is a wash (3 better, 3 worse, 2 unchanged), and it breaks
6 already-close pairs.

**The flag stays OFF with both arms on record.** What survives is
the finding underneath it and one measured gain - the absolute
stop clears without a repair. What is closed is a route: two
independent rearrangement routes to the scaffolding pairs are now
both measured harmful on this extract, which agrees with the
curve trace's own 158-of-164-inside-the-draw reading.



Last sprint delivered the demo with its asks shipped same-day,
the self-contained team bundle with double-click launchers, and
the neural engine's fidelity campaign on the real extract -
close 42.6% -> 80.9% against the 87.9 bar, direction 97.9%
PASS, inversions 10 -> 1, every fix behind a prediction on
record. The enterprise channel is live and verified from a
second clone, and three different verify environments each
caught a real defect, which is the argument for keeping them.
Goal 5's two measured targets were NOT touched (superseded in
priority by the neural path) and goals 7/8 and the multi-table
stretch did not move - carried below with that said plainly.

This sprint is the team actually using the thing, the last
certification blocker, and the close bar.

Each item states its EXIT CRITERION - the sentence that must be
true on 2026-10-22.

## 1. The kit feedback loop (weeks 1-2)

The bundles are distributable as of this week - repo for
networked teammates, zip with launchers for locked-down
machines. The standing rule is the point: anything broken
becomes a check, and the kit gets harder.

EXIT: every reported break is either a new check in the net
(counted: breaks in -> checks added) or a recorded won't-fix
with its reason. A kit session that finds nothing is also a
result - record who tried what. Zero sessions by anyone is the
one failing outcome.

## 2. The output-surface attack at width (week 1)

The last certification blocker before the neural engine's
posture can be written down as decided. The nearest-neighbor
adversary reads 0.500 at 77-column width even when handed the
members VERBATIM - a control that cannot catch a republish
certifies nothing. Distance concentration is the named cause;
the attack must be rebuilt on a surface where a republish is
catchable (per-column match counts, rare-combination hits, or
a learned distinguisher - whatever survives width).

EXIT: an output-surface attack whose republish control FAILS
loudly at real width, and the honest arm's reading recorded -
whichever way it reads. With it, the crowning decision written
with its numbers: what is certified, what is not, both
postures stated.

PROGRESS 2026-10-08: the blindness was a PARSE HOLE, not
geometry - float("nan") passed the `is None` guards and tied
every sparse candidate at infinity; a verbatim republish at
0.500 could never have been concentration, and the
contradiction sat unread. Fixed, watched red, and measured at
the 77-column fixture over 3 seeds: honest output arm
0.495-0.556 with the republish control 1.000 CAUGHT on the
same arm, weights arm 0.544-0.574, worst mean 0.560 PASS. The
duel footer now carries the decided posture.

RESOLVED 2026-10-12: the battery ran on the REAL extract.
Output surface 0.514/0.523/0.551 over three seeds with the
republish control 1.000 CAUGHT on the same arm - certified.
Weights arm 0.366/0.479/0.619, one MARGINAL, recorded as-is;
the network never leaves. Item CLOSED; the crowning posture
stands as written, now on the data of record.

## 3. The close bar - 80.9% against 87.9% (weeks 1-2)

The drift list after the quota build names rare-token pairs
and the parked ring-adjacency family. Next mechanism from the
list, fixture first, prediction on record before the real run
- same discipline that carried 42.6 -> 80.9.

EXIT: either close MET on a real run, or the next mechanism
named with its fixture reproduction and the residual gap
attributed (bound-explained / ring-parked / open), stated on
the gate's own denominator.

PROGRESS 2026-10-12: the re-baseline ran (run_oct12): close
76/94 = 80.9%, direction 97.9% PASS, INVERTED 1 - identical to
the prior build, stable, no regression. quota_landing says
enforcement LANDS at scale (40 adopted, 1 off), so the drift
is not the adopted pairs. The inversion has coordinates:
conditional value corr src -0.306 gen +0.229 on a 0.2%-present
parent with a copied-set-size child - the next fixture is that
exact shape. Still wanted from the run: the Dashboard's
gate-issues drifted list, which names the other 18 pairs.

PROGRESS 2026-10-12 (later): the fixture REPRODUCED the
inversion (two seeds of eight) and the instrument found the
real fault - the 94-row channel decodes to its mean (sd 0.2
against 10.5), so the conditional corr was rank-of-noise.
Fixed with the k-banded sparse grid plus jointly-enforced
k-screened rank couplings (one partner under-covers - the
token-quota lesson). Eight seeds: -0.22..-0.36 against source
-0.34, zero inversions, marginal exact. PREDICTION for the
next real run, on record: the INVERTED 1
(procedure_count <- MAP_invasive) clears, the invasive-family
sparse columns regain their spread, and any close pairs whose
columns are sub-5%-presence numerics move toward source;
close pairs on dense columns are NOT claimed. If INVERTED
clears and close still misses the bar, the next mechanism is
named by the fresh drift list, not by this fix.

PREDICTION FAILED 2026-10-12 (run_oct125), AND THE RUN SAID
WHY: the tier's four partner slots filled with the colinear
pressure family and the procedure_count coupling ranked fifth
- the token-quota cap lesson, re-made. Cap removed, decoy
fixture reproduces the shape (sign 7/8, zero inversions).
REVISED prediction, on record: INVERTED 1 clears on the next
real run; close 76 -> 77 at most from this fix alone; the
rest of the gap belongs to the drift list.

FAILED AGAIN 2026-10-13 (run_oct13), AND THE TELL WAS
SEVENTEEN IDENTICAL DIGITS: the diagnostic byte-matched the
previous run - the enforcement never executed. The
all-partners-present mask emptied on co-measured sparse
siblings; it anchors on the child's rows now, absent partners
contribute their mean, and every reorder prints ran-or-
skipped. Co-measured fixture: sign 8/8, zero inversions.
PREDICTION v3: INVERTED clears AND the run narration shows
"reorder ran for mean_arterial_pressure_invasive" - the
second clause is the guard the first two predictions lacked.

HELD 2026-10-13 (run_oct135): all three clauses. INVERTED
1 -> 0 PASS absolute, the narration line present on every
seed, close 76 -> 77/94 (81.9%), direction 98.9%. The
inversion chapter is CLOSED on the real extract.

THE DRIFT LIST IS READ, AND IT IS ONE FAMILY: zero of 17
pairs are k-rule-explained - all chaseable - and 12+ are
drug<->route cross-set token pairs, six sharing
drug_routes__has__IV Push (ondansetron 0.77->0.24 at the
head). The known residual is the suspect: quota conditioners
come from EARLIER file columns only, and active_drugs
precedes drug_routes, so drug-side tokens cannot adopt route
conditioners - the exact direction 12 pairs point. The bar
needs +6; the IV-Push cluster alone is 6-7. Fix shape: a
second-direction pass over the earlier column once the later
exists (the Jacobi-final-pass pattern), books rebalanced,
Oral sign guard held. Smaller second cluster: two
heart_rate_monitored pairs, temperature_oral <-
condition_count, span_days <- procedure_quantity. Check-it
list: conditions token D89.40 drawn at 2.6%/0.0% beside a
PASS token-shares chip.

THE MECHANISM HAS ITS TRUE NAME (2026-10-13 night): the
IV-Push fixture reproduced the drift at full magnitude on
the first try, and the instrument chain found three layers.
(1) The greedy-by-gain allocator with a hard budget ZEROED
whichever conditioners ran last, and the wipe had deleted
the decoder picks their rows held - a faded pair became a
manufactured negative (diphenhydrAMINE src +0.36 gen -0.14).
Replaced with pro-rata over passes; kept, because it removes
the INVERTED-risk class. (2) Pro-rata then exposed the
shortage as STRUCTURAL: total quota demand exceeds the
token's budget because the generated triggers under-overlap.
(3) Measured root: WITHIN-COLUMN token co-occurrence is lost
- the acute drug cluster reads src +0.10..+0.47, gen +0.35
down to -0.10. The cross-column fades are the symptom. NEXT
BUILD: within-column pair quotas - same detection, the
conditioner being the same column's already-final picks,
enforced by reallocating the implied token's rows, count
exact, Oral sign guard held. The fixture is in hand;
prediction v4 waits until it lands there.

RE-BASELINE 2026-10-14 (run_oct14, build a174681): pro-rata
alone moved close 77 -> 79/94 (84.0%) on the real extract -
plus two pairs - with INVERTED 0 held absolute and direction
98.9%. The fixture's seed-0 worry (strong pairs regressing)
did not transfer; on the real frame the triggers overlap
more than the fixture's, so spreading the budget helped.
Attribution is clean for the next build: the bar is now FOUR
pairs away (79 -> 83 of 94), and the within-column
co-occurrence pass is the named mechanism for them.

BUILT 2026-10-14: same-column conditioners ride the existing
quota machinery - detection allows the column itself as a
conditioner source (Oral broad-token cap retained), and
same-column triggers read a per-iteration SNAPSHOT so
symmetric cluster pairs cannot read each other's in-flight
reallocations (the Gauss-Seidel fault, pre-empted). A second
enforcement pass was measured and REVERTED: symmetric pairs
double-dip and the cluster OVERSHOOTS (+0.20 source becoming
+0.45 generated) - manufactured structure with the other
sign. On the IV-Push fixture, one pass: seed 1 lands five of
six route pairs within 0.10 and seed 0 lands three, with the
cluster partially restored - full joint cluster placement is
the next mechanism IF the real run comes back short. Checks:
same-column detection, sign-and-substance on the generated
cluster, and the stripped-rules mutation watched red.

PREDICTION v4, on record before the run: (guard clause) the
conditional-quota count in the run narration JUMPS - the
same-column adoptions should take it from ~73 well past 100
- and the drift list's IV-Push pairs move toward source.
Claimed: close reaches 82-85 of 94; INVERTED stays 0;
coverage/tokens/EMPTY stay PASS. NOT claimed: the bar
(83/94 = 87.9% needs close to land at the top of that
band); shapes 7/8 and surfaces 0/5 (untouched mechanisms).
If the quota count does NOT jump, the build did not deploy
and nothing else in the run is evidence.

VERDICT 2026-10-14 (run_oct145): MIXED, and the run named the
next mechanism itself. Guard HELD (quotas 73 -> 139-144 per
seed). The denominator moved BY THE BUILD'S OWN SUCCESS -
restored token structure made 13 more pairs measurable (94 ->
107 related, scaffolding 67 -> 80) - so the claimed band was
non-evaluable as written; the honest read: close 79/94
(84.0%) -> 92/107 (86.0%), +13 absolute, ~3 pairs from the
bar. INVERTED 0 held; seed-level inversions lowest ever (7).
BROKEN CLAIM: set token shares 42/42 PASS -> 58/59 FAIL, and
quota_landing 1 off -> 13 of 40 OFF with OVERSHOOTS
(ICD10 I25.10~E11.22 +0.23 -> +0.52, N18.9 +0.53 -> +0.74) -
all conditions-column ICD pairs: on a dense many-token
column the CHAINED same-column conditioners compound, the
two-pass overshoot class re-emerging through chains in one
pass. NEXT: fixture reproducing the chained overshoot;
overshoot-aware enforcement (credit existing co-occurrence
against the target, or break chains at adoption).
PREDICTION v5 guard: the quota_landing off-count returns
toward 1 while close holds its absolute gains.

FIXED 2026-10-14 (same day): the ICD fixture reproduced the
overshoot first try (src +0.18..+0.24 generating +0.37..
+0.65, 6-10 pairs per seed), and the mechanism is precise -
within a pro-rata pass every need was computed from
pass-start state, so overlapping triggers (the comorbid
stratum) double-filled the overlap and P(b|a) landed above
target. Need is computed FRESH at placement time now, scale
kept from pass start: the sequential credit (overshoot fix)
and the pro-rata scale (starvation fix) at once. Chain
drift 0.16-0.21 -> 0.04; overshot pairs 6-10 -> 0-1; the
IV-Push neighbor holds with its two small overshoots gone
and mild honest fade on the hard seed - the correct trade,
since manufactured structure is the worse class. The smoke
check's first fixture measured the WRONG mechanism (small
frames overshoot in the BASE draw with quotas inert -
measured, quotas on == off to the digit) and was
recalibrated to the shape where quotas act, with the
shape-selection measurements in the check's comment.

PREDICTION v5, full statement: (guard) quota_landing "N off
by more than 0.15" returns to <= 3 from 13. Claimed: set
token shares returns to PASS; close holds >= 92 absolute
and 86.0% - any gain is from the healed conditions pairs;
INVERTED stays 0. NOT claimed: the bar itself, shapes,
surfaces. If the guard fails, the landing instrument -
which measures top conditioners only - is the next suspect,
not the enforcement.

v5 FAILED 2026-10-15 (run_oct15): landing 10 off (claimed
<= 3) - but every offender is now a FADE; the overshoots
are gone, and close 88/104 = 84.6% gave back part of the
overshoot-built gains. Honest series: 84.0 -> 86.0 (partly
manufactured) -> 84.6 (honest). INVERTED 0 held, 4th run.

OPTION A BUILT 2026-10-15: JOINT CLUSTER PLACEMENT. Five
measured iterations, each caught by its own instrument:
(1) independent placement within the stratum - the decoder's
scores COMPETE and members partitioned it (drift WORSE,
0.198); (2) pattern-draw designed - k-screened joint
combinations, each standing on >= k patients, drawn as
OBJECTS; (3) byte-identical metrics exposed that NOTHING
re-serialized the column - three builds mutated pick arrays
the file never heard about (the quota loop owns
serialization only for its own columns); (4) p11 exact but
diphenhydrAMINE's share 0.078 -> 0.211: the starved-row
repair reopened closed books, piling argmax mass on one
member - restored by dropping weakest BACKGROUND picks,
patterns never touched; (5) background placed AVOIDING
member rows so co-presence is owned by patterns alone.
FINAL: drug-drug drift 0.014/0.013 (was 0.097 at best),
co-presence and shares exact to 3 decimals, routes
0.094/0.054 (best both-seeds arm), ICD chain 0.010 with
zero over AND zero under. Clustered members are quota
targets NOWHERE - one owner per property. Suite checks
updated to interrogate the cluster tier; 79/79.

PREDICTION v6, on record: (guard, twofold) the run
narration shows "cluster of N in active_drugs" AND "cluster
of N in conditions" lines with "cluster placed" counts, and
quota_landing reads <= 3 off. Claimed: close reaches 90-95
of ~104 (86-91%) - the cluster pairs and their dependent
route pairs carry it; set token shares PASS; INVERTED 0.
The BAR (87.9%) is inside the claimed band and MAY be met -
claimed as possible, not promised. NOT claimed: shapes,
surfaces. If the narration lines are absent, the clusters
did not deploy and nothing else is evidence.

v6 FAILED 2026-10-15 (run_oct155): the guard HELD - every
cluster narration present, token shares healed to 66/66
PASS, INVERTED 0 - and close CRASHED to 74/114 (64.9%),
direction failing (93.0%) for the first time in the
campaign. The narration explained it: union-find chained
the extract's implication edges into GIANT components
("cluster of 56 in active_drugs - 15 patterns clear k -
1.6% of rows" against a column averaging 3.7 tokens), the
k rule published a sliver of their joint, and the tier
wiped every member and rebuilt only that sliver with
background AVOIDING co-occurrence - destroying the
structure it existed to preserve. The fixture's blind
spot: its 6-member cluster's patterns covered ~100% of its
co-presence; coverage share was never a variable until the
extract made it one.

THE COVERAGE GATE (same day): a cluster is adopted only if
its k-cleared patterns cover >= 60% of the source's own
co-presence mass; otherwise REJECTED BY NAME with its
numbers, and the pairwise quotas stand. Measured: the tight
fixture still adopted and landing (dd 0.014); a 20-member
giant fixture rejected ("77 patterns cover 5.7%") with
pairwise behavior intact, no flips; the suite's own weak
route column rejected at 15.2% without harming a check.
80/80.

PREDICTION v7, deliberately modest, on record: (guard) the
run narration shows REJECTED lines for the giant components
(active_drugs, conditions, drug_routes at minimum) while
small tight clusters may adopt. Claimed: close returns to
the 84-86% neighborhood; token shares hold their 66/66
PASS if the small clusters keep it, else return to ~58/59;
direction returns to PASS; INVERTED 0. NOT claimed: the
bar. If v7 holds, the residual gap's attribution is
written: the remaining close drift lives in giant-component
joint structure THE K RULE ITSELF DECLINES TO PUBLISH -
privacy by design, stated with numbers, which is the
sentence this instrument exists to be able to say.

v7 HELD 2026-10-16 (run_oct16, driven end to end over HANDS):
every clause. Giants REJECTED by name - active_drugs 6.6%
coverage, drug_routes 36.0%, two procedures clusters at 59.9
and 55.6 just under the gate - while the 31-member imaging
cluster and the tight triples adopted and placed. close
88/104 = 84.6% (the claimed neighborhood, identical to the
pre-cluster run: destruction fully reversed, adopted clusters
harmless); direction 102/104 = 98.1% PASS recovered; INVERTED
0, fifth consecutive run; token shares 58/59, the stated
alternative branch - the healed token went with the rejected
giant.

ITEM 3 CLOSES ON THE ATTRIBUTION BRANCH, exit satisfied on
the gate's own denominator: the residual close gap (88 -> 92
of 104) is ATTRIBUTED to giant-component joint structure
whose k-cleared patterns cover 6-36% of its own co-presence -
the k rule declining to publish it is privacy by design,
stated with the run's own REJECTED lines as receipts. Shapes
7/8 and surfaces 0/5 remain the ring research item. Future
knobs, recorded not promised: the two procedures clusters sit
just under the 60% coverage gate (a dial-worthy margin), and
TIGHTER cluster edges would split giants into higher-coverage
subclusters. INVERTED 0 standing, direction 98.1%, zero
false findings - the file's posture sentence is earned.

## 4. Governance parity for the neural engine (week 2)

The rules engine has a published auditable contract and dials;
the neural engine has neither, and that gap is on the crowning
list. Scope: the run artifacts state what was learned and
under what bounds (k, visit-count cap, token caps, identity
tiers adopted), readable by the same deck pages - not a new
dial system, a written contract of what this run did.

EXIT: a neural run's artifacts carry the contract statement,
the sign-off page renders it, and one check asserts it cannot
be silently absent.

SHIPPED 2026-10-16: the contract block in provenance.json -
k, blur, denoising sd, split, token cap, and EVERY tier's
count read off the fitted engine itself (size/arithmetic/
near/sparse/quotas, plus cluster adoptions AND rejections
with their coverage numbers), the posture sentence from one
source of truth. The sign-off page renders it as "What this
run did, signed"; a neural run without one reads as a LOUD
finding. Four checks, both branches through the real
renderer, the stripped-contract mutation watched red. The
cluster rejections quoting coverage make the privacy story
concrete: the page now SHOWS the k rule declining to publish
a joint, by name. PREDICTION v8 (the contract's run of
record, on record): guard - provenance carries the contract
with rejections matching the narration; claimed - signoff
renders it and the gate holds within seed noise (close
84-86%, direction PASS, INVERTED 0); NOT claimed - any
fidelity movement: a record that moves numbers is not a
record.

v8 HELD 2026-10-19 (run_oct19, driven over HANDS): every
clause. The contract rides provenance with four cluster
rejections matching the narration in count and coverage;
the sign-off page built from the run carries "What this
run did, signed", the rejections by name, and the posture
verbatim; and the gate is IDENTICAL to run_oct16 to the
digit - direction 102/104, close 88/104, INVERTED 0 for
the SIXTH consecutive run. The record moved nothing, which
was the point. ITEM 4 COMPLETE with its run of record.

SPRINT CLOSE-OUT, three days early: all four committed
items done - the width attack certified, the close bar
closed on the attribution branch with receipts, the kit
loop live (first tester through, first finding logged:
the Describe station must say the LLM is optional for
everything else), and the governance contract shipped and
verified on the real extract. Goals 7/8 carry to next
sprint as planned pulls.

BUNDLE AUDIT 2026-10-19, before the second tester: static
read of every teammate-facing file plus a LIVE first-teammate
rehearsal of the actual zip on the data machine, twice. Two
findings, both fixed and verified in-artifact: the launcher
only knew `python` (machines carrying only the `py` launcher
were told Python was missing - fallback added, refusal names
both), and START_HERE predated the launcher (told an
already-installed double-click user to pip install again,
with Unix-style paths in a Windows-only bundle - launcher-
aware preamble, Windows-first commands). Final artifact:
scan CLEAN, new launcher verified inside the zip by grep,
both ABI wheel sets, and a cold-folder double-click reaching
a live bench in 150 seconds on the hospital's own laptop.

## 5. Goal 8 - a challenger worth the name (carried, week 2)

Unmoved last sprint. Build the gradient-boosted challenger
with a feature-engineering pass, structurally blinded, in the
vendor seat of the existing exams.

EXIT: on the clinic exam and the real-shaped exam, the card
shows floor / challenger / ceiling with the measured share of
the gap closed. Goal 8 re-scored on the number.

## 6. Goal 7 - a real vendor in the seat (carried, scheduling)

The backend deep-dive puts the team in front of the code; the
exam seat takes any `package.module:function`, and a
teammate's kit-built solver counts.

EXIT: one showdown where the vendor seat is not ours, or a
named commitment with a date.

## 7. Goal 5 residuals (carried, explicitly deprioritized)

(a) The small-cohort token solve (rules engine, flat-vocabulary
shape, constant ~1/3 multiplier) and (b) the
inversion-fragility correlation. Both stand exactly as
recorded; both matter less while the neural path leads. Touch
only if an item above closes early.

EXIT: moved or re-parked with this paragraph updated either way.

## Small debts carried in

- ~~The bench reads 11/13 against a recorded 12/13 - still
  unattributed.~~ ATTRIBUTED 2026-11-06 by a seed sweep: 11,
  12, 11, 11, 11 over seeds 0-4. The only moving kind is
  `heterogeneous`, which sits at discovery's INCLUSION
  THRESHOLD - its measured source strength ran 0.182 / 0.247 /
  0.234 / 0.230 / 0.184 and it was found only at 0.247, so a
  miss at 0.234 and a find at 0.247 are the same effect either
  side of the cut. **Not a regression; the recorded 12/13 was
  the lucky seed of five.** The bench now prints the RANGE with
  the kind named, from the recorded sweep rather than from a
  typed number, and `smoke_bench` asserts the arithmetic.
  (`lagged-cross-column` misses on every seed because it needs
  `--lags`, which exists - a permanent miss, not a fragile
  one.)
- ~~`discover.py` SettingWithCopyWarning spam on pandas 2.x -
  cosmetic, gone on the 3.13/3.14 lanes, fix at leisure.~~
  GONE 2026-11-06, and MEASURED rather than assumed: zero
  occurrences in a full net run on the 3.10 / pandas 2.3 lane,
  and zero warnings of any kind from a direct `discover()` call
  there with `simplefilter("always")`. The debt was overtaken by
  intervening work. Re-measure a recorded open item before
  working on it - that is twice tonight (the presence/count
  defect did not reproduce either).
- The enterprise repo maintenance rule is now written in the
  RUNBOX (push only when a pull brought something the team
  repo should have) - keep it true.

## Not this sprint, said out loud

~~The ring-adjacency ceiling and free-text PHI stay parked - one
is the genuine research unknown, the other is a governance
gate.~~ **The ring ceiling was REFUTED on 2026-11-07 (RING-1):
it does not exist, so there is no research unknown to park. The
free-text PHI ENGINEERING landed on 2026-11-06 (PHI-7); the
governance decision is what stays parked, and that part was
always correct.** The multi-table intake (goal 1) drops OFF the
stretch list this sprint rather than pretending a third time; it
comes back when an item above frees a week.


# Sprint plan: 2026-10-20 to 2026-11-04 (task-force sprint)

Set by the 2026-10-20 compliance meeting: the concern is not
privacy (handled, certified) but VALUE EXTRACTION - a vendor
training on the patterns a high-fidelity release carries. The
ask: versions of the 100-case cohort at different fidelity
settings, guidance compliance can read, and the kit through
the AI task force on Nov 4.

## 1. Release dials for the neural path (week 1)

(a) global pattern-strength dial 0..1 - how much learned
relationship structure survives a SHARED file; (b) named-
pattern suppression - "this relationship must not exist",
actively randomized, not merely weakened; (c) poison hooks
built dark (plant with adversarial intent - machinery
exists), shipped only if compliance asks. EVERY dial lands
in the governance contract as requested-vs-achieved - the
--time-col lesson applied from day one, because a dial a
compliance officer cannot verify on the sign-off page is a
knob, not a control.

EXIT: on a fixture, close/direction degrade MONOTONICALLY
with the dial and a named pair measures |r| < 0.05 when
suppressed, both printed requested-vs-achieved; the contract
carries settings; checks fail-first.

## 2. The versions deliverable (week 1-2)

The Yesha cohort generated at full / damped / suppressed,
each with dashboard + signed contract, side by side - the
compliance conversation's exhibit and the task-force demo.
Dates planted by declaration once the range arrives.

EXIT: three run directories + one page comparing them in
compliance-readable words.

DELIVERED 2026-10-20 (v1, v2 on the REAL Yesha cohort over
HANDS): yesha_v1_full (strength 1.0, full fidelity, gate
close 72.3% - a 100-patient cohort, 12 columns too sparse to
clear k, which IS the measured 'how much data' answer) and
yesha_v2_damped (strength 0.5 requested, measured 0.712x
achieved - relationships diluted ~29%, marginals exact,
recorded in v2's own signed contract). The dial PROVED
itself on real data, requested-and-achieved on the page. v3
suppression waits on compliance naming the pattern. Two real
intake defects found and fixed en route (the date-stripped
drug join; an all-blank categorical column crashing the
draw) - the first external cohort exercising paths no
fixture reached.

## 3. Task force packet (by Nov 4)

Intake doc (Michelle), AI-components disclosure (configurable
to zero AI; measure route uses none), testing-framework story
(the answer-key methodology: clinic kit + the 100-case
cohort), the transparency tour (sign-off, contract, gate,
dashboard). Echo's approach as the template (Patrick/Hari).

EXIT: packet submitted before Nov 4; dry-run of the demo done
on the bench.

## Explicitly out of scope, said in the meeting

Structured free-text generation - named as the next step
AFTER task force, not presented as current capability.


## Beyond-sprint: dynamics is a MEASURED gate line now (2026-10-20)

The single largest disclaimer in the project - "a patient's
course over time is not modeled" - was prose on the sign-off
page and never a number. The MEASUREMENT already existed
(synthkit.dynamics: within-patient lag-1 and stickiness,
time-ordered, with the recorded uncentered-estimator fix) and
the RULES engine applied it; nothing had ever COMPARED source
vs generated, so the loss was ungraded.

BUILT: a `dynamics tracked` gate criterion. compare() now
grades within-patient structure source-vs-generated, counted
only on columns where the source HAS a course to lose and only
when there are repeat visits; it feeds the gate conditionally
(silent on cross-sectional data, never a fail on absence), with
guidance in both EXPLAIN and NEXT_STEPS. Fail-first on a
planted-persistence fixture: the criterion FIRES (2 compared),
a faithful generation TRACKS (1/2), a within-patient SHUFFLE
(marginals identical, order destroyed) scores LOWER (0/2) -
seeing exactly what per-row fidelity is blind to - and
cross-sectional data stays silent. 50/50 dynamics, 107/107
fidelity, 167/167 gui.

WHAT THIS UNLOCKS: the two engines are comparable on dynamics
for the first time (the duel was blind to it); the neural
engine's dynamics loss is now a number on its own sign-off
page, not a disclaimer; Yesha's cohort gets a trajectory-
fidelity score; and this is the measurement that MUST exist
before dynamics can be built INTO the neural path - the next
real capability, now with a ruler waiting for it.


## The release-dial family is COMPLETE (2026-10-21)

Four value-control dials, each requested-vs-achieved on the
sign-off page, built for the compliance conversation about
vendor value extraction. v1/v2 were two points on ONE axis;
these are four distinct axes covering the possibility space.

- STRENGTH (--release-strength 0..1): weaken ALL learned
  relationships uniformly; marginals exact. v2 = 0.5, measured
  0.712x on Yesha's data.
- SUPPRESS (--suppress A~B): remove a NAMED relationship
  entirely (-> 0). For compliance's specific asks.
- SUPPRESS-TOP (--suppress-top K): the MINIMUM-SHAREABLE
  control - auto-detect the K strongest pairs and remove
  exactly those, keeping the clinically-ordinary ones.
  Compliance need not name a pattern it has never seen; the
  tool names them by strength. Measured: a crown jewel (0.978)
  removed to -0.008 while a textbook pair (0.748) survived.
- POISON (--poison A~B=RHO): force a relationship to a chosen,
  possibly FALSE value - invert +0.7 to -0.8, or plant one
  that is not real. A vendor trains on the lie; it stays a
  gradeable TEST because the true and planted values are both
  recorded (we hold the answer key). Measured: a true +0.82
  forced to -0.81, the column's own distribution intact.

ALL run LAST, after the identity tiers (which would otherwise
re-impose a near-identical suppressed/poisoned pair - the same
"tiers re-impose" property the global dial handles by stating
its residual as honest arithmetic). Fail-first across the
family, 92/92 smoke_latent. The three-version menu for
compliance (v1 max value / v2 blurred / v3 minimum-shareable)
plus poison-on-demand is the full control surface, every
setting proving itself on the page.


## The latent space is a station in the bench (2026-10-21)

The 3D view the operator asked for - every point a patient-row
in the autoencoder's compressed feature space, original against
synthetic - is now a bench station, not only a shareable
artifact. One code path (`latent_viz.build_from_run`) emits a
self-contained WebGL page; the CLI writes it to a file and the
Latent Space station drops the identical HTML into a sandboxed
iframe, so the interactive view and the artifact cannot drift -
the same rule the deck has had since it became a station.

- FOUR metrics per point, any assignable to x / y / z / color
  from the page's own dropdowns: centroid distance (k-means),
  nearest-neighbour distance, reconstruction error, and
  original<->synthetic distance. Green-yellow-red on whichever
  metric drives the color; three labelled axis arrows name what
  each axis currently shows. Group toggles (original / synthetic)
  and click-to-pick a point. No libraries, no CDN - hand-written
  WebGL, which the artifact CSP requires and the bench inherits.
- It reads the run's own `generated.csv` and the source CSV,
  re-encodes both through the trained weights, and colours the
  cloud by the chosen metric. It is a COMPARISON tool: the two
  groups sitting in one space is the fidelity claim made visible.

### Two kit-friction fixes Jason surfaced, folded in

- A FOLDER given where a FILE was expected now names the CSVs it
  found instead of a bare "No file at ...". `_src_problem` in the
  bench and a dir guard in the neural CLI's `_read_source` - a
  teammate who points the tool at their data folder gets told
  which file to pick, not a stack trace.
- Python-install wording in the bundle's launcher and INSTALL.md
  points at python.org/downloads with "Add python.exe to PATH"
  and the no-admin "Install for me only" choice, and says plainly
  NOT to use the Microsoft Store shortcut - it does not land on
  PATH, which is exactly the hole Jason fell in.


## The showcase slide is a repo capability (2026-10-21)

Yesha's call: the team is strong at building and weak at
marketing; lead with something sexy, show input -> output ->
impact, skip the details for the ten-second walk-around. The
answer is a SLIDE that lives in the repo, not a one-off export.

`scripts/showcase.py` builds one premium, self-contained page
from a neural run directory - the same ONE-CODE-PATH rule the
deck has: the CLI writes it, a bench iframe can serve the same
string, so the slide and the report cannot disagree.

- The hero spins the latent space - real and synthetic patients
  in the autoencoder's own compressed view, which land on top of
  each other because the synthetic data carries the same
  structure. It is a hand-written WebGL point cloud with the
  PCA-whitened coordinates BAKED in at build time: ~190 KB, a few
  thousand points, no library, no CDN, no multi-megabyte GIF in
  git. Auto-spins, drag to spin, one button toggles real-vs-
  synthetic <-> fidelity (green dense core = reproduced, red
  sparse edge = rare, protected).
- Below the fold, the SAME performance plots the deck draws -
  fidelity_deck's own hist_svg and heatmap_pair, recoloured for
  the dark ground and rendered static - plus the gate scorecard
  from synthkit.gate. The correlation heatmap keeps its `hm`
  class so the deck's own CSS shows original-left / synthetic-
  right with clean titles; stripping it garbled the two titles
  into one frame, which a check now guards.
- Self-contained is a CHECK, not a hope: the page must reach no
  external host (the CSP an artifact runs under, and a bench
  iframe, both forbid it). Fail-first: breaking the heatmap CSS
  and injecting an external link each turn the right check red.
  `smoke_showcase.py` builds the page from a tiny fast fixture
  through the real LatentGen path and asserts the cloud bakes
  3-D points, the plots render, the scorecard is conditional on
  a fidelity.json, and the PCA dim guard renders a 3-coordinate
  cloud even when the latent space is thinner than three.

## What landed overnight 2026-11-06 — ten commits, all green

Three sprint items closed, two goals moved, and two ideas
refuted by measurement before any code changed. Every number
below is measured; the data machine confirmed ALL GREEN twice,
with the dev/data delta reading exactly TWELVE both times.

**MT-2 — the joint cross-table solve.** MT-1 enforced one
coupling per link, the strongest. Paired on one fixture at one
seed, two children riding the same parent, only the coupling set
differing: total error **0.171 → 0.029**, and the second column
is the whole of it (enforcing one left `lab_b` at +0.738 against
its source +0.883).

But a single foreign key is one choice per row, so the
correlations a link can carry have **RANK ONE**. Two children on
DIFFERENT parents is a rank-two target and no assignment
produces it — the first cut fitted rank one anyway and landed
one pair at +0.994 against a target +0.914 while losing the
other entirely. Worse than what it replaced. So unreachable is
now a VERDICT: `carried` says in advance how much of a target
one assignment can hold, and below the bar the solve enforces
the strongest and NAMES what cannot come with it.

**MT-7 — the assignment overshot every weak coupling, in
shipped code.** Found by asking what MT-6 does on a REALISTIC
shape rather than the strong one that justified it. The
assignment jitters the child's ranks and takes the scale whose
achieved correlation is closest to the target, so the reachable
correlations are exactly what its search grid produces — and the
joint path's grid stopped at a scale of 4.0, a floor of about
+0.40. Measured with the destroyed-coupling arm beside every
reading:

    source    assigned   (destroyed +0.0137 throughout)
    +0.1155   +0.4055
    +0.1426   +0.4055
    +0.2327   +0.4053
    +0.3678   +0.4046

About +0.405 WHATEVER the source was. An overshoot is the half
this project calls worse than a fade, and the real OMOP read on
this record puts that extract's surviving cross-table pairs
"near the 0.1 floor" — exactly the band the grid could not
reach. The report was honest about the NUMBER; nothing said the
target had never been reachable. Fixed with the engine's own
instrument: draw the noise ONCE so the achieved correlation is
strictly monotone in the scale, then search on the measured
result — a bisection where there is one target and a ternary
search where there are several, since all entries scale together
and the squared error is then a quadratic. After: +0.1155,
+0.1427, +0.2324, +0.3687 — within 0.001 of source throughout,
with the strong diagonal case improved too. Three red on the
mutation back to a top scale of 4.0.

**MT-6 — the rank-one ceiling is the ASSIGNMENT's, not the
link's.** MT-2 named the ceiling and refused the targets it
cannot reach, and Goal 1/M3 carried the other half beside it: a
child's VALUES are never re-drawn from its parent, only which
parent it points at. Those are two statements about different
things. Attaching a child row is one choice per row, but once it
is attached the parent's column is ON its row — which MT-3
already materialises — so each child COLUMN can be permuted
against it independently and k columns give k degrees of freedom.
Measured on the diagonal shape MT-2 refuses, targets +0.8229 and
+0.8026:

    arm                  va~pa     vb~pb     va~vb
    source              +0.8229   +0.8026   +0.2348
    assignment only     +0.8229   -0.0245   +0.0190
    values coupled      +0.8264   +0.8043   +0.2268

The pair named unreachable lands, and the within-child
correlation is RECOVERED rather than merely spared, because it
joins the same solve as a held partner. (These are the POST-MT-7
numbers: the fix above made the assignment land its target
exactly, so the first reading of this table — `+0.8302 /
+0.0157` assigned — describes a build that no longer exists. The
conclusion is sharper for it.) It lands the published
rho rather than +1.000 — sorting straight onto the parent's rank
reads +1.0000 against a source +0.8229, which manufactures a
relationship. The joint solve is now ONE module both the
inversion repair and this pass call, extracted BYTE-IDENTICALLY
on three arms of a real repair. And a child column's couplings
must share ONE solve: grouping per parent column re-ranked the
same column once per coupling and each pass threw away the last,
which the WRITTEN-FILE check caught at +0.983 → **+0.0047** on a
400-parent fixture that a 500-parent one could not reach.
`--couple-values`, OFF by default — no real multi-table arm has
measured it, and the real OMOP read says that extract's
cross-table structure is weak once identifiers are screened out.

**MT-3 — two hops, which were never searched for.**
`cross_couplings` iterates the links, so it only compared a
child against its DIRECT parent. A lab value riding the
PERSON's age spans two links: source +0.976, generated
**−0.000**, with the run reporting "0 cross-table coupling(s)" —
absent, not weakened. Fixed with no new solver, because once a
visit is attached to a person that visit ROW carries the
person's age: the inherited columns are materialised onto the
parent frame and a two-hop coupling becomes an ordinary one on a
`__via__` column. Now **+0.981**, with `--no-couple` still
reading −0.000. (Three or more hops were named unmeasured here
and are not: MT-4 measured them and MT-5 carried four hops at
93% of source, with the bound reading `depth <= hops + 1`.)

**`synthkit relate` — and the fault underneath it.** After
improving the joint solve I asked what calls it: **nothing**.
`detect`, `cross_couplings` and `assign_keys` were reachable
only from Python and invoked by nothing but their own suite, and
`synthkit schema` reported a schema it could not act on. The
capability-wired-to-nothing fault at its largest, and the check
that finds it is one grep for callers outside the suite.
`relate` reads several tables, detects keys from the VALUES,
measures and enforces the couplings, and writes the set with
BOTH integrity readings. `--no-couple` ships as the named
control arm.

**PHI-4 / PHI-5 — Safe Harbor coverage, and what it does not
reach.** ZIP detection (three tells: ZIP+4, a preserved leading
zero, or the header), generalised to three digits WITH the
seventeen sparse areas sent to 000 — the half of the rule a
plain truncation skips. Web and IP addresses, which were missing
outright. City and county, header-driven and saying so. And
`scrub --inventory`: all **18 categories** with a status and a
note each — 8 covered, 6 partial, **2 NOT COVERED**, 2
not-in-a-table — because a detector that finds nothing reads as
a clean bill of health and is not one.

Verified on the real 55,428-row extract: **zero false
positives** from any new detector, with `gender` / `race` /
`ethnicity` confirmed clear. That is the exact mistake the FIRST
name detector made on this same file, where `apply` would have
dropped three covariates.

**REC-1 — receipts.** Goal 3's PLANNED item. The evidence
existed but was SPREAD across three artifacts, two of them
prose, so auditing ONE pattern meant holding all three in your
head. `synthkit receipts RUNDIR` assembles one receipt per
claim, **recomputing nothing** (asserted to the digit), each
with a LIMITS section: association not causation, one cohort, a
weak skill called weak, seed-fragile attribution named, and —
sharpest — a claim whose child is a search column saying it
cannot be checked in the output at all.

First real read on `run_deliverable`: **88 claims, 64 of them on
columns the operator never receives.** Nearly three quarters.
The project knew that qualitatively; it is countable now.

**Two ideas refuted before any code changed.** The close
criterion judges the scaffolding-inclusive total while
`pairs_own_close` existed in a note, so switching it to the
operator's columns looked like a route to Goal 5's named item.
Measured first: close reads 87.6% over all pairs and **85.2%
over the operator's own columns** — the scaffolding is
FLATTERING the total, not dragging it down, because a 0/1 token
indicator tied to its own set survives better than a clinical
column. The change would not have cleared the bar and would
have been the move-the-denominator mistake. The criterion still
judges the total; the stricter number is now PRINTED beside it,
which was a real reporting defect (the breakdown was on
`direction kept` and not on the criterion that FAILS).

And the recorded presence/count defect does not reproduce —
0.826 source against 0.814 generated where it was 79.6 against
97.3. The set rewrite fixed it incidentally. Re-measure a
recorded open item before working on it.

**One real fidelity fix.** A published coverage was being
overwritten by the size identity: the identity is DETECTED on
both-present rows and was ENFORCED wherever the SET is present,
and a set column cannot be missing at all, so the copy ran on
every row. `procedure_count` came back present on 100% against
a published 0.9375 — coverage delta **+0.0625 → −0.0100**,
FAIL to PASS, with the identity still holding on 100% of
both-present rows and the output BIT-IDENTICAL where the
partner has no missingness.

**And the page claiming completeness had no checks on it.**
`goals_scorecard.md` contradicted itself within the session —
headings at 90, summary list at 86 — and that shipped.
`smoke_scorecard` now asserts the headings EQUAL the list, the
overall is their mean, and every goal under 100% names what
remains. Its first mutation is literally the inconsistency that
got committed.

**Goals: 90, 84, 90, 95, 90, 100, 92, 90 — overall ~91.4%**,
from ~86.5% at the start of the session. 96 suites, 3054 checks.

**Carried, unchanged, and genuinely open:** ~~free-text PHI (the
M6 governance decision, not engineering); vehicle and device
serial numbers, which have no distinctive shape and are NAMED as
uncovered; the ring-adjacency ceiling; the unrepaired engine
reaching the close bar on its own; three-or-more-hop
couplings.~~

**RE-MEASURED 2026-12-07 and THREE OF THE FIVE WERE ALREADY
CLOSED.** A board that lists a finished item as open sends the
next person at work that is done, which is the same cost as a
stale number. Checked against the record rather than from
memory:

| item | status |
| --- | --- |
| free-text PHI | the ENGINEERING landed (PHI-7): the scan runs over the TOKENS, counts by kind, quotes nothing it finds, and carries a `review` remedy with exit 3. The GOVERNANCE decision is what remains, and that was always the honest half |
| vehicle (12) and device (13) serials | **CLOSED** (PHI-6). "No distinctive shape" was my own sentence and it was wrong: a VIN carries a check digit at position nine, and a device UDI's production identifiers are distinguishable from its device identifier. Every Safe Harbor category is now at least partially reached |
| the ring-adjacency ceiling | **REFUTED** (RING-1). Swept across skill over eight seeds the sweeps deliver the skill they were GIVEN to within about 0.02, with no cap anywhere — 0.97 → 0.949, 0.99 → 0.980. The 0.78 that looked like a ceiling was the fixture's own hardcoded skill |
| three-or-more-hop couplings | **DONE** (MT-4): `with_inherited` recurses and reaches a great-grandparent, bounded at three with a visited-set guard. ~~FOUR or more is still unmeasured~~ — **also measured, by MT-5**: four hops lands at 93% of source (+0.607 against +0.654, control −0.005) with only the direct couplings enforced, because each link's own enforcement composes. ~~What genuinely remains is four hops on a shape where composition CANNOT happen~~ — **built and measured the same evening, and that does not remain either.** Detection succeeds exactly when `depth <= hops + 1`, because `with_inherited` is called on the PARENT side and a bound of three spans four links. The shipped bound covers four hops; the first uncovered depth is **five**. ~~What is measured there is REACH, not how well a coupling lands at depth~~ — **CARRIAGE is measured now too (2026-12-07), with the coupling-destroyed arm beside every reading**: on the no-composition shape, depth 5 at the shipped bound 3 is **LOST rather than weakened** (ZERO couplings, −0.0138, against a destroyed arm at +0.0045), and bound 4 **CARRIES** it at **+0.9263** against a source +0.8940. The earlier "bound 4 carries depth 5" was inferred from detection counts; it is now measured through `assign_keys` and the joined-up correlation. Raising the bound costs **13% at depth 5 and nothing at depths 3–4** — it only binds where the chain is deep enough — and is inert on a shallow schema (the same two couplings at bounds 3/4/5 on a star that HAS one). The default stays at three because this is one fixture shape; the checks pin the LAW (`a bound of N carries depth N+1 and loses N+2`) rather than the bound's value, so raising it cannot turn a check red for being an improvement |
| the close bar's five researcher-facing misses | **NAMED AND ONE MECHANISM MEASURED 2026-12-08.** All five on seed 11: `body_mass_index_measured <- race` (+0.291 → +0.068), `procedure_count <- MAP_invasive` (−0.306 → +0.034), `procedure_count <- condition_count` (+0.267 → +0.057), `procedure_quantity <- span_days` (+0.459 → −0.003), `procedure_quantity <- active_drug_count` (+0.497 → +0.035) — cross-checked against the run's own `pairs_own` minus `pairs_own_close`, which is five. The detail was in `fidelity.json`'s `relationships.pairs` all along (252 entries, uncapped); the board's "capped at ten" was about `worst`. FOUR of the five are the copied family and the fifth is a `correlation_ratio` pair on a CATEGORICAL parent, so quoting the family as the whole group sends the next person at the wrong fifth. All five FADE; none overshoots. **And the worst has a complete measured cause**: `span_days` is 98.38% zero across 41 distinct values, so the quantile grid collapsed to ONE point, `effect_curve` returned None, and the blueprint named it as the TOP parent (importance 0.491, 17× the next) with no curve — generation had nothing to apply. Fixed by generalising the binary-grid fallback to any collapsed grid; inert on normal, skewed, binary and constant columns |
| both copied-column fixes - REFUSED, and the copy is a passenger | **MEASURED 2026-12-08 on three seeds with the gate's own `_tightness` and the project's own `rearrange.arrange`.** Choosing the present rows lands the pair and moves the copy's marginal TVD 0.06 -> 0.30-0.39; rearranging the revalued values collapses the identity tightness **0.92 -> 0.01** and gains NOTHING, because where the copy's order is already right the shipped revalue already lands the published correlation (+0.394 vs +0.393, +0.412 vs +0.412, +0.410 vs +0.409), multiset identical on both arms. **CORRECTED 2026-12-09 - I read that as putting the leverage on the dense column, and the arithmetic on these same figures says otherwise.** The copy's rho on its rows IS the count's rho restricted to those rows, so the gap decomposes **24% count and 76% MASK**: the restriction effect FLIPS SIGN (+0.188 in source, -0.063 generated), and fixing the dense column outright leaves +0.208 against a published +0.459, still a miss of 0.251. My own candidate for the residual - tie attenuation from the revalue's rank map - is refuted at **0.0015 to 0.0031** over four draw shapes and three seeds. **MEASURED ON THE EXTRACT 2026-12-11, and that refutes BOTH of the conclusions above.** The predicted enrichment is confirmed - the copy's present rows carry a nonzero span on **7.41% against 1.62%** over all rows, a 4.58-fold enrichment, against a predicted 10% with 1.6% named in advance as the refuting value - and the source sits at **93.0% of the ceiling its own rows permit** (+0.4588 of +0.4934, reproducing the published figure to three decimals from an independent read). The generated mask is **exactly flat: 3.53% against 3.48%, a ratio of 1.01**. **But 'no rearrangement can close it' is wrong, and it was wrong because I simulated the generated file instead of reading it:** the real generated `span_days` is 96.52% zero rather than the source's 98.38%, so its ceiling is **+0.3531 and not the +0.21 I simulated - understated by 39%**. Rearranging on the written file takes the pair **+0.1279 -> +0.3531, a drift of 0.331 -> 0.106 against a 0.2 bar, from a MISS to CLOSE**, with the second graded parent unharmed (+0.0383 -> +0.0647) and the multiset identical. The cost is the identity and it is **half what the fixture said**: tightness starts at **0.4410** on the extract where three fixture seeds read 0.91-0.94. The gap decomposes **arrangement 68%, mask ceiling 42%, source-below-its-own-ceiling -10%** - the arrangement dominates, which is the opposite of what a simulation said twice. Narrowness: this is the EXTREME single-target arm so it bounds gain and collateral rather than describing the joint solve; the tightness is a one-parent linear fit, so only the collapse is comparable to recorded levels; and `conditions__n` is scaffolding dropped before the file is written, so one of the copy's three pairs cannot be measured on the deliverable at all. **What remains is a decision rather than a measurement: a researcher-facing pair crossing the bar against a declared identity falling to nothing** |
| `--impose-correlations` - the fitted path consumes its own joint structure | **BUILT 2026-12-11, OFF, and it is the largest single move measured on `close`.** `blueprint.build` publishes `correlations` - every numeric pair the SOURCE relates at 0.1 or more, the gate's own floor - and **the fitted path had never read it**, while `tableplan.py` carried a correlation imposition for the authored path all along. Three frames x two generate seeds through the gate's own `compare` and `assess`: **close 75-100% -> 100% on six of six and never worse**, shapes never worse and better on four, **icc preserved EXACTLY**, every marginal identical, and BYTE-IDENTICAL output where nothing misses. Both rules were forced by a failure: whole PATIENT BLOCKS because a global reorder took icc **0.83 -> 0.12** while every graded criterion improved and the gate still read MET; and only-where-a-pair-misses because an unconditional pass took shapes **15/15 -> 10/15** on a frame already right. Two of my own cuts measured WORSE (restricting the permuted columns, 87.5% -> 50%; targeting satisfied pairs at their current value, 87.5% -> 62.5%) and are recorded with the reason. **Fires on the extract**: a 3,000-row slice publishes 93 pairs, 17 miss, 62 columns permuted. **What remains is the paired real arm**, running |
| `--rearrange-copied` | **BUILT 2026-12-11, OFF, both arms on record.** The pass spends a copied column's arrangement on the pair correlations the BLUEPRINT publishes rather than on the order inherited from the column it was copied from. Targets read from `correlations` - the pairs the source relates at 0.1 or more, which is the gate's own floor - and the solve is `rearrange.arrange`, never a second copy. Priced on the extract: the pair crosses a 0.2 bar, the identity falls 0.441 to 0.004, the multiset is identical. The fixture took three attempts to become honest - the first was green about a condition it did not contain - and now reproduces both mask properties (**source enrichment 4.75x against 4.58, generated 0.99x against 1.01**) while NOT reproducing the dense column's own degradation, so it exercises the mechanism and understates the gain. A guard I wrote proved unreachable and the comment says so rather than implying a protection. **What remains is the PAIRED REAL ARM**, which needs the current build on the data machine - the tree there is stale and not importable |
| the shared solve reported an impossible ask as reachable | **FOUND AND FIXED 2026-12-09, in a module with four callers.** `solve_weights` guards `b'Rb <= 1` - the asks needing more variance than one arrangement has - which bounds the continuous SCORE; the child sorted onto it is bounded by TIES. A single ask of 0.459 costs 0.21 of the budget, so it sails through: asked +0.459 against a 98.4%-tied partner the solve reported `reachable=True`, `scaled_by=1.0`, no `why`, and delivered the ceiling **to within 0.001 on three seeds** - returning the maximum any arrangement can and calling it a landing. `partner_band` reports it either way in its own fields, so `reachable` keeps the meaning four callers already read, and BOTH ends are computed because a tie structure does not bound the two directions equally ([-0.2037, +0.2063] measured). Controls: a continuous partner bands at [-1, +1] and an in-band ask against the SAME coarse partner reports nothing. The band was ALSO being computed in three places - the dials, the poison dial and now the solve - agreeing exactly on four shapes, which is how three copies stay invisible until somebody edits one; extracted to one function, behaviour-preserving to the sixth decimal, sharing asserted by ROUTING rather than by a text check |
| the copy's arrangement - what it is spent on | **NAMED 2026-12-08, and my first framing CORRECTED the same night.** `--revalue-copied` draws the copy from its own published grid and places the values with `np.sort(draw[ok])[np.argsort(np.argsort(cur[ok]))]` - a rank map, so the multiset becomes correct and the ARRANGEMENT is inherited from the count. I called that unspent freedom; the comment three lines up states the reason ("keeps the order - and with it the rank relationship to the column it was copied from") and the run bears it out: **deterministic_compared 4, kept 4, loosened 0** with the revalue on. **The trade, both sides read off the run:** the inherited order keeps 4/4 identities plus a rank relationship to `procedure_count` that is NOT a published correlation and NOT a graded pair (`PAIRS 0` between the two columns), and forgoes **5 published correlations** on the copy including span_days +0.4588, active_drug_count +0.4967 and conditions__n +0.3423 - two of them the biggest researcher-facing misses. So the protected thing is graded as an IDENTITY and the forgone ones as PAIRS. **Nothing built**: whether a rearrangement among the surviving rows would loosen that identity line is unmeasured, and a monotone map keeps a tightness reading where an arbitrary permutation need not |
| the copy's presence - a solvable degree of freedom | **PROTOTYPED 2026-12-08 on three seeds, NOT built.** Located from two sides: `peek rerank` excludes `procedure_quantity` as CYCLIC ("the refinement sweep already owns it") while the sweep's own report skips it as "COPIED ... never drawn and has no marginal of its own to re-rank onto" - **a copied cyclic column is re-ranked by neither pass, and both reports are locally correct**, which is why nothing flagged it. The copy equals its source wherever present, so WHICH ROWS are present is free and `==` holds by construction - unlike `--copy-coverage-guard`, which buys the marginal by refusing the copy (identity 0.994 -> 0.248). At the extract's own coordinates, drawn values held fixed: source copy +0.434 / +0.427 / +0.413, **flat mask loses 0.08-0.11 on every seed**, the source's own presence rule is WORSE than flat (+0.292 on all three - independently reproducing the real-arm refutation of `--copy-presence-model`), and solving for the published rho lands within 0.002-0.020. **A prototype of a mechanism is not a measurement of the engine** - the reverted visit-rhythm build is the precedent - and the fixture loss is 0.08-0.11 against a 0.33 gap on the extract, so this cannot be the whole of it. One seed overshot by 0.020, so a real tier needs a cap at the published value rather than a nearest-match search |
| where the copied family's close gap actually is | **LOCALISED 2026-12-08 to the COPY rather than its source.** Four of five researcher-facing misses are `procedure_count`/`procedure_quantity`. On the one parent where both pairs are graded, `span_days`, the dense count retains **71%** (+0.271 -> +0.191) and the sparse copy **28%** (+0.459 -> +0.128) - same relationship, same parent, same run. The copy's other two parents keep 8% and 1% with no count counterpart to compare, so the direction is one pair and not a magnitude. **All three built tiers are exhausted**: `--copy-presence-model` cost a direction pair and worsened the marginal on a paired real arm, `--copy-coverage-guard` is a measured trade (marginal back, identity 0.994 -> 0.248), and `--presence-rerank` reports 0 columns on gf_s11's own blueprint - re-measured, not carried forward, which saved a 40-minute arm. What remains is a NEW mechanism for which rows a copied column is present on, named rather than half-built |
| does the grid fix move the close bar? | **MEASURED 2026-12-08 as a paired arm (gf_s11 vs cg_s11) and the answer is NO, with the mechanism confirmed.** Same source, same seed 11, same flags, ONE code change, and the denominator unmoved at 151 pairs - which is the comparison three earlier close-bar claims lacked. **close 128 both arms** (84.8% against 87.9%), direction 137 -> 140, own-column close 24 -> 25, own INVERTED 0 both. The pair it was built for - `procedure_quantity <- span_days`, whose parent is 98.38% zero so its grid collapsed to one point and the blueprint named it TOP parent with no curve - goes **source +0.459, before -0.003 (absent and wrong-signed), after +0.128**: a relationship generation could not apply at all is now partly carried, and still a miss at 0.331 against a 0.2 bar. **Inert where its mechanism is absent, measured on real data**: `bmi <- race` is +0.068 on both arms, because a categorical parent has no quantiles to collapse. The pair that closed is NOT one of the five, all of which still miss, and the three direction pairs are one seed and not banked |
| the fifth miss - a CARRIED curve that fades | **RESOLVED 2026-12-08, and it was not a contradiction.** `body_mass_index_measured <- race` traces CARRIED while the gate's `correlation_ratio` fades, and two measurements of one pair disagreeing is this project's alarm. Re-read off the run's own trace with a live marker: CARRIED with **first 0.3542, last 0.1420**, and its sibling `bmi <- year_of_birth` CARRIED at 0.5303 -> 0.1263. Both keep 40% and 24% of what the draw achieved. The trace grades DIRECTION ABOVE A FLOOR at the end and the gate grades MAGNITUDE against the source, so both are correct; the mistake was reading CARRIED as a strong statement when it is binary against a floor. Three mechanisms were refuted first (compression moves both together; a partial curve flatter than the marginal LANDS the marginal; breaking the co-parent path fades both), and in every arm the two measures AGREE. The census now prints how much a carried curve kept - median plus the three worst, BESIDE the count, reported and not gated. **And the control found a separate limit: `_eta` is unsigned, so permuting every level leaves it UNCHANGED (0.7030 -> 0.7245) while a signed reading goes -0.7366** - the categorical criterion is `generated >= 0.6 * source`, a magnitude test with no signed term, so a reversed mixed pair passes by construction. Whether that bites on the extract is a two-frame measurement; the probe is written and shown to fire on a planted reversal |
| the `--help` audit's selection rule | **WIDENED 2026-12-08 and it found TWELVE more.** The filter had been too narrow twice in the same direction - first a spelling, then dispatch-on-membership, which is still a spelling since a script reading `sys.argv` positionally has no parser either. Measured: **27 tools take arguments without a parser, 10 were audited, and 12 answered a help request with a non-zero exit** (cohort_argument, cohort_charts, cohort_stats, compare_sources, dialback, find_extract, handover_report, pattern_dials, route_b_sweep, sayn, verify_permutation, within_stay). None did the WORK on `--help`, which is the dangerous version. The recorded objection to widening does not apply to this predicate: 146 scripts take no arguments at all and the filter already excluded them. All twelve answer 0 now, every one still refuses an unknown argument, and the audited set's SIZE is pinned so a third narrowing fails here rather than passing with fewer scripts examined |
| the unrepaired engine reaching the close bar | ~~GENUINELY OPEN, and the only one of the five that is~~ **MEASURED 2026-12-08 and the answer is NO, with a range.** Three fresh fits and generates of the shipped engine on the real extract, each gated: close reads **84.8% (seed 11), 83.0% (37) and 82.4% (20260731)** against an 87.9% bar - five, seven and nine pairs short - and direction reads 90.7-91.5% against 93.9%. The 87.84% the board had been carrying belongs to a build 182 commits old, re-scored with current measurement code; nobody had gated the current engine fresh. **The absolute stop is CLEAR on all three unrepaired**, which the deliverable needed a reordered column to reach. The misses decompose with the researcher-facing group at exactly FIVE on every seed and the token groups at 16-19, fades outnumbering overshoots 22:1, 23:1 and 24:2 - so structure is being lost rather than invented. Closing the five clears the bar on seed 11 only; the other two need two to four more. The item is now a target rather than a question |

So the carried list is ONE item plus a governance gate plus a
named four-hop gap. Re-measure a recorded open item before
working on it — this file already says that twice, about a
presence/count defect that did not reproduce and a pandas
warning that intervening work had removed.

## ~~The bench explains itself to someone who already knows how it works~~ LANDED (added 2026-11-19, done by 2026-12-08) — 2 Sp

**All three EXIT clauses are met**, verified against the
tree rather than from memory: every one of the gate's nine
criteria has a `PLAIN_NAME` and an `EXPLAIN` entry; the
checker is in the net as `smoke_plainlang` at 25 checks,
scanning `gate.EXPLAIN`, `gate.PLAIN_NAME` AND
`explain.as_json()` - all 153 reader-facing strings rather
than the gate alone; and the pre-rewrite text is recorded
as having read **4 of 9 rules RED**. The item's own counts
("21 criteria", "46 explain entries") were loose - the
gate has nine criteria and `explain` carries 49 terms -
so they are corrected here rather than left to read as a
shortfall. A board that lists a finished item as open
sends the next person at work that is done.


Found while writing the Yesha walkthrough, not by any check. The
speaker notes had to be rewritten end to end because the source
material was unsayable: 1,629 words of spoken script came out of
the same facts, and a jargon audit of the rewrite found exactly
ONE technical term surviving. So the translation is possible and
the gap is the text, not the subject.

The bench's own reader-facing prose has the same fault at a
bigger scale. `gate.EXPLAIN` carries 21 criteria and about 3,000
characters of explanation; `explain.py` carries 46 terms. The
station labels and criterion names a clinician actually meets -
`set token shares`, `interaction surfaces`, `dynamics tracked`,
`coverage`, `inverted` - are internal vocabulary presented as
though it were plain English. A reader who does not already know
how the engine works cannot parse the line that reports their
own data's quality.

**This is not a request for more explanations.** The machinery
already exists and is good: every term is a door, the panel
travels inside the deck, and `[[slug]]` tokens are asserted to
resolve. What is wrong is the WORDS behind the doors.

**The check is the interesting half, because "plainer" is not a
property a test can assert on its own.** Three that can:
(a) a banned-term list - a term from it may appear in a
reader-facing string only if it is GLOSSED in the same sentence
or resolves in `explain.py`, which is the `[[slug]]` rule
extended to bare words; (b) a sentence-length cap on spoken-
register strings; (c) every criterion name must have an
explain entry written for a reader who has never seen the tool.

**And the fail-first is the point: the CURRENT text must fail
the new check.** A plain-language check that passes on the prose
that prompted it is decoration, and this file has a rule about
checks that cannot fail.

EXIT: the gate's 21 criterion explanations and the 46 explain
entries rewritten so a clinical reader can follow them without
a second door; the checker in the net; and the pre-rewrite text
recorded as having FAILED it. Station labels are in scope -
`set token shares` is not a phrase anybody says out loud.

NOT in scope: renaming the criteria in the artifacts. The JSON
field names are an on-disk contract and this project has a rule
about renaming those - the display name changes, the key does
not.
