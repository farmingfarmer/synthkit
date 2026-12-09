# The eight goals: where each one stands

Dated 2026-09-01. Every number below was measured — most on the real
800-patient extract (55,428 rows x 44 columns), the rest on fixtures
built from its measured statistics. Percentages are judgments; the
evidence beside each is not. Milestone letters refer to the roadmap
agreed 2026-08-25.

The one-line summary: **the middle of the pipeline (discover ->
anonymize -> generate -> verify) is strong and measured; the edges
(intake breadth, PHI scrubbing, the vendor-facing loop run
end-to-end) are where the remaining work lives.**

---

## Goal 1 — Universal upload with auto schema mapping   **~96%**

**What works, measured**
- Single-table CSV end to end. Types detected in seconds
  (`synthkit types`), including the silent-fault parsers: dates,
  currency, percent, clock time. Long/EAV extracts detected and
  pivoted (`--long CONCEPT=VALUE`).
- The shape sweep (`scripts/shape_sweep.py`) runs the whole pipeline
  over 23 dataset shapes a customer could send — flat tables with no
  grouping column, free text, high-cardinality codes, 92% sparse,
  one entity holding half the rows, unicode, duplicates, boolean
  spellings. **22 of 23 come out clean**; the 23rd is a documented
  privacy consequence, predicted in rows before generation.
- Flat data comes back flat: no invented columns, and the one
  derived column (within-entity order) appears only where entities
  repeat, and is named in the run.

**What remains**
- ~~The 23-shape sweep is clean.~~ RE-RUN 2026-11-08 and it
  CRASHED — `wide + 92% sparse` raised `ValueError: window shape
  cannot be larger than input array shape`. Not from any of this
  project's changes (the same crash is there at the previous
  commit) and not ours: **scikit-learn 1.9.0 refuses ANY all-NaN
  feature column**, at any row count, where earlier versions
  handled it. The sweep was last re-run on the older stack, so
  the recorded claim went stale the day the data machine's
  libraries moved. Discovery splits on the rows where the TARGET
  is observed, so a column present on 8% of the frame can be
  entirely absent from that slice — the fit that died was 56 rows
  by 39 columns with one column wholly empty. Such a feature is
  dropped now (version-independently right: it carries no
  information about the rows being fitted), and discovery's whole
  catalogue is BYTE-IDENTICAL with and without the drop on a
  frame with real relationships. The sweep reads **23 of 23
  complete, 22 `ok`**, with the 23rd being the designed privacy
  effect — `imbalanced groups rows −27%`, one entity holding half
  the rows — which the old "23 of 23 clean" glossed.

- Multi-table intake, M3's gate, DONE 2026-11-04
  (`synthkit/multitable.py`, `synthkit schema`): three
  fixtures — a star, a chain and one whose headers lie — with
  keys auto-detected FROM THE VALUES and referential integrity
  reproduced. Orphans are kept rather than cleaned away: the
  star plants 20, the source measures 97.8%, and the generated
  set reads 97.8% with the orphans pointing at invented keys
  that belong to nobody. No real key is republished. The
  negative controls carry the weight — a continuous
  measurement is refused as a key (the first version made a
  lab value a primary key and would have linked tables on it),
  a two-value column is refused, and unrelated tables produce
  NO links and say so.
- ~~FITTING the linked tables~~ LANDED 2026-11-06 (MT-1, MT-2
  and `synthkit relate`). Cross-table couplings are measured in
  the source and enforced through the KEY ASSIGNMENT. Measured
  through the written files, one seed, one flag apart:
  source `+0.892`/`+0.875`, enforced `+0.871`/`+0.865`,
  `--no-couple` **`-0.028`/`-0.066`** — without enforcement the
  structure is destroyed, not weakened, and `--no-couple` ships
  as the named control arm. Two couplings on one link land
  jointly where enforcing the strongest alone left one behind
  (total error 0.029 against 0.171).
- **AND THE WHOLE THING HAD NO OPERATOR PATH UNTIL `relate`
  EXISTED.** `detect`, `cross_couplings` and `assign_keys` were
  called by nothing but their own suite — `synthkit schema`
  reported a schema it could not act on. The
  capability-wired-to-nothing fault, at its largest.

**What remains for M3**
- **The rank-one ceiling, which is arithmetic rather than a
  gap to close.** One foreign key is one choice per row, so the
  correlations a link can carry have rank one. Two children
  riding DIFFERENT parents is a rank-two target and no
  assignment produces it; the solve reports `carried` in
  advance and REFUSES, naming what cannot come with the pair it
  enforces. Fitting a rank-one approximation anyway was
  measured WORSE than enforcing the strongest (it landed one
  pair at +0.994 against a target +0.914 and lost the other
  entirely).
- ~~A child's VALUES are never re-drawn from its parent — only
  which parent it points at.~~ LANDED 2026-12-08 (MT-6), behind
  `relate --couple-values`, OFF by default. The ceiling above is
  a property of the ASSIGNMENT rather than of the link: once a
  child is attached its parent's column is on its row, so each
  child COLUMN can be permuted against it independently and k
  columns give k degrees of freedom. On the diagonal shape the
  assignment REFUSES — two child columns riding different parent
  columns — targets +0.8229 and +0.8026 read `+0.8229 / −0.0245`
  under the assignment alone and **`+0.8264 / +0.8043`** with the
  values coupled, with the within-child correlation RECOVERED
  (+0.0190 → +0.2268 against a source +0.2348) because it joins
  the same solve as a held partner. It lands the published rho
  rather than +1.000: sorting straight onto the parent's rank
  reads +1.0000 against a source +0.8229, which manufactures a
  relationship this project calls worse than a missing one. The
  joint solve is ONE shared module now (`synthkit/rearrange.py`)
  and the extraction is proven BYTE-IDENTICAL on three arms of a
  real repair. It costs nothing on the ordinary rank-one shape
  (+0.9809 → +0.9835 against a source +0.9832), keeps a negative
  sign, and is byte-identical where no coupling is detected.
  A chain is walked PARENT-FIRST: re-ranking a middle table
  changes what its child inherits, and walked child-first the
  leaf's pair read +0.9688 against the assignment's own +0.9963
  while REPORTING +0.9936 — worse than doing nothing, and
  reported as a gain. Found by red-teaming work that was already
  green at 57 checks.
  OFF by default because no real multi-table arm has measured
  it, and the real OMOP read on this file says the clinical
  cross-table structure there is weak once the identifiers are
  screened out.
- ~~Multi-hop couplings~~ LANDED 2026-11-06 (MT-3). A lab value
  riding the PERSON's age spans two links and was never
  searched for — not weakened, absent, with the run reporting
  "0 cross-table coupling(s)". Measured through the written
  files on a three-table chain: source `+0.976`, before
  `-0.000`, after **`+0.981`**, `--no-couple` control `-0.000`.
  The fix needs no second solver: once a visit is attached to a
  person that visit row CARRIES the person's age, so the
  inherited columns are materialised onto the parent frame and a
  two-hop coupling becomes an ordinary one-hop coupling on a
  `__via__` column. One function serves the source (real keys)
  and the generated set (invented keys), so detection and
  enforcement cannot disagree about what a two-hop coupling is.
  The link loop is topological now, and no `__via__` column
  reaches a written file.
- ~~Three or more hops are not measured.~~ LANDED 2026-11-07
  (MT-4). Three hops were UNREACHABLE, not weakened — on a
  person → visit → order → result chain a result riding the
  PERSON's age read source `+0.976`, output `+0.010`, with the
  run reporting "0 couplings". `with_inherited` is recursive
  now, bounded at three, so a grandparent's column arrives on
  the parent as a `__via__` column and is carried one level
  further: **`+0.981`**, control arm `+0.010`. The path is in
  the name (`__via__visit_id>person_id__age`) because it
  appears in the run's report, and a cycle is refused by a
  visited-set guard rather than truncated by the depth bound.
- ~~FOUR or more hops are not measured, and the rank-one limit
  compounds along a chain.~~ MEASURED 2026-11-08 (MT-5,
  `scripts/hop_depth.py`), and the answer is that neither was
  the gap. On a five-table chain with **only the DIRECT
  couplings enforced**, a FOUR-hop correlation lands at 93% of
  source with the control arm at zero — each link's own
  enforcement COMPOSES, so depth arrives for free:

      hops   source   coupled   control   share
         1    0.900     0.879     0.006    0.98
         2    0.810     0.769     0.003    0.95
         3    0.729     0.676     0.002    0.93
         4    0.654     0.607    -0.005    0.93

  At the shipped bound of 3 the same cells read 0.98 / 0.95 /
  0.93 / 0.92, so **the multi-hop detection adds nothing on a
  chain** — which does not make it useless: it is load-bearing
  exactly where composition CANNOT happen, on MT-3's shape where
  the intermediate table carries no numeric to compose through
  (source 0.897, one-hop 0.010, multi-hop 0.817, control
  −0.013). And what three reaches is FOUR links, not three: the
  old comment understated it by one, because `cross_couplings`
  climbs from the PARENT side. On a five-table chain where ten
  couplings exist, bounds 0–4 detect 4 / 7 / 9 / 10 / 10 —
  three is already complete and raising it finds nothing new.
- **AND THE BOUND WAS DOCUMENTED AS A SETTING AND FROZEN AT
  IMPORT.** `hops: int = VIA_HOPS` in the signature, and a
  default argument is evaluated once — so reassigning
  `multitable.VIA_HOPS` changed nothing and the two call sites
  that omit it were pinned at three forever, while the module's
  own comment said "deeper is a setting, not a default". The
  measurement script then printed "detection ran at VIA_HOPS =
  4" over a run that used three. Read at call time now, and the
  check asserts the OUTCOME — couplings found at bound 0/1/2 go
  3, 5, 6 where the frozen version gives 6, 6, 6.
- **AND THE CHAIN EXPOSED A REAL DEFECT: colinear targets were
  collapsing onto one number while `carried` read 1.00.** A
  chain's parent frame carries a column plus the same column
  from one and two links up, correlated 0.89 and 0.79 with each
  other, so one link's target is three different numbers against
  three near-twins — and the solve weighted the parent score by
  the SVD's right singular vector, which is the TARGET DIRECTION
  and not the SCORE WEIGHTS that reach it. The achieved spread
  collapsed from the target's 0.187 to **0.010**. Whitening each
  side through its own correlation matrix improves all ten
  multi-target links over five seeds: squared error per link
  0.0119 → **0.0019**, worst single pair 0.1328 → **0.0351**,
  and the DIRECT coupling's error 0.0705 → **0.0296**. A
  single-coupling link is byte-identical, pinned as a digest.
  `carried` was right throughout — the metric answered its
  question and the weights did not reach what it promised.
- ~~File formats beyond CSV~~ SHIPPED 2026-11-03:
  `synthkit.intake` reads .csv/.tsv/.txt, .jsonl/.ndjson/.json,
  .xlsx/.xlsm and .parquet, dispatching on the extension, with
  `--sheet` for workbooks. The load-bearing check is not that
  each format opens but that EVERY FORMAT PRODUCES THE IDENTICAL
  FRAME to the CSV path — the reader is part of the suspect path,
  and a second reader that disagrees about a blank or a number
  would put the folded-empties fault back invisibly. That check
  immediately caught one: pandas' own `dtype=str` renders an
  integral float 60.0 as "60" where the CSV path preserves
  "60.0", so Excel disagreed on exactly those cells. Integrality
  is now decided per COLUMN by one renderer. A format whose
  package is absent is refused with the install that would fix
  it; an absent worksheet is refused listing the real ones.
- Document upload is the M6 free-text decision, not promised yet.

**Time**: relational has landed through four hops. What is left
on this goal is the M6 free-text decision, which is governance
before it is engineering.

---

## Goal 2 — Automatic de-identification   **~97%**

**What works, measured**
- Everything published is k-anonymous over PATIENTS, never rows:
  bounds are means of the k most extreme patients' extremes; visit
  counts go through the same rule; set tokens are screened by
  patients; levels below k are suppressed and the suppression
  reported.
- High-cardinality identifiers (codes, IDs, free text fields) now
  publish only their SHAPE and generate invented labels: 1,436
  distinct in, zero real labels republished.
- Attacked, with positive controls: membership worst AUC 0.52
  (coin flip 0.50) where a leaking generator scores 1.00 and FAILs;
  attribute-disclosure excess -0.009 against +0.145 for a
  republishing generator; a near-verbatim set republish (one token
  swapped) is caught at 0.998 where string comparison scored 0.500.

- ~~The structured PHI layer~~ SHIPPED 2026-09-18
  (`synthkit/scrub.py`, `synthkit scrub CSV [--apply OUT]`):
  names, SSNs, phones, emails, street addresses, birth dates and
  per-patient identifiers, detected from VALUES with headers only
  assisting — a renamed SSN column is caught, a column NAMED ssn
  holding lab values is not. Gated both ways in `smoke_scrub`:
  7/7 planted PHI columns caught AND 0/7 near-miss clinical
  controls flagged (visit dates, `Oxygen Therapy`-shaped labels,
  shared nine-digit accession numbers), because a detector that
  flags everything also catches everything. Both mutations kill
  the gate (lexicon emptied → name missed; threshold unreachable
  → zero findings). Free-text columns are reported OUT OF SCOPE
  by name, never silently skipped.

- ~~The real-extract read~~ DONE 2026-09-22, and it earned its
  place: one true catch (visit_id, a per-row identifier - the
  wording now states the measured ratio, about one per row, where
  the first version printed "one per person" beside 55,428
  distinct over 800 patients) and three detector faults the
  fixture could not reach - visit dates flagged as identifiers
  (the fixture's date control had 9 distinct values against a
  rule that needs 0.9x the patient count; the extract has 4,692),
  and active_drugs misread as free text when it is a
  semicolon-joined set. Fixed: dates are never identifiers, set
  columns are judged by their TOKENS (a set of email addresses is
  caught where the joined string matches nothing), each fault
  reproduced from the measured statistic and watched red first.
- ~~The confirming re-read~~ DONE 2026-09-23: the corrected scrub
  read the extract again — visit_id the lone catch, honestly
  worded ("about one per row"); both dates and active_drugs back
  in the clear count, 42 of 44 clear.

- ~~ZIP codes and the coverage question~~ DONE 2026-11-06
  (PHI-4). A ZIP is the one kind whose value shape cannot carry
  the detection — five digits is a visit count, a lab result, a
  row id — so it requires one of three tells: ZIP+4, a
  preserved leading zero, or the header. Generalised to the
  first three digits WITH the half of the rule a plain
  truncation skips: the 17 sparse three-digit areas go to 000.
  Remedy is generalise, never drop, because geography carries
  catchment and travel distance. Web addresses and IP addresses
  (categories 14 and 15) were missing outright and are now in
  the value battery. Five mutations each turn the gate red, and
  the negative controls caught a real bug: `\bzip\b` cannot
  match `patient_zip`, because `_` is a word character.
- ~~"what does this actually reach?"~~ ANSWERED 2026-11-06.
  `scrub --inventory` prints all **18 Safe Harbor categories**
  with a status and note each — **8 covered, 6 partial, 2 NOT
  COVERED, 2 not-in-a-table** — counts derived from the rows,
  gaps NAMED rather than summed, and no CSV required because
  the question is asked before anybody has a table. A detector
  that finds nothing reads as a clean bill of health and is
  not one.

**What remains**
- ~~**An Expert Determination RUN OF RECORD.**~~ **IT EXISTS,
  2026-11-08: TEN OF ELEVEN ELEMENTS MEASURED ON THE REAL
  EXTRACT**, with the membership, attribute and linkage
  batteries all pointed at the extract rather than a fixture,
  and every piece of evidence verified as being about THIS
  cohort at THESE caps.
  Membership at the released configuration: worst **0.6253
  MARGINAL** (weights surface, never released) with the
  republish control at **1.000 CAUGHT**. Attribute disclosure:
  excess **−0.0055** with the leaky control at **+0.2289**.
  Memorization: held-out reconstruction **1.1196** of training
  against a 9.7 control on a frame with nothing to learn. The
  Linkage reads **CLEAN** at 11.3% of what a verbatim
  republish achieves (542 selections, control +0.0746, honest
  +0.0084) — found by SEARCHING the banding ladder, since both
  arrangements tried by hand failed at opposite ends. The one
  element still OWED is `residual`, a statement about scope
  that a person writes. **Readiness is not a determination** — that is a
  qualified person's to make, and the tool refuses to imply
  otherwise.
<!-- claim: determination-residual-needs-a-written-scope -->
- What remains on that: the scope statement signed off by a
  qualified person. That is the only element a RUN cannot
  supply. The evidence package is built
  (ED-1/ED-2/ED-3/LK-1, `synthkit determination`)
  and now covers ELEVEN elements, including the statute's "in
  COMBINATION with other reasonably available information" half
  that the two attack adversaries do not reach — `synthkit.
  linkage` measures what the release tells someone who already
  knows who you are, as the EXCESS over a non-member arm, with
  the bar set as a fraction of what a verbatim republish
  achieves on the same cohort (an absolute 0.10 bar was above
  its own ceiling: a republish reaches only 0.026–0.104 sd).
  Evidence from another dataset reads **FIXTURE** and evidence
  from different caps reads **CONFIG**; neither counts toward
  readiness, because the two runs MEASURE DIFFERENT
  THINGS - a larger token cap publishes more vocabulary about
  members - and neither is evidence for the other. (Measured on
  the real extract, the DIRECTION is not established: the
  output-surface adversary read 0.498 at cap 60 against 0.561 at
  cap 800 on one seed and 0.521 against 0.485 on another.) It marks every element present or
  **OWED** — but no run has all
  ten present, because that needs the two attack batteries and
  a WRITTEN scope statement on the machine that holds the
  extract. The tool exits 3 while anything is owed and refuses
  to call itself a determination; what remains is assembling
  the evidence on a real run and putting it in front of a
  qualified person.
- **Differential privacy now has a mechanism and a measured
  price for ALL FIVE stages** (DP-1, DP-2, DP-3), and what
  remains is a DECISION rather than a build. The prices are the
  finding. A DP vocabulary **selection** at epsilon 3 keeps 12%
  of what the k rule publishes on an 800-patient cohort, 6% at
  epsilon 1 — so DP on the SELECTION is affordable at a cohort
  size this project does not have, which is why the
  k-anonymous aggregate release is not a shortcut taken instead
  of DP. And the latent mixture's cost is a SHAPE cost that
  more epsilon cannot buy off: 0.391 gap mass against a source
  0.020 at epsilon 1, 3 and 10 alike, while every moment comes
  back to three decimals. Only the WEIGHTS epsilon is
  affordable, and it ships.
- ~~**What is owed on that is one measurement, not a build:**
  whether the real latent cloud is lumpy enough for the mixture
  cost to matter.~~ **MEASURED 2026-12-07, and it IS lumpy.** The
  fixture's own measure could not transfer - it counts points in
  a hole at a known separation on a known axis - so the question
  was re-asked as a held-out likelihood comparison, which needs
  no known geometry. On the extract, split BY PATIENT, across all
  three clouds the engine fits a mixture to: gains over one
  Gaussian of +21.37 (rows), +6.72 (centres) and +14.38 (dev)
  against split-noise floors of 3.22, 0.94 and 3.59. The engine's
  own component counts are at the optimum on two of the three.
  So the mixture cost applies to this cohort and the weights-only
  posture is strengthened rather than softened - and the headline
  finding of building it was that splitting by ROW manufactures
  lumpiness out of between-patient structure, which flips the
  verdict on the same cloud.
- Free text PHI is the M6 decision gate.
- ~~City and county names~~ SHIPPED 2026-11-06 (PHI-5,
  `geography`). Header-driven and the finding says so: a city
  name and a race category are the same shape, so no test on
  the VALUES separates them. The value gate refuses numbers
  under a city-ish header; a combined `city_state` field IS
  caught; a STATE is left alone because the rule asks for
  subdivisions SMALLER than a state. Remedy is DROP, because
  Safe Harbor names no coarsening for a place name and a
  city-to-state table is data this project cannot keep correct.
  **`ethnicity` ends in `city`** — a loose pattern would have
  deleted a covariate, so it was tested against `ethnicity`,
  `capacity`, `toxicity`, `specificity` and `downtown` before
  the detector was written. Five mutations each red.
- ~~Vehicle (12) and device (13) serial numbers are NOT
  covered~~ BOTH MOVED 2026-11-07 (PHI-6). That entry's
  reasoning — "a VIN is indistinguishable from any other
  alphanumeric code" — was wrong about the VIN: it is 17
  characters, excludes I/O/Q, and position nine is a **check
  digit** computed from the other sixteen, with a measured
  3.1% coincidence floor against a 50% share bar. And a device
  UDI has two halves: `device_serial` fires on a PRODUCTION
  identifier (serial, lot, expiry) and deliberately NOT on a
  device identifier alone, because a bare GTIN is a model code
  that identifies nobody and dropping it would remove the
  clinical fact rather than an identifier. **Every Safe Harbor
  category is now at least partially reached: 8 covered, 8
  partial, 2 not-in-a-table, zero NOT COVERED.**
- Still not reached, and named in the inventory's own notes:
  **license plates** (short, alphanumeric, state-varying, no
  checksum) and **free-form device serials** with no GS1 syntax
  and no check digit.
- City and county names (part of category 2) are ordinary short
  strings with no shape to find and no per-patient constancy a
  demographic does not also have.
- ~~No differential privacy at all~~ PARTLY ADDRESSED 2026-11-07
  (DP-1): `--dp-epsilon` trains the neural path's autoencoder
  with DP-SGD and an RDP accountant verified four ways against
  itself. Measured price at 51,200 rows, against a control arm
  that is the same network with the noise off — **1.16× at ε=8,
  1.78× at ε=3, 5.02× at ε=1** — and the cost is dominated by
  ROW COUNT, 18.8× on 3,200 rows against 4.6× on 51,200.
  **The epsilon covers the WEIGHTS only.** Five stages still
  touch the data unaccounted (k-screen and vocabulary, the
  published bounds, the latent mixture, the visit-count and
  set-size grids, the identity tiers); the module names them and
  the run REFUSES to describe its output as differentially
  private. Those remaining stages are mostly counts and
  quantiles, which have standard mechanisms — the hard part is
  done and the rest is named.
<!-- claim: dp-covers-the-weights-not-the-output -->
- Honest posture: k-anonymity on what is published is NOT
  differential privacy, and neither is DP on one component; the
  attack results are a floor on one cohort shape, not a
  certificate.

**Time**: the real-extract reading is one command on the data
machine; the free-text decision is governance, not engineering.

---

## Goal 3 — Pattern analysis, explained with receipts   **~97%**

*(2026-09-09: +10 — the dashboard's pattern cards, SHAP attribution
on both tables with interaction ranking, per-run shape and surface
fidelity, and the self-explaining gate all landed.)*

**What works, measured**
- Discovery confirmed out of sample, split by patient. On the
  planted-truth fixture: **12/13 relationship kinds found, 0 noise
  edges** — including a U-shape with zero linear correlation, an
  XOR, a Simpson's reversal. The miss needs `--lags`, which exists.
- Effect curves per parent (including measured-alone curves so a
  correlated co-parent cannot flip a sign), interaction surfaces,
  presence-as-signal, heteroscedastic residual profiles.
- Receipts today: `findings.txt` (skill, parents, what was trimmed
  and what was re-applied, dropped-edge accounting with a total),
  `catalogue.json` with per-claim skill and importances.
- The atlas (docs/system_map.html) now covers the fitted path and
  the verification layer: 97 components, code extracted live by ast
  so the map cannot drift, with a plain-English walkthrough for
  every component — the build REFUSES if any narrative is missing.

- ~~Per-claim receipt JSON as a formal artifact~~ SHIPPED
  2026-11-06 (`synthkit/receipts.py`, `synthkit receipts
  RUNDIR`). One receipt per published claim, assembled from
  `catalogue.json` / `blueprint.json` / `fidelity.json` and
  **recomputing nothing** — asserted to the digit against those
  artifacts, because a receipt that re-derived its numbers could
  disagree with the gate reading the same run. Each carries a
  LIMITS section stating what it does NOT establish: association
  not causation, one cohort, a skill under 0.30 called weak
  rather than suppressed, seed-fragile attribution named, a sign
  that reverses when co-parents are held fixed, the k it was
  screened at, and that trims are not asserted because the trim
  record is prose. **A claim whose child is a search column says
  it cannot be checked in the output at all** — the column is
  dropped before the file is written. 24 checks, five mutations
  each red.

**What remains**
- ~~The M4 bar: >= 12/13 found including lagged.~~ MET
  2026-11-08, and the reason it had not been was the INSTRUMENT.
  `bench_new_path.py` scored `lagged-cross-column` as a
  permanent miss with its own note saying the kind "needs
  --lags, which exists" — it exists in the PIPELINE, and the
  bench called `discover` on the raw frame and never built the
  lag features, so the kind could not be found by construction.
  Over the same five seeds: 11/12/11/11/11 without, and
  **12/13/12/12/12 with**, adding exactly one kind on every seed
  (asserted as a property, so a future change cannot report a
  broad gain through this door).
- **AND THE FLAG WAS A TRADE UNTIL IT WAS FIXED.** On those
  same runs the output acquired a SAME-VISIT correlation of
  **0.97** on a pair the source relates at 0.00, where without
  the flag it correctly reads 0.00 — and the lagged relationship
  did not survive either (lag recomputed from each table's own
  ordering: source **+0.98**, output **−0.002**). An invented
  relationship is worse than a missing one, so the kind FAILED
  survival rather than scoring the point. Re-measured on five
  seeds after the fix: FOUND and SURVIVING on all five, source
  **0.944–0.947** against generated **0.969–0.973**, and
  SURVIVED went 9/11 → 10/11 on the paired seed with every other
  row byte-identical. Seed 1 reads 13/13 found and **11/11
  surviving**.
- **AND THE INVENTED HALF IS FIXED, same day.** The cause was
  `discover._source` folding `x__prev` to `x` so the catalogue
  reads in the operator's own names — right, and it also erases
  WHEN, which is the whole substance of a lagged finding. The
  claim RECORDS the engineered members in `via` and
  `blueprint.build` never read that field, so a relationship
  found on the previous visit was applied as a same-visit curve.
  Paired on a planted fixture, one file apart: same-visit
  **+0.7901 → −0.0106** against a source −0.0038, with the
  honest same-visit relationship beside it unmoved (+0.9645 →
  +0.9591). The refusal is reported in
  `excluded.lag_only_parents` with the figure that justified it.
  Two near-misses of my own, both caught by mutation: deciding
  on rank correlation alone deletes a U-shape (−0.032 on
  Spearman, 2.52 sd on the bend), and neither measure can see an
  interaction-only parent — on `c = 8ab` with `--lags`,
  `c <- ['a','b']` became `c <- ['a']` until a parent named by
  the claim's own `interaction.pair` was made exempt.
- **AND THE OTHER HALF LANDED THE SAME DAY: the lagged
  relationship SURVIVES.** No lag column needed to reach the
  written file at all — the curve `discover` publishes under the
  base name IS the lag's (on a fixture whose same-visit pair reads
  0.00, that curve comes back `increasing` with a response range
  of 37 over a child of sd 10), so the shape was right and only
  the column it was read from was wrong. The parent is MARKED in
  `evidence.lag_parents` rather than dropped, and the sampler
  reads it from the patient's previous row:

      pair                      source    before     after
      x~y (same visit)         −0.0038   +0.7901   +0.0149
      x_(t−1) ~ y (lagged)     +0.8871   −0.0020   +0.7870
      u~w (honest same-visit)  +0.9698   +0.9645   +0.9645

  An absent temporal relationship carried at **89% of source**,
  the invented pattern gone, the honest one bit-identical. And it
  is INERT where its mechanism is absent, asserted as a digest: a
  blueprint predating the field generates byte-identically to one
  carrying it empty, which is what makes a four-call-site change
  to the sampler core safe to ship.
- **WHAT THE MEASUREMENT EXPOSED INSTEAD is a separate defect in
  the output: `visit_number` is in row order on 100% of generated
  patients and `visit_start_date` on 0.8%.** Reading the lagged
  pair by the index gives +0.86 and by the date +0.31. Two columns
  in one file disagreeing about the order of a patient's visits is
  this project's own alarm, it is there with or without `--lags`,
  and the obvious fix was checked against the source first — the
  tidy fixture's own rows are monotone within a patient on only
  47.5% of patients, so the source does not encode visit order in
  its rows either. The direction is therefore to make
  `visit_number` follow the generated dates, and it is not free:
  the real extract declares `visit_start_date <-> visit_end_date`
  at skill 0.9999, so permuting one date column within a patient
  while the other stays would destroy a near-identity.
- ~~Next step, measured rather than assumed cheap.~~ DONE the
  same day, 2026-11-08. A patient's dates go in visit order now — **0.2% →
  100% of patients** — and the near-identity survives because ONE
  permutation serves every date column, so each row keeps its own
  pair: start~end reads **+0.9988 in both arms**, bit-identical,
  and with constraint enforcement on `end >= start` holds on 100%
  of rows after the reorder. The VALUES move, not the rows,
  because the persistence lives in the row layout and reordering
  rows would destroy the thing this repairs. The time axis is
  recorded in `patients.time_column` so the sampler does not need
  a second detection rule.
  The price is one number and it is stated: a planted date-driven
  NUMERIC reads +0.9730 in source, +0.9643 before and **+0.9029**
  after. The whole gate is IDENTICAL on both arms — seven
  criteria unmoved.
- **AND THE CLAIM THAT THE GATE WAS AFFECTED IS WITHDRAWN.** The
  first measurement read the output's course by DATE (0.4026
  against a source 0.6456, where row order gives 0.6647) and I
  was one step from recording that `dynamics tracked` had been
  understated by a measurement artifact. `pipeline.compare`
  already orders the generated frame by `visit_number`. Running
  the gate rather than reasoning about it is the only reason that
  did not ship.
- ~~What remains on dynamics is the care episode — a generated
  patient's dates spread across the cohort rather than
  clustering.~~ **RETIRED BY A CLEAN NEGATIVE, measured on the
  real extract rather than on either fixture (2026-11-08).** The
  engine
  already reproduces the real spread: `visit_start_date` span
  ratio reads **source 0.2994 against generated 0.3053**, within
  six thousandths, and a SECOND arm with a different time axis
  reads **0.3144** on both of its date columns against the same
  source. Two arms landing within 0.015 of the source is a
  measurement rather than one draw. **There is nothing to model
  here** — the patient-level level plus its icc already carries
  it — so the anchor-and-gaps route is not a fidelity gap on this
  extract, and the price it would have cost the date column's
  published marginal is a price for nothing.
- Why that item existed at all is worth keeping: the
  within-patient autocorrelation was read as **0.74 against a
  source 0.98**, and the 0.98 came from a fixture built with
  cumulative gaps where every patient is an episode by
  construction. The repo's own extract-shaped fixture has
  `visit_start_date` at **icc 0.0062** with a mean within-patient
  span HALF the cohort's — so the two fixtures disagreed with
  each other AND with the data, and only the extract could
  settle it.
<!-- claim: expand-cap-is-24-and-not-a-flag -->
- The search cap: only 24 tokens per set column can carry a
  relationship; on the extract the excluded tokens hold 72% of
  `conditions` mass. Measured, reported by `peek cap`, unresolved —
  the fix is a runtime budget decision (521 slots needed vs 96).

**Time**: receipts est. 1 week; cycle ceiling is the open research
item of M4 (plan Oct 31) — est. 2–3 weeks, the least certain number
on this page.

---

## Goal 4 — Dials over every pattern   **~96%**

**What works, measured**
- `--dial` reaches patients.count, coverage, shift, scale,
  persistence, clustering, visits_scale. Requested-vs-achieved is
  written into findings.txt, because a dial can be capped by the k
  bound or undone by constraint repair — a silent difference is the
  failure this tool exists to refuse. Unknown dial names are errors.
- shift and scale act independently about the PUBLISHED center
  (they used to fight; measured and fixed).

**What remains**
- ~~M5: every dial class verified requested-vs-achieved with
  its neighboring properties asserted~~ DONE 2026-11-03,
  including the first run ON THE REAL BLUEPRINT
  (`dial_matrix.py --blueprint`). Four columns measured
  against 88 relationships. `span_days.shift` and `.scale`
  read CLEAN — that column was the recorded NO-OP until the
  cyclic-sweep fix. THREE dials LEAK on the real graph where
  all of them were clean on the one-relationship fixture:
  `missing_clustering` moves its own column's persistence
  (+0.13), `patients.count` moves `age_at_visit.persistence`
  (+0.10) and a pair (+0.16), `patients.visits_scale` moves
  `span_days.spread` (+0.12 — a second column it appeared to
  move was measured as SEED NOISE, floor +0.17, once the
  matrix was taught to measure its own floor). TWO are
  genuine
  NO-OPs on real data — `span_days.persistence` and
  `span_days<-procedure_count.strength`.
  **RESOLVED 2026-12-08 by a re-run at TWELVE noise seeds.** Two
  of those three leaks were the instrument's own floor taken from
  three draws: `patients.count` moves `procedure_count.spread` by
  +0.71 against a 12-seed floor of **+0.75**, and
  `patients.visits_scale` by +0.51 against the same floor — both
  INSIDE it and reported as noise. The floor for that property
  read +0.17 in the 3-seed era, a 4.4× understatement. The dial
  table goes from **4 of 9 clean to 6 of 9**. ONE leak survives a
  four-times-better floor and is therefore the real one:
  `systolic_blood_pressure.coverage` moves its OWN column's
  persistence by +0.12.
- Per-pattern dials over every pattern KIND the inventory
  names, shipped 2026-11-03: relationship, effect curve,
  identity, set token and interaction surface all reachable
  by an invertible output permutation the cipher can undo.
- ~~Dials over relationships~~ SHIPPED 2026-09-18:
  `--dial "CHILD<-PARENT.strength=0..1"` weakens ONE edge.
  Measured on a two-parent child: dialing both directions of the
  target pair to 0 takes it 0.919 → 0.056 while the neighboring
  relationship on the same child survives at 0.555; strength=1.0
  is bit-identical to no dial; an unknown edge errors with a
  did-you-mean. The first cut scaled ALL parents and killed the
  neighbor — caught because the check asserted the neighboring
  property, the shift/scale lesson applied on day one.

**Time**: verification pass est. 1 week; relationship dials est.
1–2 weeks (M5, plan Nov 14 holds).

---

## Goal 5 — High-fidelity generation   **~97%**

**What works, measured — on the real extract**

*2026-11-04 night, on `phase2_800` — the extract the run was
actually built from, confirmed by the provenance guard rather
than by reading a number off a screen. Every figure in this
block is from one file, one denominator:*

| criterion | before repair | after repair |
|---|---|---|
| direction kept | 145/148 = 98.0% | **146/148 = 98.6%** PASS |
| close (bar 87.9%) | 130/148 = 87.8% FAIL | **133/148 = 89.9%** PASS |
| inverted | 0 | 0 |

The repair reorders ONE column jointly against its partners.
`verify_permutation` reads both files from disk and returns PURE
REARRANGEMENT: four columns reordered, multisets identical, 40
columns byte-identical. A permutation cannot move a marginal, so
the published bounds, point masses and k-anonymous extremes are
exactly what they were.

*Earlier real-extract figures, kept for continuity:*
- Coverage 42/42; center within 10% of spread on 30/33 (was 18/34);
  set token shares 62/62 (was 54 of 91 missing); set EMPTY rates
  4/4 including the zero point-mass fix; inverted relationships 0;
  direction kept 108/115 = 93.9%.
- Against rulers: synthkit keeps 118.7 sign-correct relationships
  where a Gaussian copula keeps 76.7. On the transfer bench, only a
  "no relationships" generator collapses model ranking (-0.48);
  faithful reads +0.86.
- Spread that varies with the prediction, informative missingness,
  patient-level constancy, constraints discovered and (opt-in)
  repaired by swapping, dates rendered after arithmetic.

**What remains**
- **THE INSTRUMENT FOR THE SURFACE GAP EXISTS NOW AND THE
  MEASUREMENT DOES NOT — the percentage is deliberately unmoved
  (2026-12-07).** `interaction surfaces` reads 23 of 53 on the
  re-scored deliverable, and until now nothing said WHERE the other
  thirty go. The trace follows a published two-factor surface at
  the same eleven pass boundaries as a curve, through the engine's
  own `surface_pair` and `_surface_delta`, and carries the
  publication identity `published == traced + not-a-parent +
  absent + thin` so a surface published and never probed cannot be
  invisible. On a pure-interaction fixture three surfaces read 0.73
  at the draw and **0.92 at the end**, while the pair's individual
  curves read under 0.11 and are correctly reported not-a-loss.
  **A tool built is not an answer measured**, and the run that
  answers it is one `curve_trace.py` invocation against a run
  directory on the machine that holds the data.
- **AND THE MEASUREMENT LANDED THE SAME DAY: NO PASS COSTS A
  SINGLE SURFACE ON THE REAL EXTRACT (run_vr_off, seed 11).**
  Every figure spelled back by the machine:

      surfaces traced   64
        CARRIED         34
        DROPPED          8
        NEVER-APPLIED   22      the three add to 64
      curves traced    278

  278 reproduces this run's own recorded curve census exactly,
  which is what makes the surface number readable rather than
  floating. **All 8 DROPPED are at `after-masks`, and all eight
  are the probe's own sample collapsing** — rows 57,684 down to
  421–6,484 — because `_surface_delta` returns zero where either
  parent is absent, so masking a sparse parent re-measures on the
  parent's surviving rows and the child never moved. So every one
  of the thirty losses is inside the DRAW (22) or the instrument
  re-measuring (8), and a pass-hunt would find nothing.
- **AND ON THE COLUMNS A RESEARCHER RECEIVES THE ACTIONABLE SET IS
  ONE SURFACE.** Of 64 traced, 57 are scaffolding — the same
  dominance recorded for the curves (230 of 278) and the claims
  (64 of 88). The seven own-column surfaces are 3 CARRIED, 3
  sample collapses and **exactly ONE genuinely lost, inside the
  draw** — which points at `_apply_numeric` rather than at any
  pass, and is a far smaller statement than `interaction surfaces
  16/57 FAIL`.
- **AND THE DELIVERABLE COULD NOT BE TRACED AT ALL, which is the
  guard working.** `curve_trace.py` on `run_deliverable_rescored`
  refused: its provenance records no seed, and a guessed seed
  would trace a different draw. `run_vr_off` records seed 11 and
  its curve census is on record, which is why it is the right
  target.
- **AND THE READY-MADE EXPLANATION FOR THE GAP IS REFUTED, WHICH
  IS WHY THE RUN IS WORTH MORE RATHER THAN LESS.** The account on
  file was that a surface whose child is a token indicator cannot
  be applied by the engine at all. Measured on a fixture built as a
  known loss: `drugs__has__ceftriaxone <- pa x pb` reads **0.082 at
  the draw and 0.555 at the end, carried at after-sweeps**. True of
  `_apply_numeric` — an indicator is derived from the drawn set, so
  the relationship path is never reached — and false of the engine,
  because the set rearrangement lands the token where the parents
  say. So the thirty are not accounted for, and the trace is the
  only thing that can name them.

- **THE ABSOLUTE STOP CLEARS ON THE REAL EXTRACT WITH NO REPAIR,
  AND SURFACES GO FROM NONE (2026-11-08 night).** Two runs on
  `phase2_800\tidy_visits.csv` (55,428 rows, confirmed by a count
  whose verdict crossed as a word), same settings as the
  deliverable, every figure read back spelled:

      criterion             deliverable      tonight
      inverted               1 FAIL          0 PASS
      interaction surfaces   0/5 FAIL        2/5 FAIL
      dynamics tracked      17/87           35/89
      coverage              42/42 PASS      42/42 PASS

  And both published arithmetic identities hold on **1.0** of
  rows in the written file — `visit_start_date == visit_end_date
  − span_days` and `age_at_visit == f(year_of_birth,
  visit_end_date)` — measured by recomputing from the written
  parents. A first reading of 0.6267 for the second was my own
  reader's tolerance (2% of a nineteen-year spread is 0.38, and
  the tier rounds a whole-number child by up to 0.5) and is
  withdrawn.

  `inverted` is the one criterion this project calls an absolute
  stop, and the deliverable needed a reordered column to clear
  it. Surfaces go from NONE to two of five — the pressure family
  sitting on the enforced arithmetic, exactly where the identity
  tier was predicted to land. Dynamics double.
- **AND `close` DID REGRESS — measured, after one more tool.**
  The percentages are not comparable: each run's pair surface
  comes from its OWN blueprint vocabulary, so tonight's 101/125 =
  80.8% and the recorded 120/137 = 87.6% are over different sets,
  and regating the deliverable's own output with today's code on
  the same source still gives 148 against 125. `scripts/regate.py`
  therefore reports `close` on the pairs BOTH runs relate, which
  is the only comparable form:

      shared related pairs   135
      run_deliverable        119 close
      tonight                107 close

  **Twelve pairs worse** — and NOT from tonight's work. Four
  control arms, each paired on the same source and seed:

      the identity detector   107 vs 108    1 pair
      the date reorder        108 vs 108    ZERO
      identity enforcement    108 vs 108    ZERO
      the sparse-slice drop   fired on 0 targets here

  Two flags were added so the last two could be measured at all
  (`--no-reorder-dates`, `--no-identities`), because a cost
  nobody can turn off is a cost nobody can measure. All four are
  acquitted. The deliverable's `provenance.json` names build
  `203c4ae` dated 2026-10-26 — **182 commits** before tonight —
  so the gap spans two weeks, and narrowing it means bisecting:
  about eight runs at 26 minutes each, roughly three and a half
  hours of unattended machine time. Every cheap guess tonight was
  wrong, which is the argument for paying that rather than
  guessing a fifth time.
- **AND THE REAL EXTRACT FOUND A DEFECT IN THE TIER THE DAY IT
  SHIPPED.** The first run published FOUR identities; two claimed
  a child that IS one other column, with dropped set scaffolding
  as the second parent. `PAIR_GAIN` is a RATIO and both sides of
  it were float noise — 7.9e-15 and 8.7e-15 — and the ratio is a
  coin flip there (0.0125 at one seed, 0.267 at another on the
  same frame). Every fixture here used integer counts, where both
  residuals are exactly zero and the guard works. Fixed with a
  floor under the denominator, and the rule is now a pure
  function checked on the extract's own four pairs.
- ~~The rules engine enforces no arithmetic identity.~~ FIXED
  2026-11-08 (`synthkit/identities.py`). `mean_arterial_pressure`
  IS `(systolic + 2*diastolic)/3` and a length of stay IS the end
  date minus the start — and the engine that SHIPS only ever
  MEASURED those, through `tightness`, while the neural path has
  enforced them since 2026-09-29. Measured: `end − start == los`
  held on 100% of source rows and **11.9%** of generated ones.
  One module both halves now call; paired on one fixture, one
  file apart:

      measure                     source   before    after
      end − start == los          1.0000   0.1185   1.0000
      interaction surfaces           -      1/2      2/2
      shapes tracked                 -      4/9      5/9

  Two criteria improve, one to a PASS — the pressure-family
  surfaces sit exactly on this — with `los`'s own marginal
  untouched and direction / close / inverted / coverage
  unchanged. WHICH member is computed decides whether the column
  is right: protecting every date made `los` the child and it
  came out at sd 4.92 against a source 2.28, because the
  generated dates are not the source's PAIRED dates; protecting
  only the time axis makes the end date the child and all three
  agree. The time axis must stay protected because the
  within-patient date reordering owns it, and two repairs that
  each own one of the same columns undo each other.
  And the residual bar ALONE was not enough: a child that is one
  other column plus a small difference cleared it — a fixture's
  `visit_end = visit_start + span` has a residual of 0.8% of the
  start's spread — so the end date was computed as the start plus
  a constant and the length of stay VANISHED, which four
  constraint-repair checks caught by no longer having a violation
  to reproduce. The pair must beat its best SINGLE parent by a
  factor of four; measured, that ratio reads **1.000** for a
  noise second parent and **5.6e-14** for a real identity. A
  whole-number child is rounded, because least squares returns
  weights of 0.9999999999 and the `age_at_visit` identity was
  then false on every row by exact comparison while a tolerance
  said it held — the canonical fixture went from 21.4% to
  **100.0%**.
- **The close gap is no longer the open M0 item** — it clears on
  the repaired artifact and misses by 0.1 points without the
  repair. What remains on this goal is the *unrepaired* engine
  reaching the bar on its own. **The ring ceiling is REFUTED**
  (2026-11-07, RING-1): swept across skill over eight seeds the
  sweeps deliver adjacent correlation equal to the skill they
  were given — 0.97 → **0.949**, 0.99 → **0.980** — with no cap
  anywhere, and the shape gap at high skill is 0.059 sd against
  a 0.35 bar, which is the floor between two draws of the SAME
  blueprint. The recorded sentence compared this fixture at its
  own hardcoded skill of 0.75 against what a near-identity
  needs at 0.97. On the real extract
  `visit_start_date ↔ visit_end_date` is declared at skill
  0.9999 in both directions and comes out at rho **1.0000**.
  Pinned as checks; a genuine 0.78 clamp turns three red.
  Five further close misses sit on TOKEN INDICATORS, which are
  search scaffolding dropped before `generated.csv` is written
  and so unreachable by any rearrangement of the output; going
  after them through their set column was measured HARMFUL
  (close 46/57 -> 32/57) and is off by default.
- **HOW SEVERAL COLUMNS MOVE TOGETHER ACROSS VISITS IS MEASURED,
  RECORDED AND TRACKED** (2026-12-02, `synthkit/multivar.py`).
  Every criterion here graded either one column's own course or
  two columns WITHIN a visit, so a relationship that acts only
  ACROSS visits was invisible to all of them - and `generate`'s
  own report said so. A joint VAR(1) over up to eight columns on
  within-patient deviations now publishes `patients.cross_lag`,
  `compare` grades it entry by entry against the generated file,
  and `peek RUNDIR crosslag` reads it from the run directory.
  THE CONTROL ARM IS THE ARGUMENT: shuffling one column within
  each patient leaves its marginal BYTE-IDENTICAL and takes a
  measured coupling from +0.524 to +0.012, while that file passes
  `dynamics tracked`, passes `close`, and the gate reads MET.
  REPORTED, NOT GATED - a bar would change what a MET means on a
  threshold nobody has measured a basis for. Off-diagonal and
  diagonal are counted apart, because the diagonal restates the
  course `dynamics tracked` already grades. Entries whose own
  split-half floor reaches the bar are NOT READABLE and counted in
  neither bucket, which is what keeps collinear columns from
  reporting noise as structure without a ridge.
- **`dynamics tracked` is NO LONGER STRUCTURAL** (2026-11-07,
  DYN-1). It read 17/87 with "the engine is row-level and models
  no patient trajectory" beside it. An AR(1) on the latent
  deviation gives a patient a course, the rho is SOLVED against
  the source's own within-patient AR rather than guessed, and a
  column that IS the within-patient index is reproduced by
  position. Across two longitudinal shapes and three seeds the
  graded columns go 1.17 -> 2.17 on average, worse on NO arm,
  with `close` and `inverted` identical on every arm and a
  cross-sectional control grading zero columns.
  **THE REAL-EXTRACT CONTROL PAIR HAS NOW DECIDED IT**, same
  extract and seed, one flag apart: dynamics **21/93 -> 28/93**,
  close 133/148 -> 131/149, sign 145 -> 146, INVERTED 1 both
  ways. Seven more graded columns at a cost of about two close
  pairs, landing at 87.92% against an 87.9% bar where the
  control passed at 89.86%. **Still OFF by default**, because
  trading a comfortably-passing criterion for a marginally
  passing one is an operator's decision; the price is on record
  so the choice can be made. The mechanism transferred; the
  no-cost claim did NOT - our own nine-arm sweep read "never
  worse on close" because its fixtures relate only three pairs.
  And the real course is WEAK: the extract's latent deviation
  lag-1 is +0.351 over 45,608 pairs against 0.89-0.95 on every
  fixture, so the measured ~0.40 ceiling is not what binds
  here.
- *Superseded, kept so the trail is readable:* `close` at 76.5%
  against the 87.9% bar —
  and the seed sweep (76.5/80.6/80.2) says the gap is REAL, not
  noise. The real-data reading is complete: shapes survive
  (8/9, 7/7, 7/7 across seeds), published surfaces mostly do not
  (2/6 — the application machinery works, 787_2 tracks despite
  losing both pair members; the residue is the ring-adjacency
  ceiling plus 3 marginal misses), close drift concentrates in
  set-token relationships, and two inversions appeared on seed 37
  only (that file does not circulate).
- The mechanisms live on the reproduction fixtures (pressure
  family, attribution triangle) with measured gates; the
  synchronized final pass fixed surfaces on the fixture (2/5 →
  0/5 seeds failing) and did NOT transfer to the extract — the
  prediction was on record, and `peek surfaces` now diagnoses
  from the run directory.

**Time**: the RING CEILING is closed — refuted by measurement,
not solved, and the ~2–4 week estimate it carried is returned.
What remains is the *unrepaired* engine reaching the close bar,
plus one re-aimed question: since the sampler renders whatever
skill it is handed, a shape gap on a near-identical pair comes
from DISCOVERY's skill assignment or the curve. The September
`map_cuff` symptom cannot be re-measured — those columns are
not in the current blueprint, where the pressure variants
appear only as weak parents at skill 0.07–0.36.

---

## Goal 6 — Self-assessment for sign-off   **~100%**

*(2026-09-14: CLOSED — scripts/signoff.py ships the roll-up page;
read failing before it shipped, on a fixture shaped like the real
extract's current gate.)*

*(2026-09-09: +10 — the gate grew to eight criteria including shapes
and interaction surfaces, every criterion explains itself with an
inspect-it-yourself pointer, failures are enumerated in the
dashboard, and what-now guidance carries exact commands.)*

**What works, measured**
- `fidelity.json` + findings verdicts; `contradictions.find` (the
  report cannot disagree with itself), `find_blueprint` (the
  contract cannot disagree with itself — predicted a -20% row
  shortfall, run came out -27%); `invariants.find` (declared
  properties asserted row-wise, no source data needed);
  `scripts/m0_gate.py` (six criteria, honest exit code — currently
  5/6); `peek` views for post-hoc diagnosis without one-liners.
- The run explains its own limits in place: k-rule costs in tokens
  per row, per-column survival (patients per level vs the k floor),
  privacy-caused spread shortfalls attributed, invented columns
  named.

**What remains**
<!-- claim: signoff-rolls-up-gate-and-disobedience -->
- ~~M5's single sign-off artifact: one page a decision-maker
  signs~~ BUILT 2026-09-14, and this line was stale for eleven
  weeks afterwards: `scripts/signoff.py`
  has `build_signoff`, is wired as `synthkit signoff RUNDIR`, and
  rolls up THREE of the four - the gate, contradictions and
  disobedience, all read from `fidelity.json`.
<!-- claim: signoff-states-when-it-has-no-attack-numbers -->
- ~~What it does NOT carry is the MEASURED ATTACK NUMBERS.~~
  CLOSED 2026-12-06. The page took `blueprint.json`,
  `fidelity.json` and `provenance.json` and nothing else, while
  describing the attack posture in prose - so somebody signing it
  could reasonably believe the results were accounted for. It now
  accepts `--membership`, `--attribute` and `--linkage`, the same
  three files the determination package takes, renders each
  result BESIDE ITS POSITIVE CONTROL, and names a result whose
  battery recorded no control as not-evidence rather than
  rendering it as a pass. Supplied nothing, it says **THIS PAGE
  CARRIES NO MEASURED ATTACK NUMBERS** and points at what
  produces them - because an omission that reads as reassurance
  is the fault this project refuses everywhere, and it was
  sitting on the one artifact that carries a signature.
  `scripts/smoke_signoff.py` is new: the page a person signs had
  no suite at all, which is the gap this file already records for
  `peek.py` and `close_gap.py`.

**Time**: est. 3–5 days.

---

## Goal 7 — Vendor evaluation against planted truth   **~92%**

**What works, measured**
- `semisynth.plant/verify`: effects declared in standard
  deviations, planted +0.9/-0.5 recovered at +0.86/-0.44, a
  no-effect column reads +0.03, intercept solved not centered,
  achieved-vs-requested reported.
- `bridge.py`: measured marginals cross into the evaluation
  TableSpec as quantiles (every decile within 0.03 of a source sd
  on a column skewed 2.83); what does not cross is written on the
  artifact.
- The campaign/evaluator/gui machinery from the first engine runs
  offline and is demo-ready.

**What remains**
- ~~M1~~ DONE 2026-09-11: the loop ran end to end on 55,428
  real-shaped rows; ceiling/baseline/vendor produced, and the
  as-specified bar exposed as sitting above its own ceiling.
- ~~Repeatability~~ DONE 2026-09-18: `synthkit exam RUNDIR
  --effect col=BETA -o DIR` is the whole loop as one command —
  bridge, plant, ladder, baseline, showdown, report card — with
  per-stage echo and sentence refusals. The five-command version
  lost a day to a one-letter path typo.
- A real vendor in the vendor seat.

**Time**: vendor seat is a scheduling question, not a build.

---

## Goal 8 — AutoML competitor and report card   **~98%**

**What works, measured**
- `autosolver.py`: the deliberately modest floor (stdlib logistic
  regression, structurally blinded — trains on a shifted-seed
  table, never sees test labels). The ceiling/ours/vendor line
  exists in the campaign machinery.

**What remains**
- **THE M1 GATE'S OWN BAR IS MISCALIBRATED, and that is a
  correction rather than a shortfall.** It asked for AutoML v1
  "beating the naive baseline on all 3 planted mechanisms."
  Measured, that bar is wrong: on a LINEAR mechanism the naive
  baseline — stdlib logistic regression — *is* the right answer,
  so a model selector beating it there would mean beating the
  truth. The property worth asserting is NEVER WORSE, plus
  decisively better where the floor is blind, and that is what
  shipped and is pinned: 0 of 9 arms worse by >0.01, xor
  0.49–0.52 → **0.88–0.90**, curved 0.54–0.58 → **0.72–0.76**,
  and a correct TIE on linear where it names logistic regression
  the winner itself. This project has the precedent — the
  2026-09-11 real run's own finding was a bar demanding 0.700
  over a 0.698 ceiling, and the rule from it was to set bars
  beneath the ceiling or judge on gap. Same class of error, in
  our own gate.
- ~~The single report-card artifact from a real run~~ RUN
  2026-11-08. `CARD.html` from `run_dial1`'s four-arm showdown on
  the real extract, every figure read back spelled by the
  machine:

      tier            ceiling   floor   automl   vendor   bar
      strong-signal    0.7884  0.7611   0.7841   0.7611  PASS
      as-specified     0.7040  0.6872   0.6955   0.6872  FAIL
      weak-signal      0.6301  0.6248   0.6082   0.6248  PASS

  The exam has now run twice on the real extract on two
  DIFFERENT synthetic draws of the same cohort and reproduced
  itself — every tier within 0.006 and every GAP within 0.001 of
  September's 0.758/0.786, 0.683/0.698, 0.617/0.622. That is the
  computable ceiling's whole claim, and it had never been tested
  across two synthetic files of one cohort.
- **AND THAT RUN PUT MY OWN COMPETITOR BELOW THE STDLIB FLOOR ON
  THE WEAK TIER — 0.6082 against 0.6248 — against the "never
  worse than the floor" claim recorded below.** The cause is
  switching families on a difference the held-out selection
  slice cannot resolve: with little signal a bare argmax picks
  whichever family the noise favoured. Fixed by making the
  SIMPLEST family the incumbent and requiring a flexible one to
  beat it by `1/sqrt(min(pos, neg))` on the slice — the
  approximate standard error of an AUC, so the bar tightens as
  the slice grows. Worst weak-arm delta **-0.0123 → -0.0000**,
  with the xor and curved gains intact and the selector still
  naming different families by mechanism. My first attempt at
  that fix was UNREACHABLE CODE — it decided inside the loop and
  `FAMILIES` is ordered simplest-last, so every candidate was
  simpler than the incumbent and the branch never ran; both arms
  came out byte-identical including the -0.0123.
- **AND THE CARD NOW CALLS OUT A BAR TIGHTER THAN EVERY MEASURED
  GAP**, the milder form of the miscalibration it already names.
  The as-specified tier's 0.700 bar sits 0.004 under a ceiling
  of 0.704 — achievable, but by less than any solver on that
  tier left on the table — where in September it sat ABOVE its
  ceiling. Reported separately from the strict case, because
  they have the same fix for different reasons.
- ~~What remains is narrow and named: the competitor has been
  measured on three planted mechanisms, three seeds each, and
  the real extract's three tiers. It is not swept across cohort
  SIZE, and a selection slice carved from 120 rows is where the
  margin rule is least tested.~~ **SWEPT 2026-12-07, and it found
  a defect the sweep alone would have missed.** Four sizes x three
  mechanisms x three seeds, with the stdlib floor on the same
  split as the control: worst single-seed delta **-0.0031**, so
  never-worse-than-the-floor survives above 120 rows. And the
  margin rule is load-bearing, shown by a PAIRED probe rather
  than asserted - at **linear, 180 rows, seed 1** removing it
  switches to a random forest and loses **0.0938** to the floor,
  on the mechanism logistic regression is FOR.
- **AND THE PRICE IS LARGER THAN THE FIRST READING SUGGESTED.**
  The same rule BLOCKS real gains: at 180 rows on a curved
  mechanism it holds the incumbent and forgoes **+0.2738**.
  Refusing to act on a difference inside the noise costs the
  gains that sat inside the noise, and a rule described as safe
  without that number reads as free.
- **AND BELOW 120 ROWS THE CLAIM IS VIOLATED, WHICH THE MARGIN
  RULE CANNOT FIX - open, and pinned as a characterization test.**
  At 90 rows two cells read below the floor by more than the
  suite's own 0.01 tolerance (linear seed 2 at -0.0104, xor seed
  0 at **-0.0154**), and BOTH held the incumbent. No family
  switch happened, so tightening the margin cannot help. The
  candidate cause is that the two arms run DIFFERENT logistic
  regressions - the floor's `LogisticBaseline` against the
  competitor's own regularized one - named as a candidate because
  it has not been isolated.
- **AND MY FIRST CHECK FOR THIS WAS NOT A GUARD.** It used xor at
  120 rows and PASSED with the margin rule removed entirely; two
  arms that agree are one arm. The cell that discriminates had to
  be SEARCHED for, which is this project's own
  fixture-must-contain-the-thing rule: "a small cohort" was not
  specific enough.
- ~~A competitor beyond the stdlib floor~~ SHIPPED 2026-11-03:
  `synthkit.automl` tries three model families with light
  feature engineering (numerics as numerics, capped one-hots,
  and a MISSING INDICATOR per column, because being measured is
  itself a signal) and picks by held-out AUC on a slice carved
  from the TRAINING rows. Measured across three mechanisms and
  three seeds: **never worse than the floor** (0 of 9 arms worse
  by >0.01), and decisively better where the floor is blind —
  xor **0.49–0.52 → 0.88–0.90**, curved **0.54–0.58 →
  0.72–0.76** — while correctly TYING on a linear mechanism and
  naming logistic regression as the winner there. It records
  every family it tried with its score, refuses to hold a
  contest below 120 rows, and falls back to the floor saying
  **"this run is NOT a competitor result"** when scikit-learn is
  absent, so a report card cannot claim one that never ran.
  Registered as `automl`.

**Time**: both shipped and both run on the real extract.

---

## The milestone table, honestly

| Milestone | Agreed | Status 2026-09-01 |
|---|---|---|
| M0 fidelity core | Aug 29 | **CLEARS AFTER REPAIR, 2026-11-04 night.** On the extract the run was actually built from (`phase2_800`, accepted by the provenance guard): close **130/148 = 87.8% unrepaired**, one tenth of a point under the bar, and **133/148 = 89.9% after `repair_inversions --close`** - PASS. direction kept 145->146/148 = 98.6%. INVERTED 0. The repair is a verified PURE REARRANGEMENT of four columns, so the privacy posture is exactly what was published. Earlier readings of 87.6% / 76.5% were against a different cohort or the wrong source file; see the note below. **AND READ THIS ROW AS BEING ABOUT THE DELIVERED ARTIFACT, NOT THE ENGINE AS IT STANDS (noted 2026-12-08).** That output was generated at commit 203c4ae, 182 commits back, and re-scored with current measurement code - nobody had gated the current engine fresh until now. Three fresh fits and generates on the same extract read close **84.8% / 83.0% / 82.4%** across seeds 11, 37 and 20260731, so the shipped engine is five to nine pairs short of the bar on its own. What DOES improve is the absolute stop: zero own-column inversions on all three unrepaired, where this artifact needed the repair. |
| M1 evaluation loop | Sep 12 | **ASSEMBLED RUN DONE** - this line was stale. `docs/e2e/end_to_end.json` records a full pass: 24 score checks passed, attack verdict PASS, showdown ceiling 0.9104 against a vendor 0.7308 with `vendor_beats_ours` False. The 2026-09-11 real run went bridge -> plant -> three tiers -> showdown on 55,428 rows, and its own finding was a MISCALIBRATED BAR: the as-specified tier demanded 0.700 over a 0.698 ceiling, visible in one line only because the ceiling is computable from the planted answer. Remaining: `vendor_exam` route A is built and exercised, the vendor SEAT is scheduling rather than building. |
| M2 structured PHI | Sep 26 | not started; holds if begun within ~a week |
| M3 relational intake | Oct 17 | **detection DONE 2026-11-04** (`synthkit schema`, 3 fixtures, keys from the values, integrity reproduced). The remainder is now MEASURED rather than described: a lab value planted at 2.0x its visit's length of stay reads source **+0.906** and generated **+0.021** - fitting each table alone destroys the cross-table relationship. Pinned as a characterization check, so the day joint fitting lands it goes red and the claim gets updated with it. |
| M4 pattern ceiling | Oct 31 | 12/13 forest; ring survival is the open research item |
| M5 dials + sign-off | Nov 14 | **DONE 2026-11-03**, and the CIPHER CHAIN now runs end to end on the real extract (2026-11-05): released file VERIFIED as a faithful rearrangement (43 columns untouched, every distribution unchanged); a vendor who TRAINS on it goes from **+0.690 to -0.055** skill, **denied 0.744**; a vendor who SCORES our rows returns the key answer **EXACTLY**, no surrogate. The dial also reported its own ceiling honestly - asked -0.60, landed -0.24, reachable band [-0.284, +0.392] bounded by the four distinct values the dialled column holds, so the ask did not exist. |
| M6 free text | Dec 5 | decision gate at M2, intentionally unpromised |

Projected completion, carrying the observed ~1-week M0 slip through
the near milestones and holding the far ones: **without free text,
mid-November; with free text (if M2 says yes), mid-December.** The
original plan's estimate-quality caveat stands in both directions:
the last runtime estimate on this project was wrong by 30x, upward.

## Deployment — added 2026-11-04

Not one of the eight goals, and needed before any of them ship
to a hospital: `synthkit batch`, `synthkit/cloud.py`, a
`Dockerfile` and `docs/AWS.md`. The compute goes to the data —
`fetch_source` brings a source IN and there is no function that
sends one anywhere. Only allow-listed artifacts leave; the
source extract and `key.csv` are both refused by name and the
list cannot be extended by a flag.

**Updated 2026-11-23.** The absolute claim is gone, because it
stopped being true: the 800-patient deliverable's dataset and
dictionary were uploaded into a real bucket in the dev account,
which needed `AWS_CA_BUNDLE` because the network intercepts TLS.
`cloud.STATUS_VERIFIED` and `STATUS_OWED` carry the two lists
separately, the tool prints them, and `smoke_cloud` asserts
`docs/AWS.md` says the same — two places stating a deployment's
status is how they come to disagree. **Still owed: a `batch` fit
inside the account, under a task role, in the container.** The
upload that happened was a publish, not a fit, and the
credentials were a pasted session.

Four gaps closed on our side the same day, each of them a
capability that existed and could not be reached:

- **`synthkit publish RUNDIR DEST`.** `cloud.publish` was
  reachable only from `batch` after a fresh fit, so a run
  already on disk could not be published through the tool at
  all — and the rename a recipient asked for, which `publish`
  grew a parameter for, had no path to reach it. `--dry-run`
  lists what would leave **and what stays**.
- **`synthkit cloud-check DEST`.** A preflight that names its
  own cause: missing credentials, an expired session, a denied
  action, the wrong region, an unreachable endpoint, intercepted
  TLS, or a bucket policy requiring encryption — which arrives
  *as* an access-denied and reads like a permissions problem.
  Read-only by default; the canary write is opt-in, read back
  byte for byte, and deleted.
- **`synthkit cloud-policy`.** The least-privilege policy
  generated from what the code actually does — `s3:GetObject` on
  one object, `s3:PutObject` on one prefix, `s3:ListBucket`
  conditioned on it — printed with what it does *not* cover.
  Handing somebody "write a policy" hands them a guess.
- **`batch` forwards the fit's own flags.** It could pass only
  `--group-by` and `--max-rows`, so the one entrypoint a
  deployment uses could not reproduce the run we ship. A
  duplicate of an option it owns is refused on the RAW arguments,
  because argparse silently takes the last one.

Reviewed 2026-11-05 and **one real defect found by reading it**:
the image set `ENV OMP_NUM_THREADS=1`, which is the TEST-RUN
setting. Fixture frames spend more time starting threads than
computing — worth 35x to the net — but a real extract is 55,428
rows where the threads genuinely pay, and the net sets the
variable on its own subprocesses by `setdefault` so an image ENV
is exactly the outside value that beats it. Every production fit
in that container would have run single-threaded, silently.
Removed, with a check that fails if it comes back, plus the two
cheapest real assertions about a deployment nobody has built:
every `COPY` path exists, and the `ENTRYPOINT` names a console
script the package actually declares — a Dockerfile naming a
missing file fails only at build time.

## Weighted overall

## Proposed working order (updated 2026-09-23)

The 2026-09-09 order's five named steps ALL LANDED: the
end-to-end run (09-11), the seed sweep (09-10), the report card
(09-11), the sign-off page (09-14), the structured PHI scrub
(built 09-18, corrected by its first real read 09-22, confirmed
on re-read 09-23) — plus relationship dials and the one-command
exam runner (09-18). Durations are from now, deliberately not
dates:

1. **The team's try-to-break findings** from the kit handout —
   each becomes a check; the suite grows and the kit gets
   harder. ~days, interleaved with everything else.
2. **Goal 5 — the close-gap mechanisms**, on the reproduction
   fixtures where they now live (trim machinery: attribution
   flip, set-token drift; the ring ceiling is the research
   piece). ~2-4 weeks, then confirmation on the next real refit.
3. **Goal 1 — multi-table intake**, the last big unstarted
   piece. ~3-6 weeks.
4. **Goal 3 — per-claim receipts.** ~1 week.
5. **Goal 2 — the free-text decision gate**, governance first.
   ~2-3 weeks of engineering IF the gate says yes.
6. **Goal 4 — the per-class verification pass.** ~1-2 weeks.
7. **Goal 7 — a real vendor in the vendor seat**: scheduling,
   not building.
8. **Goal 8 and the research tail** — a challenger worth the
   name, the attribution-flip stabilization, the ring-adjacency
   ceiling: ongoing and unscheduled, because unknowns move dates
   and these are the genuine unknowns.

Equal-weighting the eight goals: **~96.6% complete** as of
2026-12-08 — 96, 97, 97, 96, 97, 100, 92, 98.

Moved 2026-12-08 (overnight): goal 1 95→96 and goal 4 95→96.
Goal 1 for closing M3's named "a child's VALUES are never
re-drawn from its parent" — measured on the diagonal shape the
assignment refuses, with the rank-one ceiling re-characterised as
a property of the ASSIGNMENT rather than of the link — and for
MT-7, a weak-coupling OVERSHOOT found in shipped code by
measuring on the strength the real extract has rather than the
one that made the mechanism easy to see. Goal 4 for answering
its one unresolved item: a 3-seed per-property noise floor
measures up to 6.29x too low, so the recorded dial-leak reading
could not settle its own question either way, and the matrix now
reports what a verdict's floor rests on. Neither goal is at 100%
and both remainders are named: Goal 1's rank-one ceiling is
arithmetic, and Goal 4 still owes the real-blueprint re-run at
twelve seeds.

Moved 2026-11-09 (overnight): goal 5 96→97, for a measured
fidelity gain and a new measure, and against an honest
correction of my own.

**Token co-occurrence is modelled.** Set tokens were drawn
independently within a row; the draw now reweights each pick
by the k-screened structure the blueprint publishes,
including tokens already drawn in earlier set columns. On the
real extract, paired through the full CLI at one seed and one
flag apart: **close 102/125 → 106/125**, and on the
re-measured 136-pair shared surface **110 → 113**. OFF by
default until it is measured across seeds — those arms are
running.

**Total variation distance is reported over EVERY pair.**
The gate's pair criteria are pass/fail on a correlation delta
over the pairs the source relates; TVD on discretised
distributions is continuous and covers all pairs, so it moves
when the engine moves and it sees a generator inventing
structure where there was none. It is the form MOSTLY AI and
SDV publish — first real-extract reading **accuracy 0.928**.
Reported, never gated: a bar would change what a MET means on
a threshold nobody has measured a basis for.

**And a correction that cost a feature.** A set-size coupling
was built, measured as a large win on a fixture, and then
REMOVED — because the fixture baseline was an artifact of my
own restricted discovery. Measured through the real CLI path
the engine already carries that structure: it routes a
derived-indicator relationship to its set column and
rearranges which row gets which drawn set. On the real
extract the feature moved the mean set-size correlation from
0.1499 to 0.1520 against a source 0.4210, and added two
scaffolding inversions. The checks that claimed otherwise
were rewritten to run through the CLI.

Moved on 2026-11-09: goal 3 95→97 and goal 5 95→96, both for
the same finding. A planted relationship of the kind that
DOMINATES the real extract - a set token driving a numeric,
about 110 of the 135 pairs its gate relates - was in neither
the answer key nor the noise list, so the instrument that
scores recall could neither credit nor penalise it, and
`bench_new_path.py` had no `--set-vocab` flag so it could not
build the column at all. The same shape as the `--lags`
finding the day before. Measured at 300 patients: the driver
is on 0.81% of 22,910 rows and lifts its child by 7.2 sd, and
the output carried **1.4%** of it.

The obvious cause was the search cap, and a paired arm at cap
60 REFUTED it: there the driver is expanded, published as a
parent by name, and the output still carries 1.4% - for 3.8x
the wall clock and one lost close pair. Reading the published
evidence instead of guessing found the real cause: the claim's
`effect` dict held only two noise parents. `_grid_for` sweeps
the 2nd to 98th percentile, so a binary indicator that is 1 on
under 2% of rows has every quantile at 0, the grid collapses
to one point, `effect_curve` returns None and the curve is
skipped with a bare `continue` - so the contract named the
driver as a parent and published no evidence for it, and
generation had nothing to apply. A binary column has two
values by construction.

With the grid fix, paired at cap 60 on one seed with one code
change: **1.4% → 83.9%** of the source relationship, curve
range +2.46 against a planted lift of 2.50, and **close 42 of
45 on BOTH arms with not one pair lost**. The fix is ADDITIVE
- above a 2% share the quantile grid already returned [0, 1] -
which is why a one-line change inside every effect curve in
the project reads ALL GREEN across 103 suites. On the
fixture's own vocabulary 91-92% of the tokens that clear k sit
under a 2% share, and 36 of the 72 MODELLED indicators do.
Goal 3 also gains `peek curves`, which lists every parent the
contract names and publishes no curve for - a parent
generation cannot apply was the read-but-not-used fault in the
one artifact generation reads, and nothing listed them.

NOT counted as more than this: the fix is INERT at the shipped
cap on that fixture, because ZERO relationships in either
blueprint there have an indicator PARENT - two arms that agree
are one arm, and that is a statement about the fixture. What
it buys on the real extract turns on how many sparse indicator
parents that blueprint has, which is a one-minute read of an
artifact already on disk and is not yet run.

Moved on 2026-11-08: goal 5 93→95 because the engine that SHIPS now
enforces arithmetic identities — it had only MEASURED them, while
the neural path has enforced them since September, and a length
of stay agreed with its own two dates on 11.9% of generated rows
against 100% in source. One module both halves call;
`interaction surfaces` goes 1/2 → 2/2 PASS and `shapes tracked`
4/9 → 5/9 with every other criterion unchanged. Also goal 3
90→95 because M4's bar — twelve of thirteen
planted kinds FOUND including the lagged one — is met on all five
seeds, and the reason it had not been was the instrument rather
than the engine: the bench never built the lag features the
pipeline builds, so the one kind needing them could not be found
by construction. Turning them on then exposed a real defect it
had been hiding — a lag parent folded to its base column and
applied at the SAME visit, inventing a 0.97 correlation on a pair
the source relates at 0.00 — and with that fixed the lagged
relationship is FOUND and SURVIVES on five seeds of five. Also
goal 1 90→95 because FOUR-hop cross-table couplings
are measured and the two things left named on M3 both turned out
not to be the gap — a chain composes, so a four-hop correlation
lands at 93% of source with ONLY the direct couplings enforced,
and the bound of three is already complete on a five-table
chain. What the measurement DID find is a real defect it was not
looking for: colinear targets on one link were collapsing onto a
single achieved number while `carried` read 1.00, and whitening
the score weights through each side's own correlation matrix
improves every one of ten multi-target links. Also goal 8 90→98 because the report card of record now
EXISTS — `CARD.html` from the real extract's four-arm showdown,
and the exam reproduced itself across two different synthetic
draws of one cohort to within 0.006 a tier and 0.001 a gap —
and because that run put my own AutoML competitor BELOW the
stdlib floor on the weak tier (0.6082 against 0.6248), which is
now diagnosed, fixed to −0.0000, and pinned. And goal 2 96→97
because LINKAGE is measured on the real extract, which takes
the Expert Determination package to TEN of eleven elements: the
measurable band was found by SEARCH (`--scan`) after both
hand-tried band arrangements failed at opposite ends — one with
no power, one with nothing scored. Earlier the same day: goal 2
94→96 for the determination run of record itself, each element
with the positive control that makes it worth reading, and the
gaps named rather than counted. Previously moved on
2026-11-07: goal 2 92→94 for two measured pieces, both of
which SAY what they do not cover. The Expert Determination
EVIDENCE PACKAGE (`synthkit determination`) assembles the ten
elements 45 CFR 164.514(b)(1) asks for from a run's own
artifacts, marks each present or **OWED**, exits 3 while
anything is owed, and refuses to call itself a determination —
that is a qualified person's to make. And the four unaccounted
differential-privacy stages now have mechanisms with a measured
price: a DP vocabulary **selection** at epsilon 3 keeps 12% of
what the k rule publishes on an 800-patient cohort, which is
why the k-anonymous aggregate release is not a shortcut taken
instead of DP. Previously moved on
2026-11-06, each for a measured reason: goal 1 78→90 (the
cross-table couplings are enforced and REACHABLE —
`synthkit relate`, with `--no-couple` as the named control arm
reading −0.028 against a source +0.892, and the rank-one
ceiling stated as arithmetic rather than a gap, and TWO-HOP
couplings that were never searched for — source +0.976,
before −0.000, after +0.981); goal 2 65→90
(ZIP detection with the sparse-ZIP3 half of the rule, web and
IP addresses, and an inventory naming this tool's coverage
across all 18 Safe Harbor categories — verified on the real
extract with ZERO false positives); goal 3 82→90 (per-claim
receipts as a formal artifact, recomputing nothing, each
stating what it does NOT establish). Previously 86.5% on
2026-11-05 — 78, 65, 82, 95, 90, 100, 92, 90. Moved that week,
each for a measured reason and not a feeling: goal 1 75→78
(multi-table detection landed on real OMOP tables, and the
cross-table gap is now a number rather than a caveat); goal 3
80→82 (every declared edge is accounted for, so the gate's
denominator can be audited); goal 4 90→95 (the cipher chain ran
end to end on the real extract — verified rearrangement, denied
0.744, exact recovery, and both recovery routes measured); goal
5 85→90 (M0 `close` clears on the repaired artifact, 89.9%
against an 87.9% bar, and misses by 0.1 points without it);
goal 7 90→92 (route A exercised against a planted answer).
**The percentages are judgments; the numbers beside them are
not.** (Earlier: ~78%, goal 2 60→65 on 2026-09-23 — the
real-extract read, its three detector lessons, and the
confirming re-read.) Core complete in roughly
**6-7 weeks from 2026-09-23** — early November — with free text,
if its gate says yes, adding ~6 weeks beyond. The unweighted
number understates the risk profile: what remains is mostly
breadth (multi-table, receipts, verification) plus two genuine
unknowns — the `close` gap and the cycle ceiling — and unknowns,
not assembly, are what move dates.

## Research tail, added 2026-10-27

Two items from the UM-tool sizing question, which asked for the
smallest cohort carrying the patterns that matter and got the
answer that the trade runs the other way.

### Temporal predictive modelling — within-stay trends   **TODO**

The delivered engine is row-level: a synthetic patient is a genuine
person-shaped bundle of visits, but a patient's course over TIME is
not modelled. Measured consequence: within-patient persistence
falls 0.4952 -> 0.1568 on the extract, and it falls on a thin
cohort too (0.3939 -> 0.0869), so it is structural rather than a
sizing problem. Any rule depending on a trend inside one admission
-- "haemoglobin falls 2 g/dL in 24h" -- cannot be exercised at any
patient count.

**The approach, as proposed by the operator and worth recording
because it sidesteps the obvious objection.** Fit a model on the
REAL patients' courses that learns what happens next given a
patient's current state, then use it to extend each synthetic
patient forward from their first visit. The reason this beats
modelling whole trajectories: learning TRANSITIONS pools evidence
across the entire cohort, where a trajectory SHAPE would need k
patients sharing a near-identical course. "Haemoglobin tends to
fall after this diagnosis" is fittable from every patient who had
it, so the thin-cell arithmetic that kills three-way combinations
does not bind the same way.

Three gates, cheapest first, and the first can kill it outright:

1. **Is the signal in the extract at all?** The tidy file is one row
   per visit. If serial measurements inside a stay were collapsed at
   extraction, no model can synthesise what the source does not
   contain. One query answers it.
2. **Sample, do not predict.** A point prediction gives the
   conditional MEAN and every synthetic patient's labs then glide
   smoothly - nobody ever drops two points in a day, which is the
   rule the work exists to support. It needs the conditional SPREAD
   too, heteroscedastic, which is the residual-profile machinery
   this file already records (source grew 1.85x where generation was
   flat at 1.02x until it was published).
3. **A course is more identifying than a visit.** The weights-leak
   adversary already reads 0.776 FAIL at width on the row-level
   engine; a sequence model trained on 800 trajectories has few
   examples to interpolate between, so its nearest plausible path
   may be a specific real person's. Run the nn-ratio tripwire and
   the membership battery against generated trajectories BEFORE
   building, not after.

Recommended shape: a two-week spike that answers all three with
numbers, not a build. The rules engine's lag machinery is a crude
version that already works (persistence within 0.15 on 28/34
columns on the real extract) and carries two known defects - a lag
parent can be dropped silently by cyclic refinement, and the
within-patient lag-1 estimate was attenuated 0.453 against a true
0.700. Those are the starting points if the spike says go.

### Complex combination patterns   **IN PROGRESS**

Three-way structure reads 0.000 into the synthetic data, and the
three causes need separating because they imply different work:
thin cells below the k floor (more patients fixes it), the
denoising regularizer discarding thin structure BY DESIGN (the same
change that took the membership adversary 0.776 -> 0.569), and the
engine losing three-way even on ample fixture data (two-way XOR
survives every seed; the 3-way mostly dies). Only the first two are
data-quantity problems.

**Done 2026-10-27: the measure can now SEE the clinical shape.**
The combinations a UM tool asks about - "infection diagnosis AND
high WBC AND intravenous antibiotic" - are two set tokens and a
lab. Set columns reach the report as semicolon-joined strings, so
`pd.to_numeric` made them NaN; and even expanded, `three_way`'s
`nunique >= 8` floor rejected the 0/1 indicators. The pattern class
the page is most asked about was outside the page TWICE OVER.
Tokens now expand through `sets.vocabulary` - the same screener the
generator uses, so the report and the engine cannot disagree about
what is publishable - and genuine binary indicators are admitted
(a CONSTANT column is not). A planted three-way spanning two set
tokens and a lab is found, with both mutations watched red.

NOT yet known: whether any such combination exists in the real
extract. The next real run answers it, and the expansion count is
printed so an unexamined token is distinguishable from an absent
pattern.
