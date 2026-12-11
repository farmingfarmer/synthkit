# SynthKit — source material for a one-pager

Written 2026-12-11 for someone summarising SynthKit for an
audience that does not work on it. Every figure here is measured
and dated; nothing is an estimate. Cut it down freely, but if you
move a number, keep the sentence that qualifies it — most of them
mean something narrower than they look.

## What it is, in one sentence

SynthKit builds synthetic clinical datasets that keep the
statistical shape of a real extract while containing none of its
records, and it measures how well it did rather than asserting it.

## The problem

Sharing real patient data with a vendor, a researcher or a model
is slow and risky. Sharing nothing means they cannot build or
evaluate anything. The usual middle ground — de-identified real
records — still contains real people, so it still needs the slow
path.

The core rule here is different: **real data teaches parameters;
generation never touches a record.** SynthKit measures the
extract, writes down what it learned as a reviewable contract,
and then generates from that contract alone. No row of the output
is derived from any row of the input.

## Two ways in

**From a real extract.** Point it at tables. It measures the
distributions, the missingness, the contamination and the
relationships between fields — including curved ones a
correlation cannot express — and hands back a contract in which
every number is editable and auditable.

**From a description.** Write what you need in plain English. It
compiles that to a strict specification, plants known structure
and known mess, and keeps a record of every corruption it made —
so a tool's output can be scored against truth somebody planted
rather than against an opinion.

## The privacy position

This is the part worth being precise about, because it is where
the tool differs most from the alternatives.

- **Nothing published is one person's value.** Where a bound is
  needed, it is the average of the ten most extreme patients, not
  the most extreme patient.
- **The threshold counts people, not rows.** One patient seen two
  hundred times cannot set a published figure alone.
- **The attacks are run, with controls that can fail.** A clean
  score from a test that cannot fail is worthless. So every
  privacy measurement runs twice: once honestly, and once against
  a deliberately leaky generator. The second must be caught, or
  neither number counts.

Measured results, and **read the attribution carefully — the
figures belong to different things**:

| test | result | the control |
|---|---|---|
| can an attacker tell who was in the cohort | worst 0.52, where 0.50 is a coin flip | a leaky generator is CAUGHT at 1.00 |
| does the release help guess a sensitive field | -0.0055 — no better than on a non-member | a leaky generator fires at +0.2289 |

**The membership figure is from a test cohort, not the real
extract.** We call it a floor rather than a certificate. It is one
cohort shape at one threshold, and it is not a release decision
for a different cohort.

A separate and more aggressive battery has been run on the real
extract. It read 0.514-0.551, with the republish control caught
at 1.000. But it ran against our experimental second engine, not
the one that produced the delivered file — so it must not be
quoted as though it certified that file.

**What this is not:** it is not a formal differential-privacy
guarantee for the whole pipeline, and we do not claim one. Ten of
the eleven elements an expert determination asks for have been
measured on this cohort; the eleventh is a scope judgement a
qualified person has to write, and no tool can supply it.

## How we know it works

Every claim is backed by a check that has been watched failing
before it was trusted — a test that cannot fail proves nothing.
The current suite is **150 test suites and 5,142 checks**, run
green end to end.

The output is graded against the source on nine criteria. On the
real extract, unrepaired, across three independent runs:

- **Relationships pointing the wrong way: zero, on all three.**
  This is the one result treated as a stop — a reversed
  relationship reads as a finding and is worse than a missing
  one.
- Relationships retained closely: 82–85% against an 88% bar — a
  real gap, named, with the remaining misses tracked to five
  specific field pairs.

We publish the failures. The gate is a floor, not a marketing
number.

## What it does not do

Stated plainly, because a tool that hides its limits costs more
than it saves.

- It models fields and the relationships between them. It does
  **not** currently model a patient's full trajectory through
  time.
- Structure involving three or more fields at once needs roughly
  3,200 patients to detect reliably; this cohort has 800. That is
  a limit of the data, not of the method.
- The synthetic data is for building, testing and evaluating. It
  is not a substitute for real data in a study whose conclusion
  depends on the real values.

## Where it is

Working on a real 800-patient, 55,428-row clinical extract.
Output, a data dictionary and a sign-off page have been produced
and reviewed. The remaining work is fidelity on named field
pairs, not plumbing.
