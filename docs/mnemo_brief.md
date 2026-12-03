# SynthKit — live brief for Mnemo (2026-11-25)

Measured figures only. If asked something not here, say it is not
measured rather than estimating.

## One sentence
SynthKit studies the patterns in real patient records, writes them
down as a readable list, and builds new patients from the list. No
real record is ever copied. It also GRADES stand-in data, including
its own.

## The dataset we can hand over
`dev\handover_rv11\` on the data machine. 11 files; the data itself
is `generated.csv` — 57,684 visits, 800 patients, 44 columns.
Chosen from four runs by a rule written down BEFORE the numbers were
read. A 5x version exists (284,436 visits, identical pattern list).
It is NOT yet anywhere Yesha can reach — that is the AWS request.

## The scorecard, in plain terms
All-or-nothing: only completely right counts as a pass.
- Nothing runs backwards — 0 reversals — PASS (the one we refuse to
  ship on; a reversed relationship is worse than a missing one)
- Every field filled in as often as real life — 42 of 42 — PASS
- "Nothing recorded" as common as real life — 4 of 4 — PASS
- Relationships point the same way — 134 of 151 — FAIL
- ...and are about as strong — 127 of 151 — FAIL
- Individual codes appear as often as they do — 94 of 96 — FAIL
- Relationships that bend keep their bend — 31 of 42 — FAIL
- Effects depending on two things at once — 16 of 57 — FAIL
- A patient's course over time — 40 of 92 — FAIL

151 = relationships found in the real data strong enough to check.
Quality went 43% -> 81% -> 85% on "about as strong", against a
target of 88%. The count grew 94 -> 151, so it is a better score on
a 60% bigger test: 76 came through properly, now 128.

## We made our own tests harder
One check was grading 9 of 281 things — 3% of the work, scored on
that 3%. Another looked at 7 of 75. Both fixed. The first thing the
fixed version found was the largest error in the file (body weight
against age). So some failures are NEW INFORMATION, not new faults.

## Privacy — always quote the control beside the number
- Can anyone tell who was in the original group: we read 0.51-0.55,
  guessing is 0.50, a cheating version reads 1.00 CAUGHT
- Does it help guess something private: -0.006, cheat +0.229 CAUGHT
- Did it memorise: 1.12x, a memorising system 9.7x CAUGHT
Never publish anything fewer than TEN patients share. Counted in
PATIENTS not visits. Cost: about 9 in 10 diagnosis codes cannot be
published — a real limit on rare-condition work.

## Newest capability: clinical notes
We generate the notes too, from the stand-in patient's own record,
AND hold a list of exactly what is true in each. So a note-reading
tool can be marked exactly. On 789 real encounters a simple keyword
reader invented 427 statements; a careless one invented 2,247. Our
own notes make 3,311 statements with ZERO unsupported, and a planted
falsehood was caught 789 of 789.
The trade worth explaining: a keyword reader gets 100% of plain
negations wrong ("patient denies chest pain"). Fix that and it fails
the harder ones — "no family history of diabetes, patient IS
diabetic" — dropping to about 1 in 5. Neither is better; they are
differently wrong, and the test says how.

## Prente: six of nine capabilities testable
CAN TEST: readmission/utilisation flags; structured encounter
summaries; missing-data handling; source-field traceability; speed
and repeatability.
PARTLY: expected vs actual length of stay (we hold actual).
BLOCKED: assigning the billing group (DRG); flagging the
complications that raise the tier; separating main from secondary
diagnosis.
Why blocked: a DRG is set by which diagnosis was the MAIN reason for
admission, which conditions count as complications, procedures, and
where the patient went. Our file has none of those four markers.
TWO of the three are ONE data request away — the hospital system
records whether a condition was present on arrival; it was dropped
when this file was assembled. Same for lab timestamps.
Scope gap: they asked for adult medical patients managed by the
hospitalist team; ours is ~789 inpatient visits, unfiltered.

## If asked about giving Dr D the answer key
Give ALL explanatory variables at full fidelity. Split the delivery:
a development set WITH answers, and a scoring set with the answer
SCRAMBLED. We keep the true values and the exact un-scrambling.
Measured: scrambling the OUTCOME took a vendor from +0.433 to
-0.111 (worse than guessing); scrambling a PREDICTOR denied nothing
(-0.025), because a model routes around one corrupted column.
A score ABOVE the computable ceiling means something leaked.
Say it as being in HIS interest: a blind score is evidence he can
show the next hospital; a score with the answer key in hand is not.

## AWS: what is done, what is owed, what we are asking for

WHAT THE 3 DEC CALL SETTLED, and it supersedes the 25 Nov
"nothing currently for SynthKit": she asked the model question
directly - she had read "not required" beside something that
read yes - and the answer was given. Her own summary of the
scope, in her words, is **S3, ECS, and CloudWatch logs**. That
is correct and matches what the code does.
- NO Bedrock model. Verified: zero references in pipeline,
  generate, blueprint, discover, cloud, sets, multivar and
  dynamics. Bedrock lives only in the optional
  describe-in-English compiler and the local bench.
- NO Lambda. Zero references anywhere. The workload is one
  Fargate task.
- NO Neptune, and no database of any kind.
- Exactly ONE AWS client is constructed in the whole codebase:
  `boto3.client("s3")`.
She is handing the account over to us.

OWED BY US, ONE THING, and it is not a code change: open a
ServiceNow ticket for an SSL certificate. In SNOW, not by
email; there are templates for certificate requests; it is
INTERNAL and not external, which she named as the box people
get wrong. Then share the TICKET NUMBER with her - she creates
the CSR herself because she needs the private key to import it
into AWS. The SLA is 30 days, so it may be next week.

AND THE HOSTNAME IS NOT KNOWN, which blocks the form. A
certificate request needs a Common Name, and SynthKit SERVES
NOTHING - the deployment entrypoint is `synthkit batch`, a task
that reads one S3 object and writes one S3 prefix, with no
endpoint and no load balancer. The only thing that serves HTTP
is the local bench on localhost. So the certificate is for
something in the HANDOFF - the site she says we cannot load
until it lands - rather than for the tool, and the hostname has
to come from her. Worth confirming it is not another leftover
from the Grievance POC, which is where Neptune and
VPC-attached Lambda came from.

AND IT IS NOT THE TLS PROBLEM WE ALREADY HIT. Ours was
AWS_CA_BUNDLE: the network intercepts TLS, so boto3 did not
trust the chain, and the fix is a CA bundle PEM - client-side
trust, no CSR and no private key. Hers is a SERVER certificate
imported into AWS. If anyone says the certificate ticket
resolves our TLS issue, it does not; that one is already
solved and recorded in `cloud.py`.
This was the subject of the 25 Nov meeting with Hari and
Brittney. A written document with the full detail is on both
machines:
`SYNTHKIT_AWS_ASKS_2026-11-24.html`.

The shape of it: compute goes to the data. The tool reads ONE
object from S3, writes a fixed list of files to ONE prefix, and
runs as a Fargate task — ECS on Fargate. There is no function in
it that sends a source anywhere, and that absence is deliberate.

DONE, and each of these was run rather than assumed:
- A real upload into a real S3 bucket in the dev account has
  already happened — the dataset and the data dictionary.
- It needed a certificate bundle — AWS_CA_BUNDLE — because the
  network intercepts TLS. We never turned verification off.
- The container builds, runs as a non-root user, carries its own
  test net, and holds no patient file of any kind. That was
  checked by scanning the built image, not by reading a config —
  a spreadsheet was found inside it that way, and removed.
- A full fit runs end to end INSIDE the container.
- Both chip types build and run. We name the chip type explicitly
  because a mismatch fails in a way that looks like a broken
  image rather than a wrong setting.

OWED — four things, and every one needs the account, not more
code from us:
- The tool has never run against an S3 source and prefix.
- No run has ever used a task role. Everything so far used a
  pasted session, which is not what a deployment uses.
- The container is not in their registry (ECR) and no task
  definition is registered.
- We have never written to a bucket that requires server-side
  encryption, so the SSE path is code and tests, not a
  measurement.

WHAT THE 2026-11-25 REVIEW ACTUALLY SETTLED, and it was not
much for us: the asks below were NOT raised — the standing
answer given was "nothing currently for SynthKit" — and the
outstanding resource request to Brittney was deferred to a
later call. So treat all of this as still outstanding.
Three things did land:
- The cost-allocation tag value for this project is `synthkit`,
  lowercase, no department prefix. The MCP work needed a prefix;
  ours does not. The tag KEY was not agreed, and a key has to be
  ACTIVATED in Billing before it reports anything — an
  unactivated key looks identical to no tag at all.
- Stated priority: grievance first, SynthKit next, PFT lowest,
  with PFT development starting mid-December.
- Bedrock permissions were pruned: Sonnet 3.5, Sonnet 3.7,
  Haiku 3 and Haiku 3.5 removed; Sonnet 4.5, 4.6, Haiku 4.5 and
  Titan kept. IF ASKED WHETHER THAT AFFECTS US: no. The fitted
  path imports no model at all — checked, zero references in the
  pipeline, generate, blueprint, discover and cloud modules.
  Bedrock is only the optional describe-in-English compiler. Two
  of our own documents pointed at Sonnet 3.5 and were corrected.

THE NINE ASKS, in the order they unblock things:
1. A bucket, a prefix, and the extract staged at a known key.
2. A task role. We supply the policy — they do not write it.
3. A container registry — ECR — and permission to push to it.
4. Does the bucket require encryption — server-side encryption,
   SSE, AES256 or KMS — and if KMS, which key ARN.
5. The network: VPC subnets, security group, and whether a
   private subnet has an S3 VPC endpoint or egress.
6. A CloudWatch log group and the region.
7. Confirm the execution role — usually their existing
   ecsTaskExecutionRole — and the CPU architecture, X86_64 or
   ARM64.
8. Does traffic from inside their network get intercepted the way
   it does on the laptops.
9. Confirm the cost-allocation tag KEY and activate it in
   Billing. The value `synthkit` is already in the task
   definition we hand over; without the key an otherwise
   correct tag attributes nothing.
Items 1 to 3 unblock a first run. 4 to 6 are needed before that
run will succeed. 7 to 9 are one-word answers or a console
setting.

WE HAND THEM TWO FINISHED ARTIFACTS so nobody guesses: the IAM
policy for the task role and the ECS task definition JSON, both
generated from what the code actually does. Every gap in them is
marked and listed by name.

SIZING, measured on a fit at the real extract's scale: about ten
minutes of wall clock, just under a gigabyte of memory at peak.
The number that matters is the processor time — roughly 1,050
seconds of user time and 1,900 of system time, so the fit used
about five processors at once. On two, it takes three to five
times as long. SAY THIS IF TIMEOUTS COME UP: a timeout set at ten
minutes would kill a healthy run. The task defaults are two
processors and eight gigabytes — nearly nine times the measured
peak, deliberately, because the real extract is wider than the
fixture and this project once died allocating one and a half
gigabytes in a single step. If someone asks why so much headroom,
that is the answer; it is not a measurement of what it needs.
These are measured on a fixture at the extract's scale on a
laptop — NOT a measurement of their cloud.

WHAT CAN EVER LEAVE: sixteen named files, and nothing else. A
request naming anything off that list is refused by name, and a
request mixing allowed and refused files is refused whole — a
half-finished upload that looks complete is worse than a clean
failure. The source extract is not on the list and cannot be
added by a setting.

IF ASKED WHAT GOES WRONG FIRST: the encryption one. A bucket that
requires encryption rejects the upload as a PERMISSIONS error, so
somebody gets sent to the wrong console. The tool tests for that
specifically and before the generic permissions check.

ONE THING WE FOUND AND ARE VOLUNTEERING: the file that records
how a deliberately scrambled release was scrambled was on the
upload list and should not have been. Released file plus that
record reconstructs the withheld values exactly. We demonstrated
it rather than assumed it, removed it, and added a test. No harm
done — the one real upload was the dataset and the dictionary,
and no scrambled release has ever been published. We are raising
it rather than waiting for a reviewer to find it.

## Never claim
Do not claim an Expert Determination — we have ten of eleven
elements measured; a qualified person writes the eleventh.
Do not call the output differentially private.
Do not quote AWS dollar figures.
Do not say SynthKit "runs in AWS" or "is deployed". It runs in a
container on our side and has uploaded to a bucket once. It has
never run inside their account, under a task role, or from their
registry.
Do not promise a date for the first cloud run — it depends on the
eight asks above, not on us.
