"""The clipboard transfer's traps, encoded so they cannot recur.

Two cmd quirks broke the same hand-rolled transfer twice on
2026-12-09/10, and both were invisible until every chunk had been
sent. The fix is `send_clip.py`; these are the checks that make
the fix load-bearing rather than a comment.
"""
import base64
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import send_clip as S                                 # noqa: E402

FAIL = 0
RAN = 0


def check(label, ok):
    # THE COUNT IS PART OF THE SUCCESS MARKER. The net parses
    # `All (\d+) checks passed` - a suite whose every check
    # passes but prints no number is recorded as FAILED, which
    # is what happened to this file on its first net run.
    global FAIL, RAN
    RAN += 1
    print(("ok   " if ok else "FAIL: ") + label)
    if not ok:
        FAIL += 1


print("-- the digit-before-redirect trap --")
# MEASURED: `echo CHUNK>>f` where CHUNK ends in a digit makes cmd
# read `1>>` as a file-descriptor redirect and the chunk is lost
# with no error - 711 bytes delivered as 81.
for d in "0123456789":
    c = S.append_cmd("QUJD" + d, "%USERPROFILE%\\x.b64")
    check("a chunk ending in %s is not read as a redirect (%s)"
          % (d, c.split()[-2] + " " + c.split()[-1]),
          (d + ">>") not in c and " >>" in c)

print()
print("-- the rewritten-nul trap --")
# MEASURED: the bridge rewrites `nul`, so `del /q f 2>nul` never
# runs and the next chunks append to the previous failed attempt -
# a file that should have been 948 bytes arrived at 1071.
cc = S.clear_cmd("x.b64")
check("the clear step uses no cmd redirect at all", ">" not in cc)
check("and does not mention nul, which the bridge rewrites",
      "nul" not in cc.lower())
check("it is a real truncate rather than a delete",
      "del " not in cc.lower() and "open" in cc)

print()
print("-- a verdict must be a word the MACHINE computes --")
# Digits do not survive the screen channel: this project has
# recorded 0 reading as 6, as 8 and as @.
vc = S.verify_cmd("x.b64", "x.txt", "deadbeef", 10)
check("MATCH is not a literal in the command, so the command's "
      "own echo cannot satisfy a grep for it",
      "MATCH" not in vc)
check("neither is DIFF", "DIFF" not in vc)
check("both are built at runtime instead",
      S.chr_expr("MATCH") in vc and S.chr_expr("DIFF") in vc)
check("and the expected digest is built the same way, so it "
      "cannot be matched out of the echo",
      "deadbeef" not in vc)
check("chr_expr never contains its own word",
      all(w not in S.chr_expr(w) for w in ("MATCH", "DIFF", "PEARL")))

print()
print("-- chunking round-trips --")
raw = ("Both buckets exist - a message with digits 1234567890 "
       "and punctuation, long enough to need several chunks. " * 6)
b64 = base64.b64encode(raw.encode("utf-8")).decode("ascii")
parts = S.chunk_b64(b64)
check("it takes more than one chunk, or this proves nothing",
      len(parts) > 1)
check("rejoining the chunks reproduces the base64 exactly",
      "".join(parts) == b64)
check("and decoding it reproduces the message",
      base64.b64decode("".join(parts)).decode("utf-8") == raw)

print()
print("-- verify as you go, not at the end --")
src = (ROOT / "scripts" / "send_clip.py").read_text(encoding="utf-8")
body = src.split("for i, c in enumerate(", 1)[1]
body = body.split("print(_run(verify_cmd", 1)[0]
check("the size is checked INSIDE the per-chunk loop - both "
      "recorded failures were invisible until the end precisely "
      "because nobody looked here",
      "size_cmd(" in body)

print()
print("-- it refuses a help request properly --")
r = subprocess.run([sys.executable,
                    str(ROOT / "scripts" / "send_clip.py"), "--help"],
                   capture_output=True, text=True, timeout=60)
check("--help exits 0 rather than being read as a failure",
      r.returncode == 0)
check("and it does not transfer anything on a help request",
      "CLEARED" not in r.stdout)

print()
if FAIL:
    print("%d of the checks failed." % FAIL)
    sys.exit(1)
print("All %d checks passed." % RAN)
