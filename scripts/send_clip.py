"""Put a message on the data machine's clipboard, once, correctly.

WHY THIS IS A TOOL AND NOT A NOTE. The same transfer was
hand-rolled three times on 2026-12-09/10 and broke twice, both
times on a cmd quirk that is known and written down:

  `echo CHUNK>>f`  a base64 chunk ending in a DIGIT makes cmd
                   read `1>>` as a file-descriptor redirect, so
                   that chunk silently vanishes. Measured: 711
                   bytes delivered as 81.

  `del /q f 2>nul` the bridge rewrites `nul`, so the delete never
                   runs and the next chunks append to the
                   PREVIOUS failed attempt. Measured: a file that
                   should have been 948 bytes arriving at 1071.

Both were caught only after all chunks were sent, because the
size was checked at the END. A note telling the next person to
remember two cmd quirks and verify as they go is the weaker half
of a fix; this file IS the fix, and the quirks are encoded as
pure functions a check can fail on.

EVERY VERDICT IS A WORD THE MACHINE COMPUTES. Digits do not
survive the screen channel - this project has recorded 0 reading
as 6, 8 and @ - so sizes are for the log and MATCH/DIFF decides.
And every answer word is built with chr() so the command's own
echo cannot satisfy the grep that reads it.
"""
import argparse
import base64
import hashlib
import io
import os
import subprocess
import sys
import time

HANDS = os.path.expanduser("~/ai_copilot/hands")
CHUNK = 350


def chunk_b64(text, size=CHUNK):
    """Split base64 into pieces small enough to type reliably."""
    return [text[i:i + size] for i in range(0, len(text), size)]


def chr_expr(word):
    """A python expression building `word` from chr() calls.

    THE COMMAND'S OWN ECHO MUST NOT CONTAIN THE ANSWER. The bridge
    prints the command above its output, so a literal marker in
    the command satisfies any grep that reads the screen - this
    project has recorded six probes returning their own command
    text. Building the word at runtime makes that impossible at
    the source rather than at the match.
    """
    return "+".join("chr(%d)" % ord(c) for c in word)


def append_cmd(chunk, path):
    """Append one chunk to `path` on the remote machine.

    THE SPACE BEFORE `>>` IS LOAD-BEARING. Without it a chunk
    ending in a digit is read by cmd as a file-descriptor
    redirect and the chunk is lost with no error.
    """
    return "echo %s >>%s" % (chunk, path)


def clear_cmd(path):
    """Truncate `path`, without a cmd redirect.

    NOT `del /q path 2>nul`: the bridge rewrites `nul`, the
    delete does not run, and the transfer silently appends to
    whatever the last failed attempt left behind.
    """
    return ('python -c "import io;io.open(%s,%s).close();print(%s)"'
            % (chr_expr(path), chr_expr("w"), chr_expr("CLEARED")))


def size_cmd(path):
    """Cumulative size, checked after EVERY chunk rather than at
    the end - which is the only reason either bug above survived
    to be delivered."""
    return "for %%I in (%s) do @echo SIZE=%%~zI" % path


def verify_cmd(b64_path, out_path, digest8, nbytes):
    """Decode and answer MATCH or DIFF - a word, not a digit."""
    return ('python -c "import base64,io,hashlib;'
            'd=io.open(%s).read().split();'
            'b=base64.b64decode(%s.join([]).join(d));'
            'io.open(%s,%s).write(b);'
            'print(len(b),%s if hashlib.md5(b).hexdigest()[:8]==%s'
            ' else %s)"'
            # `chr(0).join([])` is an EMPTY STRING with no quote
            # character in it - the command crosses a shell that
            # mangles nested quoting, so the joiner is built
            # rather than written.
            % (chr_expr(b64_path), "chr(0)",
               chr_expr(out_path), chr_expr("wb"),
               chr_expr("MATCH"), chr_expr(digest8),
               chr_expr("DIFF")))


def clip_cmd(out_path):
    """Set the clipboard and report its length in one command, so
    the set and the read-back cannot describe different states."""
    return ('powershell -NoProfile -Command "Set-Clipboard -Value '
            '(Get-Content -Raw -Encoding UTF8 %s); '
            'Write-Output (Get-Clipboard -Raw).Length"' % out_path)


def _run(cmd, tail=4):
    for pre in (["focus"], ["key", "esc"]):
        subprocess.run([HANDS] + pre, capture_output=True, timeout=120)
        time.sleep(1)
    r = subprocess.run([HANDS, "run", "--wait", "--no-clear", cmd],
                       capture_output=True, text=True, timeout=300)
    out = r.stdout
    if "--- output ---" in out:
        out = out.split("--- output ---", 1)[1]
    return "\n".join(out.strip().splitlines()[-tail:])


def send(text, name="clip"):
    raw = text.encode("utf-8")
    b64 = base64.b64encode(raw).decode("ascii")
    digest8 = hashlib.md5(raw).hexdigest()[:8]
    b64p = "%%USERPROFILE%%\\%s.b64" % name
    txtp = "%%USERPROFILE%%\\%s.txt" % name

    print(_run(clear_cmd(b64p)))
    for i, c in enumerate(chunk_b64(b64), 1):
        _run(append_cmd(c, b64p))
        time.sleep(1)
        # VERIFY AS YOU GO. Both recorded failures were invisible
        # until the end precisely because nobody looked here.
        print("  chunk %d -> %s" % (i, _run(size_cmd(b64p), tail=2)))
    print(_run(verify_cmd(b64p, txtp, digest8, len(raw))))
    print(_run(clip_cmd(txtp)))
    print("expected length %d, expected digest %s" % (len(raw), digest8))


def main():
    ap = argparse.ArgumentParser(
        description="put a message on the data machine's clipboard")
    ap.add_argument("--file", required=True,
                    help="file holding the message text")
    ap.add_argument("--name", default="clip")
    a = ap.parse_args()
    send(io.open(a.file, encoding="utf-8").read().rstrip("\n"), a.name)
    return 0


if __name__ == "__main__":
    if any(x in ("-h", "--help") for x in sys.argv[1:]):
        print(__doc__)
        sys.exit(0)
    sys.exit(main())
