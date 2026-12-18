# Driving the data machine (HANDS)

The real extract never leaves the DATA MACHINE — a locked-down
Windows laptop. It is driven from the development machine over a
bridge called HANDS, which **types keystrokes into whatever window
is in the foreground and reads the screen back by OCR**. Both halves
of that sentence are the source of every rule below.

The bridge lives outside this repository (`~/ai_copilot` on the
current development machine); this page is about using it, not
about how it is built.

## The command surface

    ./hands status                  reachable / keyboard / busy / awake
    ./hands run --wait "CMD"        type CMD, press enter, return the screen
    ./hands run --wait --no-clear   same, but skip the screen clear
    ./hands ocr                     read the foreground window
    ./hands key esc                 clear a console stuck in selection mode
    ./hands term new                open a fresh console
    ./hands focus                   try to bring the console forward
    ./hands scroll -6               scroll down (+ is up)

## The rule that matters most

**Grep for `HANDS refused` BEFORE slicing the output.** The refusal
prints ABOVE the `--- output ---` marker, so a pipeline that slices
from that marker throws away the only line that says the command
never ran. Hours have been lost to reading a stale screen as a
result.

    R=$(./hands run --wait "CMD" 2>&1)
    echo "$R" | grep -qi "HANDS refused" && { echo REFUSED; exit; }
    echo "$R" | sed -n '/--- output ---/,$p'

## Do not use `--no-clear` for anything that types

`--no-clear` skips the screen clear, which is where the focus guard
reports most clearly. With it, a command can be typed into whatever
window is foreground. This has put text into an open document. Use
the plain form, check every call for a refusal, and stop on the
first one.

## Reading output

**Digits do not survive OCR.** Zero has been read as 6, 8 and `@`;
a length of 800 read as 860 while its digest matched. Anything that
decides something must cross as WORDS, or be compared BY THE MACHINE
and answered as a word:

    python -c "print(chr(77)+chr(65)+chr(84)+chr(67)+chr(72) if h==expected else chr(68)+chr(73)+chr(70)+chr(70))"

**A marker must be built with `chr()`.** The bridge echoes the
command above its output, so any literal marker in the command
satisfies its own grep. Safe letters are A E F H K M N P R T U V W X
Y — Q reads as 0, I as T, O as @, S as 5, B as 8.

**A read without your fresh marker is stale**, not empty. Settle and
re-probe once; if the marker is still absent, stop driving.

## Transferring text (the verified recipe)

Every step below exists because skipping it cost a transfer.

1. Clear the target file and **verify the clear**. Piping it to
   `/dev/null` once appended a message onto 60 KB of stale content.
2. `base64 | tr -d '\n' | fold -w 600`. 600 works; 1500 chokes the
   bridge and stalls for minutes per chunk.
3. `printf '\n' >> chunks.txt` — `while read` silently drops a final
   line with no trailing newline.
4. `echo $L >>file` — **the space before `>>` is load-bearing**. A
   chunk ending in a digit becomes a file-descriptor redirect.
5. Decode stripping space, `\n` **and `\r`** — each echoed line
   arrives with a trailing CR.
6. Verify by **digest, compared machine-side**, never by reading a
   length back.

`scripts/send_clip.py` encodes steps 1, 4 and the clipboard write as
functions with checks, so they cannot be got wrong by hand again.

## What the refusals mean

| refusal | meaning | what to do |
|---|---|---|
| `cmd prompt not foreground` | another window has focus | wait; ask the operator to bring the console forward |
| `terminal busy (screen is changing)` | a job is **alive** | wait for it — this is good news |
| `no cmd channel found` | the console is gone | `key esc` then `term new`, in that order |

## Stop conditions

Stop driving and hand back when: a read lacks your fresh marker
twice; the foreground is any window other than the console; or the
operator is visibly working on the machine. Never use a global
window key (`win+m`, alt-tab loops) — **the machine is shared**, and
never click a logged-in corporate window.

## One driver at a time

A background poller plus a foreground read interleaves keystrokes
into one console and returns nonsense. If a long job is running in
the foreground, do not probe — read the refusal reason instead,
which distinguishes alive from finished on its own.
