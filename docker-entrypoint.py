#!/usr/local/bin/python
"""Make the mounted work area writable, then DROP PRIVILEGES and exec.

WHY THIS EXISTS, measured rather than assumed. An ECS volume mounts
EMPTY and ROOT-OWNED over its container path, which HIDES the
Dockerfile's `chown synth /work` - so a container running as uid
10001 cannot write to the one directory it was given. On 2026-12-31
that surfaced on a real Fargate run as

    FileNotFoundError: [Errno 2] No usable temporary directory found
    in ['/work/run', '/tmp', '/var/tmp', '/usr/tmp', '/work']

with `/work/run` FIRST in the list - so TMPDIR was honoured and the
mount simply was not writable. The root filesystem is read-only by
design (a deliberate guardrail), so the mount is the ONLY writable
place and it has to work.

The alternative is `"user": "0"` in the task definition, which runs
the WHOLE application as root. This is better: root exists only long
enough to chown the mount, and the fit itself runs unprivileged.
"""
import os
import sys

USER = "synth"


def _writable(path):
    """Can this process actually create a file here? Asked, not assumed -
    `os.access` lies under some mount options, so try it."""
    if not path or not os.path.isdir(path):
        return False
    probe = os.path.join(path, ".synthkit-write-probe")
    try:
        with open(probe, "w") as fh:
            fh.write("x")
        os.unlink(probe)
        return True
    except OSError:
        return False


def main(argv):
    import pwd
    try:
        ent = pwd.getpwnam(USER)
    except KeyError:
        # No such user - run as whoever we are rather than refusing.
        os.execvp("synthkit", ["synthkit"] + argv)

    # Deduplicated, order preserved: TMPDIR is usually one of the
    # others, and a refusal that reads "Tried ['/work/run',
    # '/work/run', '/work']" makes a reader doubt the message
    # rather than the mount.
    targets = []
    for _d in (os.environ.get("TMPDIR"), "/work/run", "/work"):
        if _d and _d not in targets:
            targets.append(_d)
    if os.geteuid() == 0:
        for d in targets:
            if d and os.path.isdir(d):
                try:
                    os.chown(d, ent.pw_uid, ent.pw_gid)
                except OSError:
                    # A read-only path cannot be chowned and does not
                    # need to be - the writable mount is what matters.
                    pass
        os.setgid(ent.pw_gid)
        try:
            os.initgroups(USER, ent.pw_gid)
        except OSError:
            pass
        os.setuid(ent.pw_uid)

    # HOME on the read-only root is not writable, and some libraries
    # write config there. Point it at the mount when there is one.
    for d in targets:
        if _writable(d):
            os.environ.setdefault("TMPDIR", d)
            os.environ["HOME"] = d
            # SAY WHAT HAPPENED. A reader of a CloudWatch log should
            # not have to infer whether privileges were dropped or
            # which directory ended up writable - both have already
            # cost a debugging cycle on this deployment.
            print("entrypoint: running as uid {} gid {}, writable "
                  "directory {}".format(os.geteuid(), os.getegid(), d),
                  file=sys.stderr)
            break
    else:
        print("STOPPED: no writable directory. Tried {}. The task "
              "definition needs a writable volume mounted at one of "
              "them, or TMPDIR pointed at one."
              .format([d for d in targets if d]), file=sys.stderr)
        return 2

    os.execvp("synthkit", ["synthkit"] + argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
