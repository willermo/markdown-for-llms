"""A Docker daemon for the tests of the ledger folder of the host (MFL067 B), with the real code on both sides.

The functions of scripts/env-preflight.sh run for real, in `sh` (`dash` where a test asks for it), against a fake
`docker` written in Python. The one-off containers of the profile `admin` are run for real on the host: `mdf ...` is
`markdown_for_llms.cli` of the package under test, and the fixed script of the second wall (`sh -c`) is run by the `sh`
of the host, with the paths of the containers given back as the folders of the test: a volume is a folder
FAKE_STATE/vol-<data|state> (with the file FAKE_STATE/volume-<name> of its labels, tests/unit/test_env_preflight.py),
and a `-v SRC:DST` of the recipe maps DST to SRC. `init` makes the two volumes, `admin-mounts` the two mount points
(umask 077), as in compose.yaml. Every other call goes to the fake of tests/unit/test_env_preflight.py (`docker-base`).

FAKE_CRASH_AFTER=N stops the container as a kill does (`os._exit(137)`, nothing cleaned) at the N+1-th call of what
FAKE_CRASH_IN names: `copy` (`archive_backup._copy`, the copy of a file of a move or of a restore) or `unlink` (a
removal of a file, the cleaning of the volume), only in the command that has the argument FAKE_CRASH_ON when it is
given (a restore runs `mdf` twice: the volumes, then the ledgers). FAKE_ADMIN_FAILS names a service whose run fails.

`LedgerCase.readers` puts in the PATH a `find` and a `sha256sum` that refuse what the kernel refuses to a user: a file
without `r`, a folder without `r` or `x`. The suite of the container runs as UID 0, which may read both: with them the
same test means the same in both places, and nothing is skipped. FAKE_READ_FAILS=NAME makes `sha256sum` fail on the
file NAME, which is readable (an error of the disk), only in the folder FAKE_READ_FAILS_IN when it is given;
FAKE_FIND_FAILS=PATH makes `find PATH ...` fail as under a folder that is closed.

Nothing here reads a key, a spend file of the user or a folder outside the test.
"""
import hashlib
import os
from pathlib import Path
import shutil
import sys

import markdown_for_llms

from test_env_preflight import DAEMON_ID, HostTestCase

PACKAGE_PARENT = str(Path(markdown_for_llms.__file__).resolve().parents[1])

# the two readers of the trees (F1), each a wrapper of the real one
READERS = {"sha256sum": r'''#!/bin/sh
[ "$#" -gt 0 ] || exec '@REAL@'
bad=0
for f; do
  [ "$f" != -- ] || continue
  if [ "${f##*/}" = "${FAKE_READ_FAILS:-}" ] && [ "${FAKE_READ_FAILS_IN:-$(pwd -P)}" = "$(pwd -P)" ]; then
    echo "sha256sum: $f: Input/output error" >&2; bad=1
  elif [ -n "$('@FIND@' "$f" -prune -type f ! -perm -400)" ]; then
    echo "sha256sum: $f: Permission denied" >&2; bad=1
  else
    '@REAL@' -- "$f" || bad=1
  fi
done
exit "$bad"
''', "find": r'''#!/bin/sh
if [ "$1" = "${FAKE_FIND_FAILS:-}" ]; then echo "find: '$1': Permission denied" >&2; exit 1; fi
case "$*" in
  *" -exec sha256sum "*)
    closed=$('@REAL@' "$1" -type d ! -perm -500 -prune -print | head -n 1)
    if [ -n "$closed" ]; then
      '@REAL@' "$1" -type d ! -perm -500 -prune -o -type f -exec sha256sum -- {} +
      echo "find: '$closed': Permission denied" >&2
      exit 1
    fi ;;
esac
exec '@REAL@' "$@"
'''}

# what the container runs before `mdf`: the crash of FAKE_CRASH_AFTER, then the command line of the product
BOOT = r'''
import os, sys
n = os.environ.get("FAKE_CRASH_AFTER")
if n and os.environ.get("FAKE_CRASH_ON", sys.argv[1]) in sys.argv[1:]:
    calls = [0]
    def wrap(real):
        def call(*args, **kwargs):
            calls[0] += 1
            if calls[0] > int(n):
                os._exit(137)
            return real(*args, **kwargs)
        return call
    if os.environ.get("FAKE_CRASH_IN", "copy") == "copy":
        from markdown_for_llms import archive_backup
        archive_backup._copy = wrap(archive_backup._copy)
    else:
        os.unlink = wrap(os.unlink)
from markdown_for_llms.cli import main
sys.exit(main(sys.argv[1:]))
'''

FAKE = r'''#!@PYTHON@ -B
import os, subprocess, sys
args = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write(" ".join(args) + "\n")
state = os.environ["FAKE_STATE"]
project = os.environ.get("COMPOSE_PROJECT_NAME", "")
vol = lambda v: os.path.join(state, "vol-" + v)
COMPOSE = ["compose", "--progress", "quiet", "--env-file", "/dev/null"]
ADMIN = COMPOSE + ["--profile", "admin", "run", "--rm", "--no-deps", "-T"]
if args[:2] == ["buildx", "build"]:
    sys.exit(1 if os.environ.get("FAKE_BUILD_FAILS") else 0)
if args == COMPOSE + ["run", "--rm", "--no-deps", "-T", "init"]:
    for v in ("data", "state"):
        label = os.path.join(state, "volume-%s_mdf-%s" % (project, v))
        if not os.path.exists(label):
            with open(label, "w") as f:
                f.write("%s mdf-%s\n" % (project, v))
        os.makedirs(vol(v), mode=0o700, exist_ok=True)
    sys.exit(0)
if args[:len(ADMIN)] == ADMIN:
    rest, maps = args[len(ADMIN):], {}
    while rest and rest[0].startswith("-"):
        if rest[0] == "--pull":
            rest = rest[2:]
        elif rest[0] == "-v":
            src, dst = rest[1].split(":")[:2]
            maps[dst] = src
            rest = rest[2:]
        else:
            sys.exit("fake docker: an option of compose run not expected: %s" % rest[0])
    service, cmd = rest[0], rest[1:]
    if service == os.environ.get("FAKE_ADMIN_FAILS"):
        print("Error response from daemon: synthetic failure of %s" % service, file=sys.stderr)
        sys.exit(1)
    maps.update({"admin": {}, "admin-data": {"/data": vol("data")}, "admin-state": {"/state": vol("state")},
                 "admin-archive": {"/data": vol("data"), "/state": vol("state")},
                 "admin-mounts": {"/state": vol("state")}}[service])
    def host(arg):
        for dst in sorted(maps, key=len, reverse=True):
            if arg == dst or arg.startswith(dst + "/"):
                return maps[dst] + arg[len(dst):]
        return arg
    if service == "admin-mounts" and not cmd:
        os.umask(0o077)
        for tree in ("gpu-ledger", "bench/runs"):
            os.makedirs(os.path.join(maps["/state"], tree), exist_ok=True)
        sys.exit(0)
    if cmd[:2] == ["sh", "-c"]:
        script = cmd[2].replace("cd /state", "cd '%s'" % maps["/state"])
        script = script.replace("/tmp/ledger-lines", os.path.join(state, "ledger-lines"))
        sys.exit(subprocess.call([os.environ.get("FAKE_SHELL", "sh"), "-c", script]))
    if cmd[0] != "mdf":
        sys.exit("fake docker: a command not expected in %s: %s" % (service, cmd))
    argv = [host(a) for a in cmd[1:]]
    if argv[0] in ("ledger", "restore", "backup") and "/state" in maps:
        argv += ["--state", maps["/state"]]
    if argv[0] in ("restore", "backup") and "/data" in maps:
        argv += ["--data", maps["/data"]]
    env = dict(os.environ, PYTHONPATH=os.environ["FAKE_PYTHONPATH"])
    sys.exit(subprocess.call([sys.executable, "-B", "-c", os.environ["FAKE_BOOT"]] + argv, env=env))
base = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "docker-base")
os.execve(base, [base] + args, dict(os.environ, FAKE_LOG=""))
'''


class LedgerCase(HostTestCase):
    """The synthetic checkout of HostTestCase with the fake above, under umask 022 (E1, E2: the writers and the
    commands are proven with the umask of a host, not the 077 of the containers)."""

    def setUp(self):
        super().setUp()
        self.addCleanup(os.umask, os.umask(0o022))
        bin_dir = self.base / "bin"
        (bin_dir / "docker").rename(bin_dir / "docker-base")
        (bin_dir / "docker").write_text(FAKE.replace("@PYTHON@", sys.executable))
        (bin_dir / "docker").chmod(0o755)
        self.log = self.base / "docker.log"
        self.log.write_text("")
        self.env.update(FAKE_LOG=str(self.log), FAKE_CONTEXT="rootless", FAKE_PYTHONPATH=PACKAGE_PARENT, FAKE_BOOT=BOOT)
        self.root = Path(self.env["MDF_COMPOSE_LEDGER_DIR"])
        self.vstate = self.fake_state / "vol-state"
        self.vdata = self.fake_state / "vol-data"
        self.label = "%s_mdf-state@%s" % (self.PROJECT, DAEMON_ID)

    def volumes(self):
        """The receipt of the checkout and its two volumes, empty, on the fake daemon."""
        self.bind()
        for top in (self.vdata, self.vstate):
            top.mkdir(mode=0o700, exist_ok=True)

    def old_volume(self, populated=True, top=None):
        """A state volume as the code of before MFL067 B leaves it, with its old modes (worker-logs 0755,
        session.json 0644 under umask 022): config/, bench/cache/, gpu-ledger/ with an empty folder and, populated,
        bench/runs/ with a run."""
        v = Path(top or self.vstate)
        for rel in ("config", "bench/cache/tools", "gpu-ledger/worker-logs/arm-1", "gpu-ledger/volumes",
                    "gpu-ledger/empty-dir"):
            (v / rel).mkdir(parents=True, exist_ok=True)
        files = {"config/servers.json": '{"servers":{}}\n', "bench/cache/tools/x": "cache\n",
                 "gpu-ledger/spend.jsonl": '{"kind":"synthetic","n":1}\n{"kind":"synthetic","n":2}\n',
                 "gpu-ledger/worker-logs/arm-1/session.json": '{"arm_id":"arm-1"}\n',
                 "gpu-ledger/volumes/volume-synthetic.json": '{"volume":"synthetic"}\n'}
        if populated:
            (v / "bench/runs/r1/attempts/a1/out").mkdir(parents=True)
            (v / "bench/runs/r1/work").mkdir(parents=True)
            files.update({"bench/runs/spend.jsonl": '{"kind":"synthetic","run":"r1"}\n',
                          "bench/runs/r1/state.json": "{}\n",
                          "bench/runs/r1/attempts/a1/out/engine.json": '{"status":"complete"}\n'})
        for rel, text in files.items():
            (v / rel).write_text(text)
            if rel.endswith("spend.jsonl") or rel.startswith("gpu-ledger/volumes/"):
                (v / rel).chmod(0o600)
        return v

    def run_(self, code, env=None, shell="sh"):
        """`code` after the environment of compose, in `shell`, and the script of the second wall in the same one."""
        return self.sh("compose_environment ./.env; %s" % code, {"FAKE_SHELL": shell, **(env or {})}, shell)

    def readers(self):
        """The `find` and the `sha256sum` of a user, first in the PATH (READERS)."""
        real = {name: shutil.which(name, path="/usr/bin:/bin") for name in READERS}
        for name, text in READERS.items():
            path = self.base / "bin" / name
            path.write_text(text.replace("@REAL@", real[name]).replace("@FIND@", real["find"]))
            path.chmod(0o755)

    def calls(self):
        return self.log.read_text().splitlines()

    def sibling(self, kind):
        return self.root.parent / (".%s.%s-partial" % (self.root.name, kind))

    @staticmethod
    def fingerprint(top):
        """(files, F) of the two trees of `top`, by the formula of C.3, in Python (the sh and the container compute
        theirs: the three must agree)."""
        from markdown_for_llms import ledger
        rows = {}
        for tree in ledger.TREES:
            for dirpath, _, names in os.walk(Path(top) / tree):
                for name in names:
                    path = Path(dirpath) / name
                    rows[str(path.relative_to(top))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return len(rows), ledger.fingerprint(rows)

    @staticmethod
    def folders(top):
        """The folders under the two trees, the empty ones included."""
        out = []
        for tree in ("gpu-ledger", "bench/runs"):
            for dirpath, dirs, _ in os.walk(Path(top) / tree):
                out += [str((Path(dirpath) / d).relative_to(top)) for d in dirs]
        return sorted(out)
