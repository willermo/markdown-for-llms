"""`scripts/env-preflight.sh`: what `make` and `bin/mdf` know on the host before a container starts (MFL051, plan
r2.1 J.5.3; rilievo G; E-3).

- `env_state` looks at the ORIGINAL path of the env file: inside a container the mounted file is already
  resolved, so a link can be seen only here. One word: ok, missing, link, type, owner, mode.
- `env_value` reads one name of the file, for the few settings `make` and compose need; it is how compose is kept
  from ever opening the env file of the user.
- `compose_environment` exports what compose.yaml interpolates, from the Docker context in use (E-3: the socket
  of the context, not a conventional path) and from the file.

The functions run for real, in `sh`, against synthetic files and a `docker` that answers what they ask, as a user of
the host given by `fake_host` (MFL060, E-7): the same answers from a host (1000) and from a container of a rootless
daemon (0), where the suite runs as UID 0.

MFL060 (plan r2 §3, §5.1, §7): `docker_identity` (who the containers are on the daemon in use: the user of the host
on a normal daemon, UID 0 of the namespace on a rootless one, never the root of the host) and `docker_builder` (the
capped builder of the Docker context, created or validated, never removed).

MFL053 (tranche B, §5, E4, F4): the folders of the archive and of the state are gone. `compose_environment` refuses a
line of the env file that sets MDF_COMPOSE_DATA or MDF_COMPOSE_STATE, in every form `env_value` reads, and either name
in the environment (`warn`: said, and the command goes on); the parsing of a value is fixed here on
MDF_COMPOSE_BACKUP_DIR. The receipt of the Docker daemon (`daemon_receipt`, the backup and the restore of the host)
is tests/unit/test_daemon_receipt.py.
"""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import fake_host

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "env-preflight.sh"
TOOLCHAIN = ROOT / "markdown_for_llms" / "engine" / "data" / "toolchain.json"
BUILDKIT = json.loads(TOOLCHAIN.read_text())["builder"]["image"]
DAEMON_ID = "11111111-2222-4333-8444-555555555555"                      # synthetic IDs of two daemons
OTHER_ID = "66666666-7777-4888-9999-aaaaaaaaaaaa"
NORMAL = '["name=apparmor","name=seccomp,profile=builtin","name=cgroupns"]'
ROOTLESS = '["name=seccomp,profile=builtin","name=rootless","name=cgroupns"]'
# The answers of `docker info --format ...` are chosen by the format asked: the security options (`docker_identity`),
# the ID of the daemon (`daemon_receipt`), cgroup and options (`docker_host_check`). FAKE_*_FAILS: an access denied.
# A volume is a file FAKE_STATE/volume-<name> with the labels `volume inspect` answers (`archive_volumes`, MFL053).
DOCKER = r'''#!/bin/sh
[ -z "${FAKE_LOG:-}" ] || printf '%s\n' "$*" >> "$FAKE_LOG"
denied() { echo "permission denied while trying to connect to the docker API at unix://$FAKE_SOCKET" >&2; exit 1; }
case "$*" in
  "ps -a -q --filter label="*" --filter status=running --filter status=restarting --filter status=paused")
    [ -z "${FAKE_PS_FAILS:-}" ] || denied
    case "$*" in *"label=${FAKE_UP_LABEL:-none}="*) echo c1 ;; esac ;;
  "ps -a -q --filter label=com.docker.compose.project="*) cat "$FAKE_STATE/containers" 2> /dev/null ;;
  "inspect --format"*) for last; do :; done; cat "$FAKE_STATE/$last.inspect" ;;
  "logs --tail 200 "*) for last; do :; done; cat "$FAKE_STATE/$last.log" 2> /dev/null ;;
  "context inspect"*) echo "${FAKE_ENDPOINT:-unix://$FAKE_SOCKET}" ;;
  "context show") echo "${FAKE_CONTEXT:-default}" ;;
  "volume inspect --format "*)
    for last; do :; done
    [ -z "${FAKE_VOLUME_FAILS:-}" ] || denied
    if [ -f "$FAKE_STATE/volume-$last" ]; then cat "$FAKE_STATE/volume-$last"
    else echo "Error response from daemon: get $last: no such volume" >&2; exit 1; fi ;;
  "volume rm "*) for last; do :; done; rm "$FAKE_STATE/volume-$last" ;;
  "version --format"*) [ -n "${FAKE_API:-}" ] || exit 1; echo "$FAKE_API" ;;
  "info --format {{json .SecurityOptions}}") [ -z "${FAKE_OPTIONS_FAILS:-}" ] || denied; printf '%s\n' "${FAKE_OPTIONS-$FAKE_NORMAL}" ;;
  "info --format {{.ID}}") [ -z "${FAKE_ID_FAILS:-}" ] || denied; printf '%s\n' "${FAKE_DAEMON_ID-$FAKE_DEFAULT_ID}" ;;
  "info --format"*) echo "${FAKE_INFO:-2 [name=seccomp,profile=builtin name=cgroupns]}" ;;
  "buildx inspect "*)
    if [ -n "${FAKE_BUILDER_FAILS:-}" ]; then denied; fi
    if [ -n "${FAKE_NO_BUILDER:-}" ] && [ ! -e "$FAKE_STATE/created" ]; then echo "ERROR: no builder \"$3\" found" >&2; exit 1; fi
    printf 'Name:          %s\nDriver:        %s\nLast Activity: 2026-12-09 10:00:00 +0000 UTC\n\nNodes:\n' "$3" "${FAKE_DRIVER:-docker-container}"
    for endpoint in ${FAKE_ENDPOINTS:-${FAKE_CONTEXT:-default}}; do
      printf 'Name:                  %s0\nEndpoint:              %s\n' "$3" "$endpoint"
      [ "${FAKE_OPTIONS_LINE-x}" = "" ] || printf 'Driver Options:        %s\n' \
        "${FAKE_OPTIONS_LINE:-memory-swap=\"6g\" image=\"$FAKE_BUILDKIT\" memory=\"6g\"}"
      printf 'Status:                running\nBuildKit version:      v0.35.1\n\n'
    done ;;
  "buildx create "*) : > "$FAKE_STATE/created"; echo "$3" ;;
  # MFL067 B, the second wall: the worker of the project (FAKE_STATE/worker, its mounts in <id>.inspect) and the scan of
  # the spend ledgers of the state volume in `admin-state` (FAKE_STATE/scan; by default none, the mount points there)
  "compose --env-file /dev/null ps --status running -q worker") cat "$FAKE_STATE/worker" 2> /dev/null || : ;;
  "compose --progress quiet --env-file /dev/null --profile admin run --rm --no-deps -T --pull never admin-state sh -c "*)
    [ -z "${FAKE_SCAN_FAILS:-}" ] || { echo "Error response from daemon: No such image: mdf-app:engine" >&2; exit 1; }
    cat "$FAKE_STATE/scan" 2> /dev/null \
      || printf 'files=0\nfingerprint=e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855\nmounts=ok\n' ;;
  *) echo "unexpected: $*" >&2; exit 9 ;;
esac
'''
EMPTY_SHA = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"     # the fingerprint of no file


class HostTestCase(unittest.TestCase):
    """The synthetic checkout, the fake `docker` and the user of the host of every class here; no test of its own."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(os.path.realpath(self.tmp.name))
        bin_dir = self.base / "bin"
        bin_dir.mkdir()
        (bin_dir / "docker").write_text(DOCKER)
        (bin_dir / "docker").chmod(0o755)
        host = fake_host.install(bin_dir)
        self.checkout = self.base / "My Checkout_1"
        self.checkout.mkdir()
        # the record of the capped builder (`docker_builder` reads it in the checkout it runs in)
        (self.checkout / TOOLCHAIN.relative_to(ROOT)).parent.mkdir(parents=True)
        (self.checkout / TOOLCHAIN.relative_to(ROOT)).write_text(TOOLCHAIN.read_text())
        import socket
        self.socket = self.base / "docker.sock"
        server = socket.socket(socket.AF_UNIX)
        server.bind(str(self.socket))
        self.addCleanup(server.close)
        self.fake_state = self.base / "fake-state"
        self.fake_state.mkdir()
        self.env = {"PATH": "%s:%s" % (bin_dir, os.environ.get("PATH", "/usr/bin:/bin")), "FAKE_SOCKET": str(self.socket),
                    "FAKE_API": "1.45", "FAKE_NORMAL": NORMAL, "FAKE_DEFAULT_ID": DAEMON_ID, "FAKE_BUILDKIT": BUILDKIT,
                    "FAKE_STATE": str(self.fake_state), **host,
                    # MFL067 B: the folder of the spend ledgers, mandatory; a path of the test, absent until a test makes it
                    "MDF_COMPOSE_LEDGER_DIR": str(self.base / "ledger")}

    PROJECT = "mycheckout_1"                                            # the compose project of the checkout

    def volume(self, which, labels=None):
        """A volume of the checkout on the fake daemon, with the labels compose gives it (or others)."""
        (self.fake_state / ("volume-%s_mdf-%s" % (self.PROJECT, which))).write_text(
            (labels if labels is not None else "%s mdf-%s" % (self.PROJECT, which)) + "\n")

    def bind(self, ident=DAEMON_ID, text=None, restoring=None, volumes=("data", "state")):
        """The receipt of the checkout, as `make` writes it (MFL053: .docker-daemon in its root, 0600), and the two
        volumes on the fake daemon."""
        path = self.checkout / ".docker-daemon"
        path.write_text(text if text is not None else
                        "# The Docker daemon of the archive and the state of this checkout (its named volumes): "
                        "`make bind-daemon` changes it.\n"
                        "id=%s\ncontext=rootless\nendpoint=unix:///run/user/1000/docker.sock\nbound=2026-12-09T10:00:00Z\n%s"
                        % (ident, "" if restoring is None else "restoring=%s\n" % restoring))
        path.chmod(0o600)
        for which in volumes:
            self.volume(which)
        return path

    def ledger(self, path=None, made="new", origin="none", fingerprint=EMPTY_SHA):
        """MFL067 B: a ledger folder as `make up LEDGER=new` makes it: 0700, the two trees, its receipt 0600 written
        last; by default the folder MDF_COMPOSE_LEDGER_DIR of the test."""
        root = Path(path or self.env["MDF_COMPOSE_LEDGER_DIR"])
        for folder in (root, root / "gpu-ledger", root / "bench", root / "bench" / "runs"):
            folder.mkdir(mode=0o700)
            folder.chmod(0o700)
        receipt = root / "receipt"
        receipt.write_text("made=%s\nat=2026-12-21T12:00:00Z\nfrom=%s\nfiles=0\nfingerprint=%s\n" % (made, origin, fingerprint))
        receipt.chmod(0o600)
        return root

    def worker_bound(self, root=None, gpu=None, runs=None):
        """The worker of the project running, with the two binds of the ledger folder (or the sources given)."""
        root = Path(root or self.env["MDF_COMPOSE_LEDGER_DIR"])
        (self.fake_state / "worker").write_text("w1\n")
        (self.fake_state / "w1.inspect").write_text(
            "/data=/var/lib/docker/volumes/x/_data\n/state/gpu-ledger=%s\n/state/bench/runs=%s\n"
            % (gpu or root / "gpu-ledger", runs or root / "bench" / "runs"))

    def sh(self, code, env=None, shell="sh"):
        proc = subprocess.run([shell, "-euc", '. "%s"; %s' % (SCRIPT, code)], capture_output=True, text=True,
                              cwd=self.checkout, env={**self.env, **(env or {})}, timeout=60)
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()

    def env_file(self, text, mode=0o600, name="env"):
        path = self.base / name
        path.write_text(text)
        path.chmod(mode)
        return path


class PreflightTests(HostTestCase):
    def test_the_state_of_an_env_file_on_its_original_path(self):
        good = self.env_file("A_KEY=synthetic\n")
        loose = self.env_file("A_KEY=synthetic\n", 0o644, "loose")
        link = self.base / "link"
        link.symlink_to(good)
        dangling = self.base / "dangling"
        dangling.symlink_to(self.base / "absent")
        fifo = self.base / "fifo"
        os.mkfifo(fifo)
        # MFL060: a file of another user is one the fake `ls` says so of (fake_host), never a file of the system that
        # is the suite's own when it runs as UID 0 in a container of a rootless daemon
        foreign = self.env_file("A_KEY=synthetic\n", name="FAKE_FOREIGN.env")
        cases = ((good, "ok"), (loose, "mode"), (link, "link"), (dangling, "link"), (self.base / "absent", "missing"),
                 (self.base, "type"), (fifo, "type"), (foreign, "owner"))
        for path, expected in cases:
            with self.subTest(path=path.name):
                self.assertEqual(self.sh('env_state "%s"' % path), (0, expected, ""))

    def test_a_link_is_seen_before_any_chmod_could_follow_it(self):
        """The reason the state is read first: `chmod` follows a link. `make up` gives a file its mode only in the
        state `mode`, which a link never has."""
        target = self.env_file("A_KEY=synthetic\n", 0o644, "target")
        link = self.base / "link"
        link.symlink_to(target)
        self.assertEqual(self.sh('env_state "%s"' % link)[1], "link")
        self.assertEqual(target.stat().st_mode & 0o777, 0o644)

    def test_the_same_answers_in_dash_and_bash(self):
        good = self.env_file("A_KEY=synthetic\n")
        import shutil
        for shell in ("dash", "bash"):
            if shutil.which(shell) is None:
                continue
            with self.subTest(shell=shell):
                self.assertEqual(self.sh('env_state "%s"; env_state "%s"' % (good, self.base), shell=shell)[1], "ok\ntype")

    def test_one_value_of_the_file_the_last_line_that_sets_it(self):
        path = self.env_file("# MDF_PORT=1\nMDF_PORT=23465\n  export MDF_COMPOSE_BACKUP_DIR = './my backups'  \n"
                             'MDF_COMPOSE_CLI_MEMORY="2g" # the cap of the cli\nMDF_PORT=23467\n'
                             "MDF_PORTAL=9\nA_KEY=synthetic-value\n")
        for name, expected in (("MDF_PORT", "23467"), ("MDF_COMPOSE_BACKUP_DIR", "./my backups"),
                               ("MDF_COMPOSE_CLI_MEMORY", "2g"), ("MDF_UPLOAD_MIB", ""), ("MDF_POR", "")):
            with self.subTest(name=name):
                self.assertEqual(self.sh('env_value "%s" %s' % (path, name)), (0, expected, ""))
        self.assertEqual(self.sh('env_value "%s" MDF_PORT' % (self.base / "absent")), (0, "", ""))

    def test_a_comment_is_one_only_outside_quotes(self):
        """SOL-A2-N1, CARB-R2: a folder named `Documents # keep` is an ordinary path, and the folder of the backups
        must be the one written in the file. The same lines are read by the parser of the product for the settings."""
        name = "MDF_COMPOSE_BACKUP_DIR"
        cases = (
            ("%s='./Documents # keep'" % name, "./Documents # keep"),                  # ` #` between single quotes
            ('%s="./State # keep"' % name, "./State # keep"),                          # and between double quotes
            ("%s='/srv/my #data' # the backups" % name, "/srv/my #data"),              # a comment after a quoted value
            ('%s="/srv/my #data"   # the backups' % name, "/srv/my #data"),
            ("%s='/srv/a'# no space before it" % name, "/srv/a"),
            ('%s="/srv/my#data" # the backups' % name, "/srv/my#data"),
            ("%s=/srv/backups # the backups" % name, "/srv/backups"),                  # no quotes: ` #` starts a comment
            ("%s=/srv/back#ups" % name, "/srv/back#ups"),                              # and `#` without a space does not
            ("%s=/srv/my data   " % name, "/srv/my data"),
            ("export %s='./Documents # keep' # exported" % name, "./Documents # keep"),
            ('  export   %s = "./State # keep"' % name, "./State # keep"),
            ("export %s=/srv/backups # exported" % name, "/srv/backups"),
            ("%s=''" % name, ""),
            ("%s='it''s here'" % name, "it''s here"),                                  # a quote inside: as before
            ('%s="/srv/a b"' % name, "/srv/a b"),
        )
        from dotenv import dotenv_values
        import io
        for line, expected in cases:
            with self.subTest(line=line):
                path = self.env_file("A_KEY=synthetic-value\n%s\nMDF_PORT=23465 # the port\n" % line)
                self.assertEqual(self.sh('env_value "%s" %s' % (path, name)), (0, expected, ""))
                self.assertEqual(self.sh('env_value "%s" MDF_PORT' % path), (0, "23465", ""))
                if "''s" not in line:                                   # the parser of the product reads the same value
                    self.assertEqual(dotenv_values(stream=io.StringIO(line + "\n"), interpolate=False)[name], expected)
        # what compose gets is the folder of the file, whole, and made absolute from the checkout
        for line, expected in (("%s='./Documents # keep'\n" % name, str(self.checkout / "Documents # keep")),
                               ('%s="/srv/State # keep" # state\n' % name, "/srv/State # keep")):
            status, values, err = self.exported(self.env_file(line))
            self.assertEqual((status, err), (0, ""))
            self.assertEqual(values[name], expected)

    def test_a_value_is_never_run_and_never_shown(self):
        made = self.base / "made"
        path = self.env_file("MDF_COMPOSE_BACKUP_DIR='/srv/$(touch %s) `touch %s` ; touch %s # x'\n"
                             "MDF_COMPOSE_CLI_MEMORY=\"/srv/$HOME ${PATH}\" # cap\nA_SERVICE_KEY=synthetic-value\n"
                             % (made, made, made))
        status, out, err = self.sh('compose_environment "%s"; printf "%%s\\n%%s\\n" "$MDF_COMPOSE_BACKUP_DIR" "$MDF_COMPOSE_CLI_MEMORY" > "%s"'
                                   % (path, self.base / "seen"))
        self.assertEqual((status, out, err), (0, "", ""))               # nothing on the terminal: a value is never shown
        self.assertFalse(made.exists())                                 # and never run
        self.assertEqual((self.base / "seen").read_text().splitlines(),
                         ["/srv/$(touch %s) `touch %s` ; touch %s # x" % (made, made, made), "/srv/$HOME ${PATH}"])

    def exported(self, path, env=None):
        names = ("COMPOSE_PROJECT_NAME MDF_COMPOSE_UID MDF_COMPOSE_GID MDF_COMPOSE_DOCKER_SOCKET MDF_COMPOSE_DOCKER_GID "
                 "MDF_COMPOSE_FAULT_USER MDF_COMPOSE_ENV_FILE MDF_COMPOSE_BACKUP_DIR MDF_PORT "
                 "MDF_COMPOSE_BODY_MIB MDF_COMPOSE_MAX_CHILDREN").split()
        # only what is exported: the environment of compose is what `env` shows
        status, out, err = self.sh('compose_environment "%s"; env | grep -E "^(%s)="' % (path, "|".join(names)), env)
        values = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
        return status, {name: values.get(name, "") for name in names}, err

    def test_what_compose_interpolates_with_the_defaults(self):
        status, values, err = self.exported("./.env")                   # no file yet: the defaults
        self.assertEqual((status, err), (0, ""))
        self.assertEqual(values, {
            "COMPOSE_PROJECT_NAME": "mycheckout_1",                     # the name compose derives from the directory
            # a normal daemon (MFL060): the user of the host (fake_host), the group of the socket
            "MDF_COMPOSE_UID": str(fake_host.FAKE_UID), "MDF_COMPOSE_GID": str(fake_host.FAKE_GID),
            "MDF_COMPOSE_DOCKER_SOCKET": str(self.socket), "MDF_COMPOSE_DOCKER_GID": str(fake_host.SOCKET_GID),
            "MDF_COMPOSE_FAULT_USER": "%d:%d" % (fake_host.FAKE_UID, fake_host.FAKE_GID),
            "MDF_COMPOSE_ENV_FILE": str(self.checkout / ".env"), "MDF_COMPOSE_BACKUP_DIR": str(self.checkout / "backups"),
            "MDF_PORT": "23465", "MDF_COMPOSE_BODY_MIB": "58", "MDF_COMPOSE_MAX_CHILDREN": ""})
        # a rootless daemon: UID 0 of its user namespace, which is the user of the host, and no extra group
        status, values, err = self.exported("./.env", {"FAKE_OPTIONS": ROOTLESS})
        self.assertEqual((status, err), (0, ""))
        self.assertEqual({name: values[name] for name in ("MDF_COMPOSE_UID", "MDF_COMPOSE_GID", "MDF_COMPOSE_DOCKER_SOCKET",
                                                          "MDF_COMPOSE_DOCKER_GID", "MDF_COMPOSE_FAULT_USER")},
                         {"MDF_COMPOSE_UID": "0", "MDF_COMPOSE_GID": "0", "MDF_COMPOSE_DOCKER_SOCKET": str(self.socket),
                          "MDF_COMPOSE_DOCKER_GID": "0", "MDF_COMPOSE_FAULT_USER": "65534:65534"})

    def test_what_compose_interpolates_from_the_file_and_from_make(self):
        path = self.env_file("MDF_PORT=23467\nMDF_UPLOAD_MIB=200\nMDF_COMPOSE_BACKUP_DIR=./var/backups\n"
                             "MDF_COMPOSE_MAX_CHILDREN=4\nA_SERVICE_KEY=synthetic-value\n")
        status, values, _ = self.exported(path)
        self.assertEqual(status, 0)
        self.assertEqual((values["MDF_PORT"], values["MDF_COMPOSE_BODY_MIB"], values["MDF_COMPOSE_BACKUP_DIR"],
                          values["MDF_COMPOSE_MAX_CHILDREN"], values["MDF_COMPOSE_ENV_FILE"]),
                         ("23467", "208", str(self.checkout / "var/backups"), "4", str(path)))
        status, values, _ = self.exported(path, {"MDF_COMPOSE_BACKUP_DIR": "/elsewhere"})   # `make backup MDF_...=...`
        self.assertEqual(values["MDF_COMPOSE_BACKUP_DIR"], "/elsewhere")
        # of the env file nothing else is exported: a key never reaches the environment of `make` or of compose
        status, out, _ = self.sh('compose_environment "%s"; env' % path)
        self.assertEqual(status, 0)
        self.assertNotIn("synthetic-value", out)
        self.assertNotIn("A_SERVICE_KEY", out)

    def test_the_folders_of_before_stop_every_command_but_down_and_clean(self):
        """MFL053 (§5, E4, F4): a line that sets MDF_COMPOSE_DATA or MDF_COMPOSE_STATE, in every form `env_value`
        reads (spaces before it, `export`, spaces around `=`, an empty value), or either name in the environment,
        stops with status 2 (bin/mdf: `invalid_setting`) and the way out; `warn` says so and goes on. A line that is
        commented out is not read."""
        for name in ("MDF_COMPOSE_DATA", "MDF_COMPOSE_STATE"):
            for line in ("%s=./data", "  %s=/srv/archive", "export %s=./data", "  export   %s = './my data' # x",
                         "%s=", "%s = ''"):
                with self.subTest(name=name, line=line):
                    path = self.env_file("MDF_PORT=23465\n%s\nA_KEY=synthetic-value\n" % (line % name))
                    status, out, err = self.sh('compose_environment "%s"; echo passed' % path)
                    self.assertEqual((status, out), (2, ""))
                    for text in (name, "%s_mdf-data" % self.PROJECT, "%s_mdf-state" % self.PROJECT,
                                 "docs/how-to/run-in-containers.md", "Move from the folders data and state",
                                 "comment the line out"):
                        self.assertIn(text, err)
                    self.assertNotIn("synthetic-value", err)
                    self.assertNotIn("my data", err)                    # a value is never shown
                    status, out, err = self.sh('compose_environment "%s" warn; echo passed' % path)
                    self.assertEqual((status, out), (0, "passed"))
                    self.assertIn("warning: %s" % name, err)
            with self.subTest(name=name, where="environment"):
                status, out, err = self.sh('compose_environment ./.env; echo passed', {name: "/srv/archive"})
                self.assertEqual((status, out), (2, ""))
                self.assertIn(name, err)
                self.assertEqual(self.sh('compose_environment ./.env warn; echo passed', {name: "/srv/archive"})[:2],
                                 (0, "passed"))
        for line in ("# MDF_COMPOSE_DATA=./data", "#MDF_COMPOSE_STATE=./state", "# export MDF_COMPOSE_DATA=./data",
                     "MDF_COMPOSE_DATAX=1", "XMDF_COMPOSE_STATE=1"):
            with self.subTest(line=line):
                path = self.env_file("%s\n" % line)
                self.assertEqual(self.sh('compose_environment "%s"; echo passed' % path), (0, "passed", ""))
        # the recognition is the one of env_value: every line env_sets sees is one env_value reads, and the reverse
        for line in ("MDF_COMPOSE_DATA=x", " export MDF_COMPOSE_DATA =x", "# MDF_COMPOSE_DATA=x", "MDF_COMPOSE_DATA_X=x"):
            with self.subTest(line=line):
                path = self.env_file(line + "\n")
                sets = self.sh('env_sets "%s" MDF_COMPOSE_DATA' % path)[0] == 0
                self.assertEqual(sets, self.sh('env_value "%s" MDF_COMPOSE_DATA' % path)[1] == "x")

    # F4: the step of the maintainer on the `.env` of an older checkout, one line for every form above
    COMMENT_OUT = r"sed -i -E 's/^([[:space:]]*(export[[:space:]]+)?MDF_COMPOSE_(DATA|STATE)[[:space:]]*=)/# \1/' "

    def test_the_example_passes_and_the_step_of_the_guide_comments_every_form_out(self):
        example = (Path(__file__).resolve().parents[2] / ".env.example").read_text(encoding="utf-8")
        path = self.env_file(example)
        self.assertEqual(self.sh('compose_environment "%s"; echo passed' % path), (0, "passed", ""))
        lines = ["MDF_COMPOSE_DATA=./data", "  MDF_COMPOSE_STATE=/srv/state", "export MDF_COMPOSE_DATA=./data",
                 "  export   MDF_COMPOSE_STATE = './my state' # x", "MDF_COMPOSE_DATA=", "MDF_COMPOSE_STATE = ''"]
        path = self.env_file("MDF_PORT=23465\n%s\nMDF_COMPOSE_DATAX=1\n" % "\n".join(lines))
        self.assertEqual(self.sh('compose_environment "%s"; echo passed' % path)[0], 2)
        status, out, err = self.sh(self.COMMENT_OUT + '"%s"' % path)
        self.assertEqual(status, 0, err)
        text = Path(path).read_text()
        self.assertEqual(text.splitlines(), ["MDF_PORT=23465"] + ["# " + line for line in lines] + ["MDF_COMPOSE_DATAX=1"])
        self.assertEqual(self.sh('compose_environment "%s"; echo passed' % path), (0, "passed", ""))

    def test_a_port_that_is_not_a_number_stops_before_compose(self):
        """A failure of the checkout, not of Docker, has status 2 (CNB-1: `bin/mdf` answers `invalid_setting`);
        one of the daemon in use, status 1 (IdentityTests)."""
        path = self.env_file("MDF_PORT=23465; touch %s\n" % (self.base / "made"))
        status, _, err = self.sh('compose_environment "%s"' % path)
        self.assertEqual(status, 2)
        self.assertIn("MDF_PORT", err)
        self.assertFalse((self.base / "made").exists())                 # a value is never run
        odd = self.base / "__"                                          # a directory that gives no compose project
        odd.mkdir()
        status, _, err = self.sh('cd "%s"; compose_environment ./.env' % odd)
        self.assertEqual(status, 2)
        self.assertIn("no name of a compose project", err)
        status, _, err = self.sh('compose_environment ./.env', {"FAKE_OPTIONS_FAILS": "1"})
        self.assertEqual(status, 1)
        self.assertIn("security options", err)

    def test_the_socket_is_the_one_of_the_docker_context(self):
        """E-3: no conventional path. A context on another socket is used as it is; one that is not a local
        socket, or whose socket is not there, stops with the reason."""
        # the group of the socket as `ls` gives it (fake_host, E-7): 126 on a normal daemon, whoever runs the suite
        status, out, _ = self.sh('docker_endpoint; echo "$mdf_socket $mdf_socket_gid"')
        self.assertEqual((status, out), (0, "%s %d" % (self.socket, fake_host.SOCKET_GID)))
        link = self.base / "desktop.sock"                               # Docker Desktop: a link to the real socket
        link.symlink_to(self.socket)
        status, out, _ = self.sh('docker_endpoint; echo "$mdf_socket_gid"', {"FAKE_ENDPOINT": "unix://%s" % link,
                                                                             "FAKE_SOCKET_GID": "991"})
        self.assertEqual((status, out), (0, "991"))
        for endpoint, reason in (("tcp://10.0.0.1:2376", "not a local socket"), ("ssh://host", "not a local socket"),
                                 ("unix://%s" % (self.base / "absent.sock"), "does not exist")):
            with self.subTest(endpoint=endpoint):
                status, _, err = self.sh("docker_endpoint", {"FAKE_ENDPOINT": endpoint})
                self.assertEqual(status, 1)
                self.assertIn(reason, err)

    def test_the_requirements_of_the_host(self):
        """MFL060 (plan r2 §3.2): a rootless daemon is accepted; the root of the host, an old API and cgroup v1 are
        refused as before, on both daemons."""
        self.assertEqual(self.sh("docker_host_check"), (0, "", ""))
        self.assertEqual(self.sh("docker_host_check", {"FAKE_INFO": "2 [name=seccomp,profile=builtin name=rootless]"}),
                         (0, "", ""))
        for env, reason in (({"FAKE_API": "1.44"}, "Docker Engine 26 or newer"), ({"FAKE_API": ""}, "does not answer"),
                            ({"FAKE_INFO": "1 [name=seccomp,profile=builtin]"}, "cgroup v2"),
                            ({"FAKE_INFO": "1 [name=seccomp,profile=builtin name=rootless]"}, "cgroup v2"),
                            ({"FAKE_HOST_UID": "0"}, "not as root"),
                            ({"FAKE_HOST_UID": "0", "FAKE_INFO": "2 [name=rootless]"}, "not as root")):
            with self.subTest(env=env):
                status, _, err = self.sh("docker_host_check", env)
                self.assertEqual(status, 1)
                self.assertIn(reason, err)
        self.assertEqual(self.sh("docker_host_check", {"FAKE_API": "1.57"})[0], 0)
        self.assertEqual(self.sh("docker_host_check", {"FAKE_API": "2.0"})[0], 0)


class GpuOfTheUserTests(PreflightTests):
    """MFL051 B: `gpu_host_check` (an amd64 daemon with the runtime of the NVIDIA Container Toolkit) and
    `server_environment` (the remote server: an address that is not the loopback, its port, two private files)."""

    def test_the_host_of_a_gpu(self):
        nvidia = '{"io.containerd.runc.v2":{},"nvidia":{"path":"nvidia-container-runtime"}}'
        self.assertEqual(self.sh("gpu_host_check", {"FAKE_API": "amd64", "FAKE_INFO": nvidia})[0], 0)
        code, _, err = self.sh("gpu_host_check", {"FAKE_API": "arm64", "FAKE_INFO": nvidia})
        self.assertEqual(code, 1)
        self.assertIn("amd64 only", err)
        code, _, err = self.sh("gpu_host_check", {"FAKE_API": "amd64", "FAKE_INFO": '{"runc":{}}'})
        self.assertEqual(code, 1)
        self.assertIn("NVIDIA Container Toolkit", err)

    def server(self, lines, key_mode=0o600, tls_key_mode=0o600):
        (self.checkout / "srv" / "tls").mkdir(parents=True, exist_ok=True)
        for path, mode in ((self.checkout / "srv" / "key", key_mode), (self.checkout / "srv" / "tls" / "server.key",
                                                                        tls_key_mode),
                           (self.checkout / "srv" / "tls" / "server.crt", 0o644)):
            path.write_text("synthetic\n")
            path.chmod(mode)
        env = self.env_file(lines)
        return self.sh('compose_environment "%s" > /dev/null && server_environment "%s" && echo '
                       '"$MDF_COMPOSE_SERVER_ADDRESS $MDF_COMPOSE_SERVER_PORT $MDF_COMPOSE_SERVER_TLS '
                       '$MDF_COMPOSE_SERVER_KEY"' % (env, env))

    def test_the_environment_of_the_remote_server(self):
        files = "MDF_COMPOSE_SERVER_TLS=./srv/tls\nMDF_COMPOSE_SERVER_KEY=./srv/key\n"
        code, out, err = self.server("MDF_COMPOSE_SERVER_ADDRESS=192.0.2.10\n" + files)
        self.assertEqual(code, 0, err)
        self.assertEqual(out, "192.0.2.10 23467 %s/srv/tls %s/srv/key" % (self.checkout, self.checkout))
        for address in ("", "127.0.0.1", "::1", "localhost", "0.0.0.0"):
            with self.subTest(address=address):
                code, _, err = self.server("MDF_COMPOSE_SERVER_ADDRESS=%s\n" % address + files)
                self.assertEqual(code, 1)
                self.assertIn("MDF_COMPOSE_SERVER_ADDRESS", err)
        code, _, err = self.server("MDF_COMPOSE_SERVER_ADDRESS=192.0.2.10\n" + files, key_mode=0o644)
        self.assertEqual(code, 1)
        self.assertIn("MDF_COMPOSE_SERVER_KEY", err)
        code, _, err = self.server("MDF_COMPOSE_SERVER_ADDRESS=192.0.2.10\n" + files, tls_key_mode=0o640)
        self.assertEqual(code, 1)
        self.assertIn("MDF_COMPOSE_SERVER_TLS", err)
        code, _, err = self.server("MDF_COMPOSE_SERVER_ADDRESS=192.0.2.10\nMDF_COMPOSE_SERVER_PORT=8443x\n" + files)
        self.assertEqual(code, 1)
        self.assertIn("not a number", err)

    def test_the_remote_server_is_never_on_every_address_nor_the_loopback_in_ipv6(self):
        # SOL-B-N1: compose takes an IPv6 address between brackets ([::] and [::1] were published as :: and ::1);
        # every form of the unspecified address and of the loopback is refused, with or without the brackets
        files = "MDF_COMPOSE_SERVER_TLS=./srv/tls\nMDF_COMPOSE_SERVER_KEY=./srv/key\n"
        # an IPv4 address mapped is written as two parts here, so that the guard of repository hygiene does not read
        # the text as an address of the internet (tests/unit/test_repository_hygiene.py)
        mapped = ":".join(("", "", "ffff", ""))
        refused = ("::", "::1", "0:0:0:0:0:0:0:0", "0::0", "::0", "0:0:0:0:0:0:0:1", "0000:0000::0001", "::0:1",
                   mapped + "127.0.0.1", mapped + "127.9.8.7", mapped + "0.0.0.0", "::FFFF:7f00:1", mapped + "0:0",
                   "::1%lo")
        for address in refused + tuple("[%s]" % a for a in refused) + ("[]", "LocalHost", "127.1.2.3"):
            with self.subTest(address=address):
                code, out, err = self.server("MDF_COMPOSE_SERVER_ADDRESS=%s\n" % address + files)
                self.assertEqual((code, out), (1, ""))
                self.assertIn("MDF_COMPOSE_SERVER_ADDRESS is not the loopback nor every address", err)
        for address in ("[2001:db8::10]", "2001:db8::10", "[2001:db8:0:0:0:0:0:1]", "[fe80::1]",
                        "[%s192.0.2.10]" % mapped, "[::2]", "192.0.2.10"):
            with self.subTest(address=address):
                code, out, err = self.server("MDF_COMPOSE_SERVER_ADDRESS=%s\n" % address + files)
                self.assertEqual(code, 0, err)
                self.assertEqual(out.split(" ")[0], address)


DRIVERS_DOCKER = r'''#!/bin/sh
printf '%s\n' "$*" >> "$FAKE_LOG"
case "$*" in
  "context inspect"*) echo "${FAKE_ENDPOINT:-unix://$FAKE_SOCKET}" ;;
  "compose --env-file /dev/null --profile tools ps --status running -q launcher") [ -n "${FAKE_DOWN:-}" ] || echo c1 ;;
  "compose --env-file /dev/null --profile tools run "*) exit 0 ;;
  "image inspect "*) [ -z "${FAKE_NO_IMAGE:-}" ] ;;
  "inspect --format {{.State.Running}} "*) [ -z "${FAKE_RUNNING:-}" ] && echo false || echo true ;;
  "inspect --format {{.State.Status}} "*)
    for last; do :; done
    [ -n "${FAKE_RUNNING:-}" ] || { echo "error: no such object: $last" >&2; exit 1; }
    echo running ;;
  "kill --signal "*|"logs -f "*|"ps -a -q --filter name="*|"rm -f "*) exit 0 ;;
  "run "*) exit 0 ;;
  *) FAKE_LOG= exec "$(dirname "$0")/docker-base" "$@" ;;              # logged once, here
esac
'''
FAKE_GIT = '#!/bin/sh\nprintf "%040d\\n" 7\n'

# CARBON CNB-1: a Docker with the state of one container (FAKE_STATE/status) and a client `compose run` that the signal
# finds at one point of its start (FAKE_MODE). The client of a background list in `sh` has SIGINT ignored (POSIX), so it
# leaves only at the SIGTERM of `drivers_run`, as a client still busy with its API calls; what the daemon has done by
# then is the mode: `created` (created, never started), `race` (it starts the container while it closes), `exited`
# (the container ended, not removed yet), `none` (nothing created), `running` (the client leaves, the container goes on).
# An absent container is answered as Docker 29.10 does (checks/inspect-absent-host.txt of MFL056); FAKE_INSPECT_FAILS
# (a number, or `always`) makes the first readings of the state fail as with a daemon out of reach (DELTA-N2).
SIGNAL_DOCKER = r'''#!/bin/sh
printf '%s\n' "$*" >> "$FAKE_LOG"
st="$FAKE_STATE/status"
case "$*" in
  "compose --env-file /dev/null --profile tools run "*)
    case "$FAKE_MODE" in
      created|race) echo created > "$st" ;;
      running|exited) echo running > "$st" ;;
    esac
    case "$FAKE_MODE" in
      race) trap 'echo running > "$st"; echo client-ended >> "$FAKE_LOG"; exit 143' TERM ;;
      exited) trap 'echo exited > "$st"; echo client-ended >> "$FAKE_LOG"; exit 143' TERM ;;
      *) trap 'echo client-ended >> "$FAKE_LOG"; exit 143' TERM ;;
    esac
    : > "$FAKE_STATE/ready"
    while :; do sleep 0.05; done ;;
  "inspect --format {{.State.Running}} "*) [ "$(cat "$st" 2> /dev/null)" = running ] && echo true || echo false ;;
  "inspect --format {{.State.Status}} "*)
    for last; do :; done
    n=$(cat "$FAKE_STATE/failed" 2> /dev/null || echo 0)
    if [ "${FAKE_INSPECT_FAILS:-0}" = always ] || [ "$n" -lt "${FAKE_INSPECT_FAILS:-0}" ]; then
      echo $((n + 1)) > "$FAKE_STATE/failed"; echo inspect-failed >> "$FAKE_LOG"
      echo "Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?" >&2
      exit 1
    fi
    [ -f "$st" ] || { echo "error: no such object: $last" >&2; exit 1; }
    cat "$st" ;;
  "kill --signal "*)
    [ "$(cat "$st" 2> /dev/null)" = running ] || { echo kill-missed >> "$FAKE_LOG"; exit 1; }
    rm -f "$st"; echo kill-delivered >> "$FAKE_LOG" ;;                    # it ends, the daemon removes it (--rm)
  "logs -f "*) exit 0 ;;
  "ps -a -q --filter name="*) [ ! -f "$st" ] || echo c9 ;;
  "rm -f "*) rm -f "$st" ;;
  *) echo "unexpected: $*" >&2; exit 9 ;;
esac
'''


def expand(target, values):
    """The recipe of `target` of the Makefile as `make -n` gives it: the variables of the Makefile and of the call
    replaced, `$$` as `$`, the lines joined (the container of the suite may have no `make`)."""
    import re
    text = (ROOT / "Makefile").read_text()
    body = re.search(r"^%s:[^\n]*\n((?:\t[^\n]*\n)+)" % re.escape(target), text, re.M).group(1)
    body = body.replace("\\\n", " ").replace("\t", "").strip().lstrip("@")
    names = dict(values)
    names.setdefault("DRIVERS_READY", re.search(r"^DRIVERS_READY = (.*)$", text, re.M).group(1))
    names.setdefault("TOOLS", "docker compose --env-file /dev/null --profile tools")
    names.setdefault("IMAGE", "mdf-app")
    for _ in range(3):
        for name, value in names.items():
            body = body.replace("$(%s)" % name, value)
    return body.replace("$$", "$")


class DriversTargetsTests(PreflightTests):
    """MFL056 (D.1, row «Ricette dei bersagli»; SOL-R2-C1, CARBON-R3-C3): the targets of the drivers check the env file
    on its current path before compose_environment reads it and before every `compose run` mounts it; no chmod; the
    launcher of the product must run; `run-tool-tests` reads no env file and calls no compose."""

    def setUp(self):
        super().setUp()
        bin_dir = self.base / "bin"
        (bin_dir / "docker").rename(bin_dir / "docker-base")              # the other commands: the fake of the class
        (bin_dir / "docker").write_text(DRIVERS_DOCKER)
        (bin_dir / "docker").chmod(0o755)
        (bin_dir / "git").write_text(FAKE_GIT)
        (bin_dir / "git").chmod(0o755)
        self.log = self.base / "docker.log"
        self.log.write_text("")
        self.env.update(FAKE_LOG=str(self.log))
        (self.checkout / "scripts").mkdir()
        (self.checkout / "scripts" / "env-preflight.sh").write_text(SCRIPT.read_text())
        self.bind()                                                      # MFL060: bound to the daemon of the fake
        self.ledger()                                                    # MFL067 B: the ledger folder,
        self.worker_bound()                                              # and the worker running with its binds

    def target(self, target, env_file, args="catalog", extra=None):
        code = expand(target, {"ENV": str(env_file), "ARGS": args, "DIR": "temp/run1", "TOOL": "p0_read.py"})
        proc = subprocess.run(["sh", "-c", code], capture_output=True, text=True, cwd=self.checkout,
                              env={**self.env, **(extra or {})}, timeout=60)
        return proc.returncode, proc.stderr, [x for x in self.log.read_text().splitlines()]

    def runs(self, lines):
        return [x for x in lines if " run " in " " + x + " " and x.startswith("compose")]

    def test_the_file_on_its_current_path_before_every_run(self):
        env = self.env_file("MDF_GPU_CAP_USD_RUNPOD=2.00\n")
        code, err, lines = self.target("runpod-session", env, "status --name N")
        self.assertEqual(code, 0, err)
        run, = self.runs(lines)
        self.assertIn("driver_entry session", run)
        self.assertIn("--spend-cap-usd 2.00", run)
        self.assertIn("--expect-data %s,%s" % ("0" * 39 + "7", "0" * 39 + "7"), run)
        # the same file replaced by a link: refused before compose_environment, no run more
        target = self.env_file("MDF_GPU_CAP_USD_RUNPOD=9\n", name="elsewhere")
        env.unlink()
        env.symlink_to(target)
        code, err, lines = self.target("runpod-session", env, "status --name N")
        self.assertNotEqual(code, 0)
        self.assertIn("is a link", err)
        self.assertEqual(len(self.runs(lines)), 1)
        self.assertEqual(len([x for x in lines if x.startswith("context inspect")]), 1)   # compose_environment not run
        # a file 0644: the run, and its mode unchanged (no chmod)
        env.unlink()
        env = self.env_file("MDF_GPU_CAP_USD_RUNPOD=2.00\n", mode=0o644)
        code, err, lines = self.target("runpod", env, "catalog --clouds")
        self.assertEqual(code, 0, err)
        self.assertEqual(len(self.runs(lines)), 2)
        self.assertEqual(oct(env.stat().st_mode & 0o777), "0o644")
        env.unlink()
        code, err, lines = self.target("runpod", env)
        self.assertNotEqual(code, 0)
        self.assertIn("cp .env.example .env, then make up", err)
        self.assertEqual(len(self.runs(lines)), 2)

    def test_the_product_must_run(self):
        env = self.env_file("")
        code, err, lines = self.target("runpod", env, extra={"FAKE_DOWN": "1"})
        self.assertNotEqual(code, 0)
        self.assertIn("run make up", err)
        self.assertEqual(self.runs(lines), [])

    def test_run_tool_dirs_and_run_tool_tests_without_the_env_file(self):
        run = self.checkout / "temp" / "run1"
        (run / "tools" / "tests").mkdir(parents=True)
        (run / "tools" / "p0_read.py").write_text("")
        code, out, err = self.sh('run_tool_dirs temp/run1 p0_read.py; echo "$mdf_tool_dir $mdf_tool_out"')
        self.assertEqual(code, 0, err)
        self.assertEqual(out, "%s %s" % (run.resolve() / "tools", run.resolve() / "live"))
        self.assertEqual(oct((run / "live").stat().st_mode & 0o777), "0o700")
        for d, t, reason in (("other/run1", "p0_read.py", "under temp/"), ("temp/run1", "../x", "the name of a file"),
                             ("temp/../run1", "p0_read.py", "no .."), ("temp/run1", "absent.py", "is not a file"),
                             ("temp/none", "p0_read.py", "not a directory")):
            with self.subTest(d=d, t=t):
                code, _, err = self.sh('run_tool_dirs "%s" "%s"' % (d, t))
                self.assertNotEqual(code, 0)
                self.assertIn(reason, err)
        code, err, lines = self.target("run-tool-tests", self.base / "absent.env")
        self.assertEqual(code, 0, err)
        # no compose; of the daemon only the two readings of `docker_identity` (MFL060, E-7)
        self.assertFalse([x for x in lines if x.startswith("compose")])
        self.assertEqual([x for x in lines if x.startswith("context") or x.startswith("info")],
                         ["context inspect --format {{.Endpoints.docker.Host}}", "info --format {{json .SecurityOptions}}"])
        docker_run, = [x for x in lines if x.startswith("run ")]
        self.assertIn("--network none", docker_run)
        self.assertNotIn("/run/mdf/env", docker_run)
        self.assertIn("--user 1000:1000 ", docker_run)                  # the user of the host on a normal daemon
        self.log.write_text("")
        code, err, lines = self.target("run-tool-tests", self.base / "absent.env", extra={"FAKE_OPTIONS": ROOTLESS})
        self.assertEqual(code, 0, err)
        docker_run, = [x for x in lines if x.startswith("run ")]
        self.assertIn("--user 0:0 ", docker_run)                        # UID 0 of the namespace on a rootless one
        code, err, lines = self.target("run-tool-tests", self.base / "absent.env", extra={"FAKE_NO_IMAGE": "1"})
        self.assertNotEqual(code, 0)
        self.assertIn("run make up", err)

    def test_drivers_run_sends_the_signal_to_the_container(self):
        """H.8 (j) found false on 28/11: `docker compose run -T` forwards no signal; `drivers_run` names the container,
        sends it the signal the shell got (or SIGTERM when the client ended with the container still running) and
        follows it to its end. The run itself is proven on the host (checks/signals-host.txt of the run)."""
        code, out, err = self.sh("COMPOSE_PROJECT_NAME=synthetic; drivers_run drivers true; echo ok")
        self.assertEqual((code, out), (0, "ok"), err)
        run, = [x for x in self.log.read_text().splitlines() if x.startswith("compose")]
        self.assertRegex(run, r"run --rm -T --no-deps --name synthetic-drivers-[0-9a-f]{12} drivers true$")
        self.assertFalse([x for x in self.log.read_text().splitlines() if x.startswith("kill")])
        self.log.write_text("")
        # the client ended while the container still runs (a Ctrl+C reached the client): SIGTERM to the container
        code, out, err = self.sh("COMPOSE_PROJECT_NAME=synthetic; drivers_run drivers true || echo exit $?",
                                 {"FAKE_RUNNING": "1"})
        lines = self.log.read_text().splitlines()
        self.assertEqual(out, "exit 130")
        self.assertTrue([x for x in lines if x.startswith("kill --signal TERM synthetic-drivers-")], lines)
        self.assertTrue([x for x in lines if x.startswith("logs -f --since ")], lines)

    def test_drivers_run_reads_the_state_after_the_client(self):
        """CARBON CNB-1: the client is closed before the state of the container is read; `running` gets the signal."""
        code, out, err = self.sh("COMPOSE_PROJECT_NAME=synthetic; drivers_run drivers true || echo exit $?",
                                 {"FAKE_RUNNING": "1"})
        lines = self.log.read_text().splitlines()
        status = [i for i, x in enumerate(lines) if x.startswith("inspect --format {{.State.Status}} synthetic-")]
        kills = [i for i, x in enumerate(lines) if x.startswith("kill --signal TERM synthetic-drivers-")]
        self.assertEqual(out, "exit 130")
        self.assertTrue(status and kills and status[0] < kills[0], lines)
        self.assertFalse([x for x in lines if x.startswith("rm ")], lines)

    def test_the_data_of_the_checkout(self):
        code, out, err = self.sh("gpu_data_id")
        self.assertEqual((code, out), (0, "%s,%s" % ("0" * 39 + "7", "0" * 39 + "7")))


class DriversSignalTests(unittest.TestCase):
    """CARBON CNB-1: a SIGINT to the group of `drivers_run` while the client of `compose run` still creates or starts
    the container (`SIGNAL_DOCKER`). The client is closed first, then the state decides: a container `running` gets
    the signal and is followed to its removal; `created` or `exited` is removed with `rm -f`; none, nothing."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(os.path.realpath(self.tmp.name))
        (base / "bin").mkdir()
        (base / "bin" / "docker").write_text(SIGNAL_DOCKER)
        (base / "bin" / "docker").chmod(0o755)
        self.state, self.log = base / "state", base / "docker.log"
        self.state.mkdir()
        self.env = {"PATH": "%s:%s" % (base / "bin", os.environ.get("PATH", "/usr/bin:/bin")),
                    "FAKE_STATE": str(self.state), "FAKE_LOG": str(self.log)}

    def interrupt(self, mode, extra=None):
        import signal
        import time
        self.log.write_text("")
        for f in self.state.iterdir():
            f.unlink()
        proc = subprocess.Popen(["sh", "-euc", '. "%s"; COMPOSE_PROJECT_NAME=synthetic; drivers_run drivers sleep 30 '
                                 '|| echo "exit $?"' % SCRIPT], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, env={**self.env, "FAKE_MODE": mode, **(extra or {})},
                                start_new_session=True)
        deadline = time.monotonic() + 10
        while not (self.state / "ready").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        os.killpg(proc.pid, signal.SIGINT)
        started = time.monotonic()
        out, err = proc.communicate(timeout=30)
        status = self.state / "status"
        return {"out": out.strip(), "err": err, "seconds": time.monotonic() - started,
                "status": status.read_text().strip() if status.exists() else "removed",
                "lines": self.log.read_text().splitlines()}

    def first(self, lines, prefix):
        return next((i for i, x in enumerate(lines) if x.startswith(prefix)), None)

    def test_a_container_created_and_never_started_is_removed_at_once(self):
        got = self.interrupt("created")
        self.assertEqual((got["out"], got["status"]), ("exit 130", "removed"), got)
        self.assertIsNotNone(self.first(got["lines"], "rm -f synthetic-drivers-"), got)
        self.assertIsNone(self.first(got["lines"], "kill --signal"), got)
        self.assertLess(got["seconds"], 10, got)                       # never the 60 s of the removal loop

    def test_a_container_started_while_the_client_closes_gets_the_signal(self):
        got = self.interrupt("race")
        lines = got["lines"]
        self.assertEqual((got["out"], got["status"]), ("exit 130", "removed"), got)
        self.assertIn("kill-delivered", lines)
        self.assertNotIn("kill-missed", lines)
        self.assertLess(lines.index("client-ended"), self.first(lines, "inspect --format {{.State.Status}}"), lines)
        self.assertIsNotNone(self.first(lines, "kill --signal INT synthetic-drivers-"), lines)
        self.assertIsNotNone(self.first(lines, "logs -f --since "), lines)
        self.assertIsNone(self.first(lines, "rm -f"), lines)

    def test_an_exited_container_is_removed_and_none_is_left_alone(self):
        got = self.interrupt("exited")
        self.assertEqual((got["out"], got["status"]), ("exit 130", "removed"), got)
        self.assertIsNotNone(self.first(got["lines"], "rm -f synthetic-drivers-"), got)
        self.assertIsNone(self.first(got["lines"], "kill --signal"), got)
        got = self.interrupt("none")
        self.assertEqual(got["out"], "exit 130", got)
        self.assertIsNone(self.first(got["lines"], "rm -f"), got)
        self.assertIsNone(self.first(got["lines"], "kill --signal"), got)

    def test_a_running_container_gets_the_signal_after_the_client_is_closed(self):
        got = self.interrupt("running")
        lines = got["lines"]
        self.assertEqual((got["out"], got["status"]), ("exit 130", "removed"), got)
        self.assertLess(lines.index("client-ended"), self.first(lines, "kill --signal INT synthetic-drivers-"), lines)
        self.assertIn("kill-delivered", lines)
        self.assertIsNone(self.first(lines, "rm -f"), lines)

    def status_readings(self, lines):
        return [x for x in lines if x.startswith("inspect --format {{.State.Status}} synthetic-drivers-")]

    def test_a_reading_of_the_state_that_fails_once_is_read_again(self):
        """DELTA-N2: an error of the daemon on the reading of the state is not an absence; read again, `running` gets
        the signal and is followed to its removal, as without the error."""
        got = self.interrupt("running", {"FAKE_INSPECT_FAILS": "1"})
        lines = got["lines"]
        self.assertEqual((got["out"], got["status"]), ("exit 130", "removed"), got)
        self.assertEqual(lines.count("inspect-failed"), 1, lines)
        self.assertLess(lines.index("inspect-failed"), self.first(lines, "kill --signal INT synthetic-drivers-"), lines)
        self.assertIn("kill-delivered", lines)
        self.assertIsNone(self.first(lines, "rm -f"), lines)
        self.assertNotIn("not attested", got["err"])

    def test_a_state_never_read_gets_the_signal_and_the_removal_and_is_said(self):
        """DELTA-N2: a state that stays unknown gets the signal, the wait for its end and `docker rm -f` all the same;
        its end is not attested, and stderr says so. The exit code stays 130."""
        got = self.interrupt("running", {"FAKE_INSPECT_FAILS": "always"})
        lines = got["lines"]
        self.assertEqual((got["out"], got["status"]), ("exit 130", "removed"), got)
        kill, rm = self.first(lines, "kill --signal INT synthetic-drivers-"), self.first(lines, "rm -f synthetic-drivers-")
        self.assertTrue(kill is not None and rm is not None and kill < rm, lines)
        self.assertIn("kill-delivered", lines)
        self.assertIn("cannot be read (Cannot connect to the Docker daemon", got["err"])
        self.assertIn("is not attested (state: unreadable", got["err"])
        self.assertGreater(len(self.status_readings(lines)), 1, lines)            # read again, not taken as absent
        self.assertLess(got["seconds"], 25, got)                                  # bounded readings, no 60 s wait

    def test_a_real_absence_is_left_alone_as_before(self):
        """DELTA-N2: the answer of the daemon that no such container exists (Docker 29.10) is an absence: one reading,
        no signal, no removal, nothing on stderr."""
        got = self.interrupt("none")
        lines = got["lines"]
        self.assertEqual(got["out"], "exit 130", got)
        self.assertEqual(len(self.status_readings(lines)), 1, lines)
        self.assertIsNone(self.first(lines, "kill --signal"), lines)
        self.assertIsNone(self.first(lines, "rm -f"), lines)
        self.assertNotIn("drivers:", got["err"])


class RestartReportTests(PreflightTests):
    """The note of the supervision on A2-M2: the restart policy stays (`unless-stopped`), so a service that leaves
    with an error is started again for ever; `make status`, and `make up` after its wait, name it with its count of
    restarts (`RestartCount` of `docker inspect`) and the last error line of its log."""

    def setUp(self):
        super().setUp()
        self.state = self.base / "docker-state"
        self.state.mkdir()
        self.log = self.base / "docker.log"
        self.env.update(FAKE_STATE=str(self.state), FAKE_LOG=str(self.log), COMPOSE_PROJECT_NAME="synthetic")

    def container(self, ident, service, restarts, status, log=""):
        with open(self.state / "containers", "a") as stream:
            stream.write(ident + "\n")
        (self.state / (ident + ".inspect")).write_text("%s %s %s\n" % (service, restarts, status))
        (self.state / (ident + ".log")).write_text(log)

    def report(self):
        status, out, err = self.sh("restart_report")
        self.assertEqual(err, "")
        return status, out.splitlines()

    def test_no_service_was_started_again(self):
        self.assertEqual(self.report(), (0, []))                        # the product is down: no container
        self.container("aaa", "worker", 0, "running", '{\n  "error": "an error of an earlier life"\n}\n')
        self.container("bbb", "init", 0, "exited", "init: /volumes/work ok\n")
        self.container("ccc", "config", 0, "exited")
        self.assertEqual(self.report(), (0, []))
        calls = self.log.read_text().splitlines()
        self.assertEqual(calls[-4], "ps -a -q --filter label=com.docker.compose.project=synthetic")   # this project only
        self.assertFalse([call for call in calls if call.startswith("logs")])                         # no log is read

    def test_a_service_that_keeps_leaving_is_named_with_the_last_error_line_of_its_log(self):
        self.container("aaa", "launcher", 0, "running")
        self.container("bbb", "worker", 7, "restarting",
                       '{\n  "error": "Unsupported database schema"\n}\n{\n  "error": "Storage upgrade incomplete"\n}\n\n')
        self.container("ccc", "api", 3, "running", "INFO: started\r\nTraceback (most recent call last):\nValueError: boom\n\n")
        self.container("ddd", "nginx", 2, "running")
        status, lines = self.report()
        self.assertEqual(status, 1)
        self.assertEqual(lines, [
            # the errors of the services are JSON over several lines: the line that names the error, not the brace
            'worker: started again by Docker 7 times (now restarting); the last error line of its log: '
            '"error": "Storage upgrade incomplete"',
            # no line names an error: the last line that is not empty
            "api: started again by Docker 3 times (now running); the last error line of its log: ValueError: boom",
            "nginx: started again by Docker 2 times (now running); the last error line of its log: (no log)"])

    def test_a_first_restart_in_progress_counts_and_a_long_line_is_bounded(self):
        self.container("aaa", "api", 0, "restarting", "error: " + "x" * 1000 + "\n")
        status, lines = self.report()
        self.assertEqual(status, 1)
        self.assertTrue(lines[0].startswith("api: started again by Docker 0 times (now restarting); the last error line"))
        self.assertLessEqual(len(lines[0]), 400)

    def test_an_inspect_that_fails_or_answers_something_else_is_skipped(self):
        with open(self.state / "containers", "w") as stream:
            stream.write("gone\n")                                      # removed between `ps` and `inspect`
        self.container("odd", "worker", "<no value>", "running")
        self.assertEqual(self.report(), (0, []))

    def test_the_recipes_that_report_it(self):
        import re
        text = (ROOT / "Makefile").read_text()
        bodies = {target: re.search(r"^%s:[^\n]*\n((?:\t[^\n]*\n)+)" % target, text, re.M).group(1) for target in ("up", "status")}
        for target, body in bodies.items():
            self.assertIn("restart_report ||", body, target)
        up = bodies["up"]
        self.assertEqual(up.count("restart_report"), 2)                 # when the wait ends well, and when it times out
        self.assertLess(up.index("$(COMPOSE) up -d --no-build"), up.index("restart_report"))
        # the restart policy of the product itself is not changed; the local GPU of the profile `gpu` (MFL051 B) alone
        # has a bounded one, so that a vLLM that cannot start does not hold a GPU for ever
        compose = (ROOT / "compose.yaml").read_text()
        self.assertEqual(compose.count("restart: unless-stopped"), 4)
        self.assertEqual(compose.count("on-failure"), 1)
        self.assertIn("restart: on-failure:3", compose[compose.index("\n  gpu:\n"):])



class IdentityTests(HostTestCase):
    """MFL060 (plan r2 §3.2): `docker_identity`, who the containers of the product are on the daemon in use. A normal
    daemon: the user of the host, the group of the socket. A rootless one (the exact element `"name=rootless"` of its
    security options): UID 0 of its user namespace, which is the user of the host, on a socket of that user. The root
    of the host is refused on both; a reading that is not certain stops, without a fallback."""

    NAMES = ("MDF_COMPOSE_UID", "MDF_COMPOSE_GID", "MDF_COMPOSE_DOCKER_SOCKET", "MDF_COMPOSE_DOCKER_GID",
             "MDF_COMPOSE_FAULT_USER")

    def setUp(self):
        super().setUp()
        self.log = self.base / "docker.log"
        self.log.write_text("")
        self.env.update(FAKE_LOG=str(self.log))

    def identity(self, env=None):
        status, out, err = self.sh('docker_identity; env | grep "^MDF_COMPOSE_" | grep -v "^MDF_COMPOSE_LEDGER_DIR=" | sort;'
                                   ' echo passed', env)
        return status, out.splitlines(), err

    def expected(self, uid, gid, docker_gid, fault, socket=None):
        values = (uid, gid, socket or self.socket, docker_gid, fault)
        return sorted("%s=%s" % pair for pair in zip(self.NAMES, values)) + ["passed"]

    def test_the_two_daemons(self):
        self.assertEqual(self.identity(), (0, self.expected(1000, 1000, 126, "1000:1000"), ""))
        self.assertEqual(self.identity({"FAKE_OPTIONS": ROOTLESS}), (0, self.expected(0, 0, 0, "65534:65534"), ""))
        # another user of the host: its numbers on the normal daemon; on the rootless one, its socket, still 0
        other = {"FAKE_HOST_UID": "1001", "FAKE_HOST_GID": "1002"}
        self.assertEqual(self.identity(other), (0, self.expected(1001, 1002, 126, "1001:1002"), ""))
        self.assertEqual(self.identity(dict(other, FAKE_OPTIONS=ROOTLESS)), (0, self.expected(0, 0, 0, "65534:65534"), ""))
        # what it asks the daemon: the endpoint of the context and the security options, nothing else
        self.assertEqual(sorted(set(self.log.read_text().splitlines())),
                         ["context inspect --format {{.Endpoints.docker.Host}}", "info --format {{json .SecurityOptions}}"])

    def test_rootless_only_with_the_exact_element(self):
        for options in ('["name=seccomp,profile=builtin","name=rootlessness"]', '["name=seccomp,profile=name=rootless"]',
                        '["name=rootless,extra"]', '["xname=rootless"]', "[]"):
            with self.subTest(options=options):
                self.assertEqual(self.identity({"FAKE_OPTIONS": options}),
                                 (0, self.expected(1000, 1000, 126, "1000:1000"), ""))
        self.assertEqual(self.identity({"FAKE_OPTIONS": '["name=rootless"]'}), (0, self.expected(0, 0, 0, "65534:65534"), ""))

    def test_what_stops(self):
        foreign = self.base / "FAKE_FOREIGN.sock"                        # the socket of another user (fake_host)
        import socket
        server = socket.socket(socket.AF_UNIX)
        server.bind(str(foreign))
        self.addCleanup(server.close)
        cases = (({"FAKE_HOST_UID": "0"}, "not as root"),
                 ({"FAKE_HOST_UID": "0", "FAKE_OPTIONS": ROOTLESS}, "not as root"),
                 ({"FAKE_OPTIONS_FAILS": "1"}, "security options"),
                 ({"FAKE_OPTIONS": ""}, "security options"),
                 ({"FAKE_OPTIONS": "null"}, "security options"),
                 ({"FAKE_OPTIONS": "<no value>"}, "security options"),
                 ({"FAKE_ENDPOINT": "tcp://10.0.0.1:2376", "FAKE_OPTIONS": ROOTLESS}, "not a local socket"),
                 ({"FAKE_ENDPOINT": "unix://%s" % foreign, "FAKE_OPTIONS": ROOTLESS}, "belongs to another user"))
        for env, reason in cases:
            with self.subTest(env=env):
                self.log.write_text("")
                status, out, err = self.identity(env)
                self.assertEqual((status, out), (1, []))
                self.assertIn(reason, err)
                if env.get("FAKE_HOST_UID") == "0":                     # the root of the host: before any call
                    self.assertEqual(self.log.read_text(), "")
        # the socket of another user is a fact of a rootless daemon only: a normal one is owned by root
        self.assertEqual(self.identity({"FAKE_ENDPOINT": "unix://%s" % foreign})[0], 0)


class BuilderTests(HostTestCase):
    """MFL060 (plan r2 §5.1, E-1): `docker_builder [GIVEN]` prints the name of the capped builder of the Docker context
    in use, after creating it or validating it: the given name first, `mdf-bench-toolchain` on the context `default`,
    `mdf-bench-toolchain-<context>` on another. A builder on another daemon, or without the caps of toolchain.json, is
    refused with the command that removes it; it is never removed here."""

    def setUp(self):
        super().setUp()
        self.log = self.base / "docker.log"
        self.log.write_text("")
        self.env.update(FAKE_LOG=str(self.log))

    def builder(self, given="", env=None):
        self.log.write_text("")
        status, out, err = self.sh('docker_builder "%s"' % given, env)
        return status, out, err, self.log.read_text().splitlines()

    def buildx(self, lines):
        return [x for x in lines if x.startswith("buildx")]

    def test_the_name_of_the_builder_of_each_context(self):
        for context, name, extra in (("default", "mdf-bench-toolchain", {}),
                                     ("rootless", "mdf-bench-toolchain-rootless", {}),
                                     ("my.ctx/é 2", "mdf-bench-toolchain-myctx2",
                                      {"FAKE_ENDPOINTS": "unix://%s" % self.socket})):
            with self.subTest(context=context):
                status, out, err, lines = self.builder(env=dict(extra, FAKE_CONTEXT=context))
                self.assertEqual((status, out, err), (0, name, ""))
                self.assertEqual(self.buildx(lines), ["buildx inspect %s" % name])

    def test_the_given_name_before_the_default(self):
        status, out, err, lines = self.builder("chosen-1", {"FAKE_CONTEXT": "rootless"})
        self.assertEqual((status, out, err), (0, "chosen-1", ""))
        self.assertEqual(self.buildx(lines), ["buildx inspect chosen-1"])
        for name in ("a b", "x;touch y", "-flag", "é"):                  # not a name of a builder: nothing is asked
            with self.subTest(name=name):
                status, out, err, lines = self.builder(name, {"FAKE_CONTEXT": "rootless"})
                self.assertEqual((status, out), (1, ""))
                self.assertIn("not a name of a builder", err)
                self.assertEqual(self.buildx(lines), [])

    def test_a_missing_builder_is_created_on_the_context_with_its_caps(self):
        status, out, err, lines = self.builder(env={"FAKE_CONTEXT": "rootless", "FAKE_NO_BUILDER": "1"})
        self.assertEqual((status, out), (0, "mdf-bench-toolchain-rootless"), err)   # what buildx says is not the name
        self.assertEqual(self.buildx(lines), [
            "buildx inspect mdf-bench-toolchain-rootless",
            "buildx create --name mdf-bench-toolchain-rootless --driver docker-container --driver-opt image=%s "
            "--driver-opt memory=6g --driver-opt memory-swap=6g rootless" % BUILDKIT,
            "buildx inspect mdf-bench-toolchain-rootless"])              # and validated as one found

    def test_the_nodes_that_pass(self):
        for env in ({"FAKE_ENDPOINTS": "rootless"}, {"FAKE_ENDPOINTS": "unix://%s" % self.socket},
                    {"FAKE_ENDPOINTS": "rootless unix://%s" % self.socket},
                    {"FAKE_OPTIONS_LINE": 'memory="6g" memory-swap="6g" image="%s"' % BUILDKIT}):
            with self.subTest(env=env):
                status, out, err, _ = self.builder(env=dict(env, FAKE_CONTEXT="rootless"))
                self.assertEqual((status, out, err), (0, "mdf-bench-toolchain-rootless", ""))

    def test_a_builder_on_another_daemon_or_without_its_caps_is_refused_never_removed(self):
        cases = ({"FAKE_ENDPOINTS": "rootless unix:///var/run/docker.sock"},     # one node of two on another daemon
                 {"FAKE_ENDPOINTS": "default"}, {"FAKE_ENDPOINTS": "unix:///var/run/docker.sock"},
                 {"FAKE_ENDPOINTS": "rootlessx"}, {"FAKE_DRIVER": "docker"}, {"FAKE_DRIVER": "kubernetes"},
                 {"FAKE_OPTIONS_LINE": 'image="%s" memory="6g"' % BUILDKIT},     # no memory-swap
                 {"FAKE_OPTIONS_LINE": 'image="%s" memory="8g" memory-swap="8g"' % BUILDKIT},
                 {"FAKE_OPTIONS_LINE": 'image="moby/buildkit:latest" memory="6g" memory-swap="6g"'},
                 {"FAKE_OPTIONS_LINE": 'image="%sx" memory="6g" memory-swap="6g"' % BUILDKIT},
                 {"FAKE_OPTIONS_LINE": ""})                                      # no options at all
        for env in cases:
            with self.subTest(env=env):
                status, out, err, lines = self.builder(env=dict(env, FAKE_CONTEXT="rootless"))
                self.assertEqual((status, out), (1, ""))
                self.assertIn("docker buildx rm mdf-bench-toolchain-rootless", err)
                self.assertEqual(self.buildx(lines), ["buildx inspect mdf-bench-toolchain-rootless"])   # no rm, no create
        # a daemon that refuses the user: stopped, nothing removed
        status, out, err, lines = self.builder(env={"FAKE_CONTEXT": "rootless", "FAKE_BUILDER_FAILS": "1"})
        self.assertEqual((status, out), (1, ""))
        self.assertFalse([x for x in lines if x.startswith("buildx rm")])


# E-2: the toolchain image on a store that gives in the iidfile the digest of the manifest, not the ID of the image
# (`docker tag <digest>` fails there). The images of the fake are files of FAKE_STATE, one for each tag, with its ID.
PREPARE_DOCKER = r'''#!/bin/sh
printf '%s\n' "$*" >> "$FAKE_LOG"
image() { printf '%s/tag-%s' "$FAKE_STATE" "$(printf '%s' "$1" | tr ':/' '__')"; }
case "$*" in
  "context inspect"*) echo "unix://$FAKE_SOCKET" ;;
  "context show") echo rootless ;;
  "info --format {{json .SecurityOptions}}") echo "$FAKE_OPTIONS" ;;
  "buildx inspect "*)
    printf 'Name: %s\nDriver: docker-container\n\nNodes:\nName: %s0\nEndpoint: rootless\n' "$3" "$3"
    printf 'Driver Options: image="%s" memory="6g" memory-swap="6g"\n' "$FAKE_BUILDKIT" ;;
  "run "*" tag") echo "mdf-bench-toolchain:0123456789abcdef" ;;
  "run "*) exit 0 ;;
  "compose --env-file /dev/null --profile tools up -d launcher") exit 0 ;;
  "image inspect --format {{.Id}} "*) for last; do :; done; cat "$(image "$last")" 2> /dev/null \
    || { echo "Error: No such image: $last" >&2; exit 1; } ;;
  "image inspect "*) for last; do :; done; [ -f "$(image "$last")" ] ;;
  "buildx build "*)
    shift 2
    while [ "$#" -gt 0 ]; do
      case "$1" in --iidfile) echo "$FAKE_IID" > "$2"; shift ;; -t) echo "$FAKE_ID" > "$(image "$2")"; shift ;; esac
      shift
    done ;;
  "tag "*)
    if [ -f "$(image "$2")" ]; then cp "$(image "$2")" "$(image "$3")"
    elif [ "$2" = "$FAKE_ID" ]; then echo "$FAKE_ID" > "$(image "$3")"
    else echo "Error response from daemon: No such image: $2" >&2; exit 1; fi ;;
  "compose --env-file /dev/null --profile tools run --rm -T --no-deps cli mdf prepare --toolchain")
    id=$(cat "$(image mdf-bench-toolchain:candidate)") || { echo "no candidate" >&2; exit 1; }
    echo "toolchain candidate ok mdf-bench-toolchain:0123456789abcdef ${FAKE_VERDICT_ID:-$id} docker 29.1.0" ;;
  "image rm mdf-bench-toolchain:candidate") rm -f "$(image mdf-bench-toolchain:candidate)" ;;
  *) FAKE_LOG= exec "$(dirname "$0")/docker-base" "$@" ;;              # MFL067 B: the receipt and the wall
esac
'''


class PrepareToolchainTests(HostTestCase):
    """MFL060, E-2: `scripts/prepare-toolchain.sh` tags the candidate in the build (`-t`), reads its ID from the daemon
    in use (`docker image inspect`), has it verified, tags it by that ID and removes the candidate; a build that
    succeeds is never a verification. The builder is the one of the context (`docker_builder`)."""

    IID = "sha256:" + "d" * 64                                          # the digest of the manifest, in the iidfile
    ID = "sha256:" + "1" * 64                                           # the ID of the image in the store

    def setUp(self):
        super().setUp()
        (self.base / "bin" / "docker").rename(self.base / "bin" / "docker-base")
        (self.base / "bin" / "docker").write_text(PREPARE_DOCKER)
        (self.base / "bin" / "docker").chmod(0o755)
        self.log = self.base / "docker.log"
        self.log.write_text("")
        self.env.update(FAKE_LOG=str(self.log), FAKE_OPTIONS=ROOTLESS, FAKE_IID=self.IID, FAKE_ID=self.ID)
        self.bind()                                                      # E7, MFL067 B: the receipt and the volumes,
        self.ledger()                                                    # and the ledger folder, checked first
        scripts = self.checkout / "scripts"
        (scripts / "bench-toolchain").mkdir(parents=True)
        (scripts / "bench-toolchain" / "Dockerfile").write_text("FROM scratch\n")
        for name in ("env-preflight.sh", "prepare-toolchain.sh"):
            (scripts / name).write_text((ROOT / "scripts" / name).read_text())

    def prepare(self, env=None):
        proc = subprocess.run(["sh", "scripts/prepare-toolchain.sh", ".env"], capture_output=True, text=True,
                              cwd=self.checkout, env={**self.env, **(env or {})}, timeout=60)
        return proc.returncode, proc.stdout, proc.stderr, self.log.read_text().splitlines()

    def tagged(self, tag):
        path = self.fake_state / ("tag-" + tag.replace(":", "_").replace("/", "_"))
        return path.read_text().strip() if path.exists() else None

    def test_the_candidate_is_made_by_the_build_and_tagged_by_its_id(self):
        self.assertIsNone(self.tagged("mdf-bench-toolchain:candidate"))  # no candidate before
        status, out, err, lines = self.prepare()
        self.assertEqual(status, 0, err)
        build, = [x for x in lines if x.startswith("buildx build ")]
        self.assertIn("--builder mdf-bench-toolchain-rootless ", build)
        self.assertIn(" -t mdf-bench-toolchain:candidate ", build)
        self.assertIn(" --iidfile ", build)
        self.assertIn("image inspect --format {{.Id}} mdf-bench-toolchain:candidate", lines)
        final = "tag %s mdf-bench-toolchain:0123456789abcdef" % self.ID
        self.assertIn(final, lines)
        self.assertLess(lines.index(final), lines.index("image rm mdf-bench-toolchain:candidate"))
        self.assertEqual(self.tagged("mdf-bench-toolchain:0123456789abcdef"), self.ID)
        self.assertIsNone(self.tagged("mdf-bench-toolchain:candidate"))
        self.assertIn(self.ID, out)                                      # both values, for the evidence
        self.assertIn(self.IID, out)
        # the containers of the script run as the identity of the daemon (docker_identity)
        runs = [x for x in lines if x.startswith("run ")]
        self.assertTrue(runs and all("--user 0:0 " in x for x in runs), lines)

    def test_the_given_builder(self):
        status, _, err, lines = self.prepare({"BUILDER": "chosen-1"})
        self.assertEqual(status, 0, err)
        build, = [x for x in lines if x.startswith("buildx build ")]
        self.assertIn("--builder chosen-1 ", build)

    def test_an_id_that_is_not_one_or_another_verdict_leaves_no_candidate_and_no_tag(self):
        for env in ({"FAKE_ID": "sha256:xyz"}, {"FAKE_ID": ""}, {"FAKE_VERDICT_ID": "sha256:" + "2" * 64}):
            with self.subTest(env=env):
                self.log.write_text("")
                status, _, err, lines = self.prepare(env)
                self.assertNotEqual(status, 0)
                self.assertIn("image rm mdf-bench-toolchain:candidate", lines)
                self.assertIsNone(self.tagged("mdf-bench-toolchain:candidate"))
                self.assertIsNone(self.tagged("mdf-bench-toolchain:0123456789abcdef"))


if __name__ == "__main__":
    unittest.main()
