"""`bin/mdf`, the CLI of the product on the host, and the file `make install-cli` writes (MFL051, plan r2.1 §6,
J.5.3, J.6; E-2), against a `docker` that is not there.

- `bin/mdf` runs `mdf ...` in the one-off `cli` service: as the user, with the current directory mounted at its
  own path, with the settings of the product and the keys file of the checkout; without a terminal, `-T`.
- The env file is looked at on its original path BEFORE anything is mounted: a link, another type or another
  owner are refused; another mode is mounted as it is (never a `chmod` here). A file of `--env-file` that is not
  there is not mounted at all: Docker would make a directory in its place.
- When the launcher of the product does not run: exit 1 with `isolation_unavailable`, and neither `compose run`
  nor `up`. Nothing is started for the user, nothing falls back to the host. `mdf configure` and
  `mdf downgrade-storage` alone run without it (SOL-A2-B2): they change the archive, which needs the product
  stopped, and they convert nothing.
- Exit codes are those of `mdf`; 127 when Docker or the checkout is missing.
- The installed file runs `bin/mdf` of the checkout it was installed from, and says so when that checkout was
  moved or removed (E-2).
- MFL060 (plan r2 §3.2, §7.5; E-6): the user of the container is the identity of the daemon in use (`docker_identity`:
  the user of the host on a normal daemon, `0:0` on a rootless one). So is it (CNB-1) when the daemon in use cannot be
  read or used, and with `invalid_setting` when a setting of the checkout is not valid.
- MFL053 (App. C, E.3, E.4): every command, `--help` and the two of the archive included, runs only on the Docker
  daemon the receipt of the checkout names (.docker-daemon), with the two volumes there (`daemon_receipt check`): on
  another one, or without a receipt and the volumes, the answer is one valid JSON line with `isolation_unavailable`,
  before any `compose run`; a receipt written again (the volumes are there) is said on stderr. `mdf backup` and
  `mdf restore FOLDER` are the commands of the host (`backup_run`, `restore_run`), before that check; `mdf config`
  runs without the launcher.
- MFL067 B: after that check, the ledger folder (MDF_COMPOSE_LEDGER_DIR) and the second wall (`ledger_check`,
  `ledger_wall frequent`), before any `compose run`: a folder that is not there or not valid, and a state volume with
  spend ledgers the folder does not account for, give `invalid_setting`, exit 1, with the reason; a worker running with
  the two binds of the folder is trusted without a container. `mdf ledger` is refused: it is `make ledger-move` and
  `make ledger-clean-volume`.

The script runs for real, in a synthetic checkout, with `docker` replaced by a recorder and the user of the host
given by `fake_host` (E-7): the same answers on a host and in a container of a rootless daemon.
"""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import unittest

import fake_host

ROOT = Path(__file__).resolve().parents[2]
DAEMON_ID = "11111111-2222-4333-8444-555555555555"                      # synthetic IDs of two daemons
OTHER_ID = "66666666-7777-4888-9999-aaaaaaaaaaaa"
ROOTLESS = '["name=seccomp,profile=builtin","name=rootless","name=cgroupns"]'
# FAKE_INFO_FAILS: an access denied as a real daemon gives it, on every `docker info`; FAKE_ID_FAILS: on the ID alone;
# FAKE_CONTEXT_FAILS: the CLI of Docker that does not answer
DOCKER = r'''#!/bin/sh
printf '%s\n' "$*" >> "$FAKE_LOG"
denied() { echo "permission denied while trying to connect to the docker API at unix://$FAKE_SOCKET" >&2; exit 1; }
case "$*" in
  "context inspect"*) [ -z "${FAKE_CONTEXT_FAILS:-}" ] || exit 1; echo "unix://$FAKE_SOCKET" ;;
  "context show") echo rootless ;;
  "info --format {{json .SecurityOptions}}")
    [ -z "${FAKE_INFO_FAILS:-}" ] || denied
    echo "${FAKE_OPTIONS:-[\"name=seccomp,profile=builtin\"]}" ;;
  "info --format {{.ID}}")
    [ -z "${FAKE_ID_FAILS:-}${FAKE_INFO_FAILS:-}" ] || denied
    echo "${FAKE_DAEMON_ID:-@DAEMON_ID@}" ;;
  "volume inspect --format "*)
    for last; do :; done
    if [ -f "$FAKE_VOLUMES/$last" ]; then cat "$FAKE_VOLUMES/$last"
    else echo "Error response from daemon: get $last: no such volume" >&2; exit 1; fi ;;
  "ps -a -q --filter label="*) [ -z "${FAKE_UP:-}" ] || echo c1 ;;
  *" ps --status running -q launcher") [ "${FAKE_NO_LAUNCHER:-}" = 1 ] || echo "launcher-container" ;;
  # MFL067 B: the worker of the product with the two binds of the ledger folder (FAKE_NO_WORKER: not running), and
  # the scan of the state volume (FAKE_SCAN: its lines)
  *" ps --status running -q worker") [ "${FAKE_NO_WORKER:-}" = 1 ] || echo "worker-container" ;;
  "inspect --format {{range .Mounts}}"*)
    printf '/state/gpu-ledger=%s/gpu-ledger\n/state/bench/runs=%s/bench/runs\n' "$MDF_COMPOSE_LEDGER_DIR" "$MDF_COMPOSE_LEDGER_DIR" ;;
  *" run --rm --no-deps -T --pull never admin-state sh -c "*) printf '%s\n' "$FAKE_SCAN" ;;
  *" run --rm "*) echo "ran in $(pwd)"; exit "${FAKE_EXIT:-0}" ;;
esac
exit 0
'''
DOCKER = DOCKER.replace("@DAEMON_ID@", DAEMON_ID)
SETTINGS = "--env-file=/run/mdf/settings/settings.env"
EMPTY_SHA = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"     # the fingerprint of no file


def make_ledger(root):
    """MFL067 B: a ledger folder as `make up LEDGER=new` makes it."""
    for folder in (root, root / "gpu-ledger", root / "bench", root / "bench" / "runs"):
        folder.mkdir(mode=0o700)
        folder.chmod(0o700)
    (root / "receipt").write_text("made=new\nat=2026-12-21T12:00:00Z\nfrom=none\nfiles=0\nfingerprint=%s\n" % EMPTY_SHA)
    (root / "receipt").chmod(0o600)
    return root
UID, GID = fake_host.FAKE_UID, fake_host.FAKE_GID                       # the user of the host (fake_host), not the process


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(os.path.realpath(tmp.name))
        self.top = self.base / "checkout"
        for directory in ("bin", "scripts"):
            (self.top / directory).mkdir(parents=True)
        shutil.copy(ROOT / "bin" / "mdf", self.top / "bin" / "mdf")
        shutil.copy(ROOT / "scripts" / "env-preflight.sh", self.top / "scripts" / "env-preflight.sh")
        (self.top / "bin" / "mdf").chmod(0o755)
        (self.top / "compose.yaml").write_text("services: {}\n")
        self.env_file = self.top / ".env"
        self.env_file.write_text("MDF_PORT=23465\nA_SERVICE_KEY=synthetic-value\n")
        self.env_file.chmod(0o600)
        self.tools = self.base / "tools"
        self.tools.mkdir()
        (self.tools / "docker").write_text(DOCKER)
        (self.tools / "docker").chmod(0o755)
        host = fake_host.install(self.tools)
        self.volumes = self.base / "volumes"
        self.volumes.mkdir()
        self.bind(DAEMON_ID)                                                    # the receipt of the checkout
        self.log = self.base / "docker.log"
        self.socket = self.base / "docker.sock"
        server = socket.socket(socket.AF_UNIX)
        server.bind(str(self.socket))
        self.addCleanup(server.close)
        self.work = self.base / "my documents"
        self.work.mkdir()
        self.ledger = make_ledger(self.base / "ledger")                       # MFL067 B
        self.env = {"PATH": "%s:%s" % (self.tools, os.environ.get("PATH", "/usr/bin:/bin")), "HOME": str(self.base),
                    "FAKE_LOG": str(self.log), "FAKE_SOCKET": str(self.socket), "FAKE_VOLUMES": str(self.volumes), **host,
                    "MDF_COMPOSE_LEDGER_DIR": str(self.ledger),
                    "FAKE_SCAN": "files=0\nfingerprint=%s\nmounts=ok" % EMPTY_SHA}

    def bind(self, ident, text=None):
        """The receipt of the checkout, as `make` writes it (MFL053, App. C.1), and its two volumes on the fake daemon
        with the labels compose gives them (the project is the directory, `checkout`)."""
        path = self.top / ".docker-daemon"
        path.write_text(text if text is not None else
                        "# The Docker daemon of the archive and the state of this checkout (its named volumes): "
                        "`make bind-daemon` changes it.\n"
                        "id=%s\ncontext=rootless\nendpoint=unix:///run/user/1000/docker.sock\nbound=2026-12-09T10:00:00Z\n"
                        % ident)
        path.chmod(0o600)
        for which in ("data", "state"):
            (self.volumes / ("checkout_mdf-" + which)).write_text("checkout mdf-%s\n" % which)

    def mdf(self, *args, program=None, cwd=None, **env):
        done = subprocess.run([str(program or self.top / "bin" / "mdf"), *args], cwd=cwd or self.work,
                              env={**self.env, **env}, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)
        calls = self.log.read_text().splitlines() if self.log.exists() else []
        self.log.write_text("")
        self.assertNotIn("synthetic-value", done.stdout + done.stderr + "\n".join(calls))
        return done, calls

    def run_call(self, calls):
        # the one run of the command; the scan of the second wall (MFL067 B, `admin-state`) is not it
        runs = [call for call in calls if " run --rm " in call and " admin-state " not in call]
        self.assertEqual(len(runs), 1, calls)
        return runs[0]


class WrapperTests(Base):
    def test_a_command_runs_in_the_cli_service_as_the_user_in_the_current_directory(self):
        done, calls = self.mdf("convert", "paper.pdf", "--out", "out dir")
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertEqual(done.stdout.strip(), "ran in %s" % self.top)           # compose runs in the checkout
        prefix = "compose --progress quiet --env-file /dev/null --profile tools"
        self.assertEqual(self.run_call(calls),
                         "%s run --rm -T --no-deps --user %d:%d -v %s:%s -w %s cli mdf %s --keys-file=/run/mdf/env "
                         "convert paper.pdf --out out dir" % (prefix, UID, GID, self.work, self.work, self.work, SETTINGS))
        # the launcher was asked for first, and nothing else was started
        self.assertEqual(calls[-2], prefix + " ps --status running -q launcher")
        self.assertFalse([call for call in calls if " up " in call or call.endswith(" up")])
        self.assertEqual(self.env_file.stat().st_mode & 0o777, 0o600)

    def test_the_exit_code_is_the_one_of_mdf(self):
        for code in (0, 1, 2, 130):
            with self.subTest(code=code):
                done, _ = self.mdf("convert", "a.pdf", "--out", "o", FAKE_EXIT=str(code))
                self.assertEqual(done.returncode, code)

    def test_without_the_launcher_nothing_runs_and_nothing_is_started(self):
        done, calls = self.mdf("convert", "paper.pdf", "--out", "o", FAKE_NO_LAUNCHER="1")
        self.assertEqual(done.returncode, 1)
        self.assertEqual(json.loads(done.stderr), {"error": "the product is not running: run make up",
                                                   "code": "isolation_unavailable"})
        self.assertEqual(done.stdout, "")
        self.assertFalse([call for call in calls if " run " in call or " up" in call or " start" in call])

    def test_every_command_but_the_two_of_the_archive_is_refused_without_the_launcher(self):
        for command in (("convert", "a.pdf", "--out", "o"), ("convert", "a.pdf", "--out", "o", "--route", "datalab"),
                        ("submit", "--wait", "a.pdf"), ("retry", "ID"), ("routes",), ("jobs",), ("show", "ID"),
                        ("presets", "list"), ("gpu", "session"), ("prepare", "--weights"),
                        ("bench", "run", "--level", "quick"), ("worker", "--once"), ("serve",),
                        ("settings-env", "--out", "x"), ("configured",), ("downgrade",)):
            with self.subTest(command=" ".join(command)):
                done, calls = self.mdf(*command, FAKE_NO_LAUNCHER="1")
                self.assertEqual((done.returncode, json.loads(done.stderr)["code"]), (1, "isolation_unavailable"))
                self.assertFalse([call for call in calls if " run " in call or " up" in call or " start" in call])

    def test_the_two_commands_of_the_archive_run_with_the_product_stopped(self):
        """SOL-A2-B2: the archive refuses them while a service holds it, so the only moment they can run is after
        `make down`, when no launcher is there to ask for. They reach the one-off container as any command does,
        with the settings of the last start; nothing else is started."""
        identity = "0f" * 32
        for command in (("configure", "--expected-config", identity, "--storage-mib", "30000"),
                        ("downgrade-storage", "--expected-config", identity, "--to-schema", "4")):
            with self.subTest(command=command[0]):
                # the product stopped: no launcher, no worker; the second wall reads the state volume (MFL067 B)
                done, calls = self.mdf(*command, FAKE_NO_LAUNCHER="1", FAKE_NO_WORKER="1")
                self.assertEqual((done.returncode, done.stderr), (0, ""))
                prefix = "compose --progress quiet --env-file /dev/null --profile tools"
                self.assertEqual(self.run_call(calls),
                                 "%s run --rm -T --no-deps --user %d:%d -v %s:%s -w %s cli mdf %s --keys-file=/run/mdf/env %s"
                                 % (prefix, UID, GID, self.work, self.work, self.work, SETTINGS, " ".join(command)))
                self.assertFalse([call for call in calls if (" ps " in call and "worker" not in call) or " up" in call
                                  or " start" in call])
                self.assertEqual(len([call for call in calls if " admin-state sh -c " in call]), 1)
                # and with the launcher running they are not stopped by the wrapper either: the archive answers
                done, calls = self.mdf(*command)
                self.assertEqual(done.returncode, 0)
                self.run_call(calls)

    def test_config_runs_without_the_launcher(self):
        """MFL053 (E.6): `mdf config put|get` writes or reads one file of config/ in the state; it converts nothing."""
        for command in (("config", "put", "servers.json"), ("config", "get", "servers.json", "--out", "copy.json")):
            with self.subTest(command=command[1]):
                done, calls = self.mdf(*command, FAKE_NO_LAUNCHER="1")
                self.assertEqual((done.returncode, done.stderr), (0, ""))
                self.assertTrue(self.run_call(calls).endswith(" cli mdf %s --keys-file=/run/mdf/env %s"
                                                              % (SETTINGS, " ".join(command))))
                self.assertFalse([call for call in calls if " ps " in call and "worker" not in call])

    def test_backup_and_restore_are_the_commands_of_the_host(self):
        """MFL053 (E.3, E.4): `mdf backup` and `mdf restore FOLDER` run `backup_run` and `restore_run`, with the product
        stopped; no launcher is asked for, and the one-off `cli` is never run. A restore is reached before the check
        of the receipt (a first restore has none), with its folder made absolute from the current directory."""
        done, calls = self.mdf("backup", FAKE_UP="1")
        self.assertEqual(done.returncode, 1)
        self.assertIn("backup: the product checkout is running on the Docker daemon in use: `make down` first", done.stderr)
        self.assertFalse([call for call in calls if " run " in call or "launcher" in call])
        (self.top / ".docker-daemon").unlink()
        for name in os.listdir(self.volumes):
            os.unlink(self.volumes / name)
        done, calls = self.mdf("restore", "my backup")
        self.assertEqual(done.returncode, 1)
        self.assertIn("restore: %s is not a folder of yours" % (self.work / "my backup"), done.stderr)
        self.assertFalse([call for call in calls if " run " in call or "launcher" in call])
        for args in (("backup", "x"), ("restore",), ("restore", "a", "b"), ("restore", "")):
            with self.subTest(args=args):
                done, calls = self.mdf(*args)
                self.assertEqual((done.returncode, json.loads(done.stderr)["code"]), (2, "invalid_setting"))
                self.assertFalse([call for call in calls if " run " in call])

    def test_help_and_version_need_no_launcher(self):
        for argument in ("--help", "--version", "-h"):
            with self.subTest(argument=argument):
                done, calls = self.mdf(argument, FAKE_NO_LAUNCHER="1")
                self.assertEqual(done.returncode, 0)
                self.assertTrue(self.run_call(calls).endswith(" cli mdf %s --keys-file=/run/mdf/env %s" % (SETTINGS, argument)))
                self.assertFalse([call for call in calls if " ps " in call and "launcher" in call])

    def test_prepare_and_bench_have_their_own_command_line(self):
        for command in (("prepare", "--weights"), ("bench", "run", "--level", "quick")):
            with self.subTest(command=command[0]):
                _, calls = self.mdf(*command)
                self.assertTrue(self.run_call(calls).endswith(" cli mdf " + " ".join(command)))

    def test_an_env_file_that_is_not_safe_is_refused_before_any_mount(self):
        real = self.base / "real.env"
        self.env_file.rename(real)
        cases = {"link": lambda: self.env_file.symlink_to(real), "type": lambda: self.env_file.mkdir()}
        for name, make in cases.items():
            with self.subTest(state=name):
                make()
                done, calls = self.mdf("convert", "a.pdf", "--out", "o")
                self.assertEqual(done.returncode, 1)
                self.assertEqual(json.loads(done.stderr)["code"], "server_key_unsafe")
                self.assertFalse([call for call in calls if " run " in call or " -v " in call])
                if self.env_file.is_symlink():
                    self.env_file.unlink()
                else:
                    self.env_file.rmdir()
        done, calls = self.mdf("convert", "a.pdf", "--out", "o")              # no .env at all
        self.assertEqual((done.returncode, json.loads(done.stderr)["code"]), (1, "invalid_setting"))
        self.assertFalse([call for call in calls if " run " in call])

    def test_another_mode_is_mounted_as_it_is_and_never_changed(self):
        self.env_file.chmod(0o644)
        done, calls = self.mdf("routes")
        self.assertEqual(done.returncode, 0)
        self.run_call(calls)                                                    # the CLI answers with the code of the route
        self.assertEqual(self.env_file.stat().st_mode & 0o777, 0o644)

    def test_the_keys_file_of_env_file(self):
        other = self.work / "other.env"
        other.write_text("B_SERVICE_KEY=synthetic-value\n")
        other.chmod(0o600)
        for given in (["--env-file", "other.env"], ["--env-file=%s" % other]):
            with self.subTest(given=given[0]):
                _, calls = self.mdf(*given, "convert", "a.pdf", "--out", "o")
                call = self.run_call(calls)
                self.assertIn(" -v %s:/run/mdf/keys:ro cli mdf %s --keys-file=/run/mdf/keys convert a.pdf" % (other, SETTINGS), call)
        # a file that is not there is not mounted: the CLI gets a path that does not exist
        _, calls = self.mdf("--env-file", "absent.env", "convert", "a.pdf", "--out", "o")
        call = self.run_call(calls)
        self.assertIn(" cli mdf %s --keys-file=/run/mdf/absent convert a.pdf" % SETTINGS, call)
        self.assertNotIn("absent.env", call)
        self.assertFalse((self.work / "absent.env").exists())
        link = self.work / "link.env"
        link.symlink_to(other)
        done, calls = self.mdf("--env-file", "link.env", "convert", "a.pdf", "--out", "o")
        self.assertEqual((done.returncode, json.loads(done.stderr)["code"]), (1, "server_key_unsafe"))
        self.assertFalse([call for call in calls if " run " in call])
        done, _ = self.mdf("--env-file")
        self.assertEqual(done.returncode, 2)

    def test_without_docker_127(self):
        empty = self.base / "empty"
        empty.mkdir()
        for tool in ("sh", "dirname", "readlink", "pwd"):
            found = shutil.which(tool)
            if found:
                (empty / tool).symlink_to(found)
        done, _ = self.mdf("routes", PATH=str(empty))
        self.assertEqual(done.returncode, 127)
        self.assertIn("docker not found", done.stderr)

    def test_through_a_link_the_checkout_is_still_found(self):
        elsewhere = self.base / "links"
        elsewhere.mkdir()
        (elsewhere / "mdf").symlink_to(self.top / "bin" / "mdf")
        done, calls = self.mdf("routes", program=elsewhere / "mdf")
        self.assertEqual((done.returncode, done.stdout.strip()), (0, "ran in %s" % self.top))
        self.run_call(calls)


class DaemonTests(Base):
    """MFL060: the identity of the daemon in use and the binding of the archive (plan r2 §3.2, §7.5; E-6)."""

    def test_the_user_of_the_container_on_a_rootless_daemon(self):
        done, calls = self.mdf("routes", FAKE_OPTIONS=ROOTLESS)
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertIn(" run --rm -T --no-deps --user 0:0 -v ", self.run_call(calls))

    def refused(self, *args, code="isolation_unavailable", **env):
        done, calls = self.mdf(*args, **env)
        self.assertEqual((done.returncode, done.stdout), (1, ""))
        self.assertEqual(len(done.stderr.splitlines()), 1, done.stderr)   # one line: nothing before the JSON
        answer = json.loads(done.stderr)
        self.assertEqual((sorted(answer), answer["code"]), (["code", "error"], code))
        self.assertFalse([call for call in calls if " run " in call or " up" in call or " start" in call])
        return answer["error"]

    def test_every_command_on_another_daemon_is_refused_before_any_run(self):
        self.bind(OTHER_ID)
        for command in (("--help",), ("-h",), ("--version",), (), ("configure", "--storage-mib", "30000"),
                        ("downgrade-storage", "--to-schema", "4"), ("convert", "a.pdf", "--out", "o"), ("routes",),
                        ("config", "put", "servers.json")):
            with self.subTest(command=" ".join(command)):
                error = self.refused(*command)
                for text in (OTHER_ID, DAEMON_ID, "make bind-daemon CONFIRM=%s" % OTHER_ID, "make backup there"):
                    self.assertIn(text, error)

    def test_a_receipt_written_again_is_said_and_the_command_runs(self):
        (self.top / ".docker-daemon").unlink()
        done, calls = self.mdf("routes")
        self.assertEqual(done.returncode, 0)
        self.assertEqual(done.stderr.strip(), "receipt: written again for the Docker daemon %s (context rootless): the "
                                              "volumes of this checkout are there." % DAEMON_ID)
        self.run_call(calls)
        self.assertIn("id=%s\n" % DAEMON_ID, (self.top / ".docker-daemon").read_text())

    def test_without_the_volumes_on_the_daemon_in_use(self):
        for name in os.listdir(self.volumes):
            os.unlink(self.volumes / name)
        self.assertIn("no archive on this daemon", self.refused("routes"))
        (self.top / ".docker-daemon").unlink()
        self.assertIn("make bind-daemon CONFIRM=new", self.refused("--help"))

    def test_every_reading_that_is_not_certain_is_refused(self):
        cases = ({"FAKE_ID_FAILS": "1"}, {"FAKE_DAEMON_ID": "a b"})
        for env in cases:
            with self.subTest(env=env):
                self.refused("--help", **env)
        # a receipt that is not one, or none at all without the volumes: the same answer, one line of valid JSON
        for text in ('id=%s\ncontext=ro"ot\\less\n' % OTHER_ID, "id=%s\nid=%s\n" % (DAEMON_ID, DAEMON_ID), "\x01\n",
                     "id=%s\nrestoring=../x\n" % DAEMON_ID):
            with self.subTest(text=text):
                self.bind(DAEMON_ID, text=text)
                self.refused("configure", "--storage-mib", "30000")
        (self.top / ".docker-daemon").unlink()
        for name in os.listdir(self.volumes):
            os.unlink(self.volumes / name)
        self.assertIn("make bind-daemon CONFIRM=new", self.refused("--version"))

    COMMANDS = (("--help",), ("convert", "a.pdf", "--out", "o"))

    def test_a_daemon_in_use_that_cannot_be_used_is_one_json_line_too(self):
        """CNB-1 (review of the diff): the identity of the daemon in use (`compose_environment`, `docker_identity`)
        is read before the binding. An access denied on every `docker info`, as a real daemon that refuses the user
        gives it; the socket of the context missing, as with the daemon stopped; the CLI of Docker that does not
        answer; the root of the host: one valid JSON line with `isolation_unavailable` and the reason, before any
        `compose run`, for `--help` as for a conversion."""
        cases = {"access denied": ({"FAKE_INFO_FAILS": "1"}, ("permission denied", "security options")),
                 "socket missing": ({"FAKE_SOCKET": str(self.base / "stopped.sock")}, ("does not exist",)),
                 "no answer": ({"FAKE_CONTEXT_FAILS": "1"}, ("Docker does not answer",)),
                 "root": ({"FAKE_HOST_UID": "0"}, ("not as root",))}
        for name, (env, reasons) in cases.items():
            for command in self.COMMANDS:
                with self.subTest(case=name, command=command[0]):
                    error = self.refused(*command, **env)
                    for reason in reasons:
                        self.assertIn(reason, error)

    def test_a_setting_of_the_checkout_that_is_not_valid_is_one_json_line_with_invalid_setting(self):
        """CNB-1: the other refusals of `compose_environment` are of the checkout, not of Docker: a value of the env
        file that must be a number, or a directory whose name gives no name of a compose project. Their code is the
        one the CLI gives to a setting that is not valid."""
        for text, name in (("MDF_PORT=23465x\n", "MDF_PORT"), ("MDF_UPLOAD_MIB=lots\n", "MDF_UPLOAD_MIB")):
            self.env_file.write_text(text)
            for command in self.COMMANDS:
                with self.subTest(setting=name, command=command[0]):
                    self.assertIn(name, self.refused(*command, code="invalid_setting"))
        self.env_file.write_text("MDF_PORT=23465\n")
        odd = self.base / "__"                                                  # a checkout named only `__`
        shutil.copytree(self.top, odd)
        for command in self.COMMANDS:
            with self.subTest(checkout=odd.name, command=command[0]):
                self.assertIn("no name of a compose project",
                              self.refused(*command, code="invalid_setting", program=odd / "bin" / "mdf"))


class InstallTests(Base):
    def install(self, checkout=None, target=None):
        target = target or self.base / "home bin"
        done = subprocess.run(["sh", "-euc", '. "$1/scripts/env-preflight.sh"; install_cli "$2" "$3"', "sh",
                               str(ROOT), str(checkout or self.top), str(target)],
                              env=self.env, capture_output=True, text=True, timeout=60)
        return done, target / "mdf"

    def test_the_installed_file_runs_the_cli_of_its_checkout(self):
        done, installed = self.install()
        self.assertEqual(done.returncode, 0, done.stderr)
        lines = installed.read_text().splitlines()
        self.assertEqual(lines, ["#!/bin/sh",
                                 "[ -x '%s/bin/mdf' ] || { echo \"checkout not found: run make install-cli again\" >&2; exit 127; }"
                                 % self.top,
                                 "exec '%s/bin/mdf' \"$@\"" % self.top])
        self.assertEqual(installed.stat().st_mode & 0o777, 0o755)
        self.assertEqual(sorted(p.name for p in installed.parent.iterdir()), ["mdf"])
        ran, calls = self.mdf("convert", "my paper.pdf", "--out", "o", program=installed)
        self.assertEqual(ran.returncode, 0)
        self.assertTrue(self.run_call(calls).endswith(" convert my paper.pdf --out o"))
        self.assertIn("is not on your PATH", done.stdout)                       # said, not fixed

    def test_a_checkout_that_was_removed_or_moved_is_said_with_127(self):
        """E-2: the second line of the installed file. Without it the shell would answer only "not found"."""
        _, installed = self.install()
        moved = self.base / "moved"
        self.top.rename(moved)
        ran, calls = self.mdf("routes", program=installed)
        self.assertEqual((ran.returncode, ran.stderr.strip(), ran.stdout), (127, "checkout not found: run make install-cli again", ""))
        self.assertEqual(calls, [])
        again, installed = self.install(checkout=moved)                         # installed again from the new place
        self.assertEqual(again.returncode, 0)
        # MFL053: the compose project is the name of the directory, and so are its volumes
        ran, calls = self.mdf("routes", program=installed)
        self.assertIn("no archive on this daemon (no volume moved_mdf-data", ran.stderr)
        for which in ("data", "state"):
            (self.volumes / ("moved_mdf-" + which)).write_text("moved mdf-%s\n" % which)
        ran, calls = self.mdf("routes", program=installed)
        self.assertEqual((ran.returncode, ran.stdout.strip()), (0, "ran in %s" % moved))
        shutil.rmtree(moved)                                                    # the checkout is gone
        ran, _ = self.mdf("routes", program=installed)
        self.assertEqual((ran.returncode, ran.stderr.strip()), (127, "checkout not found: run make install-cli again"))

    def test_a_path_that_cannot_be_quoted_is_refused_and_nothing_is_written(self):
        for name in ("it's here", "two\nlines"):
            with self.subTest(name=name):
                odd = self.base / name
                shutil.copytree(self.top, odd)
                done, installed = self.install(checkout=odd, target=self.base / ("bin-" + name[:3]))
                self.assertEqual(done.returncode, 1)
                self.assertFalse(installed.exists())
        done, installed = self.install(checkout=self.base / "absent")
        self.assertEqual(done.returncode, 1)
        self.assertFalse(installed.exists())

    def test_the_recipe_installs_in_bin_of_the_home_by_default_and_wherever_asked(self):
        text = (ROOT / "Makefile").read_text()
        self.assertRegex(text, r"(?m)^BIN \?= \$\(HOME\)/\.local/bin$")
        self.assertIn('install_cli "$(CURDIR)" "$(BIN)"', text)
        self.assertRegex(text, r"(?m)^install-cli:.*## \S")
        self.assertNotRegex(text, r"(?m)^cli:")                                 # there is no `make cli`



class LedgerTests(Base):
    """MFL067 B (App. A, Q2): the ledger folder the `cli` service mounts, and the second wall, before any `compose run`
    of the command; `mdf ledger` is the business of `make`."""

    def refused(self, done, calls, status, reason):
        self.assertEqual(done.returncode, status, done.stderr)
        answer = json.loads(done.stderr)
        self.assertEqual(answer["code"], "invalid_setting")
        self.assertIn(reason, answer["error"])
        self.assertFalse([call for call in calls if " cli mdf " in call])

    def test_the_commands_of_the_ledger_are_those_of_make(self):
        for args in (("ledger", "move", "--into", "/ledger", "--from", "x"), ("ledger-move",), ("ledger-clean-volume",)):
            with self.subTest(args=args[0]):
                done, calls = self.mdf(*args)
                self.refused(done, calls, 2, "make ledger-move, make ledger-clean-volume")
                self.assertFalse([call for call in calls if " run " in call])

    def test_a_folder_not_there_or_not_set_stops_before_the_cli(self):
        os.rename(self.ledger, self.base / "elsewhere")
        done, calls = self.mdf("routes")
        self.refused(done, calls, 1, "is not there: nothing was mounted")
        self.assertIn("make up LEDGER=new", json.loads(done.stderr)["error"])
        self.assertFalse([call for call in calls if " run " in call])
        done, calls = self.mdf("routes", MDF_COMPOSE_LEDGER_DIR="")
        self.refused(done, calls, 1, "MDF_COMPOSE_LEDGER_DIR is not set")
        done, calls = self.mdf("routes", MDF_COMPOSE_LEDGER_DIR="relative/ledger")
        self.refused(done, calls, 1, "is not an absolute path")

    def test_the_wall_trusts_a_bound_worker_and_reads_the_volume_otherwise(self):
        done, calls = self.mdf("routes")                                      # the worker runs with the binds
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertFalse([call for call in calls if " admin-state " in call])
        self.run_call(calls)
        done, calls = self.mdf("routes", FAKE_NO_WORKER="1")                 # no worker: the volume is read
        self.assertEqual(done.returncode, 0, done.stderr)
        scan, = [call for call in calls if " admin-state sh -c " in call]
        self.assertIn(" --pull never ", scan)
        self.assertLess(calls.index(scan), calls.index(self.run_call(calls)))
        # a volume with spend ledgers the folder does not account for: stopped, the cli never run
        foreign = "files=3\nfingerprint=%s\nmounts=ok" % ("a" * 64)
        done, calls = self.mdf("routes", FAKE_NO_WORKER="1", FAKE_SCAN=foreign)
        self.refused(done, calls, 1, "that the ledger folder %s does not account for" % self.ledger)
        self.assertIn("make ledger-move", json.loads(done.stderr)["error"])


if __name__ == "__main__":
    unittest.main()
