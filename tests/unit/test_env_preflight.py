"""`scripts/env-preflight.sh`: what `make` and `bin/mdf` know on the host before a container starts (MFL051, plan
r2.1 J.5.3; rilievo G; E-3).

- `env_state` looks at the ORIGINAL path of the env file: inside a container the mounted file is already
  resolved, so a link can be seen only here. One word: ok, missing, link, type, owner, mode.
- `env_value` reads one name of the file, for the few settings `make` and compose need; it is how compose is kept
  from ever opening the env file of the user.
- `compose_environment` exports what compose.yaml interpolates, from the Docker context in use (E-3: the socket
  of the context, not a conventional path) and from the file.

The functions run for real, in `sh`, against synthetic files and a `docker` that answers what they ask.
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "env-preflight.sh"
DOCKER = r'''#!/bin/sh
[ -z "${FAKE_LOG:-}" ] || printf '%s\n' "$*" >> "$FAKE_LOG"
case "$*" in
  "ps -a -q --filter label=com.docker.compose.project="*) cat "$FAKE_STATE/containers" 2> /dev/null ;;
  "inspect --format"*) for last; do :; done; cat "$FAKE_STATE/$last.inspect" ;;
  "logs --tail 200 "*) for last; do :; done; cat "$FAKE_STATE/$last.log" 2> /dev/null ;;
  "context inspect"*) echo "${FAKE_ENDPOINT:-unix://$FAKE_SOCKET}" ;;
  "version --format"*) [ -n "${FAKE_API:-}" ] || exit 1; echo "$FAKE_API" ;;
  "info --format"*) echo "${FAKE_INFO:-2 [name=seccomp,profile=builtin name=cgroupns]}" ;;
  *) echo "unexpected: $*" >&2; exit 9 ;;
esac
'''


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(os.path.realpath(self.tmp.name))
        bin_dir = self.base / "bin"
        bin_dir.mkdir()
        (bin_dir / "docker").write_text(DOCKER)
        (bin_dir / "docker").chmod(0o755)
        self.checkout = self.base / "My Checkout_1"
        self.checkout.mkdir()
        import socket
        self.socket = self.base / "docker.sock"
        server = socket.socket(socket.AF_UNIX)
        server.bind(str(self.socket))
        self.addCleanup(server.close)
        self.env = {"PATH": "%s:%s" % (bin_dir, os.environ.get("PATH", "/usr/bin:/bin")), "FAKE_SOCKET": str(self.socket),
                    "FAKE_API": "1.45"}

    def sh(self, code, env=None, shell="sh"):
        proc = subprocess.run([shell, "-euc", '. "%s"; %s' % (SCRIPT, code)], capture_output=True, text=True,
                              cwd=self.checkout, env={**self.env, **(env or {})}, timeout=60)
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()

    def env_file(self, text, mode=0o600, name="env"):
        path = self.base / name
        path.write_text(text)
        path.chmod(mode)
        return path

    def test_the_state_of_an_env_file_on_its_original_path(self):
        good = self.env_file("A_KEY=synthetic\n")
        loose = self.env_file("A_KEY=synthetic\n", 0o644, "loose")
        link = self.base / "link"
        link.symlink_to(good)
        dangling = self.base / "dangling"
        dangling.symlink_to(self.base / "absent")
        fifo = self.base / "fifo"
        os.mkfifo(fifo)
        cases = ((good, "ok"), (loose, "mode"), (link, "link"), (dangling, "link"), (self.base / "absent", "missing"),
                 (self.base, "type"), (fifo, "type"), (Path("/etc/hostname"), "owner"))
        for path, expected in cases:
            with self.subTest(path=path.name):
                if expected == "owner" and (not path.is_file() or path.stat().st_uid == os.getuid()):
                    self.skipTest("no regular file of another user to look at")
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
        path = self.env_file("# MDF_PORT=1\nMDF_PORT=23465\n  export MDF_COMPOSE_DATA = './my data'  \n"
                             'MDF_COMPOSE_STATE="/srv/state" # where the state goes\nMDF_PORT=23467\n'
                             "MDF_PORTAL=9\nA_KEY=synthetic-value\n")
        for name, expected in (("MDF_PORT", "23467"), ("MDF_COMPOSE_DATA", "./my data"), ("MDF_COMPOSE_STATE", "/srv/state"),
                               ("MDF_UPLOAD_MIB", ""), ("MDF_POR", "")):
            with self.subTest(name=name):
                self.assertEqual(self.sh('env_value "%s" %s' % (path, name)), (0, expected, ""))
        self.assertEqual(self.sh('env_value "%s" MDF_PORT' % (self.base / "absent")), (0, "", ""))

    def test_a_comment_is_one_only_outside_quotes(self):
        """SOL-A2-N1, CARB-R2: a folder named `Documents # keep` is an ordinary path, and the archive must be the
        one written in the file. The same lines are read by the parser of the product for the settings."""
        cases = (
            ("MDF_COMPOSE_DATA='./Documents # keep'", "./Documents # keep"),            # ` #` between single quotes
            ('MDF_COMPOSE_DATA="./State # keep"', "./State # keep"),                    # and between double quotes
            ("MDF_COMPOSE_DATA='/srv/my #data' # the archive", "/srv/my #data"),        # a comment after a quoted value
            ('MDF_COMPOSE_DATA="/srv/my #data"   # the archive', "/srv/my #data"),
            ("MDF_COMPOSE_DATA='/srv/a'# no space before it", "/srv/a"),
            ('MDF_COMPOSE_DATA="/srv/my#data" # the archive', "/srv/my#data"),
            ("MDF_COMPOSE_DATA=/srv/archive # the archive", "/srv/archive"),            # no quotes: ` #` starts a comment
            ("MDF_COMPOSE_DATA=/srv/arch#ive", "/srv/arch#ive"),                        # and `#` without a space does not
            ("MDF_COMPOSE_DATA=/srv/my data   ", "/srv/my data"),
            ("export MDF_COMPOSE_DATA='./Documents # keep' # exported", "./Documents # keep"),
            ('  export   MDF_COMPOSE_DATA = "./State # keep"', "./State # keep"),
            ("export MDF_COMPOSE_DATA=/srv/archive # exported", "/srv/archive"),
            ("MDF_COMPOSE_DATA=''", ""),
            ("MDF_COMPOSE_DATA='it''s here'", "it''s here"),                            # a quote inside: as before
            ('MDF_COMPOSE_DATA="/srv/a b"', "/srv/a b"),
        )
        from dotenv import dotenv_values
        import io
        for line, expected in cases:
            with self.subTest(line=line):
                path = self.env_file("A_KEY=synthetic-value\n%s\nMDF_PORT=23465 # the port\n" % line)
                self.assertEqual(self.sh('env_value "%s" MDF_COMPOSE_DATA' % path), (0, expected, ""))
                self.assertEqual(self.sh('env_value "%s" MDF_PORT' % path), (0, "23465", ""))
                if "''s" not in line:                                   # the parser of the product reads the same value
                    self.assertEqual(dotenv_values(stream=io.StringIO(line + "\n"), interpolate=False)["MDF_COMPOSE_DATA"],
                                     expected)
        # what compose gets is the folder of the file, whole
        path = self.env_file("MDF_COMPOSE_DATA='./Documents # keep'\nMDF_COMPOSE_STATE=\"/srv/State # keep\" # state\n")
        status, values, err = self.exported(path)
        self.assertEqual((status, err), (0, ""))
        self.assertEqual((values["MDF_COMPOSE_DATA"], values["MDF_COMPOSE_STATE"]),
                         (str(self.checkout / "Documents # keep"), "/srv/State # keep"))

    def test_a_value_is_never_run_and_never_shown(self):
        made = self.base / "made"
        path = self.env_file("MDF_COMPOSE_DATA='/srv/$(touch %s) `touch %s` ; touch %s # x'\n"
                             "MDF_COMPOSE_STATE=\"/srv/$HOME ${PATH}\" # state\nA_SERVICE_KEY=synthetic-value\n"
                             % (made, made, made))
        status, out, err = self.sh('compose_environment "%s"; printf "%%s\\n%%s\\n" "$MDF_COMPOSE_DATA" "$MDF_COMPOSE_STATE" > "%s"'
                                   % (path, self.base / "seen"))
        self.assertEqual((status, out, err), (0, "", ""))               # nothing on the terminal: a value is never shown
        self.assertFalse(made.exists())                                 # and never run
        self.assertEqual((self.base / "seen").read_text().splitlines(),
                         ["/srv/$(touch %s) `touch %s` ; touch %s # x" % (made, made, made), "/srv/$HOME ${PATH}"])

    def exported(self, path, env=None):
        names = ("COMPOSE_PROJECT_NAME MDF_COMPOSE_UID MDF_COMPOSE_GID MDF_COMPOSE_DOCKER_SOCKET MDF_COMPOSE_DOCKER_GID "
                 "MDF_COMPOSE_ENV_FILE MDF_COMPOSE_DATA MDF_COMPOSE_STATE MDF_PORT MDF_COMPOSE_BODY_MIB "
                 "MDF_COMPOSE_MAX_CHILDREN").split()
        status, out, err = self.sh('compose_environment "%s"; for n in %s; do eval "v=\\${$n:-}"; echo "$n=$v"; done'
                                   % (path, " ".join(names)), env)
        return status, dict(line.split("=", 1) for line in out.splitlines() if "=" in line), err

    def test_what_compose_interpolates_with_the_defaults(self):
        status, values, err = self.exported("./.env")                   # no file yet: the defaults
        self.assertEqual((status, err), (0, ""))
        self.assertEqual(values, {
            "COMPOSE_PROJECT_NAME": "mycheckout_1",                     # the name compose derives from the directory
            "MDF_COMPOSE_UID": str(os.getuid()), "MDF_COMPOSE_GID": str(os.getgid()),
            "MDF_COMPOSE_DOCKER_SOCKET": str(self.socket), "MDF_COMPOSE_DOCKER_GID": str(self.socket.stat().st_gid),
            "MDF_COMPOSE_ENV_FILE": str(self.checkout / ".env"), "MDF_COMPOSE_DATA": str(self.checkout / "data"),
            "MDF_COMPOSE_STATE": str(self.checkout / "state"), "MDF_PORT": "23465", "MDF_COMPOSE_BODY_MIB": "58",
            "MDF_COMPOSE_MAX_CHILDREN": ""})

    def test_what_compose_interpolates_from_the_file_and_from_make(self):
        path = self.env_file("MDF_PORT=23467\nMDF_UPLOAD_MIB=200\nMDF_COMPOSE_DATA=/srv/archive\n"
                             "MDF_COMPOSE_STATE=./var/state\nMDF_COMPOSE_MAX_CHILDREN=4\nA_SERVICE_KEY=synthetic-value\n")
        status, values, _ = self.exported(path)
        self.assertEqual(status, 0)
        self.assertEqual((values["MDF_PORT"], values["MDF_COMPOSE_BODY_MIB"], values["MDF_COMPOSE_DATA"],
                          values["MDF_COMPOSE_STATE"], values["MDF_COMPOSE_MAX_CHILDREN"], values["MDF_COMPOSE_ENV_FILE"]),
                         ("23467", "208", "/srv/archive", str(self.checkout / "var/state"), "4", str(path)))
        status, values, _ = self.exported(path, {"MDF_COMPOSE_DATA": "/elsewhere"})      # `make up MDF_COMPOSE_DATA=...`
        self.assertEqual(values["MDF_COMPOSE_DATA"], "/elsewhere")
        # of the env file nothing else is exported: a key never reaches the environment of `make` or of compose
        status, out, _ = self.sh('compose_environment "%s"; env' % path)
        self.assertEqual(status, 0)
        self.assertNotIn("synthetic-value", out)
        self.assertNotIn("A_SERVICE_KEY", out)

    def test_a_port_that_is_not_a_number_stops_before_compose(self):
        path = self.env_file("MDF_PORT=23465; touch %s\n" % (self.base / "made"))
        status, _, err = self.sh('compose_environment "%s"' % path)
        self.assertEqual(status, 1)
        self.assertIn("MDF_PORT", err)
        self.assertFalse((self.base / "made").exists())                 # a value is never run

    def test_the_socket_is_the_one_of_the_docker_context(self):
        """E-3: no conventional path. A context on another socket is used as it is; one that is not a local
        socket, or whose socket is not there, stops with the reason."""
        status, out, _ = self.sh('docker_endpoint; echo "$mdf_socket $mdf_socket_gid"')
        self.assertEqual((status, out), (0, "%s %d" % (self.socket, self.socket.stat().st_gid)))
        link = self.base / "desktop.sock"                               # Docker Desktop: a link to the real socket
        link.symlink_to(self.socket)
        status, out, _ = self.sh('docker_endpoint; echo "$mdf_socket_gid"', {"FAKE_ENDPOINT": "unix://%s" % link})
        self.assertEqual((status, out), (0, str(self.socket.stat().st_gid)))
        for endpoint, reason in (("tcp://10.0.0.1:2376", "not a local socket"), ("ssh://host", "not a local socket"),
                                 ("unix://%s" % (self.base / "absent.sock"), "does not exist")):
            with self.subTest(endpoint=endpoint):
                status, _, err = self.sh("docker_endpoint", {"FAKE_ENDPOINT": endpoint})
                self.assertEqual(status, 1)
                self.assertIn(reason, err)

    def test_the_requirements_of_the_host(self):
        self.assertEqual(self.sh("docker_host_check"), (0, "", ""))
        for env, reason in (({"FAKE_API": "1.44"}, "Docker Engine 26 or newer"), ({"FAKE_API": ""}, "does not answer"),
                            ({"FAKE_INFO": "1 [name=seccomp,profile=builtin]"}, "cgroup v2"),
                            ({"FAKE_INFO": "2 [name=seccomp,profile=builtin name=rootless]"}, "rootless")):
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
  *) exec "$(dirname "$0")/docker-base" "$@" ;;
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
        self.assertFalse([x for x in lines if x.startswith("compose") or x.startswith("context")])
        docker_run, = [x for x in lines if x.startswith("run ")]
        self.assertIn("--network none", docker_run)
        self.assertNotIn("/run/mdf/env", docker_run)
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


if __name__ == "__main__":
    unittest.main()
