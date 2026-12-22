"""The receipt of the Docker daemon of the archive and the state, and the commands of the host around it (MFL053,
tranche B: D4, App. C and E of the plan, E9, E13, F1, F2).

The archive and the state are the named volumes <project>_mdf-data and <project>_mdf-state of one Docker daemon; the
checkout keeps a receipt of it, `.docker-daemon`, in its root. `daemon_receipt MODE` decides, for each state of the
receipt and of the volumes on the daemon in use, what `make up`, the targets of `BOUND`, `make bind-daemon`, `make
restore` and `make clean-archive` do (the table of App. C.2), with the messages of App. C.3. `backup_run`,
`restore_run`, `backup_folders_run`, `clean_archive_run`, `config_put` and `config_get` are the recipes of the host.

MFL067 B (C.5, Q7): `backup_run` takes the spend ledgers from the ledger folder, read-only, after the second wall (from
the state volume when the folder is not there, and says so); `restore_run` compares a folder that is there with the
backup before any volume is looked at (`ledger=differs` stops), and with LEDGER=new and no folder makes it from the
backup in its sibling, published by one rename after the volumes, before the receipt loses `restoring=`.

The functions run for real, in `sh`, against a fake `docker` (tests/unit/test_env_preflight.py): a volume is a file of
FAKE_STATE with its labels; the one-off containers of the profile `admin` answer what the Python of the image answers
(tests/product/test_backup_restore.py proves that side); every call is logged, so the order of the steps and the
mounts are read from the log.
"""
import os
from pathlib import Path
import stat
import subprocess

from test_env_preflight import DAEMON_ID, EMPTY_SHA, OTHER_ID, HostTestCase

FULL = "20261220T120000Z-0123456789abcdef0123456789abcdef"            # a backup of an archive (F1)
STATE_ONLY = "20261220T120000Z-state-0a1b2c3d"                        # and of the state alone
SHA = "ab" * 32
SHA2 = "cd" * 32
FULL_ID = "%s:%s" % (FULL, SHA)
STATE_ID = "%s:%s" % (STATE_ONLY, SHA)
ARCHIVE = "0123456789abcdef0123456789abcdef"
HEADER = ("# The Docker daemon of the archive and the state of this checkout (its named volumes): "
          "`make bind-daemon` changes it.")

# The commands the recipes give compose, as a container of the profile `admin` would answer them. FAKE_STATE/check,
# inspect-data and inspect-state hold the key=value lines of `mdf restore --check` and `--inspect`.
RECEIPT_DOCKER = r'''#!/bin/sh
printf '%s\n' "$*" >> "$FAKE_LOG"
vol() { printf '%s/volume-%s_mdf-%s' "$FAKE_STATE" "$COMPOSE_PROJECT_NAME" "$1"; }
case "$*" in
  "buildx build "*) [ -z "${FAKE_BUILD_FAILS:-}" ] || { echo "build failed" >&2; exit 1; } ;;
  "compose --progress quiet --env-file /dev/null run --rm --no-deps -T init")
    for v in data state; do [ -f "$(vol $v)" ] || printf '%s mdf-%s\n' "$COMPOSE_PROJECT_NAME" "$v" > "$(vol $v)"; done ;;
  "compose --progress quiet --env-file /dev/null --profile admin run --rm --no-deps -T "*)
    case "$*" in
      *" admin mdf restore --from /backup --check")
        [ -z "${FAKE_CHECK_FAILS:-}" ] || { echo "restore: SHA256SUMS differs" >&2; exit 1; }; cat "$FAKE_STATE/check" ;;
      # MFL067 B: the check against the ledger folder (FAKE_STATE/compare, by default the same), the spend ledgers of the
      # backup into the sibling of the folder, the mount points, the scan of the second wall (FAKE_STATE/scan)
      *" admin mdf restore --from /backup --check --ledger /ledger")
        [ -z "${FAKE_CHECK_FAILS:-}" ] || { echo "restore: SHA256SUMS differs" >&2; exit 1; }; cat "$FAKE_STATE/check"; cat "$FAKE_STATE/compare" 2> /dev/null || echo "ledger=same" ;;
      *" admin mdf restore --from /backup --ledger-into /ledger --restore-id "*)
        [ -z "${FAKE_INTO_FAILS:-}" ] || { echo "restore: No space left on device" >&2; exit 1; }
        into=; prev=
        for a; do case "$prev:$a" in -v:*:/ledger) into=${a%:/ledger} ;; esac; prev=$a; done
        for last; do :; done
        (umask 077; mkdir -p "$into/gpu-ledger" "$into/bench/runs")
        (umask 077; printf 'made=restored\nat=2026-12-21T12:00:00Z\nfrom=%s\nfiles=0\nfingerprint=%s\n' "$last" \
          "$FAKE_EMPTY" > "$into/receipt")
        printf 'files=0\nfingerprint=%s\n' "${FAKE_INTO_FP:-$FAKE_EMPTY}" ;;
      *" admin-mounts") [ -z "${FAKE_MOUNTS_FAIL:-}" ] || { echo "mkdir: Read-only file system" >&2; exit 1; } ;;
      *" --pull never admin-state sh -c "*)
        cat "$FAKE_STATE/scan" 2> /dev/null || printf 'files=0\nfingerprint=%s\nmounts=ok\n' "$FAKE_EMPTY" ;;
      *" admin-data mdf restore --inspect data") cat "$FAKE_STATE/inspect-data" ;;
      *" admin-state mdf restore --inspect state") cat "$FAKE_STATE/inspect-state" ;;
      *" admin-archive mdf restore --from /backup --restore-id "*)
        [ -z "${FAKE_RESTORE_FAILS:-}" ] || { echo "restore: No space left on device" >&2; exit 1; }
        echo "state: 2 files verified and written; data: none (a new archive at the first start)" ;;
      *" admin-archive mdf backup --to /backups "*)
        [ -z "${FAKE_BACKUP_FAILS:-}" ] || { echo "backup: the product is running" >&2; exit 1; }
        echo "name=${FAKE_NAME:-20261220T120000Z-0123456789abcdef0123456789abcdef}" ;;
      *" admin mdf backup-folders --from-state /from-state --to /backups "*) echo "name=20261220T120000Z-state-0a1b2c3d" ;;
      *" admin-archive mdf config put /in/"*) for last; do :; done; echo "config: ${last##*/} written (2 B): make restart applies it" ;;
      *" admin-archive mdf config get "*) : ;;
      *) echo "unexpected admin: $*" >&2; exit 9 ;;
    esac ;;
  *) FAKE_LOG= exec "$(dirname "$0")/docker-base" "$@" ;;              # logged once, here
esac
'''


def inspect_lines(entries=0, pending=None, found="data,state", archive="none"):
    if pending is None:
        return "entries=%d\npending=none\nconfirm=none\nfound_empty=none\narchive=%s\n" % (entries, archive)
    name = pending.split(":")[0]
    confirm = name.split("-", 1)[1]
    confirm = confirm[len("state-"):] if confirm.startswith("state-") else confirm
    return "entries=%d\npending=%s\nconfirm=%s\nfound_empty=%s\narchive=%s\n" % (entries, pending, confirm, found, archive)


def check_lines(restore_id=FULL_ID, origin=OTHER_ID, context="default"):
    name = restore_id.split(":")[0]
    state_only = "-state-" in name
    confirm = name.split("-state-")[1] if state_only else name.split("-", 1)[1]
    return ("restore=%s\nconfirm=%s\narchive=%s\norigin_daemon=%s\norigin_context=%s\norigin_project=mycheckout_1\n"
            "created=2026-12-20T12:00:00Z\nstate_files=2\ndata_files=%d\nledger_files=0\nledger_fingerprint=%s\n"
            % (restore_id, confirm, "none" if state_only else ARCHIVE, origin, context, 0 if state_only else 4, EMPTY_SHA))


class ReceiptCase(HostTestCase):
    def setUp(self):
        super().setUp()
        bin_dir = self.base / "bin"
        (bin_dir / "docker").rename(bin_dir / "docker-base")
        (bin_dir / "docker").write_text(RECEIPT_DOCKER)
        (bin_dir / "docker").chmod(0o755)
        self.log = self.base / "docker.log"
        self.log.write_text("")
        self.env.update(FAKE_LOG=str(self.log), FAKE_CONTEXT="rootless", FAKE_EMPTY=EMPTY_SHA)
        self.file = self.checkout / ".docker-daemon"
        self.inspect("data")
        self.inspect("state")

    def receipt(self, mode, arg=None, env=None):
        return self.sh('compose_environment ./.env; daemon_receipt %s%s; echo "passed new=$mdf_new_volumes resume=$mdf_resume"'
                       % (mode, "" if arg is None else ' "%s"' % arg), env)

    def run_(self, call, env=None):
        return self.sh("compose_environment ./.env; %s" % call, env)

    def fields(self):
        return dict(line.split("=", 1) for line in self.file.read_text().splitlines() if not line.startswith("#"))

    def volumes(self):
        return sorted(p.name[len("volume-mycheckout_1_mdf-"):] for p in self.fake_state.glob("volume-mycheckout_1_mdf-*"))

    def inspect(self, which, text=None):
        (self.fake_state / ("inspect-" + which)).write_text(text if text is not None else
                                                             ("entries=0\n" if which == "state" else inspect_lines()))

    def calls(self):
        return self.log.read_text().splitlines()

    def leftovers(self):
        return sorted(p.name for p in self.checkout.iterdir() if p.name.startswith(".docker-daemon."))


class ReceiptTableTests(ReceiptCase):
    """Every row of App. C.2."""

    def test_valid_on_the_daemon_in_use_with_both_volumes(self):
        self.bind()
        before = self.file.read_text()
        for mode in ("up", "check"):
            with self.subTest(mode=mode):
                self.assertEqual(self.receipt(mode), (0, "passed new= resume=0", ""))
        status, out, err = self.receipt("bind", "new")
        self.assertEqual((status, err), (0, ""))
        self.assertIn("already on this Docker daemon (%s)" % DAEMON_ID, out)
        self.assertEqual(self.receipt("restore", FULL_ID), (0, "passed new= resume=0", ""))
        self.assertEqual(self.receipt("clean"), (0, "passed new= resume=0", ""))
        self.assertEqual(self.file.read_text(), before)                  # nothing written
        long_id = "a:" + "b-" * 63                                       # 128 characters: the longest ID
        self.bind(long_id)
        self.assertEqual(self.receipt("check", env={"FAKE_DAEMON_ID": long_id})[0], 0)

    def test_valid_on_the_daemon_in_use_without_volumes(self):
        for present in ((), ("data",), ("state",)):
            with self.subTest(present=present):
                for p in self.fake_state.glob("volume-*"):
                    p.unlink()
                self.bind(volumes=present)
                missing = " ".join(v for v in ("data", "state") if v not in present)
                self.assertEqual(self.receipt("up"), (0, "passed new=%s resume=0" % missing, ""))
                status, out, err = self.receipt("check")
                self.assertEqual((status, out), (1, ""))
                self.assertIn("no archive on this daemon", err)
                self.assertIn("`make up` makes a new one, `make restore BACKUP=<folder>` brings one back", err)
                self.assertIn("already", self.receipt("bind", "new")[1])
                self.assertEqual(self.receipt("restore", FULL_ID)[0], 0)
                self.assertEqual(self.volumes(), sorted(present))        # no volume is made here

    def test_valid_on_another_daemon(self):
        self.bind(OTHER_ID)
        before = self.file.read_text()
        for mode in ("up", "check"):
            with self.subTest(mode=mode):
                status, out, err = self.receipt(mode, env={"FAKE_CONTEXT": "default"})
                self.assertEqual((status, out), (1, ""))
                # App. C.3, the other daemon
                self.assertIn("the archive and the state of this checkout are on the Docker daemon %s (context rootless, "
                              "unix:///run/user/1000/docker.sock), not on the one in use, %s (context default). Either:"
                              % (OTHER_ID, DAEMON_ID), err)
                self.assertIn("run the command there (DOCKER_CONTEXT=rootless make ...);", err)
                self.assertIn("or move them: make backup there, then make restore BACKUP=<folder> here "
                              "(docs/how-to/run-in-containers.md, \"Change of Docker daemon\");", err)
                self.assertIn("or use this daemon from now on, without the data of the other: make bind-daemon "
                              "CONFIRM=%s." % OTHER_ID, err)
        for confirm in (None, "", DAEMON_ID, OTHER_ID[:-1]):
            with self.subTest(confirm=confirm):
                status, out, err = self.receipt("bind", confirm)
                self.assertEqual((status, out), (1, ""))
                self.assertIn("make bind-daemon CONFIRM=%s" % OTHER_ID, err)
        status, out, err = self.receipt("bind", "new")
        self.assertEqual((status, out), (1, ""))
        self.assertIn("the receipt names the daemon %s: CONFIRM=%s moves it" % (OTHER_ID, OTHER_ID), err)
        # a container of the project running, restarting or paused on this daemon: nothing is written
        for env in ({"FAKE_UP_LABEL": "com.docker.compose.project"}, {"FAKE_UP_LABEL": "mdf.project"},
                    {"FAKE_PS_FAILS": "1"}):
            with self.subTest(env=env):
                status, out, err = self.receipt("bind", OTHER_ID, env)
                self.assertEqual((status, out), (1, ""))
                self.assertIn("make down", err)
        self.assertEqual(self.file.read_text(), before)
        self.assertEqual(self.receipt("restore", FULL_ID)[0], 0)          # a restore moves it (request 3)
        self.assertEqual(self.receipt("clean")[0], 0)                     # the last step on the old daemon (C.4)
        status, out, err = self.receipt("bind", OTHER_ID)
        self.assertEqual(status, 0, err)
        self.assertIn("from now on", out)
        self.assertEqual(self.fields()["id"], DAEMON_ID)
        calls = self.calls()
        for label in ("com.docker.compose.project", "mdf.project"):
            self.assertIn("ps -a -q --filter label=%s=mycheckout_1 --filter status=running --filter status=restarting "
                          "--filter status=paused" % label, calls)

    def test_a_restore_not_finished_stops_everything_but_its_resume_and_its_undo(self):
        for rid, confirm in ((FULL_ID, ARCHIVE), (STATE_ID, "0a1b2c3d")):          # F1: the two kinds of backup
            with self.subTest(restore=rid.split(":")[0]):
                self.bind(restoring=rid)
                before = self.file.read_text()
                for mode, arg in (("up", None), ("check", None), ("bind", "new"), ("bind", DAEMON_ID)):
                    status, out, err = self.receipt(mode, arg)
                    self.assertEqual((status, out), (1, ""), mode)
                    # App. C.3, the restore interrupted
                    self.assertIn("a restore of %s is not finished: make restore BACKUP=<that folder> resumes it; without "
                                  "it, make clean-archive CONFIRM=%s removes only the volumes it found empty."
                                  % (rid.split(":")[0], confirm), err)
                self.assertEqual(self.receipt("restore", rid), (0, "passed new= resume=1", ""))
                other = rid.split(":")[0] + ":" + SHA2                  # the same name, another manifest
                status, out, err = self.receipt("restore", other)
                self.assertEqual((status, out), (1, ""))
                self.assertIn("is not finished", err)
                self.assertEqual(self.receipt("clean")[0], 0)
                status, out, err = self.receipt("restore-end", other)
                self.assertEqual((status, out), (1, ""))
                self.assertEqual(self.file.read_text(), before)
                # on another daemon it is resumed or undone there alone
                self.bind(OTHER_ID, restoring=rid)
                for mode, arg in (("restore", rid), ("clean", None)):
                    status, out, err = self.receipt(mode, arg)
                    self.assertEqual((status, out), (1, ""), mode)
                    self.assertIn("is not finished on the Docker daemon %s" % OTHER_ID, err)
                    self.assertIn("DOCKER_CONTEXT=rootless make clean-archive CONFIRM=%s" % confirm, err)
                self.bind(restoring=rid)
                self.assertEqual(self.receipt("restore-end", rid)[0], 0)
                self.assertNotIn("restoring", self.fields())
                self.assertEqual(self.fields()["id"], DAEMON_ID)

    def test_absent_with_both_volumes_it_is_written_again(self):
        for mode, arg in (("up", None), ("check", None), ("clean", None)):
            with self.subTest(mode=mode):
                self.volume("data")
                self.volume("state")
                if self.file.exists():
                    self.file.unlink()
                status, out, err = self.receipt(mode, arg)
                self.assertEqual((status, out), (0, "passed new= resume=0"))
                # App. C.3, written again (request 1)
                self.assertEqual(err, "receipt: written again for the Docker daemon %s (context rootless): the volumes "
                                      "of this checkout are there." % DAEMON_ID)
                self.assertEqual(self.fields()["id"], DAEMON_ID)
        self.file.unlink()
        status, out, err = self.receipt("bind")
        self.assertEqual(status, 0, err)
        self.assertEqual(self.fields()["id"], DAEMON_ID)

    def test_absent_without_volumes_the_first_start(self):
        for mode, said in (("up", "up"), ("check", "check"), ("bind", "bind-daemon")):
            with self.subTest(mode=mode):
                status, out, err = self.receipt(mode)
                self.assertEqual((status, out), (1, ""))
                # App. C.3, the first start: the exact text, with the prefix of the command
                self.assertEqual(err, "%s: no archive and no receipt of this checkout on the Docker daemon %s (context "
                                      "rootless). If this is the first start on this machine: make bind-daemon "
                                      "CONFIRM=new, then make up (LEDGER=new only where there is no spend ledger yet). If "
                                      "the archive is on another daemon: DOCKER_CONTEXT=<its context> make up. To bring a "
                                      "backup here: make restore BACKUP=<folder>."
                                 % (said, DAEMON_ID))
                self.assertFalse(self.file.exists())
        self.assertEqual(self.receipt("restore", STATE_ID), (0, "passed new= resume=0", ""))   # request 3
        self.assertEqual(self.receipt("clean")[0], 0)                    # the caller says there is nothing to remove
        self.assertFalse(self.file.exists())
        self.assertEqual(self.volumes(), [])                             # nothing is ever made here
        status, out, err = self.receipt("bind", "new")
        self.assertEqual(status, 0, err)
        self.assertIn("bind-daemon: the archive and the state of this checkout are on the Docker daemon %s (context "
                      "rootless) from now on" % DAEMON_ID, out)
        self.assertEqual(self.receipt("up"), (0, "passed new=data state resume=0", ""))

    def test_absent_with_one_volume(self):
        self.volume("state")
        for mode in ("up", "check", "bind"):
            with self.subTest(mode=mode):
                status, out, err = self.receipt(mode)
                self.assertEqual((status, out), (1, ""))
                self.assertIn("the volume mycheckout_1_mdf-state is on the Docker daemon %s" % DAEMON_ID, err)
                self.assertIn("mycheckout_1_mdf-data is not", err)
                self.assertIn("make bind-daemon CONFIRM=new", err)
        self.assertEqual(self.receipt("bind", "new")[0], 0)
        self.assertEqual(self.fields()["id"], DAEMON_ID)

    def test_a_receipt_that_is_not_valid_stops_and_is_never_written_again(self):
        self.volume("data")
        self.volume("state")
        malformed = ("", "context=rootless\n", "id=\n", " id=%s\n" % DAEMON_ID, "id=%s\nid=%s\n" % (DAEMON_ID, DAEMON_ID),
                     "id=%s\nid=%s\n" % (DAEMON_ID, OTHER_ID), "id=%s x\n" % DAEMON_ID, "id=-%s\n" % DAEMON_ID,
                     "ID=%s\n" % DAEMON_ID,
                     # F1: one grammar for `restoring=`, and only one line
                     "id=%s\nrestoring=\n" % DAEMON_ID, "id=%s\nrestoring=../x:%s\n" % (DAEMON_ID, SHA),
                     "id=%s\nrestoring=%s\n" % (DAEMON_ID, STATE_ONLY),
                     "id=%s\nrestoring=%s:%s\n" % (DAEMON_ID, STATE_ONLY, SHA[:-1]),
                     "id=%s\nrestoring=20261220T120000Z-state-0A1B2C3D:%s\n" % (DAEMON_ID, SHA),
                     "id=%s\nrestoring=%s\nrestoring=%s\n" % (DAEMON_ID, FULL_ID, FULL_ID))
        for text in malformed:
            with self.subTest(text=text):
                self.bind(text=text)
                for mode, arg in (("up", None), ("check", None), ("bind", "new"), ("bind", DAEMON_ID),
                                  ("restore", FULL_ID), ("clean", None)):
                    status, out, err = self.receipt(mode, arg)
                    self.assertEqual((status, out), (1, ""), mode)
                    self.assertIn("it was not written by make", err)
                self.assertEqual(self.file.read_text(), text)            # never written again
        self.file.unlink()
        elsewhere = self.env_file("id=%s\n" % DAEMON_ID, name="elsewhere")
        self.file.symlink_to(elsewhere)
        self.assertIn("is a link", self.receipt("up")[2])
        self.file.unlink()
        self.file.mkdir()
        self.assertIn("not a regular file", self.receipt("check")[2])
        self.file.rmdir()
        os.mkfifo(self.file)
        self.assertIn("not a regular file", self.receipt("bind", "new")[2])
        self.file.unlink()
        path = self.bind()
        path.chmod(0)
        if not os.access(path, os.R_OK):                                 # UID 0 in a container reads it
            status, out, err = self.receipt("check")
            self.assertEqual((status, out), (1, ""))
            self.assertIn("cannot be read", err)

    def test_a_receipt_of_another_user_stops(self):
        """The owner as `ls -ln` gives it (fake_host): a checkout whose path names another user."""
        foreign = self.base / "FAKE_FOREIGN-checkout"
        foreign.mkdir()
        (foreign / ".docker-daemon").write_text("id=%s\n" % DAEMON_ID)
        (foreign / ".docker-daemon").chmod(0o600)
        status, out, err = self.sh('cd "%s"; compose_environment ./.env; daemon_receipt check; echo passed' % foreign)
        self.assertEqual((status, out), (1, ""))
        self.assertIn("belongs to another user", err)

    def test_volumes_not_made_by_compose_for_this_checkout_or_not_read(self):
        self.bind()
        self.volume("data", labels="another-project mdf-data")
        for mode in ("up", "check", "restore", "clean"):
            with self.subTest(mode=mode):
                status, out, err = self.receipt(mode, FULL_ID if mode == "restore" else None)
                self.assertEqual((status, out), (1, ""))
                self.assertIn("not made by compose for this checkout", err)
                self.assertIn("docker volume inspect mycheckout_1_mdf-data", err)
        self.volume("data", labels=" ")
        self.assertIn("not made by compose", self.receipt("check")[2])
        self.volume("data")
        status, out, err = self.receipt("check", env={"FAKE_VOLUME_FAILS": "1"})
        self.assertEqual((status, out), (1, ""))
        self.assertIn("cannot be read on the Docker daemon in use", err)

    def test_an_id_of_the_daemon_that_is_not_certain_stops(self):
        self.bind()
        for env in ({"FAKE_ID_FAILS": "1"}, {"FAKE_DAEMON_ID": ""}, {"FAKE_DAEMON_ID": "-%s" % DAEMON_ID},
                    {"FAKE_DAEMON_ID": "a b"}, {"FAKE_DAEMON_ID": "x" * 129}, {"FAKE_DAEMON_ID": "<no value>"},
                    {"FAKE_DAEMON_ID": "%s\n%s" % (DAEMON_ID, DAEMON_ID)}, {"FAKE_DAEMON_ID": DAEMON_ID + "/"}):
            for mode in ("check", "up", "bind", "clean"):
                with self.subTest(env=env, mode=mode):
                    status, out, err = self.receipt(mode, env=env)
                    self.assertEqual((status, out), (1, ""))
                    self.assertIn("ID of the Docker daemon", err)
        self.assertEqual(self.fields()["id"], DAEMON_ID)

    def test_the_form_of_the_receipt(self):
        self.assertEqual(self.receipt("bind", "new")[0], 0)
        lines = self.file.read_text().splitlines()
        self.assertEqual(lines[0], HEADER)
        fields = self.fields()
        self.assertEqual(sorted(fields), ["bound", "context", "endpoint", "id"])
        self.assertEqual({k: fields[k] for k in ("id", "context", "endpoint")},
                         {"id": DAEMON_ID, "context": "rootless", "endpoint": "unix://%s" % self.socket})
        self.assertRegex(fields["bound"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        self.assertEqual(stat.S_IMODE(self.file.stat().st_mode), 0o600)
        self.assertEqual(self.leftovers(), [])                           # no temporary file left
        self.assertEqual(self.receipt("restore-begin", STATE_ID)[0], 0)
        self.assertEqual(self.fields()["restoring"], STATE_ID)
        for wrong in ("", STATE_ONLY, "../" + STATE_ID, STATE_ID + "\n" + FULL_ID):
            with self.subTest(wrong=wrong):
                self.assertEqual(self.receipt("restore-begin", wrong)[0], 1)
        self.assertEqual(self.receipt("restore-end", STATE_ID)[0], 0)
        self.assertEqual(sorted(self.fields()), ["bound", "context", "endpoint", "id"])
        self.assertEqual(self.leftovers(), [])

    def test_one_grammar_for_the_restore_of_the_two_kinds_of_backup(self):
        """F1: the identifier of a restore is <name>:<SHA-256 of the manifest>, for a backup of an archive and for one
        of the state alone; CONFIRM is the identifier of the archive, or the 8 hex digits of the name."""
        for rid, confirm in ((FULL_ID, ARCHIVE), (STATE_ID, "0a1b2c3d")):
            with self.subTest(rid=rid):
                self.assertEqual(self.sh('restore_id_valid "%s" && restore_confirm "%s"' % (rid, rid)), (0, confirm, ""))
        for wrong in ("", FULL, STATE_ONLY, FULL + ":" + SHA.upper(), "x" + FULL_ID, FULL_ID + "x",
                      "20261220T120000Z-state-0a1b2c3:%s" % SHA, "20261220T120000Z-%s:%s" % ("0" * 31, SHA),
                      "20261220T120000-%s:%s" % (ARCHIVE, SHA), FULL_ID + "\n" + FULL_ID, "../" + FULL_ID):
            with self.subTest(wrong=wrong):
                self.assertEqual(self.sh('restore_id_valid "%s"' % wrong)[0], 1)


class BackupTests(ReceiptCase):
    """`make backup` and `bin/mdf backup` (App. E.3, E13)."""

    def setUp(self):
        super().setUp()
        self.bind()

    def test_a_backup_into_a_folder_with_a_space(self):
        where = self.base / "my backups"
        status, out, err = self.run_("backup_run", {"MDF_COMPOSE_BACKUP_DIR": str(where)})
        self.assertEqual(status, 0, err)
        self.assertEqual(out.splitlines()[-1], "backup: %s/%s" % (where, FULL))
        self.assertEqual(stat.S_IMODE(where.stat().st_mode), 0o700)
        runs = [c for c in self.calls() if " admin-archive mdf backup " in c]
        self.assertEqual(len(runs), 1)
        self.assertIn(" -v %s:/backups admin-archive mdf backup --to /backups --origin-daemon %s --origin-context "
                      "rootless --origin-project mycheckout_1" % (where, DAEMON_ID), runs[0])
        builds = [c for c in self.calls() if c.startswith("buildx build ")]
        self.assertEqual(len(builds), 1)
        self.assertIn("--target engine -t mdf-app:engine .", builds[0])
        # the default folder is ./backups of the checkout
        status, out, err = self.run_("backup_run")
        self.assertEqual(status, 0, err)
        self.assertEqual(out.splitlines()[-1], "backup: %s/backups/%s" % (self.checkout, FULL))

    def test_what_stops_a_backup_before_any_container(self):
        target = self.base / "real"
        target.mkdir(mode=0o700)
        link = self.base / "link"
        link.symlink_to(target)
        loose = self.base / "loose"
        loose.mkdir()
        loose.chmod(0o775)
        afile = self.base / "afile"
        afile.write_text("")
        cases = (({"MDF_COMPOSE_BACKUP_DIR": str(link)}, "not a folder of yours"),
                 ({"MDF_COMPOSE_BACKUP_DIR": str(afile)}, "not a folder of yours"),
                 ({"MDF_COMPOSE_BACKUP_DIR": str(loose)}, "writable by group or others"),
                 ({"MDF_COMPOSE_BACKUP_DIR": str(self.base / "a:b")}, "with ':'"),
                 ({"FAKE_UP_LABEL": "com.docker.compose.project"}, "make down"),
                 ({"FAKE_UP_LABEL": "mdf.project"}, "make down"),
                 ({"FAKE_PS_FAILS": "1"}, "make down"),
                 ({"FAKE_DAEMON_ID": OTHER_ID}, "not on the one in use"))
        for env, reason in cases:
            with self.subTest(env=env):
                self.log.write_text("")
                status, out, err = self.run_("backup_run", env)
                self.assertEqual(status, 1)
                self.assertIn(reason, err)
                self.assertFalse([c for c in self.calls() if c.startswith(("compose ", "buildx build"))])
        self.assertFalse((self.base / "a:b").exists())

    def test_the_endpoint_is_a_local_socket_for_backup_and_restore(self):
        """C.5: `DOCKER_HOST=ssh://...` gives the context an endpoint that is not a local socket: the command stops
        in compose_environment, before it speaks to a daemon."""
        for call in ("backup_run", 'restore_run "%s"' % self.base):
            for endpoint in ("ssh://user@host", "tcp://10.0.0.1:2376"):
                with self.subTest(call=call, endpoint=endpoint):
                    self.log.write_text("")
                    status, out, err = self.run_(call, {"FAKE_ENDPOINT": endpoint})
                    self.assertEqual(status, 1)
                    self.assertIn("not a local socket", err)
                    self.assertEqual([c for c in self.calls() if not c.startswith("context inspect")], [])

    def test_a_backup_that_fails_says_what_is_left(self):
        status, out, err = self.run_("backup_run", {"FAKE_BACKUP_FAILS": "1"})
        self.assertEqual(status, 1)
        self.assertIn("a folder <name>.partial, if one is left, is not a backup", err)
        status, out, err = self.run_("backup_run", {"FAKE_NAME": "../x"})
        self.assertEqual(status, 1)
        self.assertIn("no name of a backup", err)

    def test_backup_folders_mounts_no_volume_of_the_product(self):
        old = self.base / "old state"
        old.mkdir(mode=0o700)
        where = self.base / "backups"
        status, out, err = self.run_('backup_folders_run "%s"' % old, {"MDF_COMPOSE_BACKUP_DIR": str(where)})
        self.assertEqual(status, 0, err)
        self.assertEqual(out.splitlines()[-1], "backup: %s/%s" % (where, STATE_ONLY))
        run = [c for c in self.calls() if " backup-folders " in c][0]
        self.assertIn(" -v %s:/from-state:ro -v %s:/backups admin mdf backup-folders --from-state /from-state" % (old, where), run)
        for wrong, reason in (("", "STATE="), (str(self.base / "absent"), "not a folder of yours")):
            with self.subTest(wrong=wrong):
                self.assertIn(reason, self.run_('backup_folders_run "%s"' % wrong)[2])


class RestoreTests(ReceiptCase):
    """`make restore` (App. E.4 with E9, F1, F2)."""

    def setUp(self):
        super().setUp()
        self.backup = self.base / "a backup"
        self.backup.mkdir(mode=0o700)
        self.ledger()                     # MFL067 B: a ledger folder that holds the ledgers of the backup (`same`)

    def restore(self, rid=FULL_ID, env=None, origin=OTHER_ID):
        (self.fake_state / "check").write_text(check_lines(rid, origin))
        self.log.write_text("")
        return self.run_('restore_run "%s"' % self.backup, env)

    def steps(self):
        order = []
        for call in self.calls():
            for step, mark in (("check", " admin mdf restore --from /backup --check"),
                               ("inspect-data", " admin-data "), ("inspect-state", " admin-state "),
                               ("init", " -T init"), ("write", " admin-archive mdf restore ")):
                if mark in call:
                    order.append(step)
        return order

    def test_a_first_restore_on_a_new_daemon(self):
        for rid in (FULL_ID, STATE_ID):                                   # F1: the two kinds of backup
            with self.subTest(rid=rid):
                for p in self.fake_state.glob("volume-*"):
                    p.unlink()
                if self.file.exists():
                    self.file.unlink()
                status, out, err = self.restore(rid)
                self.assertEqual(status, 0, err)
                lines = out.splitlines()
                what = ("of the archive %s" % ARCHIVE) if rid == FULL_ID else ("of the state alone %s" % STATE_ONLY)
                self.assertIn("restore: the backup %s from the Docker daemon %s (context default), made 2026-12-20T12:00:00Z; "
                              "it moves here, to the Docker daemon %s (context rootless)" % (what, OTHER_ID, DAEMON_ID), lines)
                self.assertIn("archive: volume mycheckout_1_mdf-data, new (context rootless, daemon %s)" % DAEMON_ID, lines)
                self.assertIn("state: volume mycheckout_1_mdf-state, new (context rootless, daemon %s)" % DAEMON_ID, lines)
                self.assertIn("state: 2 files verified and written; data: none (a new archive at the first start)", lines)
                self.assertEqual(self.steps(), ["check", "init", "write"])
                write = [c for c in self.calls() if " admin-archive mdf restore " in c][0]
                self.assertIn(" -v %s:/backup:ro admin-archive mdf restore --from /backup --restore-id %s --found-empty "
                              "data,state" % (self.backup, rid), write)
                self.assertEqual(self.fields()["id"], DAEMON_ID)
                self.assertNotIn("restoring", self.fields())
                self.assertEqual(self.leftovers(), [])

    def test_the_origin_on_the_same_daemon_does_not_move(self):
        status, out, err = self.restore(origin=DAEMON_ID)
        self.assertEqual(status, 0, err)
        line = [x for x in out.splitlines() if x.startswith("restore: the backup")][0]
        self.assertNotIn("moves here", line)

    def test_a_backup_that_is_refused_writes_nothing_and_makes_no_volume(self):
        status, out, err = self.restore(env={"FAKE_CHECK_FAILS": "1"})
        self.assertEqual(status, 1)
        self.assertIn("nothing was written, no volume was made", err)
        self.assertEqual(self.steps(), ["check"])
        self.assertEqual(self.volumes(), [])
        self.assertFalse(self.file.exists())
        (self.fake_state / "check").write_text("restore=../x\n")
        self.log.write_text("")
        status, out, err = self.run_('restore_run "%s"' % self.backup)
        self.assertEqual(status, 1)
        self.assertEqual(self.volumes(), [])

    def test_what_stops_a_restore_before_the_backup_is_read(self):
        link = self.base / "link"
        link.symlink_to(self.backup)
        for arg, env, reason in (("", None, "BACKUP="), (str(link), None, "not a folder of yours"),
                                 (str(self.base / "absent"), None, "not a folder of yours"),
                                 (str(self.backup), {"FAKE_UP_LABEL": "mdf.project"}, "make down")):
            with self.subTest(arg=arg, env=env):
                self.log.write_text("")
                status, out, err = self.run_('restore_run "%s"' % arg, env)
                self.assertEqual(status, 1)
                self.assertIn(reason, err)
                self.assertEqual(self.steps(), [])

    def test_a_restore_writes_only_into_empty_volumes(self):
        """C.2: with the receipt of this daemon and the two volumes, a restore passes only when they are empty; F2:
        the volumes are looked at for real, and an absent receipt with empty volumes is admitted (request 3)."""
        self.bind()
        for which, text in (("data", inspect_lines(entries=3, archive=ARCHIVE)), ("state", "entries=2\n")):
            with self.subTest(which=which):
                self.inspect("data")
                self.inspect("state")
                self.inspect(which, text)
                status, out, err = self.restore()
                self.assertEqual(status, 1)
                self.assertIn("the volume mycheckout_1_mdf-%s is not empty" % which, err)
                self.assertEqual(self.steps(), ["check", "inspect-data", "inspect-state"])
                self.assertNotIn("restoring", self.fields())
        self.inspect("data")
        self.inspect("state")
        self.file.unlink()
        status, out, err = self.restore()
        self.assertEqual(status, 0, err)
        self.assertEqual(self.steps(), ["check", "inspect-data", "inspect-state", "init", "write"])
        self.assertFalse([x for x in out.splitlines() if "new (context" in x])   # no volume was made

    def test_a_restore_not_finished_is_resumed_by_the_same_backup_alone(self):
        for rid in (FULL_ID, STATE_ID):
            with self.subTest(rid=rid):
                # after the marker (W2): the receipt, the marker and the manifest are the same
                self.bind(restoring=rid)
                self.inspect("data", inspect_lines(entries=5, pending=rid))
                self.inspect("state", "entries=2\n")
                status, out, err = self.restore(rid)
                self.assertEqual(status, 0, err)
                self.assertIn("is not finished: it is resumed", out)
                self.assertNotIn("restoring", self.fields())
                # before the marker (W1) or after its removal (W3): the receipt alone names it
                self.bind(restoring=rid)
                self.inspect("data", inspect_lines(entries=0))
                self.assertEqual(self.restore(rid)[0], 0)
                # another backup, or the same name with another manifest
                other = rid.split(":")[0] + ":" + SHA2
                self.bind(restoring=rid)
                status, out, err = self.restore(other)
                self.assertEqual(status, 1)
                self.assertIn("is not finished", err)
                self.assertEqual(self.steps(), ["check"])
                self.assertEqual(self.fields()["restoring"], rid)
                # a marker of another restore than the receipt
                self.inspect("data", inspect_lines(entries=5, pending=other))
                status, out, err = self.restore(rid)
                self.assertEqual(status, 1)
                self.assertIn("the receipt names the restore", err)
                self.assertEqual(self.fields()["restoring"], rid)

    def test_a_marker_the_receipt_does_not_name_stops(self):
        self.bind()
        self.inspect("data", inspect_lines(entries=1, pending=STATE_ID, found="data,state"))
        status, out, err = self.restore(STATE_ID)
        self.assertEqual(status, 1)
        self.assertIn("make clean-archive CONFIRM=0a1b2c3d", err)
        self.assertNotIn("restoring", self.fields())

    def test_a_restore_that_stops_leaves_its_mark(self):
        status, out, err = self.restore(env={"FAKE_RESTORE_FAILS": "1"})
        self.assertEqual(status, 1)
        self.assertIn("a restore of %s is not finished" % FULL, err)
        self.assertEqual(self.fields()["restoring"], FULL_ID)
        status, out, err = self.run_("daemon_receipt check")
        self.assertEqual(status, 1)
        self.assertIn("is not finished", err)


class LedgerBackupRestoreTests(ReceiptCase):
    """MFL067 B (§8, C.5, App. A, Q7): the ledger folder in `backup_run` and `restore_run`."""

    def setUp(self):
        super().setUp()
        self.backup = self.base / "a backup"
        self.backup.mkdir(mode=0o700)
        self.root = Path(self.env["MDF_COMPOSE_LEDGER_DIR"])
        self.sibling = self.base / ".ledger.restore-partial"

    def restore(self, ledger="", rid=FULL_ID, env=None):
        (self.fake_state / "check").write_text(check_lines(rid))
        self.log.write_text("")
        return self.run_('restore_run "%s" "" "%s"' % (self.backup, ledger), env)

    def index(self, mark):
        calls = self.calls()
        found = [n for n, call in enumerate(calls) if mark in call]
        self.assertTrue(found, (mark, calls))
        return found[0]

    def test_a_backup_reads_the_folder_after_the_wall(self):
        self.bind()
        self.ledger()
        status, out, err = self.run_("backup_run")
        self.assertEqual(status, 0, err)
        run, = [c for c in self.calls() if " admin-archive mdf backup " in c]
        self.assertIn(" -v %s:/ledger:ro admin-archive mdf backup --to /backups " % self.root, run)
        self.assertTrue(run.endswith(" --ledger /ledger"), run)
        self.assertLess(self.index(" admin-state sh -c "), self.index(" admin-archive mdf backup "))
        # a state volume with spend ledgers the folder does not account for: no backup
        (self.fake_state / "scan").write_text("files=2\nfingerprint=%s\nmounts=ok\n" % ("b" * 64))
        self.log.write_text("")
        status, out, err = self.run_("backup_run")
        self.assertEqual(status, 1)
        self.assertIn("does not account for", err)
        self.assertFalse([c for c in self.calls() if " admin-archive " in c])
        # a cleaning of the volume begun (Q1), in a folder moved from it: stopped before any container
        (self.fake_state / "scan").unlink()
        label = "mycheckout_1_mdf-state@" + DAEMON_ID
        (self.root / "receipt").write_text("made=moved\nat=x\nfrom=%s\nfiles=0\nfingerprint=%s\n" % (label, EMPTY_SHA))
        for name, text in (("moved-from-volume.sha256", ""), ("cleaning", "fingerprint=%s\nvolume=%s\n" % (EMPTY_SHA, label))):
            (self.root / name).write_text(text)
            (self.root / name).chmod(0o600)
        self.log.write_text("")
        status, out, err = self.run_("backup_run")
        self.assertEqual(status, 1)
        self.assertIn("ledger-clean-volume", err)
        self.assertFalse([c for c in self.calls() if c.startswith("compose ")])

    def test_a_backup_without_the_folder_takes_the_ledgers_from_the_volume_and_says_so(self):
        self.bind()
        status, out, err = self.run_("backup_run")
        self.assertEqual(status, 0, err)
        self.assertIn("the spend ledgers are taken from the state volume mycheckout_1_mdf-state", out)
        run, = [c for c in self.calls() if " admin-archive mdf backup " in c]
        self.assertNotIn("/ledger", run)
        self.assertFalse([c for c in self.calls() if " admin-state sh -c " in c])
        self.assertFalse(self.root.exists())

    def test_a_folder_that_differs_stops_the_restore_before_any_volume(self):
        self.ledger()
        (self.fake_state / "compare").write_text("ledger=differs\nledger_differs=gpu-ledger/spend.jsonl\n"
                                                 "ledger_differs=gpu-ledger/volumes/global.json\n")
        status, out, err = self.restore()
        self.assertEqual(status, 1)
        self.assertIn("does not hold the spend ledgers of the backup", err)
        self.assertIn("  state/gpu-ledger/volumes/global.json", err)
        check, = [c for c in self.calls() if " --check" in c]
        self.assertIn(" -v %s:/backup:ro -v %s:/ledger:ro admin mdf restore --from /backup --check --ledger /ledger"
                      % (self.backup, self.root), check)
        self.assertFalse([c for c in self.calls() if c.startswith("volume ") or " init" in c])
        self.assertEqual(self.volumes(), [])
        self.assertFalse(self.file.exists())
        # `extends`: the folder went on after the backup; it stays as it is
        (self.fake_state / "compare").write_text("ledger=extends\n")
        before = (self.root / "receipt").read_text()
        status, out, err = self.restore()
        self.assertEqual(status, 0, err)
        self.assertIn("(extends): it stays as it is", out)
        self.assertEqual((self.root / "receipt").read_text(), before)
        self.assertFalse([c for c in self.calls() if " --ledger-into " in c])
        self.assertLess(self.index(" admin-archive mdf restore "), self.index(" admin-mounts"))

    def test_without_the_folder_a_restore_needs_ledger_new(self):
        status, out, err = self.restore()
        self.assertEqual(status, 1)
        self.assertIn("make restore BACKUP=<folder> LEDGER=new", err)
        self.assertFalse([c for c in self.calls() if c.startswith(("compose ", "buildx build", "volume "))])
        status, out, err = self.restore("yes")
        self.assertEqual(status, 1)
        self.assertIn("LEDGER= is new", err)
        self.assertFalse([c for c in self.calls() if c.startswith(("compose ", "buildx build", "volume "))])

    def test_ledger_new_makes_the_folder_from_the_backup_after_the_volumes(self):
        status, out, err = self.restore("new")
        self.assertEqual(status, 0, err)
        self.assertIn("ledger: %s, made from the backup (made=restored, 0 files" % self.root, out)
        into, = [c for c in self.calls() if " --ledger-into " in c]
        self.assertIn(" -v %s:/backup:ro -v %s:/ledger admin mdf restore --from /backup --ledger-into /ledger "
                      "--restore-id %s" % (self.backup, self.sibling, FULL_ID), into)
        order = [self.index(m) for m in (" --check", " -T init", " admin-archive mdf restore ", " admin-mounts",
                                         " --ledger-into ")]
        self.assertEqual(order, sorted(order))
        self.assertFalse(self.sibling.exists())
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["bench", "gpu-ledger", "receipt"])
        self.assertIn("made=restored\n", (self.root / "receipt").read_text())
        self.assertNotIn("restoring", self.fields())
        self.assertEqual(self.run_("ledger_check; echo $mdf_ledger_state"), (0, "present", ""))
        # the same restore again: the folder is there, compared, never written over
        before = (self.root / "receipt").read_text()
        status, out, err = self.restore("new")
        self.assertEqual(status, 0, err)
        self.assertIn("LEDGER=new, and the ledger folder %s is there" % self.root, out)
        self.assertIn("(same): it stays as it is", out)
        self.assertFalse([c for c in self.calls() if " --ledger-into " in c])
        self.assertEqual((self.root / "receipt").read_text(), before)

    def test_an_interrupted_restore_of_the_ledgers_is_resumed_by_the_same_backup_alone(self):
        status, out, err = self.restore("new", env={"FAKE_INTO_FAILS": "1"})
        self.assertEqual(status, 1)
        self.assertIn("nothing was published", err)
        self.assertEqual(self.fields()["restoring"], FULL_ID)
        self.assertTrue(self.sibling.is_dir())
        self.assertFalse(self.root.exists())
        self.assertIn("kind=restore\nbackup=%s\n" % FULL_ID, (self.sibling / "operation").read_text())
        # every other command stops, and names the one that completes it
        status, out, err = self.run_("ledger_check")
        self.assertEqual(status, 1)
        self.assertIn("make restore BACKUP=<the same backup> LEDGER=new", err)
        # another backup: refused, the sibling kept (Q7)
        self.inspect("data", inspect_lines(entries=5, pending=FULL_ID))
        other = STATE_ID
        self.bind(restoring=other)
        status, out, err = self.restore("new", rid=other)
        self.assertEqual(status, 1)
        self.assertIn("not of this one", err)
        self.assertTrue((self.sibling / "operation").is_file())
        # the same backup: resumed and published
        self.bind(restoring=FULL_ID)
        status, out, err = self.restore("new")
        self.assertEqual(status, 0, err)
        self.assertIn("is not finished: it is resumed", out)
        self.assertFalse(self.sibling.exists())
        self.assertTrue((self.root / "receipt").is_file())
        self.assertNotIn("restoring", self.fields())

    def test_ledgers_written_aside_that_are_not_those_of_the_backup_are_not_published(self):
        status, out, err = self.restore("new", env={"FAKE_INTO_FP": "c" * 64})
        self.assertEqual(status, 1)
        self.assertIn("are not those of the backup", err)
        self.assertFalse(self.root.exists())
        self.assertEqual(self.fields()["restoring"], FULL_ID)

    def test_a_sibling_of_another_operation_stops_the_restore_before_the_backup_is_read(self):
        (self.base / ".ledger.move-partial").mkdir(mode=0o700)
        status, out, err = self.restore("new")
        self.assertEqual(status, 1)
        self.assertIn("make ledger-move", err)
        self.assertFalse([c for c in self.calls() if c.startswith("compose ")])


class CleanArchiveTests(ReceiptCase):
    """`make clean-archive` on the volume (App. C.2, E9)."""

    def clean(self, confirm="", env=None):
        self.log.write_text("")
        return self.run_('clean_archive_run "%s"' % confirm, env)

    def test_the_archive_volume_goes_by_the_identifier_of_its_archive(self):
        self.bind()
        self.inspect("data", inspect_lines(entries=4, archive=ARCHIVE))
        for confirm in ("", "new", ARCHIVE[:-1], DAEMON_ID):
            with self.subTest(confirm=confirm):
                status, out, err = self.clean(confirm)
                self.assertEqual(status, 1)
                self.assertIn("To confirm: make clean-archive CONFIRM=%s" % ARCHIVE, err)
                self.assertEqual(self.volumes(), ["data", "state"])
        status, out, err = self.clean(ARCHIVE, {"FAKE_UP_LABEL": "com.docker.compose.project"})
        self.assertEqual(status, 1)
        self.assertIn("make down", err)
        self.assertEqual(self.volumes(), ["data", "state"])
        status, out, err = self.clean(ARCHIVE)
        self.assertEqual(status, 0, err)
        self.assertEqual(self.volumes(), ["state"])                      # the state stays
        self.assertIn("volume rm mycheckout_1_mdf-data", self.calls())
        status, out, err = self.clean(ARCHIVE)
        self.assertEqual(status, 1)
        self.assertIn("no archive volume", err)

    def test_on_the_old_daemon_after_a_move(self):
        self.bind(OTHER_ID)
        self.inspect("data", inspect_lines(entries=4, archive=ARCHIVE))
        self.assertEqual(self.clean(ARCHIVE)[0], 0)
        self.assertEqual(self.volumes(), ["state"])
        self.assertEqual(self.fields()["id"], OTHER_ID)                  # the receipt names the new daemon

    def test_an_archive_volume_that_cannot_be_read_or_is_empty(self):
        self.bind()
        self.inspect("data", inspect_lines(entries=2, archive="unreadable"))
        self.assertIn("cannot be read", self.clean(ARCHIVE)[2])
        self.inspect("data", inspect_lines(entries=2, archive="none"))
        self.assertIn("no identity.json", self.clean(ARCHIVE)[2])
        self.inspect("data", inspect_lines(entries=0))
        status, out, err = self.clean()
        self.assertEqual(status, 0, err)
        self.assertIn("is empty", out)
        self.assertEqual(self.volumes(), ["data", "state"])

    def test_the_undo_of_a_restore_not_finished(self):
        """E9: CONFIRM is the one the restore names; only the volumes it found empty go, never one that held data."""
        for rid, confirm in ((FULL_ID, ARCHIVE), (STATE_ID, "0a1b2c3d")):
            with self.subTest(rid=rid, where="marker"):
                self.bind(restoring=rid)
                self.inspect("data", inspect_lines(entries=3, pending=rid, found="data"))
                self.inspect("state", "entries=2\n")
                status, out, err = self.clean("x")
                self.assertEqual(status, 1)
                self.assertIn("To confirm: make clean-archive CONFIRM=%s" % confirm, err)
                status, out, err = self.clean(confirm)
                self.assertEqual(status, 0, err)
                self.assertEqual(self.volumes(), ["state"])              # the state held data before: it stays
                self.assertNotIn("restoring", self.fields())
            with self.subTest(rid=rid, where="receipt alone, the volumes empty (a crash before the marker)"):
                self.bind(restoring=rid)
                self.inspect("data", inspect_lines(entries=0))
                self.inspect("state", "entries=0\n")
                self.assertEqual(self.clean(confirm)[0], 0)
                self.assertEqual(self.volumes(), [])
                self.assertNotIn("restoring", self.fields())
            with self.subTest(rid=rid, where="receipt alone, the volumes written (the marker removed)"):
                self.bind(restoring=rid)
                self.inspect("data", inspect_lines(entries=4, archive=ARCHIVE))
                self.inspect("state", "entries=2\n")
                status, out, err = self.clean(confirm)
                self.assertEqual(status, 0, err)
                self.assertIn("no volume of the restore", out)
                self.assertEqual(self.volumes(), ["data", "state"])
            with self.subTest(rid=rid, where="marker, the receipt line lost"):
                self.bind()
                self.inspect("data", inspect_lines(entries=1, pending=rid, found="data,state"))
                self.inspect("state", "entries=0\n")
                self.assertEqual(self.clean(confirm)[0], 0)
                self.assertEqual(self.volumes(), [])
            self.inspect("data")
            self.inspect("state")


class ConfigFileTests(ReceiptCase):
    """`make config-put` and `make config-get` (App. E.6): the checks of the host and the one file mounted."""

    def setUp(self):
        super().setUp()
        self.bind()

    def test_put(self):
        good = self.env_file("{}", name="servers.json")
        status, out, err = self.run_('config_put "%s"' % good)
        self.assertEqual(status, 0, err)
        self.assertEqual(out, "config: servers.json written (2 B): make restart applies it")
        run = [c for c in self.calls() if " config put " in c][0]
        self.assertIn(" -v %s:/in/servers.json:ro admin-archive mdf config put /in/servers.json" % good, run)
        pem = self.env_file("x", name="gpu-server-ca.pem")
        self.assertEqual(self.run_('config_put "%s"' % pem)[0], 0)
        link = self.base / "servers.json.link"
        link.symlink_to(good)
        renamed = self.base / "link-dir"
        renamed.mkdir()
        (renamed / "servers.json").symlink_to(good)
        big = self.base / "big"
        big.mkdir()
        (big / "servers.json").write_bytes(b" " * (1024 * 1024 + 1))
        cases = (("", "FILE="), (str(self.base / "absent" / "servers.json"), "not there"),
                 (str(renamed / "servers.json"), "is a link"), (str(self.env_file("{}", name="other.json")), "servers.json or"),
                 (str(self.env_file("x", name=".hidden.pem")), "servers.json or"), (str(self.base), "servers.json or"),
                 (str(big / "servers.json"), "larger than 1 MiB"))
        for path, reason in cases:
            with self.subTest(path=path):
                self.log.write_text("")
                status, out, err = self.run_('config_put "%s"' % path)
                self.assertEqual(status, 1)
                self.assertIn(reason, err)
                self.assertFalse([c for c in self.calls() if c.startswith("compose ")])

    def test_get(self):
        out_file = self.base / "out" / "servers.json"
        out_file.parent.mkdir(mode=0o700)
        status, out, err = self.run_('config_get servers.json "%s"' % out_file)
        self.assertEqual(status, 0, err)
        run = [c for c in self.calls() if " config get " in c][0]
        self.assertIn(" -v %s:/out admin-archive mdf config get servers.json --out /out/servers.json" % out_file.parent, run)
        out_file.write_text("")
        cases = (("servers.json", str(out_file), "never overwritten"), ("../x", str(self.base / "x"), "NAME="),
                 ("servers.json", "", "OUT="), ("servers.json", str(self.base / "absent" / "x"), "not a folder of yours"))
        for name, path, reason in cases:
            with self.subTest(name=name, path=path):
                self.log.write_text("")
                status, out, err = self.run_('config_get "%s" "%s"' % (name, path))
                self.assertEqual(status, 1)
                self.assertIn(reason, err)
                self.assertFalse([c for c in self.calls() if c.startswith("compose ")])


class RecipesTests(ReceiptCase):
    """The recipes of the Makefile call these functions (tests/unit/test_makefile.py has the rest)."""

    def test_the_recipes_name_the_functions(self):
        text = (Path(__file__).resolve().parents[2] / "Makefile").read_text()
        for line in ('BOUND = $(PRODUCT); daemon_receipt check', 'daemon_receipt up ||', 'volumes_made ||',
                     'daemon_receipt bind "$(CONFIRM)"', 'backup_run "$(BUILDER_GIVEN)"',
                     'restore_run "$(call GIVEN,BACKUP)" "$(BUILDER_GIVEN)"',
                     'backup_folders_run "$(call GIVEN,STATE)" "$(BUILDER_GIVEN)"',
                     'clean_archive_run "$(CONFIRM)" "$(BUILDER_GIVEN)"', 'config_put "$(call GIVEN,FILE)"',
                     'config_get "$(call GIVEN,NAME)" "$(call GIVEN,OUT)"',
                     'compose_environment "$(ENV)"; daemon_receipt check; ledger_check; ledger_wall frequent; '
                     'gpu_drivers_ready'):
            with self.subTest(line=line):
                self.assertIn(line, text)
        self.assertNotIn("daemon_binding", text)
        self.assertNotIn("archive_folders", text)
        self.assertNotIn("MDF_COMPOSE_DATA/", text)


if __name__ == "__main__":
    import unittest
    unittest.main()
