"""The three ways a ledger folder is made, and what an interruption leaves (MFL067 B, C.4, E2 sections A-D, Q6, Q7).

`make ledger-move` (`ledger_move_run`), `make up LEDGER=new` (`ledger_new_run`) and `make restore ... LEDGER=new`
(`restore_run`) make the folder MDF_COMPOSE_LEDGER_DIR aside, in a sibling `.<name>.<kind>-partial`, and publish it by
one rename once it is whole and checked, its receipt written last. Here they run for real (scripts/env-preflight.sh in
`sh`, `mdf ledger` and `mdf restore` of the package in the fake containers of tests/unit/fake_ledger.py), under umask
022, and they are interrupted: by a kill of the container in the middle of its copy, and on the host before the rename
(an `mv` that fails). After each interruption an ordinary command (`ledger_check`, what every `make` that mounts the
folder runs first) stops and names the command that completes it; that command resumes, and the folder it publishes
has the fingerprint of its source, and the same folders, the empty ones included. Section D: the second wall and the
folders not made by make. The same in `dash` for one case of each (the shell of /bin/sh on Debian).

`FingerprintTests` (F1 of the review of the diff): a fingerprint of the host that cannot be computed stops the three
functions that ask for it. `BeginTests` (F3): the mark `operation` of a sibling is on the disk before the copy begins.
"""
import hashlib
import os
import shutil
import stat
import subprocess

from fake_ledger import LedgerCase
from test_env_preflight import EMPTY_SHA

# an `mv` that fails on the rename of a sibling (FAKE_MV_FAILS), or that makes the folder just before it (FAKE_MV_ROOT:
# the folder appears between the last check and the rename, Q6)
MV = r'''#!/bin/sh
for last; do :; done
case "$*" in
  *-partial" "*)
    [ -z "${FAKE_MV_FAILS:-}" ] || { echo "mv: cannot move: Input/output error" >&2; exit 1; }
    [ -z "${FAKE_MV_ROOT:-}" ] || mkdir -m 700 "$last" ;;
esac
exec @MV@ "$@"
'''


class PublishCase(LedgerCase):
    def setUp(self):
        super().setUp()
        real = shutil.which("mv", path="/usr/bin:/bin")
        (self.base / "bin" / "mv").write_text(MV.replace("@MV@", real))
        (self.base / "bin" / "mv").chmod(0o755)

    def ordinary(self):
        """What every command that mounts the folder says first (`make up`, `make restart`, `mdf ...`)."""
        return self.run_("ledger_check && ledger_wall full && echo passed")

    def modes_hold(self, root):
        """The modes of §4: the root and the two trees 0700, gpu-ledger/ 0700/0600, bench/runs/ nothing writable by
        group or others and its spend.jsonl* 0600, the files of the root 0600."""
        for path in [root] + list(root.rglob("*")):
            mode = stat.S_IMODE(path.lstat().st_mode)
            rel = str(path.relative_to(root))
            if rel in (".", "gpu-ledger", "bench", "bench/runs") or (rel.startswith("gpu-ledger/") and path.is_dir()):
                self.assertEqual(mode, 0o700, rel)
            elif rel.startswith("gpu-ledger/") or "/" not in rel or path.name.startswith("spend.jsonl"):
                self.assertEqual(mode, 0o600, rel)
            else:
                self.assertFalse(mode & 0o022, rel)


class MoveTests(PublishCase):
    """A. `make ledger-move`: the copy aside in `admin-state`, the fingerprint of the volume before and after."""

    def move(self, env=None, shell="sh"):
        self.log.write_text("")
        return self.run_("ledger_move_run", env, shell)

    def check_published(self, out):
        n, volume = self.fingerprint(self.vstate)
        self.assertEqual(self.fingerprint(self.root), (n, volume))
        self.assertIn("moved: volume %s folder %s (%d files, %s)" % (volume, volume, n, self.root), out)
        receipt = dict(line.split("=", 1) for line in (self.root / "receipt").read_text().splitlines())
        self.assertEqual((receipt["made"], receipt["from"], receipt["files"], receipt["fingerprint"]),
                         ("moved", self.label, str(n), volume))
        manifest = (self.root / "moved-from-volume.sha256").read_text()
        self.assertEqual(hashlib.sha256(manifest.encode()).hexdigest(), volume)
        self.assertEqual(self.folders(self.root), self.folders(self.vstate))   # the empty ones too
        self.assertTrue((self.root / "gpu-ledger" / "empty-dir").is_dir())
        self.assertTrue((self.root / "bench" / "runs").is_dir())              # always, also when the volume has none
        self.modes_hold(self.root)
        self.assertFalse(self.sibling("move").exists())
        self.assertEqual(sorted(os.listdir(self.root)), ["bench", "gpu-ledger", "moved-from-volume.sha256", "receipt"])
        # the volume keeps its copy (decision 2c), and the wall of the next `make up` (its mount points first) says
        # it with the way out
        self.assertEqual(self.fingerprint(self.vstate), (n, volume))
        self.assertEqual(self.run_("admin_run admin-mounts")[0], 0)
        status, out, err = self.ordinary()
        self.assertEqual((status, out), (0, "passed"), err)
        self.assertIn("make ledger-clean-volume CONFIRM=%s" % volume, err)

    def test_the_move_and_its_interruptions(self):
        for populated in (False, True):
            for crash in (None, "0", "1", "2", "rename"):   # the volume holds 3 files or 6
                with self.subTest(populated=populated, crash=crash):
                    for path in (self.root, self.sibling("move"), self.vstate):
                        shutil.rmtree(path, ignore_errors=True)
                    self.volumes()
                    self.old_volume(populated)
                    os.chmod(self.vstate / "gpu-ledger" / "worker-logs", 0o755)   # the modes of before
                    if crash is not None:
                        env = {"FAKE_MV_FAILS": "1"} if crash == "rename" else {"FAKE_CRASH_AFTER": crash}
                        status, out, err = self.move(env)
                        self.assertEqual(status, 1, (out, err))
                        self.assertFalse(self.root.exists())
                        self.assertTrue(self.sibling("move").is_dir())
                        status, out, err = self.ordinary()
                        self.assertEqual(status, 1)
                        self.assertIn("complete it with make ledger-move", err)
                    status, out, err = self.move()
                    self.assertEqual(status, 0, err)
                    if crash is not None:
                        self.assertIn("of an operation interrupted, is emptied and made again", out)
                    self.check_published(out)

    def test_once_published_it_is_never_moved_again(self):
        """Q6: the branch `the folder is there` after the rename, apart from a resume."""
        self.volumes()
        self.old_volume()
        self.assertEqual(self.move()[0], 0)
        before = (self.root / "receipt").read_text()
        status, out, err = self.move()
        self.assertEqual(status, 0, err)
        self.assertIn("already moved from %s to %s" % (self.label, self.root), out)
        self.assertEqual((self.root / "receipt").read_text(), before)
        self.assertFalse([c for c in self.calls() if " mdf ledger move " in c])
        # a folder made otherwise is never written over
        shutil.rmtree(self.root)
        self.ledger()
        status, out, err = self.move()
        self.assertEqual(status, 1)
        self.assertIn("is never written over", err)

    def test_the_folder_that_appears_before_the_rename(self):
        """Q6: the folder made between the last check and the rename: the sibling ends inside it, and the check
        after the rename stops; nothing is lost (the sibling is whole, inside)."""
        self.volumes()
        self.old_volume()
        status, out, err = self.move({"FAKE_MV_ROOT": "1"})
        self.assertEqual(status, 1, out)
        self.assertTrue((self.root / self.sibling("move").name / "receipt").is_file())
        self.assertIn("is not an entry of a ledger folder", err)

    def test_what_stops_a_move_before_anything_is_written(self):
        self.volumes()
        self.old_volume()
        # the product running
        status, out, err = self.move({"FAKE_UP_LABEL": "com.docker.compose.project"})
        self.assertEqual(status, 1)
        self.assertIn("make down", err)
        # a sibling of another operation (D6), and one that no operation of make wrote (Q7)
        for kind in ("restore", "new"):
            with self.subTest(kind=kind):
                self.sibling(kind).mkdir(mode=0o700)
                status, out, err = self.move()
                self.assertEqual(status, 1)
                self.assertIn("make restore BACKUP=<the same backup> LEDGER=new" if kind == "restore"
                              else "make up LEDGER=new", err)
                self.sibling(kind).rmdir()
        self.sibling("move").mkdir(mode=0o700)
        (self.sibling("move") / "notes.txt").write_text("mine\n")
        status, out, err = self.move()
        self.assertEqual(status, 1)
        self.assertIn("holds files that no operation of make wrote", err)
        self.assertEqual((self.sibling("move") / "notes.txt").read_text(), "mine\n")
        shutil.rmtree(self.sibling("move"))
        # a volume without spend ledgers (its mount points empty): nothing to move
        for tree in ("gpu-ledger", "bench/runs"):
            shutil.rmtree(self.vstate / tree)
            (self.vstate / tree).mkdir()
        status, out, err = self.move()
        self.assertEqual(status, 1)
        self.assertIn("make up LEDGER=new makes an empty folder", err)
        self.assertFalse(self.sibling("move").exists())
        self.assertFalse(self.root.exists())

    def test_the_same_in_dash(self):
        if shutil.which("dash") is None:
            self.skipTest("no dash here")
        self.volumes()
        self.old_volume()
        status, out, err = self.move({"FAKE_CRASH_AFTER": "2"}, shell="dash")
        self.assertEqual(status, 1)
        status, out, err = self.move(shell="dash")
        self.assertEqual(status, 0, err)
        self.check_published(out)


class FingerprintTests(PublishCase):
    """F1: `ledger_fingerprint` fails when a file of the folder cannot be read, and its three callers stop: the volume
    is read well here, the fault is on the side of the host (FAKE_READ_FAILS_IN)."""

    def setUp(self):
        super().setUp()
        self.readers()
        self.volumes()
        self.old_volume()

    def fault(self, folder):
        return {"FAKE_READ_FAILS": "session.json", "FAKE_READ_FAILS_IN": str(folder)}

    def test_no_receipt(self):
        """`ledger_receipt_write`: never the receipt of the files that could be read."""
        for shell in ("sh", "dash"):
            if shutil.which(shell) is None:
                continue
            with self.subTest(shell=shell):
                status, out, err = self.run_('ledger_receipt_write "%s" new none; echo passed' % self.vstate,
                                             self.fault(self.vstate), shell)
                self.assertEqual((status, out), (1, ""))
                self.assertIn("session.json: Input/output error", err)
                self.assertIn("the spend ledgers in %s cannot be read (above): stopped" % self.vstate, err)
                self.assertFalse((self.vstate / "receipt").exists())
                self.assertFalse((self.vstate / "receipt.tmp").exists())

    def test_no_publication(self):
        """`ledger_publish`: the copy made aside stays there, and the same command publishes it once it can be read."""
        for shell in ("sh", "dash"):
            if shutil.which(shell) is None:
                continue
            with self.subTest(shell=shell):
                aside = self.sibling("move")
                status, out, err = self.run_("ledger_move_run; echo passed", self.fault(aside), shell)
                self.assertEqual(status, 1)
                self.assertNotIn("passed", out)
                self.assertIn("the spend ledgers in %s cannot be read (above): stopped" % aside, err)
                self.assertIn("the ledger folder made aside (%s) is not published: it stays there" % aside, err)
                self.assertFalse(self.root.exists())
                self.assertTrue(aside.is_dir())
                status, out, err = self.run_("ledger_move_run", shell=shell)
                self.assertEqual(status, 0, err)
                self.assertEqual(self.fingerprint(self.root), self.fingerprint(self.vstate))
                shutil.rmtree(self.root)

    def test_no_success_said_of_a_folder_that_cannot_be_read_again(self):
        """`ledger_move_run`, after the rename: the folder is there, and the command does not say `moved`."""
        for shell in ("sh", "dash"):
            if shutil.which(shell) is None:
                continue
            with self.subTest(shell=shell):
                status, out, err = self.run_("ledger_move_run; echo passed", self.fault(self.root), shell)
                self.assertEqual(status, 1)
                self.assertNotIn("moved:", out)
                self.assertNotIn("passed", out)
                self.assertIn("%s was published and cannot be read again (above)" % self.root, err)
                self.assertIn("the state volume keeps its copy", err)
                self.assertEqual(self.fingerprint(self.root), self.fingerprint(self.vstate))
                shutil.rmtree(self.root)


class BeginTests(PublishCase):
    """F3: a stop of the machine during the copy leaves a sibling whose `operation` says whose it is."""

    def test_the_mark_of_the_operation_is_synced_before_the_copy(self):
        for name in ("sync", "mv"):                                      # every call, in the log of the fake docker
            path = self.base / "bin" / name
            path.write_text("#!/bin/sh\nprintf '%s %%s\\n' \"$*\" >> \"$FAKE_LOG\"\nexec '%s' \"$@\"\n"
                            % (name, shutil.which(name, path="/usr/bin:/bin")))
            path.chmod(0o755)
        self.volumes()
        self.old_volume()
        status, out, err = self.run_("ledger_move_run")
        self.assertEqual(status, 0, err)
        aside = self.sibling("move")
        calls = self.calls()
        order = [calls.index("sync -- %s/operation.tmp" % aside),
                 calls.index("mv -f -- %s/operation.tmp %s/operation" % (aside, aside)),
                 calls.index("sync -- %s" % aside),
                 [i for i, call in enumerate(calls) if " mdf ledger move " in call][0]]
        self.assertEqual(order, sorted(order))


class NewTests(PublishCase):
    """B. `make up LEDGER=new`: a new empty folder, only when the state volume holds no spend ledger."""

    def new(self, env=None, shell="sh"):
        self.log.write_text("")
        return self.run_("ledger_check new; ledger_new_run", env, shell)

    def test_a_new_folder_and_its_interruption(self):
        self.volumes()
        (self.vstate / "gpu-ledger").mkdir()
        (self.vstate / "bench" / "runs").mkdir(parents=True)
        status, out, err = self.new({"FAKE_MV_FAILS": "1"})
        self.assertEqual(status, 1)
        self.assertFalse(self.root.exists())
        status, out, err = self.ordinary()
        self.assertEqual(status, 1)
        self.assertIn("complete it with make up LEDGER=new", err)
        for shell in ("sh", "dash"):
            if shutil.which(shell) is None:
                continue
            with self.subTest(shell=shell):
                shutil.rmtree(self.root, ignore_errors=True)
                status, out, err = self.new(shell=shell)
                self.assertEqual(status, 0, err)
                self.assertIn("ledger: %s, new and empty (made=new)" % self.root, out)
                self.assertEqual(sorted(os.listdir(self.root)), ["bench", "gpu-ledger", "receipt"])
                receipt = dict(line.split("=", 1) for line in (self.root / "receipt").read_text().splitlines())
                self.assertEqual((receipt["made"], receipt["from"], receipt["files"], receipt["fingerprint"]),
                                 ("new", "none", "0", EMPTY_SHA))
                self.modes_hold(self.root)
                self.assertFalse(self.sibling("new").exists())
                self.assertEqual(self.ordinary()[:2], (0, "passed"))

    def test_a_volume_with_spend_ledgers_gets_no_new_folder(self):
        self.volumes()
        self.old_volume()
        status, out, err = self.new()
        self.assertEqual(status, 1)
        self.assertIn("then make ledger-move", err)
        self.assertFalse(self.root.exists())
        self.assertFalse(self.sibling("new").exists())


class RestoreTests(PublishCase):
    """C. `make restore BACKUP=... LEDGER=new`: the spend ledgers of a real backup into the sibling, after the
    volumes, published before the receipt loses `restoring=`."""

    def make_backup(self, populated):
        from markdown_for_llms import archive_backup as ab
        source = self.base / "source"
        (source / "data").mkdir(parents=True)
        from markdown_for_llms.settings import Settings
        from markdown_for_llms.storage import Storage
        Storage(Settings(data_root=str(source / "data"), max_pages=40)).close()
        self.old_volume(populated, top=source / "state")
        backups = self.base / "backups"
        backups.mkdir(mode=0o700, exist_ok=True)
        old = os.umask(0o077)
        try:
            name = ab.backup(str(source / "data"), str(source / "state"), str(backups),
                             {"daemon": "unknown", "context": "unknown", "project": "unknown"})
        finally:
            os.umask(old)
        shutil.rmtree(source)
        return backups / name

    def from_sums(self, backup):
        """F of the backup, the formula of C.3 on SHA256SUMS, by the tools of the host."""
        proc = subprocess.run(["sh", "-c", "grep -E '  state/(gpu-ledger|bench/runs)/' \"$1\" | LC_ALL=C sort -k2 | "
                               "sha256sum | cut -d' ' -f1", "sh", str(backup / "SHA256SUMS")],
                              capture_output=True, text=True, check=True)
        return proc.stdout.strip()

    def restore(self, backup, env=None):
        self.log.write_text("")
        return self.run_('restore_run "%s" "" new' % backup, env)

    def test_the_restore_of_the_ledgers_and_its_interruptions(self):
        for populated in (False, True):
            backup = self.make_backup(populated)
            for crash in (None, "copy", "rename"):
                with self.subTest(populated=populated, crash=crash):
                    for path in (self.root, self.sibling("restore"), self.vstate, self.vdata):
                        shutil.rmtree(path, ignore_errors=True)
                    for p in self.fake_state.glob("volume-*"):
                        p.unlink()
                    receipt = self.checkout / ".docker-daemon"
                    if receipt.exists():
                        receipt.unlink()
                    if crash is not None:
                        # the volumes are written first; the kill comes in the copy of the ledgers, at the second file
                        env = ({"FAKE_MV_FAILS": "1"} if crash == "rename"
                               else {"FAKE_CRASH_AFTER": "1", "FAKE_CRASH_ON": "--ledger-into"})
                        status, out, err = self.restore(backup, env)
                        self.assertEqual(status, 1, (out, err))
                        self.assertFalse(self.root.exists())
                        self.assertTrue(self.sibling("restore").is_dir())
                        self.assertIn("restoring=", receipt.read_text())
                        status, out, err = self.ordinary()
                        self.assertEqual(status, 1)
                        self.assertIn("make restore BACKUP=<the same backup> LEDGER=new", err)
                    status, out, err = self.restore(backup)
                    self.assertEqual(status, 0, err)
                    n, value = self.fingerprint(self.root)
                    self.assertEqual(value, self.from_sums(backup))
                    self.assertIn("made=restored\n", (self.root / "receipt").read_text())
                    self.assertTrue((self.root / "bench" / "runs").is_dir())   # E9: always
                    self.assertTrue((self.root / "gpu-ledger" / "empty-dir").is_dir())
                    self.modes_hold(self.root)
                    self.assertNotIn("restoring=", receipt.read_text())
                    # the state volume holds no ledger, only its mount points; the wall passes
                    self.assertEqual(self.fingerprint(self.vstate)[0], 0)
                    self.assertTrue((self.vstate / "gpu-ledger").is_dir())
                    self.assertTrue((self.vstate / "bench" / "runs").is_dir())
                    status, out, err = self.ordinary()
                    self.assertEqual((status, out, err), (0, "passed", ""))
            shutil.rmtree(backup)


class WallAndHandMadeTests(PublishCase):
    """D. The second wall and the folders not made by make."""

    def test_a_new_folder_of_a_worktree_named_for_a_volume_with_ledgers(self):
        """D1: the folder made=new of a worktree, named by mistake in the .env of a checkout whose state volume holds
        the ledgers: the wall stops (the caps would start again from zero)."""
        self.volumes()
        self.old_volume()
        self.ledger()
        status, out, err = self.ordinary()
        self.assertEqual(status, 1)
        self.assertIn("does not account for (made=new, from=none)", err)

    def test_folders_made_by_hand(self):
        self.volumes()
        self.old_volume()
        self.root.mkdir(mode=0o700)                                          # D2: empty
        status, out, err = self.ordinary()
        self.assertEqual(status, 1)
        self.assertIn("is missing: a ledger folder is made only by make", err)
        for rel in ("gpu-ledger", "bench", "bench/runs"):                    # D3: the trees, 0700, no receipt
            (self.root / rel).mkdir(mode=0o700)
        status, out, err = self.ordinary()
        self.assertEqual(status, 1)
        self.assertIn("receipt is missing", err)

    def test_after_a_move_a_checkout_without_the_binds_writes_into_the_volume(self):
        """D4: an append to the copy of the volume after the move (old code): the fingerprint changes, the wall
        stops."""
        self.volumes()
        self.old_volume()
        self.assertEqual(self.run_("ledger_move_run")[0], 0)
        with open(self.vstate / "gpu-ledger" / "spend.jsonl", "a") as f:
            f.write('{"kind":"synthetic","n":3}\n')
        status, out, err = self.ordinary()
        self.assertEqual(status, 1)
        self.assertIn("does not account for (made=moved", err)

    def test_the_folder_is_a_link(self):
        """D7."""
        self.volumes()
        real = self.base / "real"
        self.ledger(real)
        self.root.symlink_to(real)
        status, out, err = self.ordinary()
        self.assertEqual(status, 1)
        self.assertIn("is not a folder (a link or a file)", err)
