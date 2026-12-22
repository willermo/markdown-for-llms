"""The checks of the ledger folder of the host before any command mounts it (MFL067 B, C.2, E8, E10, Q7).

`compose_environment` checks the string of MDF_COMPOSE_LEDGER_DIR (mandatory, absolute, canonical, mountable);
`ledger_check` (after it, in every `make` that mounts the folder, `bin/mdf` and `scripts/prepare-toolchain.sh`) checks
the path (`ledger_path_check`: only readings, also on a path that is not there) and the folder (`ledger_tree_check`:
0 valid, 3 absent, 1 stop), and stops on a sibling of an interrupted operation, naming the command that completes it.
Run in `sh` and, where it is installed, in `dash`. What needs another user of the host (an ancestor or an entry of
another user) is not made here: a test cannot make a file of another user without privileges.
"""
import os
from pathlib import Path
import shutil

from test_env_preflight import EMPTY_SHA, HostTestCase

SHELLS = [s for s in ("sh", "dash") if shutil.which(s)]
OTHER_SHA = "0" * 64


class StringTests(HostTestCase):
    def given(self, value, env_file=None):
        if env_file is not None:
            (self.checkout / ".env").write_text(env_file)
            (self.checkout / ".env").chmod(0o600)
        return self.sh('compose_environment ./.env; echo "$MDF_COMPOSE_LEDGER_DIR"', {"MDF_COMPOSE_LEDGER_DIR": value})

    def test_the_string_of_the_variable(self):
        for shell in SHELLS:
            for value, reason in (("ledger", "is not an absolute path"), ("~/ledger", "is not an absolute path"),
                                  ("/srv/x:/y", "has ':' or a line break"), ("/srv/x\n/y", "has ':' or a line break"),
                                  ("/", "is not a canonical path"), ("/srv//x", "is not a canonical path"),
                                  ("/srv/./x", "is not a canonical path"), ("/srv/../x", "is not a canonical path"),
                                  ("/srv/x/", "is not a canonical path"), ("/srv/x/.", "is not a canonical path"),
                                  ("/srv/x/..", "is not a canonical path")):
                with self.subTest(shell=shell, value=value):
                    status, out, err = self.sh('compose_environment ./.env', {"MDF_COMPOSE_LEDGER_DIR": value}, shell)
                    self.assertEqual(status, 2, out)
                    self.assertIn("MDF_COMPOSE_LEDGER_DIR " + reason, err)

    def test_mandatory_without_a_default_and_the_environment_first(self):
        status, out, err = self.given("", "MDF_PORT=23465\n")
        self.assertEqual(status, 2)
        self.assertIn("MDF_COMPOSE_LEDGER_DIR is not set (in ./.env or in the environment)", err)
        self.assertIn("make ledger-move", err)
        self.assertIn("make up LEDGER=new", err)
        status, out, err = self.given("", "MDF_COMPOSE_LEDGER_DIR=%s/from-file\n" % self.base)
        self.assertEqual((status, out), (0, "%s/from-file" % self.base), err)
        status, out, err = self.given("%s/from-env" % self.base)
        self.assertEqual((status, out), (0, "%s/from-env" % self.base), err)

    def test_the_commands_that_mount_no_ledger_name_a_path_that_is_never_there(self):
        for mode in ("warn", "server"):
            with self.subTest(mode=mode):
                status, out, err = self.sh('compose_environment ./.env %s; echo "$MDF_COMPOSE_LEDGER_DIR"' % mode,
                                           {"MDF_COMPOSE_LEDGER_DIR": ""})
                self.assertEqual((status, out), (0, "/nonexistent/mdf-ledger-unset"), err)


class PathTests(HostTestCase):
    def check(self, path, env=None, shell="sh"):
        return self.sh('compose_environment ./.env; ledger_check backup; echo "$mdf_ledger_state"',
                       {"MDF_COMPOSE_LEDGER_DIR": str(path), **(env or {})}, shell)

    def test_a_path_that_is_not_there_yet(self):
        """Only readings: the folder and two of its parents absent, nothing made. The temporary folder of the tests is
        under /tmp (of root, 1777): a folder of root with the sticky bit above is fine."""
        for shell in SHELLS:
            with self.subTest(shell=shell):
                path = self.base / "new" / "deep" / "ledger"
                self.assertEqual(self.check(path, shell=shell)[:2], (0, "absent"))
                self.assertFalse((self.base / "new").exists())

    def test_the_folders_above(self):
        (self.base / "real").mkdir()
        (self.base / "link").symlink_to(self.base / "real")
        (self.base / "file").write_text("x\n")
        (self.base / "repo" / ".git").mkdir(parents=True)
        (self.base / "worktree").mkdir()
        (self.base / "worktree" / ".git").write_text("gitdir: /elsewhere\n")   # a worktree: .git is a file
        (self.base / "shared").mkdir()
        (self.base / "shared").chmod(0o775)
        (self.base / "open").mkdir()
        (self.base / "open").chmod(0o757)
        for shell in SHELLS:
            for path, reason in (("link/ledger", "is a link or not a folder"),
                                 ("link/absent/ledger", "is a link or not a folder"),
                                 ("file/ledger", "is a link or not a folder"),
                                 ("repo/sub/ledger", "is inside the git work tree %s/repo" % self.base),
                                 ("worktree/ledger", "is inside the git work tree %s/worktree" % self.base),
                                 ("shared/ledger", "%s/shared is writable by group or others" % self.base),
                                 ("open/ledger", "%s/open is writable by group or others" % self.base)):
                with self.subTest(shell=shell, path=path):
                    status, out, err = self.check(self.base / path, shell=shell)
                    self.assertEqual(status, 1, out)
                    self.assertIn(reason, err)

    def test_the_folder_of_the_backups_apart(self):
        """Q7: neither inside the other, the siblings of the operations included, the links of the backups resolved."""
        root = self.ledger()
        (self.base / "blink").symlink_to(root)
        for backups, ok in (("backups", True), ("ledger", False), ("ledger/backups", False), ("", False),
                            (".ledger.move-partial", False), (".ledger.restore-partial/b", False),
                            (".ledger.new-partial", False), ("blink", False), ("blink/b", False),
                            ("ledger-backups", True), (".ledger.move-partial-x", True)):
            with self.subTest(backups=backups):
                status, out, err = self.check(root, {"MDF_COMPOSE_BACKUP_DIR": str(self.base / backups).rstrip("/")})
                if ok:
                    self.assertEqual((status, out), (0, "present"), err)
                else:
                    self.assertEqual(status, 1, out)
                    self.assertIn("keep them apart (MDF_COMPOSE_BACKUP_DIR, MDF_COMPOSE_LEDGER_DIR)", err)


class TreeTests(HostTestCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(os.umask, os.umask(0o022))   # the umask of the containers (the host's may be 002)

    def tree(self, kind="", shell="sh"):
        return self.sh('set +e; ledger_tree_check "$MDF_COMPOSE_LEDGER_DIR" %s; echo "rc=$?"' % kind, None, shell)

    def check(self, mode="", shell="sh"):
        return self.sh('compose_environment ./.env; ledger_check %s; echo "$mdf_ledger_state"' % mode, None, shell)

    def test_absent(self):
        for shell in SHELLS:
            with self.subTest(shell=shell):
                self.assertEqual(self.tree(shell=shell)[:2], (0, "rc=3"))
                status, out, err = self.check(shell=shell)
                self.assertEqual(status, 1)
                for way in ("the value in .env is wrong", "make ledger-move", "make up LEDGER=new",
                            "make restore BACKUP=<folder> LEDGER=new"):
                    self.assertIn(way, err)
                for mode in ("backup", "move", "new", "restore"):
                    self.assertEqual(self.check(mode, shell)[:2], (0, "absent"))
        self.assertEqual(self.check("other")[0], 1)

    def test_a_sibling_of_an_interrupted_operation(self):
        root = Path(self.env["MDF_COMPOSE_LEDGER_DIR"])
        commands = {"move": "make ledger-move", "restore": "make restore BACKUP=<the same backup> LEDGER=new",
                    "new": "make up LEDGER=new"}
        for shell in SHELLS:
            for kind, command in commands.items():
                with self.subTest(shell=shell, kind=kind):
                    sibling = root.parent / (".ledger.%s-partial" % kind)
                    sibling.mkdir(mode=0o700)
                    try:
                        for mode in ("", "backup") + tuple(k for k in commands if k != kind):
                            status, out, err = self.check(mode, shell)
                            self.assertEqual(status, 1, (mode, out))
                            self.assertIn("%s: an operation on the ledger folder was interrupted; complete it with %s"
                                          % (sibling, command), err)
                        # its own command goes on (and resumes it)
                        self.assertEqual(self.check(kind, shell)[:2], (0, "absent"))
                        # Q7: the folder there too, beside its own sibling: stop
                        self.ledger()
                        status, out, err = self.check(kind, shell)
                        self.assertEqual(status, 1)
                        self.assertIn("is there, and %s of an operation beside it" % sibling, err)
                        shutil.rmtree(root)
                    finally:
                        sibling.rmdir()

    def test_a_valid_folder(self):
        root = self.ledger()
        (root / "gpu-ledger" / "worker-logs" / "arm-1").mkdir(parents=True, mode=0o700)
        os.chmod(root / "gpu-ledger" / "worker-logs", 0o700)
        (root / "gpu-ledger" / "spend.jsonl").write_text("{}\n")
        (root / "gpu-ledger" / "spend.jsonl").chmod(0o600)
        (root / "bench" / "runs" / "r1" / "work").mkdir(parents=True)          # 0755 under umask 022: allowed
        (root / "bench" / "runs" / "r1" / "state.json").write_text("{}\n")    # 0644: allowed
        (root / "bench" / "runs" / "spend.jsonl").write_text("{}\n")
        (root / "bench" / "runs" / "spend.jsonl").chmod(0o600)
        for shell in SHELLS:
            with self.subTest(shell=shell):
                status, out, err = self.tree(shell=shell)
                self.assertEqual(out, "rc=0", err)
                self.assertEqual(self.check(shell=shell)[:2], (0, "present"))

    def test_what_a_ledger_folder_does_not_hold(self):
        cases = {
            "an entry at the root": (lambda r: (r / "notes.txt").write_text("x"),
                                     "notes.txt is not an entry of a ledger folder"),
            "a folder at the root": (lambda r: (r / "config").mkdir(), "config is not an entry of a ledger folder"),
            "bench/cache": (lambda r: (r / "bench" / "cache").mkdir(), "bench/ of the ledger folder holds runs/ alone"),
            "a link inside": (lambda r: (r / "gpu-ledger" / "x").symlink_to(r / "receipt"),
                              "is a link or a special file"),
            "a fifo inside": (lambda r: os.mkfifo(r / "bench" / "runs" / "f"), "is a link or a special file"),
            "the receipt a folder": (lambda r: ((r / "receipt").unlink(), (r / "receipt").mkdir(mode=0o700)),
                                     "receipt is not a regular file"),
            "no receipt": (lambda r: (r / "receipt").unlink(), "receipt is missing"),
            "no gpu-ledger": (lambda r: (r / "gpu-ledger").rmdir(), "gpu-ledger is missing"),
            "no bench/runs": (lambda r: (r / "bench" / "runs").rmdir(), "bench/runs is missing"),
        }
        for name, (make, reason) in cases.items():
            with self.subTest(name=name):
                root = self.ledger()
                make(root)
                status, out, err = self.tree()
                self.assertEqual((status, out), (0, "rc=1"), name)
                self.assertIn(reason, err)
                self.assertEqual(self.check()[0], 1)
                shutil.rmtree(root)

    def test_the_modes(self):
        def file(rel, mode):
            def make(r):
                (r / rel).parent.mkdir(parents=True, exist_ok=True)
                (r / rel).write_text("x\n")
                (r / rel).chmod(mode)
            return make

        def folder(rel, mode):
            def make(r):
                (r / rel).mkdir(parents=True, exist_ok=True)
                (r / rel).chmod(mode)
            return make
        cases = (
            (folder(".", 0o750), "its mode is not 0700"), (folder("gpu-ledger", 0o755), "its mode is not 0700"),
            (folder("bench", 0o711), "its mode is not 0700"), (folder("bench/runs", 0o750), "its mode is not 0700"),
            (folder("gpu-ledger/worker-logs", 0o755), "a folder of the gpu-ledger not 0700"),
            (file("gpu-ledger/worker-logs/session.json", 0o644), None),   # its folder first: 0755 by the umask
            (file("gpu-ledger/spend.jsonl", 0o644), "a file of the gpu-ledger not 0600"),
            (file("gpu-ledger/spend.jsonl", 0o400), "a file of the gpu-ledger not 0600"),
            (file("bench/runs/r1/state.json", 0o664), "writable by group or others under bench/runs"),
            (folder("bench/runs/r1", 0o757), "writable by group or others under bench/runs"),
            (file("bench/runs/spend.jsonl", 0o644), "a spend file not 0600"),
            (file("bench/runs/spend.jsonl.arm-1.lock", 0o644), "a spend file not 0600"),
            (file("receipt", 0o644), "receipt: not 0600"),
            (file("moved-from-volume.sha256", 0o640), "moved-from-volume.sha256: not 0600"),
        )
        for make, reason in cases:
            with self.subTest(reason=reason):
                root = self.ledger()
                old = os.umask(0o022)
                try:
                    if reason is None:
                        (root / "gpu-ledger" / "worker-logs").mkdir()
                    make(root)
                finally:
                    os.umask(old)
                status, out, err = self.tree()
                self.assertEqual(out, "rc=1")
                self.assertIn(reason or "a folder of the gpu-ledger not 0700", err)
                os.chmod(root, 0o700)
                shutil.rmtree(root)

    def test_the_receipt_and_the_manifest(self):
        for made, origin, fp, manifest, reason in (
                ("new", "none", EMPTY_SHA, False, None), ("restored", "none", EMPTY_SHA, False, None),
                ("moved", "p_mdf-state@x", EMPTY_SHA, True, None),
                ("moved", "p_mdf-state@x", EMPTY_SHA, False, "the manifest of the move (moved-from-volume.sha256) is missing"),
                ("copied", "none", EMPTY_SHA, False, "has no valid line made="),
                ("new", "none", EMPTY_SHA[:63], False, "has no valid line fingerprint="),
                ("new", "none", EMPTY_SHA.upper(), False, "has no valid line fingerprint="),
                ("new", "none", "", False, "has no valid line fingerprint=")):
            with self.subTest(made=made, fp=fp, manifest=manifest):
                root = self.ledger(made=made, origin=origin, fingerprint=fp)
                if manifest:
                    (root / "moved-from-volume.sha256").write_text("")
                    (root / "moved-from-volume.sha256").chmod(0o600)
                status, out, err = self.tree()
                self.assertEqual(out, "rc=0" if reason is None else "rc=1", err)
                if reason:
                    self.assertIn(reason, err)
                shutil.rmtree(root)
        # two lines made=: not written by make
        root = self.ledger()
        with open(root / "receipt", "a") as f:
            f.write("made=moved\n")
        self.assertEqual(self.tree()[1], "rc=1")

    def test_the_mark_of_a_cleaning_begun(self):
        """Q1: valid only on a moved folder, with its fingerprint and the volume named; the ordinary commands stop on it
        and name the CONFIRM; `make ledger-move` reads it (and says the folder is moved already)."""
        for made, fp, volume, valid in (("moved", EMPTY_SHA, "p_mdf-state@x", True),
                                        ("new", EMPTY_SHA, "p_mdf-state@x", False),
                                        ("moved", OTHER_SHA, "p_mdf-state@x", False),
                                        ("moved", EMPTY_SHA, "", False)):
            with self.subTest(made=made, fp=fp, volume=volume):
                root = self.ledger(made=made, origin="p_mdf-state@x", fingerprint=EMPTY_SHA)
                (root / "moved-from-volume.sha256").write_text("")
                (root / "moved-from-volume.sha256").chmod(0o600)
                (root / "cleaning").write_text("fingerprint=%s\nvolume=%s\nat=2026-12-21T12:00:00Z\n" % (fp, volume))
                (root / "cleaning").chmod(0o600)
                if valid:
                    self.assertEqual(self.tree()[1], "rc=0")
                    for mode in ("", "backup"):
                        status, out, err = self.check(mode)
                        self.assertEqual(status, 1)
                        self.assertIn("complete it with make ledger-clean-volume CONFIRM=%s" % EMPTY_SHA, err)
                    self.assertEqual(self.check("move")[:2], (0, "present"))
                else:
                    status, out, err = self.tree()
                    self.assertEqual(out, "rc=1")
                    self.assertIn("cleaning is not the mark of a cleaning of the move of this folder", err)
                shutil.rmtree(root)

    def test_the_folder_itself_a_link_or_a_file(self):
        root = Path(self.env["MDF_COMPOSE_LEDGER_DIR"])
        real = self.ledger(self.base / "real")
        root.symlink_to(real)
        for shell in SHELLS:
            with self.subTest(shell=shell, what="link"):
                status, out, err = self.tree(shell=shell)
                self.assertEqual(out, "rc=1")
                self.assertIn("is not a folder (a link or a file)", err)
        root.unlink()
        root.write_text("x\n")
        status, out, err = self.tree()
        self.assertEqual(out, "rc=1")
        self.assertIn("is not a folder (a link or a file)", err)
