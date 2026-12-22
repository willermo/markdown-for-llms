"""The second wall (MFL067 B, C.3, E2, Q2): `ledger_wall full|frequent [nomounts]` of scripts/env-preflight.sh.

After `ledger_check`, before anything is mounted: the state volume must hold no spend-ledger file the folder does not
account for. The one exception is the copy `make ledger-move` left there (a folder `made=moved` from that volume on
this daemon, with the same fingerprint): said, with the command that empties it. No state volume: nothing to account
for, and no container. `full` always reads the volume (the fixed script `mdf_ledger_scan`, in `admin-state`, pulling no
image, with the tools of the image alone); `frequent` trusts a worker of the project that runs with the two binds of
the folder, and reads the volume otherwise. Without `nomounts` the two mount points must be in the volume. The scan
runs for real here (tests/unit/fake_ledger.py: the `sh` of the host on the folder of the volume), and its fingerprint
is the one of the Python formula.

A reading that fails stops (F1 of the review of the diff): a file or a folder that cannot be read, or an error of the
disk, is never a volume without that file. `UnreadableTests` proves it with the fixed script itself, for each command
that decides on it, in `sh` and in `dash`.
"""
import os
import shutil

from fake_ledger import LedgerCase
from test_env_preflight import EMPTY_SHA


class WallTests(LedgerCase):
    def wall(self, args="full", env=None):
        self.log.write_text("")
        return self.run_("ledger_wall %s && echo passed" % args, env)

    def scans(self):
        return [c for c in self.calls() if " admin-state sh -c " in c]

    def mounts(self):
        for tree in ("gpu-ledger", "bench/runs"):
            (self.vstate / tree).mkdir(parents=True, exist_ok=True)

    def test_no_state_volume_no_container(self):
        self.bind(volumes=("data",))
        status, out, err = self.wall()
        self.assertEqual((status, out, err), (0, "passed", ""))
        self.assertFalse([c for c in self.calls() if " run " in c])

    def test_nothing_in_the_volume(self):
        self.volumes()
        self.mounts()
        self.ledger()
        status, out, err = self.wall()
        self.assertEqual((status, out, err), (0, "passed", ""))
        self.assertEqual(len(self.scans()), 1)
        self.assertIn(" run --rm --no-deps -T --pull never admin-state sh -c ", self.scans()[0])
        # the mount points missing (a volume of before, before its first `make up`), or one a link
        shutil.rmtree(self.vstate / "bench" / "runs")
        status, out, err = self.wall()
        self.assertEqual(status, 1)
        self.assertIn("has not the mount points of the ledger folder (gpu-ledger/, bench/runs/): make up makes them", err)
        self.assertEqual(self.wall("full nomounts")[:2], (0, "passed"))
        (self.vstate / "bench" / "runs").symlink_to(self.base)
        self.assertEqual(self.wall()[0], 1)

    def test_what_the_folder_accounts_for(self):
        self.volumes()
        self.old_volume()
        self.mounts()
        n, fp = self.fingerprint(self.vstate)
        label = self.label
        for made, origin, fingerprint, passes in (
                ("moved", label, fp, True),
                ("moved", "other_mdf-state@" + label.split("@")[1], fp, False),     # another checkout
                ("moved", label.split("@")[0] + "@another-daemon", fp, False),     # another daemon
                ("moved", label, "0" * 64, False),                                 # the volume changed since
                ("new", "none", fp, False), ("restored", "none", fp, False)):
            with self.subTest(made=made, origin=origin, fingerprint=fingerprint):
                self.ledger(made=made, origin=origin, fingerprint=fingerprint)
                if made == "moved":
                    (self.root / "moved-from-volume.sha256").write_text("")
                    (self.root / "moved-from-volume.sha256").chmod(0o600)
                status, out, err = self.wall()
                if passes:
                    self.assertEqual((status, out), (0, "passed"), err)
                    self.assertIn("notice: the state volume %s_mdf-state still holds the copy of the spend ledgers "
                                  "moved to %s (%d files)" % (self.PROJECT, self.root, n), err)
                    self.assertIn("make ledger-clean-volume CONFIRM=%s" % fp, err)
                else:
                    self.assertEqual(status, 1)
                    self.assertIn("holds %d spend-ledger files (fingerprint %s) that the ledger folder %s does not "
                                  "account for (made=%s, from=%s)" % (n, fp, self.root, made, origin), err)
                    self.assertIn("make ledger-move", err)
                shutil.rmtree(self.root)
        # without a folder (make backup of a checkout of before reads the volume itself: never this wall)
        status, out, err = self.wall("full nomounts")
        self.assertEqual(status, 1)
        self.assertIn("(made=none, from=none)", err)

    def test_the_shortcut_of_the_frequent_commands(self):
        self.volumes()
        self.mounts()
        self.ledger()
        self.worker_bound()
        status, out, err = self.wall("frequent")
        self.assertEqual((status, out), (0, "passed"), err)
        self.assertEqual(self.scans(), [])
        self.assertEqual(len([c for c in self.calls() if c.startswith("inspect --format {{range .Mounts}}")]), 1)
        # `full` reads the volume all the same
        self.assertEqual(self.wall("full")[:2], (0, "passed"))
        self.assertEqual(len(self.scans()), 1)
        # one bind of another folder, one bind only, no worker: the volume is read
        for case, kwargs in (("another gpu-ledger", {"gpu": self.base / "elsewhere" / "gpu-ledger"}),
                             ("another bench/runs", {"runs": self.base / "elsewhere" / "bench" / "runs"})):
            with self.subTest(case=case):
                self.worker_bound(**kwargs)
                self.assertEqual(self.wall("frequent")[:2], (0, "passed"))
                self.assertEqual(len(self.scans()), 1)
        (self.fake_state / "w1.inspect").write_text("/state/gpu-ledger=%s/gpu-ledger\n" % self.root)
        self.assertEqual(self.wall("frequent")[:2], (0, "passed"))
        self.assertEqual(len(self.scans()), 1)
        (self.fake_state / "worker").unlink()
        self.assertEqual(self.wall("frequent")[:2], (0, "passed"))
        self.assertEqual(len(self.scans()), 1)
        # and a volume that holds ledgers stops the frequent commands too, when the worker is not bound
        self.old_volume()
        self.assertEqual(self.wall("frequent")[0], 1)

    def test_a_scan_that_fails_stops(self):
        self.volumes()
        self.ledger()
        status, out, err = self.wall(env={"FAKE_ADMIN_FAILS": "admin-state"})
        self.assertEqual(status, 1)
        self.assertIn("the spend ledgers of the state volume %s_mdf-state cannot be read, with the image mdf-app:engine "
                      "of make up (Error response from daemon: synthetic failure of admin-state): stopped, nothing was "
                      "mounted" % self.PROJECT, err)
        self.assertEqual(self.wall("other")[0], 1)

    def test_the_scan_and_the_python_formula_agree(self):
        """E3: one formula; the scan of the volume (sh, sha256sum, sort -k2) and ledger.fingerprint."""
        self.volumes()
        self.old_volume()
        self.mounts()
        (self.vstate / "gpu-ledger" / "a name with spaces.json").write_text("{}\n")
        (self.vstate / "gpu-ledger" / "worker-logs" / "arm-1" / "2026-12-01T10:00:00Z.log").write_text("log\n")
        status, out, err = self.run_("ledger_scan; echo \"$mdf_scan_files $mdf_scan_fp $mdf_scan_mounts\"")
        n, fp = self.fingerprint(self.vstate)
        self.assertEqual((status, out), (0, "%d %s ok" % (n, fp)), err)
        status, out, err = self.sh('ledger_fingerprint "%s"' % self.vstate)
        self.assertEqual(out, "%d %s" % (n, fp))


class UnreadableTests(LedgerCase):
    """What the state volume holds of the ledgers cannot be read: the wall and the commands that make a folder stop,
    say it, and publish nothing. The volume has one ledger file alone, the one that is not read: a count without it is
    0, and a new, empty folder would start the caps again from zero."""

    SPEND = "gpu-ledger/spend.jsonl"
    # case: the one file of the volume, what is closed (mode 0), the fault of the tools, what the message repeats
    CASES = (
        ("a file", SPEND, SPEND, {}, "sha256sum: gpu-ledger/spend.jsonl: Permission denied"),
        ("a folder", "gpu-ledger/volumes/volume-synthetic.json", "gpu-ledger/volumes", {},
         "find: 'gpu-ledger/volumes': Permission denied"),
        ("the disk", SPEND, None, {"FAKE_READ_FAILS": "spend.jsonl"},
         "sha256sum: gpu-ledger/spend.jsonl: Input/output error"),
        # `bench/` closed: `[ -d bench/runs ]` is false, and that is not a volume without bench/runs
        ("the folder above", None, None, {"FAKE_FIND_FAILS": "bench/runs"}, "find: 'bench/runs': Permission denied"),
    )

    def setUp(self):
        super().setUp()
        self.readers()
        self.volumes()

    def volume_with(self, only, closed):
        """The state volume with its mount points and the one file `only`; `closed` without any permission."""
        shutil.rmtree(self.vstate)
        (self.vstate / "gpu-ledger").mkdir(parents=True)
        (self.vstate / "bench").mkdir()
        if only is not None:
            (self.vstate / "bench" / "runs").mkdir()
            (self.vstate / only).parent.mkdir(exist_ok=True)
            (self.vstate / only).write_text('{"kind":"synthetic"}\n')
        if closed is not None:
            path = self.vstate / closed
            mode = path.stat().st_mode & 0o777
            path.chmod(0)
            self.addCleanup(lambda: path.exists() and path.chmod(mode))
            return lambda: path.chmod(mode)
        return lambda: None

    def test_no_command_goes_on_without_the_reading(self):
        for shell in ("sh", "dash"):
            if shutil.which(shell) is None:
                continue
            for case, only, closed, env, said in self.CASES:
                for command, folder in (("ledger_wall full", True), ("ledger_wall full nomounts", True),
                                        ("ledger_wall frequent", True), ("ledger_check new; ledger_new_run", False),
                                        ("ledger_move_run", False)):
                    with self.subTest(shell=shell, case=case, command=command):
                        reopen = self.volume_with(only, closed)
                        if folder:
                            self.ledger()
                        status, out, err = self.run_("%s; echo passed" % command, env, shell)
                        reopen()
                        found = self.root.exists(), [self.sibling(k).exists() for k in ("new", "move", "restore")]
                        shutil.rmtree(self.root, ignore_errors=True)
                        self.assertEqual((status, out), (1, ""), err)
                        self.assertIn("the spend ledgers of the state volume %s_mdf-state cannot be read, with the image "
                                      "mdf-app:engine of make up (%s): stopped, nothing was mounted" % (self.PROJECT, said),
                                      err)
                        self.assertEqual(found, (folder, [False] * 3))   # nothing published, nothing left aside

    def test_a_file_among_others_is_not_left_out(self):
        """The volume of before with one file not read: never the fingerprint of the others."""
        for env, closed in (({"FAKE_READ_FAILS": "engine.json"}, None), ({}, "bench/runs/r1/state.json"),
                            ({}, "gpu-ledger/worker-logs")):
            with self.subTest(env=env, closed=closed):
                shutil.rmtree(self.vstate)
                self.vstate.mkdir(mode=0o700)
                self.old_volume()
                path = self.vstate / (closed or "gpu-ledger")
                mode = path.stat().st_mode & 0o777
                if closed is not None:
                    path.chmod(0)
                scan = self.run_("ledger_scan; echo passed", env)
                lines = self.sh('ledger_fingerprint "%s"; echo passed' % self.vstate, env)
                path.chmod(mode)
                for status, out, err in (scan, lines):
                    self.assertEqual((status, out), (1, ""), err)
                    self.assertIn("cannot be read", err)

    def test_a_tree_that_is_not_there_is_none(self):
        """Absent, a link or a file in its place: no error of a reading (the mount points are said `missing`)."""
        shutil.rmtree(self.vstate)
        self.vstate.mkdir(mode=0o700)
        code = 'ledger_scan; echo "$mdf_scan_files $mdf_scan_mounts"; ledger_fingerprint "%s"' % self.vstate
        for make in (lambda: None, (self.vstate / "bench").mkdir,
                     lambda: os.symlink("nowhere", self.vstate / "bench" / "runs"),
                     lambda: (self.vstate / "gpu-ledger").write_text("")):
            make()
            for shell in ("sh", "dash"):
                if shutil.which(shell) is not None:
                    status, out, err = self.run_(code, shell=shell)
                    self.assertEqual((status, out, err), (0, "0 missing\n0 %s" % EMPTY_SHA, ""))
