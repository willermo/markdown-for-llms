"""`make ledger-clean-volume CONFIRM=<F>`: the copy that `make ledger-move` leaves in the state volume, emptied (MFL067 B,
C.4, decision 2c, Q1).

Only with the product stopped, on a folder moved from the state volume of this checkout on this daemon, with CONFIRM
the fingerprint of the move, the copy in the volume still the one moved, and every file of it in the folder (the same,
or a spend file extended: the product appended to the folder after the move). Before the first removal the mark
`cleaning` goes into the folder (written whole, synced, renamed); with it every ordinary command stops and names the
command that completes the cleaning; that command resumes after a kill at any point, and stops on what in the volume
is not a part of the manifest. The mark goes last. Run for real against tests/unit/fake_ledger.py, under umask 022.

The product used between the move and the cleaning can change a receipt, a lock or a report: the cleaning still stops
(the check is not made looser), and says the two ways out, which docs/how-to/run-in-containers.md explains. A spend
file cut or changed has none: the message says to look at the files (F2 of the review of the diff).
"""
import os
import shutil

from fake_ledger import LedgerCase


class CleanTests(LedgerCase):
    def setUp(self):
        super().setUp()
        self.volumes()
        self.old_volume()
        status, out, err = self.run_("ledger_move_run")
        self.assertEqual(status, 0, err)
        self.fp = dict(line.split("=", 1) for line in (self.root / "receipt").read_text().splitlines())["fingerprint"]
        self.before = self.fingerprint(self.vstate)

    def clean(self, confirm=None, env=None):
        self.log.write_text("")
        return self.run_('ledger_clean_volume_run "%s"' % (self.fp if confirm is None else confirm), env)

    def ordinary(self):
        return self.run_("ledger_check && ledger_wall full && echo passed")

    def untouched(self):
        self.assertEqual(self.fingerprint(self.vstate), self.before)
        self.assertFalse((self.root / "cleaning").exists())
        self.assertFalse((self.root / "cleaning.tmp").exists())

    def emptied(self, out):
        self.assertIn("volume emptied: gpu-ledger/ and bench/runs/ of %s_mdf-state are empty mount points" % self.PROJECT,
                      out)
        self.assertEqual(self.fingerprint(self.vstate)[0], 0)
        self.assertEqual(os.listdir(self.vstate / "gpu-ledger"), [])
        self.assertEqual(os.listdir(self.vstate / "bench" / "runs"), [])
        self.assertEqual((self.vstate / "config" / "servers.json").read_text(), '{"servers":{}}\n')
        self.assertEqual((self.vstate / "bench" / "cache" / "tools" / "x").read_text(), "cache\n")
        self.assertFalse((self.root / "cleaning").exists())
        status, out, err = self.ordinary()
        self.assertEqual((status, out, err), (0, "passed", ""))      # no notice of a copy left any more

    def test_what_is_refused_before_anything_is_removed(self):
        for confirm in ("", "0" * 64):
            with self.subTest(confirm=confirm):
                status, out, err = self.clean(confirm)
                self.assertEqual(status, 1)
                self.assertIn("To confirm: make ledger-clean-volume CONFIRM=%s" % self.fp, err)
                self.assertFalse([c for c in self.calls() if " mdf ledger clean " in c])
                self.untouched()
        status, out, err = self.clean(env={"FAKE_UP_LABEL": "com.docker.compose.project"})
        self.assertEqual(status, 1)
        self.assertIn("is running on the Docker daemon in use: `make down` first", err)
        self.untouched()
        # the copy in the volume changed after the move (a checkout of before wrote into it): its fingerprint
        with open(self.vstate / "gpu-ledger" / "spend.jsonl", "a") as f:
            f.write('{"kind":"synthetic","n":3}\n')
        status, out, err = self.clean()
        self.assertEqual(status, 1)
        self.assertIn("the copy in the state volume is not the one moved", err)
        self.assertIn("nothing was removed", err)
        self.assertFalse((self.root / "cleaning").exists())
        self.assertEqual(self.fingerprint(self.vstate)[0], self.before[0])

    def test_a_folder_that_does_not_hold_the_copy_is_refused(self):
        """E15: a receipt of a volume that differs in the folder; a file of the manifest missing."""
        receipt = self.root / "gpu-ledger" / "volumes" / "volume-synthetic.json"
        body = receipt.read_text()
        receipt.write_text('{"volume":"another"}\n')
        status, out, err = self.clean()
        self.assertEqual(status, 1)
        self.assertIn("gpu-ledger/volumes/volume-synthetic.json in the ledger folder differs from the copy moved", err)
        self.untouched()
        receipt.write_text(body)
        (self.root / "bench" / "runs" / "r1" / "state.json").unlink()
        status, out, err = self.clean()
        self.assertEqual(status, 1)
        self.assertIn("bench/runs/r1/state.json is missing in the ledger folder", err)
        self.untouched()

    def again(self):
        """The volume and the folder as after the move."""
        shutil.rmtree(self.root)
        shutil.rmtree(self.vstate)
        self.volumes()
        self.old_volume()
        for rel, text in (("gpu-ledger/spend.jsonl.arm-1.lock", "synthetic\n"), ("bench/runs/r1/report.json", "{}\n")):
            (self.vstate / rel).write_text(text)
            (self.vstate / rel).chmod(0o600)
        status, out, err = self.run_("ledger_move_run")
        self.assertEqual(status, 0, err)
        self.fp = dict(line.split("=", 1) for line in (self.root / "receipt").read_text().splitlines())["fingerprint"]
        self.before = self.fingerprint(self.vstate)

    WAYS = ("leave the copy in the volume", "make backup", "make clean-archive CONFIRM=<id of the archive>",
            "docker volume rm %s_mdf-state", "make restore BACKUP=<that backup>",
            'docs/how-to/run-in-containers.md, "The spend ledgers on the host"')

    def test_the_ways_out_after_an_ordinary_use(self):
        """F2, the three cases of the review: a receipt written again, a lock removed, a report made again."""
        def lock():
            (self.root / "gpu-ledger" / "spend.jsonl.arm-1.lock").unlink()
        for rel, change, said in (
                ("gpu-ledger/volumes/volume-synthetic.json", None, "differs from the copy moved"),
                ("gpu-ledger/spend.jsonl.arm-1.lock", lock, "is missing in the ledger folder"),
                ("bench/runs/r1/report.json", None, "differs from the copy moved")):
            with self.subTest(rel=rel):
                self.again()
                if change is None:
                    (self.root / rel).write_text('{"synthetic":"after"}\n')
                else:
                    change()
                with open(self.root / "gpu-ledger" / "spend.jsonl", "a") as f:      # the spend went on, as it does
                    f.write('{"kind":"synthetic","later":true}\n')
                status, out, err = self.clean()
                self.assertEqual(status, 1, out)
                self.assertIn("ledger clean: %s" % rel, err)
                self.assertIn(said, err)
                for way in self.WAYS:
                    self.assertIn(way % self.PROJECT if "%s" in way else way, err)
                self.assertIn("ledger-clean-volume: stopped (above): nothing was removed", err)
                self.untouched()
                # the first way: the copy stays, and an ordinary command passes with the notice alone
                status, out, err = self.ordinary()
                self.assertEqual((status, out), (0, "passed"), err)
                self.assertIn("make ledger-clean-volume CONFIRM=%s" % self.fp, err)

    def test_no_way_out_for_a_spend_file_that_is_wrong(self):
        """F2: a ledger of the spend cut, changed or missing, alone or beside a change of an ordinary use, which comes
        first by name: the copy in the volume may be the good one, and no message says to remove it."""
        good = '{"kind":"synthetic","n":1}\n{"kind":"synthetic","n":2}\n'
        for case, text in (("cut", good.splitlines(True)[0]), ("changed", good.replace("1", "7")),
                           ("changed and grown", good.replace("1", "7") + "{}\n"), ("missing", None)):
            for beside in (False, True):
                with self.subTest(case=case, beside=beside):
                    self.again()
                    spend = self.root / "gpu-ledger" / "spend.jsonl"
                    self.assertEqual(spend.read_text(), good)
                    if text is None:
                        spend.unlink()
                    else:
                        spend.write_text(text)
                    if beside:
                        (self.root / "bench" / "runs" / "r1" / "report.json").write_text('{"synthetic":"after"}\n')
                    status, out, err = self.clean()
                    self.assertEqual(status, 1, out)
                    self.assertIn("ledger clean: gpu-ledger/spend.jsonl %s" % (
                        "is missing in the ledger folder" if text is None else "in the ledger folder differs"), err)
                    self.assertIn("look at the two files", err)
                    for word in ("leave the copy", "clean-archive", "docker volume rm", "make restore"):
                        self.assertNotIn(word, err)
                    self.untouched()

    def test_folders_not_moved_from_this_volume(self):
        receipt = (self.root / "receipt").read_text()
        (self.root / "receipt").write_text(receipt.replace("from=%s" % self.label, "from=other_mdf-state@x"))
        status, out, err = self.clean()
        self.assertEqual(status, 1)
        self.assertIn("was not moved from the state volume of this checkout on this daemon", err)
        self.untouched()
        shutil.rmtree(self.root)
        status, out, err = self.clean()
        self.assertEqual(status, 1)
        self.assertIn("is not there: the copy in the state volume is the only one", err)
        self.ledger()                                                   # made=new
        status, out, err = self.clean()
        self.assertEqual(status, 1)
        self.assertIn("(%s; it says made=new, from=none)" % self.label, err)

    def test_the_cleaning_with_the_folder_extended(self):
        """The product appended to the spend files of the folder after the move: accepted."""
        for rel in ("gpu-ledger/spend.jsonl", "bench/runs/spend.jsonl"):
            with open(self.root / rel, "a") as f:
                f.write('{"kind":"synthetic","later":true}\n')
        status, out, err = self.clean()
        self.assertEqual(status, 0, err)
        self.assertIn("(6 files removed)", out)
        self.emptied(out)
        calls = [c for c in self.calls() if " mdf ledger clean " in c]
        self.assertEqual(len(calls), 2)
        self.assertIn(" admin-state mdf ledger clean ", calls[0])        # the check: the state read-only
        self.assertTrue(calls[0].endswith(" --check"))
        self.assertIn(" admin-archive mdf ledger clean ", calls[1])
        # once more: nothing left to empty, nothing removed
        status, out, err = self.clean()
        self.assertEqual(status, 1)
        self.assertIn("the copy in the state volume is not the one moved", err)

    def test_a_removal_refused_by_the_system_names_the_file(self):
        """The real test of MFL067 B (R8): a folder of the volume without `w`, inside a tree and then between the two:
        the stop names the file, or the folder, that stays, not the root of the volume; the same command resumes."""
        run, ledger = self.vstate / "bench" / "runs" / "r1", self.vstate / "gpu-ledger"
        for folder, rel in ((run, "bench/runs/r1/state.json"), (ledger, "gpu-ledger/spend.jsonl")):
            with self.subTest(rel=rel):
                folder.chmod(0o500)
                self.addCleanup(lambda f=folder: f.exists() and f.chmod(0o700))
                status, out, err = self.clean()
                self.assertEqual(status, 1, out)
                self.assertIn("ledger clean: %s in the state volume cannot be removed: Permission denied" % rel, err)
                self.assertNotIn("cannot be opened as a folder", err)
                self.assertIn("make ledger-clean-volume CONFIRM=%s resumes it" % self.fp, err)
                self.assertTrue((self.root / "cleaning").exists())
                folder.chmod(0o700)
        # the files go, a folder cannot: named too
        run.chmod(0o500)
        status, out, err = self.clean()
        self.assertEqual(status, 1, out)
        self.assertIn("bench/runs/r1/attempts in the state volume cannot be removed: Permission denied", err)
        run.chmod(0o700)
        status, out, err = self.clean()
        self.assertEqual(status, 0, err)
        self.emptied(out)

    def test_a_kill_between_the_trees_and_inside_a_tree(self):
        """Q1: bench/runs is emptied first (3 files), then gpu-ledger (3 files)."""
        for after in ("0", "1", "3", "4"):
            with self.subTest(after=after):
                status, out, err = self.clean(env={"FAKE_CRASH_IN": "unlink", "FAKE_CRASH_AFTER": after,
                                                   "FAKE_CRASH_ON": "--from"})
                self.assertEqual(status, 1, out)
                self.assertIn("make ledger-clean-volume CONFIRM=%s resumes it" % self.fp, err)
                mark = (self.root / "cleaning").read_text()
                self.assertIn("fingerprint=%s\nvolume=%s\n" % (self.fp, self.label), mark)
                self.assertIn("spend=", mark)
                self.assertEqual(self.fingerprint(self.vstate)[0], 6 - int(after))
                for code in ("ledger_check", "ledger_check backup", "ledger_check new"):
                    status, out, err = self.run_(code)
                    self.assertEqual(status, 1, code)
                    self.assertIn("complete it with make ledger-clean-volume CONFIRM=%s" % self.fp, err)
                if after == "4":
                    break
                # a second kill on the resume, then the resume to the end
                if after == "1":
                    status, out, err = self.clean(env={"FAKE_CRASH_IN": "unlink", "FAKE_CRASH_AFTER": "1",
                                                       "FAKE_CRASH_ON": "--from"})
                    self.assertEqual(status, 1)
                    self.assertIn("a cleaning of %s_mdf-state was interrupted: it is resumed" % self.PROJECT, out)
                status, out, err = self.clean()
                self.assertEqual(status, 0, err)
                self.assertIn("it is resumed", out)
                self.emptied(out)
                # the next round: the volume and the folder as after the move
                shutil.rmtree(self.root)
                shutil.rmtree(self.vstate)
                self.volumes()
                self.old_volume()
                self.assertEqual(self.run_("ledger_move_run")[0], 0)
        # what the volume holds that is not a part of the manifest (after the kill at 4): stop, the mark stays
        (self.vstate / "gpu-ledger" / "extra.json").write_text("{}\n")
        status, out, err = self.clean()
        self.assertEqual(status, 1)
        self.assertIn("gpu-ledger/extra.json in the state volume is not a file of the manifest with its hash", err)
        (self.vstate / "gpu-ledger" / "extra.json").unlink()
        left = [p for p in (self.vstate / "gpu-ledger").rglob("*") if p.is_file()]
        self.assertTrue(left)
        left[0].write_text("changed\n")
        status, out, err = self.clean()
        self.assertEqual(status, 1)
        self.assertIn("is not a file of the manifest with its hash", err)
        self.assertTrue((self.root / "cleaning").exists())
