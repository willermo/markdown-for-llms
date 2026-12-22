"""The spend ledgers in the backups (MFL067 B, C.5, E9, E15): `markdown_for_llms/archive_backup.py` with a ledger folder.

With the folder of the host (`mdf backup --ledger`) the backup takes the two trees from it at their paths of before
(`state/gpu-ledger/...`, `state/bench/runs/...`: an old backup and a new one have the same layout), and from the state
volume only the rest: the copy that `make ledger-move` leaves in the volume is not taken, the empty mount points are
not counted, and a file in a mount point stops the backup. The receipt of the folder, the manifest of a move and the
mark of a cleaning are of the folder, not of the ledgers: never in a backup. `mdf restore --check --ledger` compares
the folder with the backup (`same`, `extends`: the folder has more lines of a spend file, `differs`: a file missing
or changed, a receipt of a volume included, E15); `--ledger-into` writes the ledgers of a backup into the sibling of a
new folder, with `bench/runs/` always (E9). The rest of the backups: tests/product/test_backup_restore.py.
"""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import os
from pathlib import Path
import shutil
import stat
import tempfile
import unittest

from markdown_for_llms import archive_backup as ab
from markdown_for_llms import ledger as lg
from markdown_for_llms.settings import Settings
from markdown_for_llms.storage import Storage

WHERE = {"daemon": "unknown", "context": "unknown", "project": "unknown"}


class Base(unittest.TestCase):
    def setUp(self):
        self.addCleanup(os.umask, os.umask(0o077))
        self.base = Path(tempfile.mkdtemp(prefix="mdf-ledger-backup-"))
        self.addCleanup(shutil.rmtree, self.base, True)
        self.data, self.state, self.backups = self.base / "data", self.base / "state", self.base / "backups"
        self.ledger = self.base / "ledger"
        for folder in (self.data, self.state, self.backups):
            folder.mkdir(mode=0o700)
        Storage(Settings(data_root=str(self.data), max_pages=40)).close()
        (self.state / "config").mkdir()
        (self.state / "config" / "servers.json").write_text('{"servers": {}}\n')
        (self.state / "bench" / "cache").mkdir(parents=True)
        (self.state / "bench" / "cache" / "c.bin").write_bytes(b"cache")
        for tree in lg.TREES:                                      # the mount points, empty
            (self.state / tree).mkdir(parents=True)
        for folder in (self.ledger, self.ledger / "gpu-ledger", self.ledger / "bench", self.ledger / "bench" / "runs",
                       self.ledger / "gpu-ledger" / "volumes", self.ledger / "gpu-ledger" / "worker-logs" / "a1",
                       self.ledger / "bench" / "runs" / "r1" / "work"):
            folder.mkdir(parents=True, mode=0o700, exist_ok=True)
        self.files = {"gpu-ledger/spend.jsonl": b'{"cents":"1.00"}\n',
                      "gpu-ledger/volumes/preset-a.json": b'{"volume_id":"v1"}\n',
                      "gpu-ledger/worker-logs/a1/session.json": b"{}\n",
                      "bench/runs/spend.jsonl": b'{"cents":"2.00"}\n',
                      "bench/runs/r1/state.json": b"{}\n"}
        for rel, body in self.files.items():
            (self.ledger / rel).write_bytes(body)
        (self.ledger / "receipt").write_text("made=new\nfingerprint=%s\n" % ("0" * 64))
        (self.ledger / "moved-from-volume.sha256").write_text("")
        (self.ledger / "cleaning").write_text("fingerprint=x\n")

    def backup(self, ledger=True):
        return ab.backup(str(self.data), str(self.state), str(self.backups), WHERE, ledger=str(self.ledger) if ledger
                         else None)

    def listed(self, name):
        doc, sha, files, folders = ab.read_backup(self.backups / name)
        return doc, sha, files, folders

    def mdf(self, *argv):
        from markdown_for_llms.cli import main
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def restore_id(self, name):
        return "%s:%s" % (name, hashlib.sha256((self.backups / name / "manifest.json").read_bytes()).hexdigest())


class RulesTests(Base):
    def test_the_rules_of_the_state_and_of_the_folder(self):
        for path, kind, rule, before, of_ledger in (
                ("config", "dir", "take", "take", "apart"), ("gpu-ledger", "dir", "apart", "take", "take"),
                ("bench", "dir", "enter", "enter", "enter"), ("bench/runs", "dir", "apart", "take", "take"),
                ("bench/cache", "dir", None, None, "apart"), ("receipt", "file", None, None, "apart"),
                ("moved-from-volume.sha256", "file", None, None, "apart"), ("cleaning", "file", None, None, "apart")):
            with self.subTest(path=path):
                self.assertEqual((ab.state_rule(path, kind), ab.state_rule_before(path, kind),
                                  ab.ledger_rule(path, kind)), (rule, before, of_ledger))


class BackupTests(Base):
    def test_the_ledgers_from_the_folder_at_their_paths_of_before(self):
        # the copy that make ledger-move leaves in the volume (decision 2c) is the volume's business: not taken
        (self.state / "gpu-ledger" / "spend.jsonl").write_bytes(b"the copy of before\n")
        shutil.rmtree(self.state / "gpu-ledger")
        (self.state / "gpu-ledger").mkdir()
        name = self.backup()
        doc, sha, files, folders = self.listed(name)
        self.assertEqual(sorted(rel for (v, rel) in files if v == "state"),
                         sorted(["config/servers.json"] + ["%s" % rel for rel in self.files]))
        for rel, body in self.files.items():
            self.assertEqual(files[("state", rel)]["sha256"], hashlib.sha256(body).hexdigest())
        self.assertIn(("state", "bench/runs/r1/work"), folders)              # the empty folders too
        names = {f["path"] for f in doc["files"]}
        for left in ("receipt", "moved-from-volume.sha256", "cleaning", "bench/cache/c.bin"):
            self.assertNotIn(left, names)
        self.assertEqual(sorted(e["path"] for e in doc["excluded"] if e["volume"] == "state"), ["bench/cache"])
        # SHA256SUMS: the formula of C.3 gives the fingerprint of the folder (ledger.py)
        rows = {rel: (hashlib.sha256(body).hexdigest(), len(body)) for rel, body in self.files.items()}
        self.assertEqual(ab.ledger_summary(files), ["ledger_files=5", "ledger_fingerprint=%s" % lg.fingerprint(rows)])

    def test_the_copy_in_the_volume_is_not_taken(self):
        (self.state / "gpu-ledger" / "spend.jsonl").write_bytes(b"the copy of before\n")
        name = self.backup()
        files = self.listed(name)[2]
        self.assertEqual(len(ab.ledger_files(files)), 5)
        self.assertEqual(files[("state", "gpu-ledger/spend.jsonl")]["sha256"],
                         hashlib.sha256(self.files["gpu-ledger/spend.jsonl"]).hexdigest())

    def test_the_mount_points_in_the_volumes_of_a_restore(self):
        """Empty, they are not counted (the volumes are empty, `make up` made them); a file in one is: the restore
        stops before writing; after it the volume holds exactly the backup, the ledgers apart."""
        name = self.backup()
        rid = self.restore_id(name)
        for top in (self.data, self.state):
            shutil.rmtree(top)
            top.mkdir(mode=0o700)
        for tree in lg.TREES:
            (self.state / tree).mkdir(parents=True)
        (self.state / "gpu-ledger" / "spend.jsonl").write_text("left\n")
        with self.assertRaisesRegex(ab.BackupError, "the volumes are not empty"):
            ab.restore(self.backups / name, self.data, self.state, rid, "data,state")
        (self.state / "gpu-ledger" / "spend.jsonl").unlink()
        self.assertEqual(ab.inspect("state", self.state), ["entries=0"])
        self.assertIn("the spend ledgers: 5 files, for the ledger folder of the host",
                      ab.restore(self.backups / name, self.data, self.state, rid, "data,state"))
        self.assertEqual(sorted(str(p.relative_to(self.state)) for p in self.state.rglob("*") if p.is_file()),
                         ["config/servers.json"])
        self.assertEqual(list((self.state / "gpu-ledger").iterdir()), [])

    def test_without_the_folder_as_before(self):
        """A checkout of before `make ledger-move`: the ledgers from the volume, with their paths."""
        (self.state / "gpu-ledger" / "spend.jsonl").write_bytes(b"in the volume\n")
        name = self.backup(ledger=False)
        files = self.listed(name)[2]
        self.assertEqual(sorted(ab.ledger_files(files)), ["gpu-ledger/spend.jsonl"])

    def test_the_command_line(self):
        code, out, err = self.mdf("backup", "--to", str(self.backups), "--data", str(self.data), "--state",
                                  str(self.state), "--origin-daemon", "unknown", "--origin-context", "unknown",
                                  "--origin-project", "unknown", "--ledger", str(self.ledger))
        self.assertEqual((code, err), (0, ""))
        name = out.strip().split("=", 1)[1]
        code, out, err = self.mdf("restore", "--from", str(self.backups / name), "--check")
        self.assertEqual((code, err), (0, ""))
        values = dict(line.split("=", 1) for line in out.splitlines())
        self.assertEqual(values["ledger_files"], "5")
        self.assertNotIn("ledger", values)                                   # no folder named, no comparison
        code, out, err = self.mdf("restore", "--from", str(self.backups / name), "--check", "--ledger",
                                  str(self.ledger))
        self.assertEqual((code, err), (0, ""))
        self.assertIn("ledger=same", out.splitlines())


class CompareTests(Base):
    def setUp(self):
        super().setUp()
        self.files_of = self.listed(self.backup())[2]

    def compare(self):
        return ab.compare_ledger(self.files_of, str(self.ledger))

    def test_same_extends_differs(self):
        self.assertEqual(self.compare(), ["ledger=same"])
        # the folder has files the backup does not have: still the same
        (self.ledger / "bench" / "runs" / "r2.json").write_text("{}\n")
        self.assertEqual(self.compare(), ["ledger=same"])
        # more lines in a spend file, the backup its first bytes: extends
        with open(self.ledger / "gpu-ledger" / "spend.jsonl", "ab") as f:
            f.write(b'{"cents":"3.00"}\n')
        self.assertEqual(self.compare(), ["ledger=extends"])
        # a spend file shorter, or changed in its first bytes: differs
        (self.ledger / "bench" / "runs" / "spend.jsonl").write_bytes(b'{"cents":"9.00"}\n{"more":1}\n')
        self.assertEqual(self.compare(), ["ledger=differs", "ledger_differs=bench/runs/spend.jsonl"])

    def test_a_missing_file_and_the_receipt_of_a_volume_differ(self):
        """E15: `volumes/<preset>.json` is not a spend file: a receipt that changed differs, it never extends."""
        (self.ledger / "gpu-ledger" / "volumes" / "preset-a.json").write_bytes(b'{"volume_id":"v1"}\n{"x":1}\n')
        (self.ledger / "gpu-ledger" / "worker-logs" / "a1" / "session.json").unlink()
        self.assertEqual(self.compare(), ["ledger=differs", "ledger_differs=gpu-ledger/volumes/preset-a.json",
                                          "ledger_differs=gpu-ledger/worker-logs/a1/session.json"])


class LedgerIntoTests(Base):
    def test_into_the_sibling_of_a_new_folder(self):
        os.umask(0o022)                                     # main() sets 077; the function alone keeps the modes too
        (self.ledger / "bench" / "runs" / "spend.jsonl").unlink()
        shutil.rmtree(self.ledger / "bench" / "runs" / "r1")
        name = self.backup()                                # bench/runs/ empty in the backup
        into = self.base / ".ledger2.restore-partial"
        into.mkdir(mode=0o700)
        (into / "operation").write_text("kind=restore\n")   # what the host writes there: kept
        lines = ab.restore_ledger_into(str(self.backups / name), str(into), self.restore_id(name))
        rows = {rel: (hashlib.sha256(body).hexdigest(), len(body)) for rel, body in self.files.items()
                if rel.startswith("gpu-ledger/")}
        self.assertEqual(lines, ["files=3", "fingerprint=%s" % lg.fingerprint(rows)])
        self.assertTrue((into / "bench" / "runs").is_dir())                  # E9: always
        for path in [into] + list(into.rglob("*")):
            mode = stat.S_IMODE(path.lstat().st_mode)
            if path.name == "operation":
                continue
            self.assertEqual(mode, 0o700 if path.is_dir() else 0o600, path)
        receipt = dict(line.split("=", 1) for line in (into / "receipt").read_text().splitlines())
        self.assertEqual((receipt["made"], receipt["from"], receipt["files"], receipt["fingerprint"]),
                         ("restored", self.restore_id(name), "3", lg.fingerprint(rows)))
        # the fingerprint of the receipt is the one of SHA256SUMS by the formula of C.3
        sums = sorted((line for line in (self.backups / name / "SHA256SUMS").read_text().splitlines()
                       if line.split("  ", 1)[1].startswith(("state/gpu-ledger/", "state/bench/runs/"))),
                      key=lambda line: line.split("  ", 1)[1].encode())
        self.assertEqual(hashlib.sha256(("\n".join(sums) + "\n").encode()).hexdigest(), receipt["fingerprint"])

    def test_another_backup_or_a_bad_identifier_is_refused(self):
        name = self.backup()
        into = self.base / ".ledger2.restore-partial"
        into.mkdir(mode=0o700)
        for rid in ("bad", "%s:%s" % (name, "0" * 64)):
            with self.subTest(rid=rid), self.assertRaises(ab.BackupError):
                ab.restore_ledger_into(str(self.backups / name), str(into), rid)
        self.assertEqual(os.listdir(into), [])


if __name__ == "__main__":
    unittest.main()
