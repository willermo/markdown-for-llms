"""Backup and restore of the archive and of the state (MFL053, App. E of plan r2 with F1 and F2), on the Python side:
`markdown_for_llms/archive_backup.py`, which the one-off containers of the profile `admin` run. The host side (the
receipt, the order of the steps, `make clean-archive`) is in tests/unit/test_daemon_receipt.py.

What must hold:
- a backup is a folder of plain files (`data/`, `state/`, `manifest.json`, `SHA256SUMS` in the format of
  `sha256sum -c`), files 0600 and folders 0700, written as `<name>.partial` and renamed when verified;
- it takes the archive (sources, results, attempts, identity, the database through the backup API of SQLite) and of
  the state config/, gpu-ledger/ and bench/runs/, never bench/cache/ nor the downloads; it needs no settings;
- an altered backup, a link, a name outside the trees a backup takes are refused before anything is written;
- the restore writes into empty volumes only, under `restore.pending`, the identity of the archive last; a crash at
  any point (F2: W1 a marker half-written, W2 the marker there, W3 the marker gone and the receipt not yet written)
  is resumed by the same backup, and refused for another one; `Storage` refuses an archive with the marker;
- the restore identifier is `<name>:<sha256 of manifest.json>` for both kinds of backup (F1).

MFL067 B: the spend ledgers (gpu-ledger/, bench/runs/) are a folder of the host. Without that folder (the backups here,
`mdf backup` without `--ledger`) a backup takes them from the state volume, as before; a restore never writes them into
the volume, and says how many it leaves to the ledger folder (tests/unit/test_archive_backup.py: `--ledger`,
`--check --ledger`, `--ledger-into`).
"""
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat
import tempfile
import unittest
from unittest import mock

from markdown_for_llms import archive_backup as ab
from markdown_for_llms.settings import Settings
from markdown_for_llms.storage import RESTORING, Storage, StorageError

DAEMON = "e4219d02-cfc1-4578-9661-66ac27948cef"
LEDGERS3 = "; the spend ledgers: 3 files, for the ledger folder of the host"     # MFL067 B
WHERE = {"daemon": DAEMON, "context": "rootless", "project": "mycheckout"}


class Crash(BaseException):
    """A stop of the container in the middle of a step (the restore catches nothing)."""


def modes(top):
    return {str(p.relative_to(top)): stat.S_IMODE(p.lstat().st_mode) for p in top.rglob("*")}


class Base(unittest.TestCase):
    def setUp(self):
        self.addCleanup(os.umask, os.umask(0o077))          # the umask of the container; the next tests keep theirs
        self.base = Path(tempfile.mkdtemp(prefix="mdf-backup-"))
        self.addCleanup(shutil.rmtree, self.base, True)
        self.data, self.state, self.backups = self.base / "data", self.base / "state", self.base / "my backups"
        for folder in (self.data, self.state, self.backups):
            folder.mkdir(mode=0o700)
        self.settings = Settings(data_root=str(self.data), max_pages=40)
        Storage(self.settings).close()
        (self.data / "sources" / "a.pdf").write_bytes(b"%PDF-1.4 synthetic")
        (self.data / "results" / "r1" / "assets").mkdir(parents=True)
        (self.data / "results" / "r1" / "document.md").write_text("# A synthetic document\n")
        (self.data / "results" / "r1" / "assets" / "f.png").write_bytes(b"\x89PNG synthetic")
        (self.data / "downloads" / "z.zip").write_bytes(b"zip")
        config = self.state / "config"
        config.mkdir(mode=0o700)
        (config / "servers.json").write_text('{"default": "x", "servers": {}}\n')
        logs = self.state / "gpu-ledger" / "worker-logs" / "a"
        logs.mkdir(parents=True)
        (self.state / "gpu-ledger" / "spend.jsonl").write_text('{"cents": "1.00"}\n')
        (logs / "2026-12-01T10:00:00Z.log").write_text("log\n")            # `:` in a name of the ledger
        (self.state / "bench" / "cache").mkdir(parents=True)
        (self.state / "bench" / "cache" / "c.bin").write_bytes(b"cache")
        (self.state / "bench" / "runs").mkdir()
        (self.state / "bench" / "runs" / "r.json").write_text("{}\n")
        self.identity = json.loads((self.data / "identity.json").read_text())

    def backup(self, now=None):
        return ab.backup(self.data, self.state, self.backups, WHERE, now=now)

    def fresh(self):
        """The volumes of a restore: the archive and the state of before moved away, two empty folders at their
        paths (the identity of an archive holds its path, /data in the containers)."""
        self.data.rename(self.base / "data-before")
        self.state.rename(self.base / "state-before")
        self.data.mkdir(mode=0o700)
        self.state.mkdir(mode=0o700)

    def restore_id(self, name):
        sha = hashlib.sha256((self.backups / name / "manifest.json").read_bytes()).hexdigest()
        return "%s:%s" % (name, sha)

    def files(self, top):
        return sorted(str(p.relative_to(top)) for p in top.rglob("*") if p.is_file())


class BackupTests(Base):
    def test_a_backup_is_a_folder_of_plain_files_sha256sum_can_check(self):
        name = self.backup(datetime(2026, 12, 20, 15, 0, 0, tzinfo=timezone.utc))
        self.assertEqual(name, "20261220T150000Z-%s" % self.identity["id"])
        self.assertRegex(name, ab.NAME_RE)
        self.assertEqual(os.listdir(self.backups), [name])                       # no .partial left
        top = self.backups / name
        self.assertEqual(sorted(os.listdir(top)), ["SHA256SUMS", "data", "manifest.json", "state"])
        for rel, mode in modes(top).items():
            self.assertEqual(mode, 0o700 if (top / rel).is_dir() else 0o600, rel)
        # SHA256SUMS: `<sha256>  <name>`, every file and the manifest, as `sha256sum -c` reads it
        listed = {}
        for line in (top / "SHA256SUMS").read_text().splitlines():
            digest, rel = re.fullmatch(r"([0-9a-f]{64})  (.+)", line).groups()
            listed[rel] = digest
        self.assertEqual(sorted(listed), [rel for rel in self.files(top) if rel != "SHA256SUMS"])
        for rel, digest in listed.items():
            self.assertEqual(hashlib.sha256((top / rel).read_bytes()).hexdigest(), digest, rel)
        manifest = json.loads((top / "manifest.json").read_text())
        self.assertEqual((manifest["format"], manifest["version"], manifest["name"], manifest["created"]),
                         ("mdf-backup", 1, name, "2026-12-20T15:00:00Z"))
        self.assertEqual(manifest["archive"], {"id": self.identity["id"], "config": self.identity["config"],
                                               "schema": manifest["archive"]["schema"]})
        self.assertEqual(manifest["origin"], WHERE)
        taken = sorted("%s/%s" % (f["volume"], f["path"]) for f in manifest["files"])
        self.assertEqual(taken, sorted([
            "data/archive.sqlite3", "data/identity.json", "data/sources/a.pdf", "data/results/r1/document.md",
            "data/results/r1/assets/f.png", "state/config/servers.json", "state/gpu-ledger/spend.jsonl",
            "state/gpu-ledger/worker-logs/a/2026-12-01T10:00:00Z.log", "state/bench/runs/r.json"]))
        excluded = sorted("%s/%s" % (f["volume"], f["path"]) for f in manifest["excluded"])
        self.assertIn("data/downloads", excluded)
        self.assertIn("state/bench/cache", excluded)
        self.assertNotIn("state/bench/runs", excluded)
        # the database: a copy SQLite reads, in the rollback journal, nothing of a WAL next to it
        with sqlite3.connect(top / "data" / "archive.sqlite3") as conn:
            self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(conn.execute("PRAGMA journal_mode").fetchone()[0], "delete")
            self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], manifest["archive"]["schema"])
        self.assertEqual(sorted(os.listdir(top / "data")), ["archive.sqlite3", "attempts", "identity.json", "results",
                                                            "sources"])

    def test_no_setting_is_needed_and_the_origin_is_recorded_in_its_grammar(self):
        """E5: `make clean` removes the settings of the last start; the archive of 40 pages is backed up with none."""
        where = ab.origin("not a daemon\nid", "ctx;rm", "Upper")
        self.assertEqual(where, {"daemon": "unknown", "context": "unknown", "project": "unknown"})
        name = ab.backup(self.data, self.state, self.backups, where)
        manifest = json.loads((self.backups / name / "manifest.json").read_text())
        self.assertEqual(manifest["archive"]["config"], self.settings.identity())
        self.assertEqual(manifest["origin"], where)

    def test_what_stops_a_backup(self):
        # a running product holds configuration.lock shared
        storage = Storage(self.settings)
        try:
            with self.assertRaises(ab.BackupError) as raised:
                self.backup()
            self.assertIn("the product is running", str(raised.exception))
        finally:
            storage.close()
        # a restore not finished
        (self.data / "restore.pending").write_text("{}")
        with self.assertRaises(ab.BackupError) as raised:
            self.backup()
        self.assertEqual(str(raised.exception), RESTORING)
        (self.data / "restore.pending").unlink()
        # no archive yet
        empty = self.base / "empty"
        empty.mkdir(mode=0o700)
        with self.assertRaises(ab.BackupError) as raised:
            ab.backup(empty, self.state, self.backups, WHERE)
        self.assertIn("holds no archive", str(raised.exception))
        self.assertEqual(os.listdir(self.backups), [])
        # a link in what a backup takes: stopped, and the folder left is a .partial
        (self.data / "results" / "r1" / "link").symlink_to("/etc/passwd")
        with self.assertRaises(ab.BackupError) as raised:
            self.backup()
        self.assertIn("results/r1/link", str(raised.exception))
        self.assertTrue(all(n.endswith(".partial") for n in os.listdir(self.backups)), os.listdir(self.backups))

    def test_a_folder_of_the_backups_writable_by_others_is_refused(self):
        self.backups.chmod(0o777)
        with self.assertRaises(ab.BackupError) as raised:
            self.backup()
        self.assertIn("writable by group or others", str(raised.exception))
        self.assertEqual(os.listdir(self.backups), [])


class ReadBackupTests(Base):
    def setUp(self):
        super().setUp()
        self.name = self.backup()
        self.top = self.backups / self.name

    def refused(self, part):
        with self.assertRaises(ab.BackupError) as raised:
            ab.read_backup(self.top)
        self.assertIn(part, str(raised.exception))

    def test_a_complete_backup_is_read_and_summarised(self):
        doc, sha, files, folders = ab.read_backup(self.top)
        self.assertEqual(sha, hashlib.sha256((self.top / "manifest.json").read_bytes()).hexdigest())
        lines = ab.summary(doc, sha)
        self.assertEqual(lines[:3], ["restore=%s:%s" % (self.name, sha), "confirm=%s" % self.identity["id"],
                                     "archive=%s" % self.identity["id"]])
        self.assertRegex("restore=%s:%s" % (self.name, sha), r"^restore=" + ab.RESTORE_ID_RE.pattern)
        self.assertIn("origin_daemon=%s" % DAEMON, lines)
        self.assertIn("state_files=4", lines)
        self.assertIn("data_files=5", lines)

    def test_an_altered_file_an_extra_file_or_a_link_is_refused(self):
        target = self.top / "data" / "sources" / "a.pdf"
        good = target.read_bytes()
        target.write_bytes(good.replace(b"synthetic", b"Synthetic"))
        self.refused("differs from its hash")
        target.write_bytes(good)
        (self.top / "state" / "config" / "extra.pem").write_text("x")
        self.refused("not listed: state/config/extra.pem")
        (self.top / "state" / "config" / "extra.pem").unlink()
        (self.top / "data" / "sources" / "b.pdf").symlink_to("a.pdf")
        self.refused("not a regular file or a folder")
        (self.top / "data" / "sources" / "b.pdf").unlink()
        (self.top / "notes.txt").write_text("x")
        self.refused("is not a backup")
        (self.top / "notes.txt").unlink()
        ab.read_backup(self.top)

    def craft(self, change):
        doc = json.loads((self.top / "manifest.json").read_text())
        change(doc)
        body = ab._dumps(doc)
        (self.top / "manifest.json").write_bytes(body)
        sums = [line for line in (self.top / "SHA256SUMS").read_text().splitlines() if not line.endswith("manifest.json")]
        sums.append("%s  manifest.json" % hashlib.sha256(body).hexdigest())
        (self.top / "SHA256SUMS").write_text("\n".join(sums) + "\n")

    def test_a_manifest_that_names_a_path_outside_what_a_backup_takes_is_refused(self):
        original = (self.top / "manifest.json").read_bytes(), (self.top / "SHA256SUMS").read_bytes()
        for path, part in (("restore.pending", "outside what a backup takes"),
                           ("configuration.lock", "outside what a backup takes"),
                           ("operations/x", "outside what a backup takes"),
                           ("../etc/passwd", "an unsafe name"), ("/etc/passwd", "an unsafe name"),
                           ("sources/../../x", "an unsafe name"), ("sources/.mdf-restore.tmp", "an unsafe name"),
                           ("sources/a\\b", "an unsafe name")):
            with self.subTest(path=path):
                self.craft(lambda doc: doc["files"].append({"volume": "data", "path": path, "bytes": 1,
                                                            "sha256": "0" * 64, "mode": "0600"}))
                self.refused(part)
                (self.top / "manifest.json").write_bytes(original[0])
                (self.top / "SHA256SUMS").write_bytes(original[1])
        self.craft(lambda doc: doc["archive"].update(id="0" * 32))
        self.refused("differs from its name")

    def test_the_sums_must_hold_exactly_the_files(self):
        lines = (self.top / "SHA256SUMS").read_text().splitlines()
        (self.top / "SHA256SUMS").write_text("\n".join(lines[1:]) + "\n")
        self.refused("SHA256SUMS does not hold exactly")


class RestoreTests(Base):
    def setUp(self):
        super().setUp()
        self.name = self.backup()
        self.rid = self.restore_id(self.name)
        self.fresh()

    def restore(self, rid=None, empty="data,state"):
        return ab.restore(self.backups / self.name, self.data, self.state, rid or self.rid, empty)

    def test_into_empty_volumes_then_the_archive_opens(self):
        self.assertEqual(self.restore(), "state: 1 files verified and written; data: 5 files" + LEDGERS3)
        self.assertFalse((self.data / "restore.pending").exists())
        self.assertEqual(self.files(self.data), sorted(["archive.sqlite3", "identity.json", "sources/a.pdf",
                                                        "results/r1/document.md", "results/r1/assets/f.png"]))
        # MFL067 B: the spend ledgers of the backup are not written into the state volume
        self.assertEqual(self.files(self.state), ["config/servers.json"])
        self.assertFalse((self.state / "gpu-ledger").exists())
        for top in (self.data, self.state):
            for rel, mode in modes(top).items():
                self.assertEqual(mode, 0o700 if (top / rel).is_dir() else 0o600, rel)
        self.assertEqual((self.data / "sources" / "a.pdf").read_bytes(), b"%PDF-1.4 synthetic")
        self.assertEqual(json.loads((self.data / "identity.json").read_text()), self.identity)
        Storage(self.settings).close()                                         # the same settings open it
        self.assertEqual(ab.inspect("data", self.data)[1:],
                         ["pending=none", "confirm=none", "found_empty=none", "archive=%s" % self.identity["id"]])

    def test_volumes_that_are_not_empty_or_another_backup_are_refused_before_any_write(self):
        (self.state / "left.txt").write_text("x")
        with self.assertRaises(ab.BackupError) as raised:
            self.restore()
        self.assertIn("not empty and hold no marker", str(raised.exception))
        self.assertEqual(os.listdir(self.data), [])
        (self.state / "left.txt").unlink()
        for rid, part in (("x", "is not the identifier of a restore"),
                          ("%s:%s" % (self.name, "0" * 64), "is not the one of the receipt"),
                          (self.rid + "\n", "is not the identifier of a restore")):
            with self.subTest(rid=rid), self.assertRaises(ab.BackupError) as raised:
                self.restore(rid)
            self.assertIn(part, str(raised.exception))
        for empty in ("", "data,data", "archive"):
            with self.subTest(empty=empty), self.assertRaises(ab.BackupError):
                self.restore(empty=empty)
        self.assertEqual((os.listdir(self.data), os.listdir(self.state)), ([], []))

    def crash_at(self, rel):
        real = ab._copy

        def copy(src_fd, src_rel, dst_fd, dst_rel, replace=False):
            if src_rel == rel:
                raise Crash(rel)
            return real(src_fd, src_rel, dst_fd, dst_rel, replace)
        return mock.patch.object(ab, "_copy", copy)

    def test_w1_a_marker_half_written_is_dropped_and_the_restore_starts(self):
        (self.data / ab.TEMPORARY).write_text('{"sha256": "')
        self.assertEqual(ab.inspect("data", self.data)[:2], ["entries=0", "pending=none"])
        self.assertTrue(self.restore().endswith("verified and written; data: 5 files" + LEDGERS3))
        self.assertFalse((self.data / ab.TEMPORARY).exists())

    def test_w2_a_crash_before_and_after_the_identity_is_resumed_by_the_same_backup(self):
        for where in ("data/identity.json", None):
            with self.subTest(crash="before " + where if where else "after the identity, before the marker goes"):
                if where:
                    patch = self.crash_at(where)
                else:
                    patch = mock.patch.object(ab, "_verify", side_effect=Crash("verify"))
                with patch, self.assertRaises(Crash):
                    self.restore()
                pending = json.loads((self.data / "restore.pending").read_text())
                self.assertEqual(pending, {"sha256": self.rid.split(":")[1], "backup": self.name,
                                           "confirm": self.identity["id"], "found_empty": ["data", "state"]})
                self.assertEqual((self.data / "identity.json").exists(), where is None)
                # every opening stops, with the way out
                with self.assertRaises(StorageError) as raised:
                    Storage(self.settings)
                self.assertEqual(str(raised.exception), RESTORING)
                lines = ab.inspect("data", self.data)
                self.assertEqual(lines[1:4], ["pending=%s" % self.rid, "confirm=%s" % self.identity["id"],
                                              "found_empty=data,state"])
                self.assertEqual(lines[4], "archive=%s" % (self.identity["id"] if where is None else "none"))
                # another backup is refused while the marker is there
                other = ab.backup_folders(self.base / "state-before", self.backups, WHERE)
                with self.assertRaises(ab.BackupError) as raised:
                    ab.restore(self.backups / other, self.data, self.state, self.restore_id(other), "data,state")
                self.assertIn("restore.pending names another backup", str(raised.exception))
                shutil.rmtree(self.backups / other)
                # the same one resumes: every file written again, verified, the marker last
                self.assertEqual(self.restore(), "state: 1 files verified and written; data: 5 files" + LEDGERS3)
                self.assertFalse((self.data / "restore.pending").exists())
                Storage(self.settings).close()
                for top in (self.data, self.state):
                    shutil.rmtree(top)
                    top.mkdir(mode=0o700)

    def test_w3_the_marker_gone_the_receipt_not_yet_written_is_verified_only(self):
        self.restore()
        before = {rel: (self.data / rel).stat().st_mtime_ns for rel in self.files(self.data)}
        self.assertEqual(self.restore(), "state: 1 files verified (the restore had already been written); data: 5 files"
                         + LEDGERS3)
        self.assertEqual({rel: (self.data / rel).stat().st_mtime_ns for rel in self.files(self.data)}, before)
        (self.data / "sources" / "a.pdf").write_bytes(b"changed")
        with self.assertRaises(ab.BackupError):
            self.restore()

    def test_a_backup_changed_after_the_receipt_was_written_is_refused(self):
        manifest = self.backups / self.name / "manifest.json"
        manifest.write_bytes(manifest.read_bytes() + b" ")
        with self.assertRaises(ab.BackupError):
            self.restore()
        self.assertEqual((os.listdir(self.data), os.listdir(self.state)), ([], []))


class StateAloneTests(Base):
    """E.5 and F1: the state folder of before (MFL060) backed up alone, then restored into two empty volumes; the
    data volume stays empty for the first start, which creates the archive."""

    def setUp(self):
        super().setUp()
        self.before = self.base / "state of before"
        config = self.before / "config"
        config.mkdir(parents=True, mode=0o700)
        (config / "servers.json").write_text('{"default": "x", "servers": {}}\n')
        (config / "servers.json.before-x").write_text("{}\n")
        (config / "ca.pem").write_text("-----BEGIN CERTIFICATE-----\nsynthetic\n-----END CERTIFICATE-----\n")
        (self.before / "docker-daemon").write_text("id=%s\n" % DAEMON)
        (self.before / "mfl058" / "inputs").mkdir(parents=True)
        (self.before / "mfl058" / "inputs" / "x.png").write_bytes(b"png")
        (self.before / "gpu-ledger" / "volumes").mkdir(parents=True)
        (self.before / "gpu-ledger" / "spend.jsonl").write_text("1\n2\n3\n")
        (self.before / "gpu-ledger" / "volumes" / "v.json").write_text("{}\n")

    def test_the_state_alone_backed_up_restored_resumed(self):
        name = ab.backup_folders(self.before, self.backups, WHERE)
        self.assertRegex(name, r"^[0-9]{8}T[0-9]{6}Z-state-[0-9a-f]{8}$")
        doc, sha, files, _ = ab.read_backup(self.backups / name)
        self.assertIsNone(doc["archive"])
        self.assertEqual(sorted(rel for _, rel in files), ["config/ca.pem", "config/servers.json",
                                                            "gpu-ledger/spend.jsonl", "gpu-ledger/volumes/v.json"])
        self.assertEqual(sorted(f["path"] for f in doc["excluded"]),
                         ["config/servers.json.before-x", "docker-daemon", "mfl058"])
        lines = ab.summary(doc, sha)
        self.assertEqual(lines[:3], ["restore=%s:%s" % (name, sha), "confirm=%s" % name[-8:], "archive=none"])
        self.assertIn("data_files=0", lines)
        rid = "%s:%s" % (name, sha)
        self.assertTrue(ab.RESTORE_ID_RE.match(rid))
        self.fresh()
        # a crash in the middle of the state: the marker holds the 8 hex digits as the confirmation
        real = ab._copy
        calls = []

        def copy(*args, **kw):
            calls.append(args[1])
            if len(calls) == 2:
                raise Crash()
            return real(*args, **kw)
        with mock.patch.object(ab, "_copy", copy), self.assertRaises(Crash):
            ab.restore(self.backups / name, self.data, self.state, rid, "data,state")
        self.assertEqual(ab.inspect("data", self.data)[1:],
                         ["pending=%s" % rid, "confirm=%s" % name[-8:], "found_empty=data,state", "archive=none"])
        self.assertEqual(ab.restore(self.backups / name, self.data, self.state, rid, "data,state"),
                         "state: 2 files verified and written; data: none (a new archive at the first start); "
                         "the spend ledgers: 2 files, for the ledger folder of the host")
        self.assertEqual(os.listdir(self.data), [])
        self.assertEqual(ab.inspect("data", self.data), ["entries=0", "pending=none", "confirm=none",
                                                         "found_empty=none", "archive=none"])
        self.assertEqual(ab.inspect("state", self.state), ["entries=1"])
        self.assertFalse((self.state / "gpu-ledger").exists())          # MFL067 B: they go to the ledger folder
        into = self.base / ".ledger.restore-partial"
        into.mkdir(mode=0o700)
        self.assertEqual(ab.restore_ledger_into(self.backups / name, str(into), rid)[0], "files=2")
        self.assertEqual((into / "gpu-ledger" / "spend.jsonl").read_text(), "1\n2\n3\n")
        Storage(self.settings).close()                                         # the first start creates the archive

    def test_a_link_in_the_folder_of_before_stops_also_when_it_would_be_left_out(self):
        """An entry the backup looks at that is a link stops, taken or not; a folder left out is not looked into."""
        (self.before / "mfl058" / "link").symlink_to("/etc/passwd")
        ab.backup_folders(self.before, self.backups, WHERE)
        for where in ("old-link", "config/servers.json.before-y"):
            with self.subTest(where=where):
                (self.before / where).symlink_to("/etc/passwd")
                with self.assertRaises(ab.BackupError) as raised:
                    ab.backup_folders(self.before, self.backups, WHERE)
                self.assertIn(where, str(raised.exception))
                (self.before / where).unlink()


class CommandLineTests(Base):
    """`mdf backup`, `mdf restore` as the recipes run them: text lines, exit 0, 1 for a stop, 2 for usage."""

    def mdf(self, *argv):
        from markdown_for_llms.cli import main
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_backup_check_restore_inspect(self):
        code, out, err = self.mdf("backup", "--to", str(self.backups), "--data", str(self.data), "--state",
                                  str(self.state), "--origin-daemon", DAEMON, "--origin-context", "rootless",
                                  "--origin-project", "mycheckout")
        self.assertEqual((code, err), (0, ""))
        name = re.fullmatch(r"name=(\S+)\n", out).group(1)
        code, out, err = self.mdf("restore", "--from", str(self.backups / name), "--check")
        self.assertEqual((code, err), (0, ""))
        values = dict(line.split("=", 1) for line in out.splitlines())
        self.assertEqual((values["restore"], values["confirm"], values["origin_project"]),
                         (self.restore_id(name), self.identity["id"], "mycheckout"))
        self.fresh()
        code, out, err = self.mdf("restore", "--from", str(self.backups / name), "--restore-id", values["restore"],
                                  "--found-empty", "data,state", "--data", str(self.data), "--state", str(self.state))
        self.assertEqual((code, out, err), (0, "state: 1 files verified and written; data: 5 files%s\n" % LEDGERS3, ""))
        code, out, _ = self.mdf("restore", "--inspect", "state", "--state", str(self.state))
        self.assertEqual((code, out), (0, "entries=1\n"))           # config/; bench/ empty is a mount point (MFL067 B)
        self.assertEqual(self.mdf("restore")[0], 2)
        code, out, err = self.mdf("restore", "--from", str(self.base / "absent"), "--check")
        self.assertEqual((code, out), (1, ""))
        self.assertTrue(err.startswith("restore: "), err)

    def test_the_umask_of_the_caller_comes_back(self):
        """The commands write with umask 077 and give the caller its own back: a process that runs more than one
        command (the tests) keeps the umask it had."""
        os.umask(0o022)
        code, _, _ = self.mdf("backup", "--to", str(self.backups), "--data", str(self.data), "--state",
                              str(self.state), "--origin-daemon", DAEMON, "--origin-context", "rootless",
                              "--origin-project", "mycheckout")
        self.assertEqual((code, os.umask(0o077)), (0, 0o022))
        os.umask(0o022)
        self.assertEqual((self.mdf("restore")[0], os.umask(0o077)), (2, 0o022))


if __name__ == "__main__":
    unittest.main()
