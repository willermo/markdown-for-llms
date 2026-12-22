"""Backup and restore of the archive and of the state of the product (MFL053, App. E of plan r2 with F1 and F2).

The archive (`/data`) and the state (`/state`) are the named volumes of the compose project (`<p>_mdf-data`,
`<p>_mdf-state`): they live in the DockerRootDir of their daemon, outside the backups of the host. These commands run
in one-off containers of the profile `admin` of compose.yaml (no network, no key, no socket), started by `make`
through scripts/env-preflight.sh (`backup_run`, `backup_folders_run`, `restore_run`, `clean_archive_run`), always
with the product stopped:

  mdf backup --to DIR                         a backup of the archive and of the state into DIR/<name>/
  mdf backup-folders --from-state DIR --to DIR   a backup of the state alone, from the folder of before (MFL060)
  mdf restore --from DIR --check              the backup verified, nothing written: `key=value` lines for the host
  mdf restore --from DIR --restore-id ID --found-empty VOLUMES   the restore into /data and /state
  mdf restore --inspect data|state            what a volume holds: `key=value` lines for the host

MFL067 B: the spend ledgers with a cap (`gpu-ledger/`, `bench/runs/`) are a folder of the host, bind-mounted on those
two paths of the state (ledger.py). A backup takes them from that folder (`mdf backup --ledger /ledger`, read-only)
with the same paths `state/gpu-ledger/...` and `state/bench/runs/...` and the same format; the two paths of the
volume are its mount points, `apart`. Without the folder (a checkout of before `make ledger-move`) they are taken from
the volume, as before. A restore never writes them into the volume: `mdf restore --check --ledger /ledger` compares
the backup with a folder that is there (`ledger=same|extends|differs`), and `mdf restore --ledger-into /ledger` writes
them into the sibling of a new folder (`make restore BACKUP=... LEDGER=new`). The empty mount points of the state
volume are not counted by `--inspect`, by the check of the empty volumes and by the verification; a file in them is.

A backup is a folder `<YYYYMMDDTHHMMSSZ>-<id of the archive>` (`...-state-<8 hex digits>` for the state alone) with
`data/`, `state/`, `manifest.json` and `SHA256SUMS` (the format of `sha256sum -c`, written last), files 0600 and
folders 0700. It is written as `<name>.partial` and renamed only when every file was read back and verified: a folder
without `.partial` is complete. Nothing rotates the backups.

The restore identifier (F1) is `<name>:<SHA-256 of manifest.json>`, one grammar for the two kinds of backup: the
receipt of the host holds it (`restoring=`) during a restore, and `restore.pending` in the archive volume. The
confirmation of `make clean-archive` after an interrupted restore is the identifier of the archive of the backup, or
the 8 hex digits of a backup of the state alone. Nothing here takes a path from a backup or from a marker: every name
is checked against closed grammars, and the files of a backup go only under the trees a backup takes.
"""
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import stat
import sys

from .files import directory, open_file, sync_directory
from .storage import RESTORING, SCHEMA, Storage, StorageError

FORMAT, VERSION = "mdf-backup", 1
NAME = r"[0-9]{8}T[0-9]{6}Z-(?:[0-9a-f]{32}|state-[0-9a-f]{8})"
NAME_RE = re.compile(NAME + r"\Z")
RESTORE_ID_RE = re.compile(r"(" + NAME + r"):([0-9a-f]{64})\Z")
ARCHIVE_ID_RE = re.compile(r"[0-9a-f]{32}\Z")
CONFIG_RE = re.compile(r"[0-9a-f]{64}\Z")
SHA_RE = re.compile(r"[0-9a-f]{64}\Z")
CREATED_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z\Z")
MODE_RE = re.compile(r"0[0-7]{3}\Z")
# what is shown of the origin recorded in a backup (a backup is a folder of the user, read as data): the grammar of
# the ID of a daemon of scripts/env-preflight.sh (`daemon_id_valid`), the characters it keeps of a context
DAEMON_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9:-]{0,127}\Z")
CONTEXT_RE = re.compile(r"[A-Za-z0-9_.:/@+-]{1,128}\Z")
PROJECT_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,127}\Z")

PENDING = "restore.pending"
MANIFEST, SUMS = "manifest.json", "SHA256SUMS"
VOLUMES = ("data", "state")
TEMPORARY = ".mdf-restore.tmp"          # the one temporary name of a restore, in the folder of the file it replaces
DATABASE, IDENTITY = "archive.sqlite3", "identity.json"
DATA_TREES = ("sources", "results", "attempts")
STATE_TREES = ("config", "gpu-ledger", "bench/runs")
# MFL067 B: the trees of the ledger folder of the host, and the folders of the state volume that are only their mount
# points (made empty by `admin-mounts`)
LEDGER_TREES = ("gpu-ledger", "bench/runs")
MOUNT_POINTS = ("gpu-ledger", "bench", "bench/runs")
CHUNK = 1 << 20
MAX_MANIFEST = 64 << 20


class BackupError(StorageError):
    """A backup or a restore that stops: nothing is half-done in silence, the message says what is left."""


# --- names and folders -----------------------------------------------------------------------------------------

def checked(rel):
    """A path of a file of a volume as the manifest and SHA256SUMS hold it: components separated by `/`, none empty,
    `.` or `..`, no control character and no backslash (SHA256SUMS would escape it), UTF-8, never the temporary name
    of a restore. A file of the gpu-ledger may hold `:`, which `files.relative` refuses: hence a rule of its own."""
    if (not isinstance(rel, str) or not rel or len(rel) > 4096 or rel.startswith("/")
            or any(ord(c) < 32 or ord(c) == 127 or c == "\\" for c in rel)
            or any(part in ("", ".", "..", TEMPORARY) for part in rel.split("/"))):
        raise BackupError("an unsafe name in a volume or a backup: %s" % ascii(rel)[:200])
    try:
        rel.encode("utf-8")
    except UnicodeEncodeError:
        raise BackupError("a name that is not UTF-8 in a volume or a backup: %s" % ascii(rel)[:200]) from None
    return rel


def _close(fd):
    try:
        os.close(fd)
    except OSError:
        pass


def _open_dir(root_fd, rel, create=False):
    """A descriptor of the folder `rel` under `root_fd` (`""`: a copy of it), each component opened without following a
    link; with `create`, the missing ones are made 0700."""
    fd = os.dup(root_fd)
    try:
        for part in (rel.split("/") if rel else ()):
            if create:
                try:
                    os.mkdir(part, 0o700, dir_fd=fd)
                except FileExistsError:
                    pass
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=fd)
            os.close(fd)
            fd = child
        return fd
    except FileNotFoundError:
        _close(fd)
        raise
    except OSError as exc:
        _close(fd)
        raise BackupError("%s: not a folder (a link, a file or a special file): %s" % (rel, exc.strerror)) from None
    except BaseException:
        _close(fd)
        raise


@contextmanager
def _root(path, writable=False):
    """The folder `path` of the container (a volume, the backups, a folder of before), opened without following a
    link: a folder of this user; with `writable`, also not writable by group and others."""
    try:
        with directory(path) as fd:
            info = os.fstat(fd)
            if info.st_uid != os.getuid():
                raise BackupError("%s is not a folder of this user (UID %d)" % (path, info.st_uid))
            if writable and info.st_mode & 0o022:
                raise BackupError("%s is writable by group or others" % path)
            yield fd
    except FileNotFoundError:
        raise BackupError("%s is not there" % path) from None
    except OSError as exc:
        if isinstance(exc, BackupError):
            raise
        raise BackupError("%s cannot be opened as a folder: %s" % (path, exc.strerror)) from None


def _kind(fd, name, rel, owner=True):
    """'dir' or 'file' for the entry `name` of the folder `fd`, never following a link; anything else (a link, a
    socket, a device) and, with `owner`, an entry of another user stop."""
    info = os.stat(name, dir_fd=fd, follow_symlinks=False)
    if stat.S_ISDIR(info.st_mode):
        kind = "dir"
    elif stat.S_ISREG(info.st_mode):
        kind = "file"
    else:
        raise BackupError("%s: not a regular file or a folder (a link or a special file)" % rel)
    if owner and info.st_uid != os.getuid():
        raise BackupError("%s belongs to another user (UID %d)" % (rel, info.st_uid))
    return kind


def _tree(root_fd, rel, files, folders):
    """The files and folders under the folder `rel` (itself not included), sorted, never following a link."""
    fd = _open_dir(root_fd, rel)
    try:
        for name in sorted(os.listdir(fd)):
            path = checked(rel + "/" + name if rel else name)
            if _kind(fd, name, path) == "dir":
                folders.append(path)
                _tree(root_fd, path, files, folders)
            else:
                files.append(path)
    finally:
        os.close(fd)


def _entries(root_fd, rel=""):
    fd = _open_dir(root_fd, rel)
    try:
        return sorted(os.listdir(fd))
    finally:
        os.close(fd)


def _exists(root_fd, rel):
    try:
        fd = _open_dir(root_fd, rel.rpartition("/")[0])
    except FileNotFoundError:
        return False
    try:
        os.stat(rel.rpartition("/")[2], dir_fd=fd, follow_symlinks=False)
        return True
    except FileNotFoundError:
        return False
    finally:
        os.close(fd)


def _select(root_fd, rule):
    """What a backup takes of a volume. `rule(path, kind)` answers 'take' (the file, or the folder with everything
    under it), 'enter' (a folder to look into), 'apart' (taken by the caller in its own way: the database) or None
    (left out, its name listed in the manifest). Returns (files, folders, excluded); an entry that is a link or a
    special file stops, also when it would be left out."""
    files, folders, excluded = [], [], []
    pending = [""]
    while pending:
        rel = pending.pop(0)
        fd = _open_dir(root_fd, rel)
        try:
            for name in sorted(os.listdir(fd)):
                path = checked(rel + "/" + name if rel else name)
                kind = _kind(fd, name, path, owner=False)
                answer = rule(path, kind)
                if answer is None:
                    excluded.append(path)
                    continue
                if answer == "apart":
                    continue
                _kind(fd, name, path)                            # what is taken, or looked into, is of this user
                if answer == "enter" and kind == "dir":
                    pending.append(path)
                elif answer == "take" and kind == "dir":
                    folders.append(path)
                    _tree(root_fd, path, files, folders)
                elif answer == "take":
                    files.append(path)
                else:
                    excluded.append(path)
        finally:
            os.close(fd)
    return files, folders, excluded


# --- files -----------------------------------------------------------------------------------------------------

def _read(root_fd, rel, sink=None):
    """(SHA-256, bytes, mode) of the regular file `rel` of this user, read without following a link."""
    parent = _open_dir(root_fd, rel.rpartition("/")[0])
    try:
        try:
            fd = os.open(rel.rpartition("/")[2], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                         dir_fd=parent)
        except OSError as exc:
            raise BackupError("%s cannot be read (a link, or not there): %s" % (rel, exc.strerror)) from None
    finally:
        os.close(parent)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise BackupError("%s: not a regular file" % rel)
        if info.st_uid != os.getuid():
            raise BackupError("%s belongs to another user (UID %d)" % (rel, info.st_uid))
        digest, size = hashlib.sha256(), 0
        while True:
            chunk = os.read(fd, CHUNK)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
            if sink is not None:
                sink(chunk)
        return digest.hexdigest(), size, stat.S_IMODE(info.st_mode)
    finally:
        os.close(fd)


def _write(root_fd, rel, source, replace=False):
    """Writes the file `rel` (0600, its folders made 0700) with what `source(sink)` gives, synced. Without `replace`
    the name must be new (a backup); with it the bytes go to a temporary name of the same folder, renamed over `rel`
    (a restore, which a resume writes again)."""
    folder, _, name = rel.rpartition("/")
    parent = _open_dir(root_fd, folder, create=True)
    try:
        target = TEMPORARY if replace else name
        flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC | (os.O_TRUNC if replace else os.O_EXCL)
        fd = os.open(target, flags, 0o600, dir_fd=parent)
        try:
            os.fchmod(fd, 0o600)

            def sink(chunk):
                view = memoryview(chunk)
                while view:
                    view = view[os.write(fd, view):]
            result = source(sink)
            os.fsync(fd)
        finally:
            os.close(fd)
        if replace:
            os.replace(TEMPORARY, name, src_dir_fd=parent, dst_dir_fd=parent)
        os.fsync(parent)
        return result
    finally:
        os.close(parent)


def _copy(src_fd, src_rel, dst_fd, dst_rel, replace=False):
    """Copies a file, then reads the copy back: (SHA-256, bytes, mode of the source); a copy that differs stops."""
    found = _write(dst_fd, dst_rel, lambda sink: _read(src_fd, src_rel, sink), replace)
    again = _read(dst_fd, dst_rel)
    if again[:2] != found[:2]:
        raise BackupError("%s: the copy read back differs from what was read" % dst_rel)
    return found


def _sync_folders(root_fd, folders):
    for rel in sorted(set(folders), key=lambda r: -r.count("/")):
        fd = _open_dir(root_fd, rel)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _bytes(root_fd, rel, limit):
    chunks = []
    total = [0]

    def sink(chunk):
        total[0] += len(chunk)
        if total[0] > limit:
            raise BackupError("%s is larger than %d bytes" % (rel, limit))
        chunks.append(chunk)
    _read(root_fd, rel, sink)
    return b"".join(chunks)


def _constant(_):
    raise ValueError("not a number of JSON")


def _json(data, what):
    try:
        return json.loads(data.decode("utf-8"), parse_constant=_constant)
    except (ValueError, UnicodeError, RecursionError):
        raise BackupError("%s is not valid JSON" % what) from None


def _dumps(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


# --- the archive opened by an administrator (E.2, E5) ----------------------------------------------------------

class Admin:
    """The archive opened without settings and without comparing identities: `make clean` removes the settings of the
    last start (`settings.env`), and a backup must still be possible. Its locks and its database are those of
    `Storage`, on the same files."""
    lock = Storage.lock
    connect = Storage.connect

    def __init__(self, root):
        self.root = Path(root)
        self.settings = None


def identity_of(data):
    value = _json(data, IDENTITY)
    if (not isinstance(value, dict) or not isinstance(value.get("id"), str) or not ARCHIVE_ID_RE.match(value["id"])
            or not isinstance(value.get("config"), str) or not value["config"]):
        raise BackupError("the identity of the archive (identity.json) is not one: no `id` of 32 hex digits or no "
                          "`config`")
    return value


@contextmanager
def open_admin(root):
    """E.2: the root of this user, not writable by others; an identity with `id` and `config`; no restore pending;
    `configuration.lock` exclusive without waiting (a service that runs holds it shared), then `admission.lock`;
    the space commitments left by a stop recovered, and none still recorded; a database of a schema this code knows.
    Yields (admin, identity, schema), the locks held."""
    root = Path(root)
    with _root(root, writable=True) as fd:
        if _exists(fd, PENDING):
            raise BackupError(RESTORING)
        if not _exists(fd, IDENTITY):
            raise BackupError("the archive volume holds no archive (no identity.json): there is nothing to back up "
                              "(the first `make up` creates the archive)")
        identity = identity_of(_bytes(fd, IDENTITY, 1 << 20))
        if not _exists(fd, DATABASE) or _kind(fd, DATABASE, DATABASE) != "file":
            raise BackupError("the archive has an identity and no database (archive.sqlite3): stopped, look at it")
    admin = Admin(root)
    with ExitStack() as stack:
        try:
            stack.enter_context(admin.lock("configuration.lock", blocking=False))
            stack.enter_context(admin.lock("admission.lock", blocking=False))
        except BlockingIOError:
            raise BackupError("the product is running: `make down` first") from None
        if (root / "operations").is_dir():
            from .capacity import recover
            recover(admin)
            if any((root / "operations").iterdir()):
                raise BackupError("an operation is still recorded in the archive: start and stop the product once "
                                  "(`make up`, then `make down`), then back it up")
        with admin.connect() as conn:
            schema = conn.execute("PRAGMA user_version").fetchone()[0]
        if not 1 <= schema <= SCHEMA:
            raise BackupError("the database of the archive has schema %d: this version knows 1 to %d" % (schema, SCHEMA))
        yield admin, identity, schema


# --- writing a backup (E.1) ------------------------------------------------------------------------------------

def stamp(now=None):
    return (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")


def origin(daemon, context, project):
    """The origin of a backup (Infrastructure 1b): the ID and the context of the Docker daemon and the compose
    project, as the host gives them; a value outside its grammar is recorded as unknown."""
    return {"daemon": daemon if isinstance(daemon, str) and DAEMON_RE.match(daemon) else "unknown",
            "context": context if isinstance(context, str) and CONTEXT_RE.match(context) else "unknown",
            "project": project if isinstance(project, str) and PROJECT_RE.match(project) else "unknown"}


class Writer:
    """A backup being written: `<to>/<name>.partial/`, renamed to `<to>/<name>/` by `finish`."""

    def __init__(self, to, name):
        self.to, self.name, self.partial = Path(to), name, name + ".partial"
        self.files, self.folders, self.excluded = [], [], []
        with _root(self.to, writable=True) as to_fd:
            self.to_fd = os.dup(to_fd)
        try:
            for taken in (self.name, self.partial):
                if _exists(self.to_fd, taken):
                    raise BackupError("a backup named %s is already in the folder of the backups: try again in a "
                                      "second" % taken)
            os.mkdir(self.partial, 0o700, dir_fd=self.to_fd)
            self.fd = os.open(self.partial, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                              dir_fd=self.to_fd)
            for volume in VOLUMES:
                os.mkdir(volume, 0o700, dir_fd=self.fd)
        except BaseException:
            _close(self.to_fd)
            raise

    def close(self):
        _close(getattr(self, "fd", -1))
        _close(self.to_fd)

    def copy(self, volume, src_fd, rel):
        digest, size, mode = _copy(src_fd, rel, self.fd, volume + "/" + rel)
        self.files.append({"volume": volume, "path": rel, "bytes": size, "sha256": digest, "mode": "0%03o" % mode})

    def folder(self, volume, rel):
        fd = _open_dir(self.fd, volume + "/" + rel, create=True)
        os.close(fd)
        self.folders.append({"volume": volume, "path": rel})

    def database(self, admin):
        """`archive.sqlite3` with the backup API of SQLite (the WAL included), in the rollback journal; then
        `integrity_check` = ok and `user_version` read on the copy, and its hash read from the file."""
        path = self.to / self.partial / "data" / DATABASE
        with admin.connect() as conn:
            copy = sqlite3.connect(path)
            try:
                conn.backup(copy)
                copy.execute("PRAGMA journal_mode=DELETE")
                check = [row[0] for row in copy.execute("PRAGMA integrity_check")]
                schema = copy.execute("PRAGMA user_version").fetchone()[0]
                copy.commit()
            finally:
                copy.close()
        os.chmod(path, 0o600)
        if check != ["ok"]:
            raise BackupError("the copy of the database does not pass integrity_check: %s" % "; ".join(check)[:300])
        for name in _entries(self.fd, "data"):
            if name.startswith(DATABASE + "-"):
                raise BackupError("SQLite left %s next to the copy of the database" % name)
        digest, size, _ = _read(self.fd, "data/" + DATABASE)
        self.files.append({"volume": "data", "path": DATABASE, "bytes": size, "sha256": digest, "mode": "0600"})
        return schema

    def finish(self, manifest):
        """manifest.json, then SHA256SUMS on every file and on the manifest, the folders synced bottom up, the rename."""
        body = _dumps(manifest)
        _write(self.fd, MANIFEST, lambda sink: sink(body))
        lines = ["%s  %s/%s\n" % (f["sha256"], f["volume"], f["path"]) for f in manifest["files"]]
        lines.append("%s  %s\n" % (hashlib.sha256(body).hexdigest(), MANIFEST))
        sums = "".join(lines).encode("utf-8")
        _write(self.fd, SUMS, lambda sink: sink(sums))
        _sync_folders(self.fd, [""] + list(VOLUMES) + ["%s/%s" % (f["volume"], f["path"]) for f in manifest["folders"]]
                      + [("%s/%s" % (f["volume"], f["path"])).rpartition("/")[0] for f in manifest["files"]])
        os.rename(self.partial, self.name, src_dir_fd=self.to_fd, dst_dir_fd=self.to_fd)
        os.fsync(self.to_fd)
        return hashlib.sha256(body).hexdigest()


def _manifest(name, archive, where, writer, excluded, now):
    return {"format": FORMAT, "version": VERSION, "name": name,
            "created": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "archive": archive, "origin": where,
            "files": writer.files, "folders": writer.folders, "excluded": excluded}


def data_rule(path, kind):
    if path in DATA_TREES and kind == "dir":
        return "take"
    if path == IDENTITY and kind == "file":
        return "take"
    if path == DATABASE and kind == "file":
        return "apart"
    return None


def in_ledger(rel):
    """A path of the state that belongs to the ledger folder of the host (MFL067 B)."""
    return any(rel == tree or rel.startswith(tree + "/") for tree in LEDGER_TREES)


def state_rule(path, kind):
    """MFL067 B: of the state volume config/; gpu-ledger and bench/runs are the mount points of the ledger folder,
    taken from that folder (`ledger_rule`): `apart`, never listed as excluded."""
    if path == "config" and kind == "dir":
        return "take"
    if path in LEDGER_TREES and kind == "dir":
        return "apart"
    if path == "bench" and kind == "dir":
        return "enter"
    return None


def state_rule_before(path, kind):
    """Without the ledger folder (a checkout of before `make ledger-move`): the ledgers are still in the volume, and
    a backup takes them from there, as before MFL067 B."""
    if path in LEDGER_TREES and kind == "dir":
        return "take"
    return state_rule(path, kind)


def ledger_rule(path, kind):
    """Of the ledger folder, the two trees; its receipt, the manifest of a move and the mark of a cleaning are of the
    folder, not of the ledgers: `apart`."""
    if path in LEDGER_TREES and kind == "dir":
        return "take"
    if path == "bench" and kind == "dir":
        return "enter"
    return "apart"


def folders_rule(path, kind):
    """E.5: of a state folder of before, `config/servers.json`, the `config/*.pem` and `gpu-ledger/` whole; every other
    entry (the `.before-*` copies, `docker-daemon`, `mfl058/`, ...) is left out by name and listed."""
    if path == "config" and kind == "dir":
        return "enter"
    if kind == "file" and path.startswith("config/") and "/" not in path[7:]:
        name = path[7:]
        if name == "servers.json" or (name.endswith(".pem") and ".before-" not in name):
            return "take"
    if path == "gpu-ledger" and kind == "dir":
        return "take"
    return None


def _take(writer, volume, src_fd, rule):
    files, folders, excluded = _select(src_fd, rule)
    for rel in folders:
        writer.folder(volume, rel)
    for rel in files:
        writer.copy(volume, src_fd, rel)
    return [{"volume": volume, "path": rel} for rel in excluded]


def backup(data, state, to, where, now=None, ledger=None):
    """`mdf backup` (E.1-E.2): the archive and the state into a new folder of `to`; the ledgers from the folder
    `ledger` (MFL067 B), or from the state volume without one. Returns its name."""
    now = now or datetime.now(timezone.utc)
    with open_admin(data) as (admin, identity, schema):
        name = "%s-%s" % (stamp(now), identity["id"])
        writer = Writer(to, name)
        try:
            excluded = []
            with _root(data, writable=True) as data_fd:
                files, folders, left = _select(data_fd, data_rule)
                for rel in folders:
                    writer.folder("data", rel)
                for rel in files:
                    writer.copy("data", data_fd, rel)
                excluded += [{"volume": "data", "path": rel} for rel in left]
                copied = writer.database(admin)
                if copied != schema:
                    raise BackupError("the schema of the database changed during the backup")
            with _root(state, writable=True) as state_fd:
                excluded += _take(writer, "state", state_fd, state_rule if ledger else state_rule_before)
            if ledger:
                with _root(ledger) as ledger_fd:
                    excluded += _take(writer, "state", ledger_fd, ledger_rule)
            archive = {"id": identity["id"], "config": identity["config"], "schema": schema}
            writer.finish(_manifest(name, archive, where, writer, excluded, now))
        except BaseException:
            writer.close()
            raise
        writer.close()
    return name


def backup_folders(from_state, to, where, now=None):
    """`mdf backup-folders` (E.5): the state alone, from a folder of before mounted read-only. Returns its name."""
    now = now or datetime.now(timezone.utc)
    name = "%s-state-%s" % (stamp(now), secrets.token_hex(4))
    with _root(from_state) as src_fd:
        writer = Writer(to, name)
        try:
            excluded = _take(writer, "state", src_fd, folders_rule)
            writer.finish(_manifest(name, None, where, writer, excluded, now))
        except BaseException:
            writer.close()
            raise
        writer.close()
    return name


# --- reading a backup (E.4, step 4) ----------------------------------------------------------------------------

def _within(volume, rel):
    """A file of a backup goes only under what a backup takes: a crafted manifest cannot name `restore.pending`, a
    lock or `operations/` of the archive."""
    if volume == "data":
        return rel in (DATABASE, IDENTITY) or rel.split("/")[0] in DATA_TREES
    return any(rel == tree or rel.startswith(tree + "/") for tree in STATE_TREES)


def _manifest_of(body):
    doc = _json(body, MANIFEST)
    if not isinstance(doc, dict) or doc.get("format") != FORMAT or doc.get("version") != VERSION:
        raise BackupError("manifest.json is not a manifest of an mdf backup, version %d" % VERSION)
    name, created, archive = doc.get("name"), doc.get("created"), doc.get("archive")
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise BackupError("manifest.json: the name of the backup is not one")
    if not isinstance(created, str) or not CREATED_RE.match(created):
        raise BackupError("manifest.json: `created` is not a time")
    suffix = name.split("-", 1)[1]
    if archive is None:
        if not suffix.startswith("state-"):
            raise BackupError("manifest.json: a backup without an archive has the name of a backup of the state alone")
    elif (not isinstance(archive, dict) or set(archive) != {"id", "config", "schema"}
          or not isinstance(archive["id"], str) or archive["id"] != suffix
          or not isinstance(archive["config"], str) or not CONFIG_RE.match(archive["config"])
          or type(archive["schema"]) is not int or not 1 <= archive["schema"] <= SCHEMA):
        raise BackupError("manifest.json: the archive of the backup (id, config, schema up to %d) is not one, or "
                          "differs from its name" % SCHEMA)
    files, folders = doc.get("files"), doc.get("folders")
    if not isinstance(files, list) or not isinstance(folders, list) or not isinstance(doc.get("excluded"), list):
        raise BackupError("manifest.json: files, folders and excluded are lists")
    seen = {}
    for entry in files:
        if (not isinstance(entry, dict) or set(entry) != {"volume", "path", "bytes", "sha256", "mode"}
                or entry["volume"] not in VOLUMES or type(entry["bytes"]) is not int or entry["bytes"] < 0
                or not isinstance(entry["sha256"], str) or not SHA_RE.match(entry["sha256"])
                or not isinstance(entry["mode"], str) or not MODE_RE.match(entry["mode"])):
            raise BackupError("manifest.json: a file entry is not one")
        key = (entry["volume"], checked(entry["path"]))
        if key in seen or not _within(*key):
            raise BackupError("manifest.json: %s/%s is twice in it, or outside what a backup takes" % key)
        seen[key] = entry
    dirs = set()
    for entry in folders:
        if not isinstance(entry, dict) or set(entry) != {"volume", "path"} or entry["volume"] not in VOLUMES:
            raise BackupError("manifest.json: a folder entry is not one")
        key = (entry["volume"], checked(entry["path"]))
        if key in seen or not _within(*key):
            raise BackupError("manifest.json: the folder %s/%s is also a file, or outside what a backup takes" % key)
        dirs.add(key)
    for volume, rel in seen:
        parts = rel.split("/")
        if any((volume, "/".join(parts[:n])) in seen for n in range(1, len(parts))):
            raise BackupError("manifest.json: %s/%s is under a file" % (volume, rel))
    data = {rel for volume, rel in seen if volume == "data"}
    if archive is None and data:
        raise BackupError("manifest.json: a backup of the state alone holds files of the archive")
    if archive is not None and not {DATABASE, IDENTITY} <= data:
        raise BackupError("manifest.json: the backup of an archive has no archive.sqlite3 or no identity.json")
    return doc, seen, dirs


def read_backup(path):
    """E.4, step 4: the backup verified whole, nothing written. Returns (manifest, its SHA-256, the files by
    (volume, path), the folders). A link, a special file, a file of another user, an entry the manifest does not list
    or a hash that differs stops."""
    with _root(path) as fd:
        top = _entries(fd)
        if sorted(top) != sorted(list(VOLUMES) + [MANIFEST, SUMS]):
            raise BackupError("%s is not a backup: data/, state/, manifest.json and SHA256SUMS, nothing else "
                              "(found: %s)" % (path, ", ".join(ascii(n) for n in top)[:300]))
        for volume in VOLUMES:
            if _kind(fd, volume, volume) != "dir":
                raise BackupError("%s/%s is not a folder" % (path, volume))
        body = _bytes(fd, MANIFEST, MAX_MANIFEST)
        sha = hashlib.sha256(body).hexdigest()
        doc, files, folders = _manifest_of(body)
        sums = _bytes(fd, SUMS, MAX_MANIFEST)
        listed = {}
        for line in sums.decode("utf-8", "replace").splitlines():
            match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
            if not match or match.group(2) in listed:
                raise BackupError("SHA256SUMS: a line is not `<sha256>  <name>`, or a name is twice in it")
            listed[match.group(2)] = match.group(1)
        expected = {"%s/%s" % key: entry["sha256"] for key, entry in files.items()}
        expected[MANIFEST] = sha
        if listed != expected:
            raise BackupError("SHA256SUMS does not hold exactly the files of manifest.json with their hashes")
        for volume in VOLUMES:
            found, dirs = [], []
            _tree(fd, volume, found, dirs)
            want = {"%s/%s" % key for key in files if key[0] == volume}
            if set(found) != want:
                extra = sorted(set(found) - want)
                raise BackupError("%s/: the files differ from the manifest (%s)" % (
                    volume, ("not listed: " + ", ".join(extra)) if extra else "some are missing"))
            for rel in found:
                digest, size, _ = _read(fd, rel)
                entry = files[tuple(rel.split("/", 1))]
                if (digest, size) != (entry["sha256"], entry["bytes"]):
                    raise BackupError("%s differs from its hash in the manifest" % rel)
        if doc["archive"] is not None:
            identity = identity_of(_bytes(fd, "data/" + IDENTITY, 1 << 20))
            if (identity["id"], identity["config"]) != (doc["archive"]["id"], doc["archive"]["config"]):
                raise BackupError("data/identity.json differs from the archive the manifest names")
    return doc, sha, files, folders


def confirm_of(name):
    """The confirmation of `make clean-archive` for the restore of the backup `name`: the identifier of its archive,
    or the 8 hex digits of a backup of the state alone."""
    suffix = name.split("-", 1)[1]
    return suffix[len("state-"):] if suffix.startswith("state-") else suffix


def summary(doc, sha):
    """`key=value` lines for the host (scripts/env-preflight.sh, `restore_run`); every value in a closed grammar."""
    where = origin(*(doc["origin"].get(k) if isinstance(doc.get("origin"), dict) else None
                     for k in ("daemon", "context", "project")))
    counts = {volume: sum(1 for f in doc["files"] if f["volume"] == volume) for volume in VOLUMES}
    return ["restore=%s:%s" % (doc["name"], sha), "confirm=%s" % confirm_of(doc["name"]),
            "archive=%s" % (doc["archive"]["id"] if doc["archive"] else "none"),
            "origin_daemon=%s" % where["daemon"], "origin_context=%s" % where["context"],
            "origin_project=%s" % where["project"], "created=%s" % doc["created"],
            "state_files=%d" % counts["state"], "data_files=%d" % counts["data"]]


# --- the volumes (E.4, F2) -------------------------------------------------------------------------------------

def pending_of(data):
    doc = _json(data, PENDING)
    if (not isinstance(doc, dict) or set(doc) != {"sha256", "backup", "confirm", "found_empty"}
            or not isinstance(doc["backup"], str) or not NAME_RE.match(doc["backup"])
            or not isinstance(doc["sha256"], str) or not SHA_RE.match(doc["sha256"])
            or doc["confirm"] != confirm_of(doc["backup"])
            or not isinstance(doc["found_empty"], list) or not doc["found_empty"]
            or any(v not in VOLUMES for v in doc["found_empty"]) or len(set(doc["found_empty"])) != len(doc["found_empty"])):
        raise BackupError("restore.pending is not the marker of a restore: stopped, look at it")
    return doc


def inspect(volume, root):
    """`mdf restore --inspect`: what a volume holds, as `key=value` lines. `data`: the number of entries of its root,
    the restore it names (`restore.pending`) and the identifier of its archive; `state`: the number of entries. The
    temporary name of a restore is not counted: it is a marker a crash left half-written, before any other file."""
    with _root(root) as fd:
        names = _entries(fd)
        if volume == "state":
            names = [name for name in names if not _mount_point_only(fd, name)]
        lines = ["entries=%d" % sum(1 for name in names if name != TEMPORARY)]
        if volume == "data":
            if PENDING in names:
                if _kind(fd, PENDING, PENDING) != "file":
                    raise BackupError("restore.pending is not a regular file: stopped, look at it")
                doc = pending_of(_bytes(fd, PENDING, 65536))
                lines += ["pending=%s:%s" % (doc["backup"], doc["sha256"]), "confirm=%s" % doc["confirm"],
                          "found_empty=%s" % ",".join(doc["found_empty"])]
            else:
                lines += ["pending=none", "confirm=none", "found_empty=none"]
            archive = "none"
            if IDENTITY in names and _kind(fd, IDENTITY, IDENTITY) == "file":
                try:
                    archive = identity_of(_bytes(fd, IDENTITY, 1 << 20))["id"]
                except BackupError:
                    archive = "unreadable"
            lines.append("archive=%s" % archive)
        return lines


def _mount_point_only(root_fd, name):
    """MFL067 B: an entry of the root of the state volume that is only the empty mount points of the ledger folder
    (`gpu-ledger/` empty, `bench/` with nothing but an empty `runs/`)."""
    if name not in ("gpu-ledger", "bench") or _kind(root_fd, name, name) != "dir":
        return False
    inside = _entries(root_fd, name)
    if name == "gpu-ledger" or not inside:
        return not inside
    if inside != ["runs"]:
        return False
    fd = _open_dir(root_fd, name)
    try:
        if _kind(fd, "runs", "bench/runs") != "dir":
            return False
    finally:
        os.close(fd)
    return not _entries(root_fd, "bench/runs")


def _volume_files(root_fd, skip=(), mounts=False):
    """The files and folders of a volume; with `mounts` (the state volume, MFL067 B) the empty mount points of the
    ledger folder are not counted, and a file in them is."""
    files, folders = [], []
    _tree(root_fd, "", files, folders)
    if mounts:
        folders = [rel for rel in folders if rel not in MOUNT_POINTS]
    return [rel for rel in files if rel not in skip], folders


def restore(backup_path, data, state, restore_id, found_empty):
    """E.4, steps 7-8: the backup written into the volumes. `restore_id` is the one the host wrote in the receipt
    (`restoring=`): the backup must still be that one. A marker of the same backup in the archive volume is a resume:
    every file is written again from the backup and verified (F2). Without a marker the two volumes must be empty;
    with the volumes holding exactly the backup and no marker the restore had already ended (the marker removed, the
    receipt not yet written again): verified only. Returns the line of the outcome."""
    match = RESTORE_ID_RE.match(restore_id or "")
    if not match:
        raise BackupError("--restore-id is not the identifier of a restore (<name>:<sha256 of the manifest>)")
    doc, sha, files, folders = read_backup(backup_path)
    if "%s:%s" % (doc["name"], sha) != restore_id:
        raise BackupError("the backup is not the one of the receipt (%s): it changed, or it is another one"
                          % restore_id.split(":")[0])
    empty = [v for v in found_empty.split(",") if v] if isinstance(found_empty, str) else []
    if not empty or any(v not in VOLUMES for v in empty) or len(set(empty)) != len(empty):
        raise BackupError("--found-empty is a list of data and state")
    # MFL067 B: the ledgers of the backup go to the ledger folder of the host (`--ledger-into`), never into the volume
    files = {key: entry for key, entry in files.items() if not (key[0] == "state" and in_ledger(key[1]))}
    folders = {key for key in folders if not (key[0] == "state" and in_ledger(key[1]))}
    with _root(backup_path) as src_fd, _root(data, writable=True) as data_fd, _root(state, writable=True) as state_fd:
        roots = {"data": data_fd, "state": state_fd}
        marker = None
        if _exists(data_fd, PENDING):
            if _kind(data_fd, PENDING, PENDING) != "file":
                raise BackupError("restore.pending is not a regular file: stopped, look at it")
            marker = pending_of(_bytes(data_fd, PENDING, 65536))
            if (marker["backup"], marker["sha256"]) != (doc["name"], sha):
                raise BackupError("restore.pending names another backup (%s): stopped" % marker["backup"])
        else:
            # a marker that a crash left half-written under its temporary name (nothing else was written yet)
            if _exists(data_fd, TEMPORARY) and _kind(data_fd, TEMPORARY, TEMPORARY) == "file":
                os.unlink(TEMPORARY, dir_fd=data_fd)
            held = {v: _volume_files(roots[v], mounts=v == "state") for v in VOLUMES}
            if any(held[v][0] or held[v][1] for v in VOLUMES):
                want = {v: sorted(rel for (vol, rel) in files if vol == v) for v in VOLUMES}
                if all(sorted(held[v][0]) == want[v] for v in VOLUMES):
                    _verify(roots, files, folders)
                    return _outcome(doc, "verified (the restore had already been written)")
                raise BackupError("the volumes are not empty and hold no marker of this restore: stopped, look at them")
            marker = {"sha256": sha, "backup": doc["name"], "confirm": confirm_of(doc["name"]), "found_empty": empty}
            body = _dumps(marker)
            _write(data_fd, PENDING, lambda sink: sink(body), replace=True)
        # the state, then the files of the archive, its database and last its identity (E.4, step 7)
        order = sorted((key for key in files if key[0] == "state"), key=lambda k: k[1])
        order += sorted((key for key in files if key[0] == "data" and key[1] not in (DATABASE, IDENTITY)),
                        key=lambda k: k[1])
        order += [key for key in (("data", DATABASE), ("data", IDENTITY)) if key in files]
        for volume, rel in sorted(folders, key=lambda k: (k[0] != "state", k[1])):
            _close(_open_dir(roots[volume], rel, create=True))
        for volume, rel in order:
            entry = files[(volume, rel)]
            found = _copy(src_fd, volume + "/" + rel, roots[volume], rel, replace=True)
            if found[:2] != (entry["sha256"], entry["bytes"]):
                raise BackupError("%s/%s changed in the backup while it was restored" % (volume, rel))
        for volume in VOLUMES:
            _sync_folders(roots[volume], [""] + [rel for (v, rel) in folders if v == volume]
                          + [rel.rpartition("/")[0] for (v, rel) in files if v == volume])
        _verify(roots, files, folders, skip=(PENDING,))
        # the marker goes last: the host then writes the receipt again without `restoring=`
        os.unlink(PENDING, dir_fd=data_fd)
        os.fsync(data_fd)
    return _outcome(doc, "verified and written")


def _verify(roots, files, folders, skip=()):
    """Every file of each volume is a file of the backup with its hash, and every file of the backup is there (the
    ledgers apart, MFL067 B: the empty mount points of the state are allowed, a file in them is not)."""
    for volume in VOLUMES:
        found, dirs = _volume_files(roots[volume], skip if volume == "data" else (), mounts=volume == "state")
        want = {rel for (v, rel) in files if v == volume}
        if set(found) != want:
            raise BackupError("the %s volume does not hold exactly the files of the backup" % volume)
        allowed = {rel for (v, rel) in folders if v == volume}
        for rel in list(want) + list(allowed):
            parts = rel.split("/")
            allowed.update("/".join(parts[:n]) for n in range(1, len(parts)))
        if not set(dirs) <= allowed or not {rel for (v, rel) in folders if v == volume} <= set(dirs):
            raise BackupError("the folders of the %s volume differ from those of the backup" % volume)
        for rel in found:
            digest, size, _ = _read(roots[volume], rel)
            entry = files[(volume, rel)]
            if (digest, size) != (entry["sha256"], entry["bytes"]):
                raise BackupError("%s/%s differs from the backup after the restore" % (volume, rel))


def _outcome(doc, how):
    ledgers = sum(1 for f in doc["files"] if f["volume"] == "state" and in_ledger(f["path"]))
    state = sum(1 for f in doc["files"] if f["volume"] == "state") - ledgers
    data = sum(1 for f in doc["files"] if f["volume"] == "data")
    text = "state: %d files %s; data: %s" % (state, how, ("%d files" % data) if data else
                                             "none (a new archive at the first start)")
    return text + ("; the spend ledgers: %d files, for the ledger folder of the host" % ledgers if ledgers else "")


# --- the ledgers of a backup and the ledger folder of the host (MFL067 B) ----------------------------------------

def ledger_files(files):
    """The ledgers of a backup ({path under the state: entry})."""
    return {rel: entry for (volume, rel), entry in files.items() if volume == "state" and in_ledger(rel)}


def ledger_summary(files):
    """`mdf restore --check`: the spend ledgers of the backup, their count and their fingerprint (the formula of
    ledger.py), which the host checks against the folder made from the backup (`make restore ... LEDGER=new`)."""
    from . import ledger as lg
    want = {rel: (entry["sha256"], entry["bytes"]) for rel, entry in ledger_files(files).items()}
    return ["ledger_files=%d" % len(want), "ledger_fingerprint=%s" % lg.fingerprint(want)]


def compare_ledger(files, ledger):
    """`mdf restore --check --ledger`: the ledger folder that is there against the backup. `same`: every file of the
    backup is in the folder with its hash; `extends`: the same, save `spend.jsonl*` of which the backup is the first
    bytes; `differs` otherwise (a file missing or changed, a receipt of a volume `volumes/<preset>.json` that differs,
    E15). Files of the folder the backup does not have are allowed. Returns the lines for the host."""
    from . import ledger as lg
    outcome, differ = "same", []
    with _root(ledger) as fd:
        for rel, entry in sorted(ledger_files(files).items(), key=lambda kv: kv[0].encode("utf-8")):
            if not _exists(fd, rel):
                differ.append(rel)
                continue
            digest, size, _ = _read(fd, rel)
            if (digest, size) == (entry["sha256"], entry["bytes"]):
                continue
            if lg.is_spend(rel) and size > entry["bytes"] and lg._prefix(fd, rel, entry["bytes"]) == entry["sha256"]:
                outcome = "extends"
                continue
            differ.append(rel)
    if differ:
        outcome = "differs"
    return ["ledger=%s" % outcome] + ["ledger_differs=%s" % rel for rel in differ[:20]]


def restore_ledger_into(backup_path, into, restore_id):
    """`mdf restore --ledger-into`: the ledgers of the backup written into the sibling of a new ledger folder (the host
    publishes it): files 0600, folders 0700 with the empty ones, bench/runs always (E9), verified, synced, the receipt
    `made=restored` last. Returns the lines for the host."""
    from . import ledger as lg
    if not RESTORE_ID_RE.match(restore_id or ""):
        raise BackupError("--restore-id is not the identifier of a restore (<name>:<sha256 of the manifest>)")
    doc, sha, files, folders = read_backup(backup_path)
    if "%s:%s" % (doc["name"], sha) != restore_id:
        raise BackupError("the backup is not the one of the receipt (%s): it changed, or it is another one"
                          % restore_id.split(":")[0])
    want = {rel: (entry["sha256"], entry["bytes"]) for rel, entry in ledger_files(files).items()}
    dirs = {rel for (volume, rel) in folders if volume == "state" and in_ledger(rel)} | set(lg.TREES)
    for rel in want:
        parts = rel.split("/")
        dirs.update("/".join(parts[:n]) for n in range(2 if rel.startswith("bench/") else 1, len(parts)))
    lg.empty_staging(into)
    with _root(backup_path) as src_fd, _root(into, writable=True) as dst:
        lg.make_trees(dst, dirs)
        for rel in sorted(want, key=lambda r: r.encode("utf-8")):
            found = _copy(src_fd, "state/" + rel, dst, rel)
            if found[:2] != want[rel]:
                raise BackupError("state/%s changed in the backup while it was restored" % rel)
        lg.check_copy(dst, want, dirs, "the backup")
        lg.sync_all(dst, want, dirs)
        lg.write_receipt(dst, "restored", restore_id, want)
        os.fsync(dst)
    return ["files=%d" % len(want), "fingerprint=%s" % lg.fingerprint(want)]


# --- the command line ------------------------------------------------------------------------------------------

def main(args):
    """The commands `backup`, `backup-folders` and `restore` of `mdf` (cli.py hands them here, before any setting is
    read). Text on stdout, the reason of a stop on stderr; exit 0, 1 for a stop, 2 for a usage error. What it
    writes is private to the user (umask 077); the umask of the caller comes back at the end."""
    previous = os.umask(0o077)
    try:
        return _command(args)
    finally:
        os.umask(previous)


def _command(args):
    try:
        if args.command == "backup":
            where = origin(args.origin_daemon, args.origin_context, args.origin_project)
            print("name=%s" % backup(args.data, args.state, args.to, where, ledger=args.ledger))
        elif args.command == "backup-folders":
            where = origin(args.origin_daemon, args.origin_context, args.origin_project)
            print("name=%s" % backup_folders(args.from_state, args.to, where))
        elif args.inspect:
            print("\n".join(inspect(args.inspect, args.data if args.inspect == "data" else args.state)))
        elif args.source is None:
            print("restore: --from DIR, or --inspect data|state", file=sys.stderr)
            return 2
        elif args.check:
            doc, sha, files, _ = read_backup(args.source)
            print("\n".join(summary(doc, sha) + ledger_summary(files)
                            + (compare_ledger(files, args.ledger) if args.ledger else [])))
        elif args.ledger_into:
            print("\n".join(restore_ledger_into(args.source, args.ledger_into, args.restore_id)))
        else:
            print(restore(args.source, args.data, args.state, args.restore_id, args.found_empty))
        return 0
    except (StorageError, ValueError, OSError, sqlite3.Error) as exc:
        print("%s: %s" % (args.command, exc), file=sys.stderr)
        return 1
