"""Single-host SQLite storage, schema lock and durable source admission."""
from contextlib import contextmanager
from importlib import resources
from pathlib import Path
import fcntl
import os
import shutil
import sqlite3
import stat
import time
import uuid

from .files import directory, open_file, read_json, write_json, sync_directory


class StorageError(ValueError):
    pass


class CapacityError(StorageError):
    """A finite space commitment was refused; stored bytes are not corrupt. `code`: the closed code of the refusal,
    when it has one (MFL053: the quota of the archive and the one of a user)."""
    code = None

    def __init__(self, message, code=None):
        super().__init__(message)
        if code is not None:
            self.code = code


class StorageQuotaError(CapacityError):
    """The quota of the archive (`MDF_STORAGE_MIB`), the database and its journal included (MFL053, E10)."""
    code = "storage_quota_exceeded"


class UserQuotaError(CapacityError):
    """The quota of the user of the request (MFL053, E2)."""
    code = "user_quota_exceeded"


SCHEMA = 6              # 4: the conversion presets of the users and their default; 5: the GPU sessions (MFL023);
                        # 6: the users, pinned, finished and removed conversions, the route and the scoped key (MFL053)
# The job options of a run of schema 3 and 4 (MFL032 C2): schema 5 adds `server_mode` and `gpu_preset` on the route
# marker-server (MFL023 B3).
V3_OPTIONS = ("route", "ocr", "lang", "datalab_mode", "transit_confirmed")
OWNER = "local"         # the owner of every document and run until the product has users
# The text of every identity that is not the one of these settings: also of an archive of the identity schemas 1 and
# 2, which no version opens since MFL053 (MFL018 (c), MFL055 (g)).
MISMATCH = ("Storage configuration mismatch: the archive was created with other settings. Put the values of before "
            "back in the env file, or keep this archive with `make backup` and start a new one (`make clean-archive`, "
            "`make up`); the steps are in docs/how-to/run-in-containers.md")
# A restore into the archive volume that is not finished (MFL053, E9): every opening stops until it is resumed or
# undone (`markdown_for_llms/archive_backup.py`, the marker restore.pending in the root of the archive).
RESTORING = ("A restore into this archive is not finished (restore.pending): `make restore BACKUP=<the same backup "
             "folder>` resumes it; without it, `make clean-archive CONFIRM=<id>` (the id the restore names) removes "
             "only the volumes it found empty. Nothing was opened or changed.")
UPGRADE_BUSY = ("Storage upgrade needs exclusive access: stop the API, worker and CLI "
                "of every version, then restart")


def migration(name):
    return resources.files("markdown_for_llms").joinpath("migrations/" + name + ".sql").read_text()


def migrations(after, upto=SCHEMA):
    """The SQL of the migrations that bring a database from schema `after` to `upto`, in order."""
    return "".join(migration("%03d" % n) for n in range(after + 1, upto + 1))


class Storage:
    def __init__(self, settings, administrative=False):
        self.settings = settings
        self.root = Path(settings.data_root)
        self._config_lock = None
        with directory(self.root, create=True):
            pass
        info = self.root.stat()
        if info.st_uid != os.getuid() or info.st_mode & 0o022:
            raise StorageError("Storage must be owned by this user and not writable by others")
        if os.path.lexists(self.root / "restore.pending"):
            raise StorageError(RESTORING)
        for name in ("sources", "attempts", "results", "staging", "downloads", "operations"):
            with directory(self.root / name, create=True):
                pass
        try:
            self._acquire(administrative)
            if self._open() and not administrative:
                # A database of an earlier schema is upgraded only by an opener that
                # holds the configuration exclusively: a shared lock is never promoted.
                self.close()
                self._acquire(True, UPGRADE_BUSY)
                self.upgrade()
                self.close()
                self._acquire(False)
                if self._open():
                    raise StorageError("Storage upgrade incomplete")
        except BaseException:
            self.close()
            raise

    def _acquire(self, administrative, busy="Stop API, worker and CLI before changing configuration"):
        lock = self.lock("configuration.lock", blocking=not administrative, shared=not administrative)
        try:
            lock.__enter__()
        except BlockingIOError:
            raise StorageError(busy) from None
        self._config_lock = lock

    def _open(self):
        """Create or verify the archive; True while its database has an earlier schema."""
        with self.lock("schema.lock"):
            schema = self._load()
        return schema != SCHEMA

    def _load(self):
        """Caller holds schema.lock: read and verify identity, schema and storage id."""
        identity_path = self.root / "identity.json"
        if not identity_path.exists():
            if (self.root / "archive.sqlite3").exists():
                raise StorageError("Storage identity missing")
            write_json(self.root, "identity.json", {"id": uuid.uuid4().hex, "config": self.settings.identity()})
            sync_directory(self.root)
        self.identity = read_json(self.root, "identity.json")
        if self.identity["config"] != self.settings.identity():
            raise StorageError(MISMATCH)
        with self.connect() as conn:
            schema = conn.execute("PRAGMA user_version").fetchone()[0]
            if schema not in range(SCHEMA + 1):
                raise StorageError("Unsupported database schema")
            if schema == 0:
                if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' LIMIT 1").fetchone():
                    raise StorageError("Unrecognized unversioned database")
                conn.executescript("BEGIN IMMEDIATE;\n" + migrations(0))
                conn.execute("INSERT INTO metadata VALUES ('storage_id',?)", (self.identity["id"],))
                conn.commit()
                schema = SCHEMA
            stored = conn.execute("SELECT value FROM metadata WHERE key='storage_id'").fetchone()
            if stored is None or stored[0] != self.identity["id"]:
                raise StorageError("Database/storage identity mismatch")
        return schema

    def upgrade(self):
        """Caller holds configuration.lock exclusively. The database takes the migrations it misses in order, in one
        transaction (schema 4, MFL023: the conversion presets; 5: the GPU sessions; 6, MFL053: the users and the
        removed conversions): an interrupted upgrade changes nothing and the next exclusive opening makes it. The
        identity of schema 3 does not depend on the database schema, and an upgrade leaves identity.json as it is;
        the identities of schema 1 and 2 are refused by `_load` (MFL018 (c))."""
        with self.lock("schema.lock"):
            schema = self._load()
            if 0 < schema < SCHEMA:
                with self.connect() as conn:
                    conn.executescript("BEGIN IMMEDIATE;\n" + migrations(schema))

    def replace_identity(self, config, entry):
        """Caller holds configuration.lock exclusively; the change is recorded in history."""
        token = uuid.uuid4().hex
        pending = 'configuration-' + token + '.pending'
        with self.reservation('admin', 65536, token, (pending,)):
            value = dict(self.identity)
            value['history'] = [*value.get('history', []), entry]
            value['config'] = config
            write_json(self.root, pending, value)
            os.replace(self.root / pending, self.root / 'identity.json')
            sync_directory(self.root)
        self.identity = value

    def quiesce(self, expected):
        """Administrative checks that precede any change, including an upgrade."""
        if expected != self.identity['config']:
            raise StorageError('Previous configuration identity mismatch')
        with self.lock('admission.lock'):
            from .capacity import recover
            recover(self)
            if any((self.root / 'operations').iterdir()):
                raise StorageError('Restart worker to reconcile interrupted operations first')

    @contextmanager
    def lock(self, name, blocking=True, shared=False):
        with directory(self.root) as fd:
            lock_fd = os.open(name, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=fd)
        try:
            info = os.fstat(lock_fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise StorageError("Unsafe lock file")
            fcntl.flock(lock_fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | (0 if blocking else fcntl.LOCK_NB))
            yield lock_fd
        finally:
            os.close(lock_fd)

    @contextmanager
    def connect(self, timeout=5):
        """A connection to the database of the archive; `timeout`, the seconds it waits for a lock (a reader
        that must not wait long gives less: the stop of the children of a GPU opening, MFL023 B10)."""
        with directory(self.root):
            for name in ("archive.sqlite3", "archive.sqlite3-wal", "archive.sqlite3-shm"):
                path = self.root / name
                try:
                    info = path.lstat()
                except FileNotFoundError:
                    # SQLite removes transient WAL/SHM files when its last
                    # connection closes. A single lstat avoids mixed observations.
                    continue
                # SQLite may unlink a last-connection sidecar while lstat is
                # returning its inode. A zero-link sidecar is already absent.
                if name != 'archive.sqlite3' and info.st_nlink == 0:
                    continue
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise StorageError("Unsafe database path")
            conn = sqlite3.connect(self.root / "archive.sqlite3", timeout=timeout)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def capacity(self, required=0, **check):
        with self.lock('admission.lock'):
            return self._capacity(required, **check)

    def _capacity(self, required=0, **check):
        """`check`: `owner` (the user of the request, also checked against its own quota), `room` (the space of
        one conversion, checked and never committed), `settle` (the token of a commitment counted for its bytes
        only) and `what` (the operation, for the message), as `capacity.capacity` takes them (MFL053)."""
        from .capacity import capacity
        return capacity(self, required, **check)

    def reservation(self, kind, budget, token=None, paths=(), owner=None, room=0):
        from .capacity import reserve
        return reserve(self, kind, budget, token, paths, owner=owner, room=room)

    def get(self, run_id, owner=None):
        """A run with its document; with `owner`, only a run of that user: one of another user is not found (E10)."""
        with self.connect() as conn:
            row = conn.execute("SELECT r.*,d.name,d.source_path,d.source_sha256,d.source_bytes,d.source_removed FROM runs r JOIN documents d ON d.id=r.document_id WHERE r.id=? AND (? IS NULL OR r.owner=?)", (run_id, owner, owner)).fetchone()
        if row is None:
            raise StorageError("Run not found")
        return dict(row)

    def list(self, owner=None):
        """The runs kept in the archive (not removed, MFL053), the newest first; with `owner`, of that user."""
        with self.connect() as conn:
            return [dict(row) for row in conn.execute("SELECT r.*,d.name FROM runs r JOIN documents d ON d.id=r.document_id WHERE r.removed IS NULL AND (? IS NULL OR r.owner=?) ORDER BY r.created DESC", (owner, owner))]

    def metadata(self):
        """The rows of `metadata` as text, {key: value}: `retention_since` and `retention_days` are numbers written
        as text, which only Python reads as numbers (E6 of MFL053)."""
        with self.connect() as conn:
            return {k: v for k, v in conn.execute("SELECT key, value FROM metadata")}

    def set_metadata(self, **values):
        with self.connect() as conn:
            for key, value in values.items():
                conn.execute("INSERT INTO metadata (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET "
                             "value=excluded.value", (key, value))

    def close(self):
        if getattr(self, '_config_lock', None):
            self._config_lock.__exit__(None, None, None)
            self._config_lock = None

    def __del__(self):
        self.close()

    @classmethod
    def configure(cls, settings, expected, **changes):
        from dataclasses import replace
        if not changes or set(changes) - {'storage_mib'}:
            raise StorageError('Only the storage quota can be changed')
        new = replace(settings, **changes)
        storage = cls(settings, administrative=True)
        try:
            storage.quiesce(expected)
            storage.upgrade()
            storage.settings = new
            storage.replace_identity(new.identity(), dict(config=settings.identity(),
                                     settings=settings.public(), changed=time.time()))
            return {'previous_config': expected, 'config': new.identity(), 'settings': new.public()}
        finally:
            storage.close()

    @classmethod
    def downgrade(cls, settings, expected, to=None):
        """Return the archive to the database schema `to`, from 3 to SCHEMA - 1 (MFL023, C-B4 of the
        plan r1): by default the schema before the current one; 3 for the binary of schema 3. The return
        to schema 2 is gone with the identities of schema 1 and 2 (MFL018 (c)). The checks of every level
        crossed run before anything changes, then the down migrations run in one transaction; identity.json
        stays as it is, byte for byte. From 4 to 3: no conversion preset of a user, no default preset, no run
        whose options have a key outside those of schema 3. From 5 to 4: no GPU session that is not closed
        (`uncertain`, `orphan` and `stopped` included), no pending GPU request, no run with `gpu`, no run on
        the route marker-server or with its options. From 6 to 5 (MFL053): no removed run or source, no pinned run,
        no user other than local, no quota exception, no key of another owner. No run may be running. A database
        already at `to` is left as it is; one under `to` is refused."""
        to = SCHEMA - 1 if to is None else to
        if isinstance(to, bool) or not isinstance(to, int) or not 3 <= to < SCHEMA:
            raise StorageError('Downgrade target: a database schema from 3 to %d' % (SCHEMA - 1))
        storage = cls(settings, administrative=True)
        try:
            storage.quiesce(expected)
            target = storage.identity['config']
            with storage.connect() as conn:
                if conn.execute("SELECT 1 FROM runs WHERE state IN ('running','publishing') LIMIT 1").fetchone():
                    raise StorageError('Downgrade unavailable: start the worker once to reconcile running runs')
                version = conn.execute("PRAGMA user_version").fetchone()[0]
                if version < to:
                    raise StorageError('Downgrade unavailable: the database is already under schema %d' % to)
                for level in range(version, to, -1):
                    storage.DOWN_CHECKS[level](conn)
            with storage.lock('schema.lock'):
                with storage.connect() as conn:
                    version = conn.execute("PRAGMA user_version").fetchone()[0]
                    if version > to:
                        conn.executescript("BEGIN IMMEDIATE;\n" + "".join(
                            migration("%03d-down" % level) for level in range(version, to, -1)))
            return {'previous_config': expected, 'config': target, 'schema': to}
        finally:
            storage.close()

    @staticmethod
    def _check_v4_content(conn):
        """What schema 4 cannot hold refuses the return from 5 (MFL023 B4): a GPU session not closed, a
        pending GPU request, the GPU facts of a run, a run on the route marker-server or with its options."""
        from .services import stored_options
        if conn.execute("SELECT 1 FROM gpu_sessions WHERE state != 'closed' LIMIT 1").fetchone():
            raise StorageError('Downgrade unavailable: a GPU session is not closed (uncertain, orphan or stopped '
                               'included): reconcile it first')
        if conn.execute("SELECT 1 FROM gpu_requests WHERE state = 'pending' LIMIT 1").fetchone():
            raise StorageError('Downgrade unavailable: a GPU request is pending')
        if conn.execute("SELECT 1 FROM runs WHERE gpu IS NOT NULL LIMIT 1").fetchone():
            raise StorageError('Downgrade unavailable: a run has the facts of a GPU session')
        for (options,) in conn.execute("SELECT options FROM runs"):
            try:
                value = stored_options(options)
            except ValueError:
                value = None
            if (not isinstance(value, dict) or value.get("route") == "marker-server"
                    or {"server_mode", "gpu_preset"} & set(value)):
                raise StorageError('Downgrade unavailable: a run is on the route marker-server')

    @staticmethod
    def _check_v3_content(conn):
        """What schema 3 cannot hold refuses the return from 4 (MFL023): the conversion presets of the
        users, a default preset, a run with job options outside those of schema 3 (a preset's name). The
        options of schema 3 are `V3_OPTIONS`, not those of the routes of today (B3 added the GPU ones)."""
        from .services import stored_options
        JOB_OPTIONS = V3_OPTIONS
        if conn.execute("SELECT 1 FROM conversion_presets LIMIT 1").fetchone():
            raise StorageError('Downgrade unavailable: the archive holds conversion presets of its users')
        if conn.execute("SELECT 1 FROM user_settings WHERE default_preset IS NOT NULL LIMIT 1").fetchone():
            raise StorageError('Downgrade unavailable: a user has a default conversion preset')
        for (options,) in conn.execute("SELECT options FROM runs"):
            try:
                value = stored_options(options)
            except ValueError:
                value = None
            if not isinstance(value, dict) or set(value) - set(JOB_OPTIONS):
                raise StorageError('Downgrade unavailable: a run has job options of schema 4')

    @staticmethod
    def _check_v5_content(conn):
        """What schema 5 cannot hold refuses the return from 6 (MFL053): a removed run or source, a pinned run,
        a user other than local, a quota exception, a key of another owner."""
        for sql, what, way in (
                ("SELECT 1 FROM runs WHERE removed IS NOT NULL LIMIT 1", "a conversion was removed", "none"),
                ("SELECT 1 FROM documents WHERE source_removed IS NOT NULL LIMIT 1", "a source was removed", "none"),
                ("SELECT 1 FROM runs WHERE pinned = 1 LIMIT 1", "a conversion is pinned", "mdf unpin"),
                ("SELECT 1 FROM users WHERE id != 'local' LIMIT 1", "the archive has a user other than local", "none"),
                ("SELECT 1 FROM users WHERE storage_mib IS NOT NULL LIMIT 1", "a user has a quota exception",
                 "mdf quota --default"),
                ("SELECT 1 FROM runs WHERE idempotency_key IS NOT NULL AND substr(idempotency_key, 1, 6) != 'local:'"
                 " LIMIT 1", "a key belongs to another owner", "none")):
            if conn.execute(sql).fetchone():
                raise StorageError('Downgrade unavailable: %s (%s)' % (
                    what, 'there is no return to 5' if way == 'none' else 'first: ' + way))

    # The checks of the return from the database schema N to N - 1, by N.
    DOWN_CHECKS = {4: _check_v3_content, 5: _check_v4_content, 6: _check_v5_content}
