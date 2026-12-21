"""Cross-process space commitments with flock-owned, crash-recoverable leases."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import stat
import uuid

from .files import directory, open_file, read_json, sync_directory, rename, FileSafetyError, decode_json

MIB = 1048576
GIB = 1024 * MIB
CONTROL = 262144
# what a commitment of each kind is for, in the messages of a quota (MFL053)
WHAT = {"upload": "upload", "worker": "conversion", "zip": "download", "control": "request", "admin": "change"}
DOWNLOADS = (".zip", ".json", ".part")


class UnsafeEntry(FileSafetyError):
    """An entry of the archive that is neither a folder nor a regular file with one name (a link, a special file, a
    hard link), met by a scan of `sizes`; `path` is the entry, relative to the archive (MFL009 I003). The text is the
    one of before: the path is for the worker, which says it in its diagnosis."""

    def __init__(self, message, path):
        super().__init__(message)
        self.path = path


def sizes(root, isolated=(), base=None):
    """Count existing bytes once, including private scratch and SQLite sidecars. The names are relative to `base`,
    the archive (by default `root`); an unsafe entry raises `UnsafeEntry` with its name."""
    found = {}
    base = root if base is None else base
    try:
        with directory(root):
            pass
    except FileNotFoundError:
        return found
    def retained(path):
        name = path.relative_to(base).as_posix()
        return any(name.startswith(prefix + '/') for prefix in isolated)
    def failed(exc):
        if not isinstance(exc, FileNotFoundError):
            raise exc
    for parent, dirs, files in os.walk(root, followlinks=False, onerror=failed):
        for name in dirs[:]:
            try:
                info = (Path(parent) / name).lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISDIR(info.st_mode):
                if not retained(Path(parent) / name):
                    raise UnsafeEntry('Unsafe storage directory', (Path(parent) / name).relative_to(base).as_posix())
                dirs.remove(name)
                found[(Path(parent) / name).relative_to(base).as_posix()] = max(info.st_size, 4096)
        for name in files:
            path = Path(parent) / name
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            # A zero-link inode was unlinked while lstat was being filled.
            if info.st_nlink == 0:
                continue
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                if not retained(path):
                    raise UnsafeEntry('Unsafe storage file in attempt; partial preserved',
                                      path.relative_to(base).as_posix())
                # Count the entry itself conservatively; never open special
                # files or follow links, including links outside the archive.
                found[path.relative_to(base).as_posix()] = max(info.st_size, 4096)
                continue
            found[path.relative_to(base).as_posix()] = info.st_size
    return found


def archive_sizes(storage):
    with storage.connect() as conn:
        isolated = tuple('attempts/' + row[0] for row in conn.execute(
            "SELECT attempt_id FROM runs WHERE state IN ('failed','interrupted','cancelled')"))
    return sizes(storage.root, isolated)


class Lease:
    def __init__(self, storage, record, fd, name):
        self.storage, self.record, self.fd, self.name = storage, record, fd, name

    def check(self, local_only=False):
        if not local_only:
            with self.storage.lock('admission.lock'):
                self.storage._capacity()
            return
        from .storage import CapacityError
        owned = 0
        for path in self.record['paths']:
            owned += sum(sizes(self.storage.root / path, base=self.storage.root).values())
        if owned > self.record['budget']:
            raise CapacityError('Operation exceeded its space commitment')
        if shutil.disk_usage(self.storage.root).free < (
                self.record['budget'] - owned + CONTROL + self.storage.settings.reserve_mib * MIB):
            raise CapacityError('Insufficient free disk space; archive preserved')

    def close(self):
        if self.fd is None:
            return
        try:
            with self.storage.lock('admission.lock'):
                cleanup(self.storage, self.record)
                (self.storage.root / self.name).unlink()
                sync_directory(self.storage.root / 'operations')
        finally:
            os.close(self.fd)
            self.fd = None

    def keep(self):
        """Hand the commitment over to the caller: the context that made it (`reserve`) no longer releases it.
        Returns the lease that now owns the record and its lock; its `close` releases it. The record stays on
        disk, its budget stays committed and, while this process lives, no `recover` collects it (MFL051, B1: the
        worker keeps the commitment of an attempt until Docker attests that none of its children is left)."""
        kept = Lease(self.storage, self.record, self.fd, self.name)
        self.fd = None
        return kept

    def abandon(self):
        """Let go of the lock without releasing the commitment: the record stays for whoever reconciles next (a
        worker that ends while the absence of the children of an attempt is still not attested)."""
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def cleanup(storage, record):
    """Delete only paths explicitly owned by this protocol, never by suffix."""
    token = record['token']
    if len(token) != 32 or any(c not in '0123456789abcdef' for c in token):
        raise ValueError('Invalid capacity owner')
    if record['kind'] == 'upload':
        stage = storage.root / 'staging' / ('upload-' + token)
        if stage.exists():
            shutil.rmtree(stage)
        path = upload_source(record)
        with storage.connect() as conn:
            accepted = conn.execute('SELECT 1 FROM documents WHERE source_path=?', (path,)).fetchone()
        if not accepted:
            (storage.root / path).unlink(missing_ok=True)
        sync_directory(storage.root / 'sources')
        sync_directory(storage.root / 'staging')
    elif record['kind'] == 'zip':
        for name in (token + '.part',):
            (storage.root / 'downloads' / name).unlink(missing_ok=True)
        sync_directory(storage.root / 'downloads')
    elif record['kind'] == 'admin':
        (storage.root / ('configuration-' + token + '.pending')).unlink(missing_ok=True)
        sync_directory(storage.root)
    elif record['kind'] not in {'worker', 'control'}:
        raise ValueError('Unknown capacity owner')


def upload_source(record):
    """The source an upload reservation owns, from its own paths (K4 of MFL032): exactly one
    `sources/<token>.<ext>` with an extension of the conversion matrix; a reservation written
    before tranche C without one owns `sources/<token>.pdf`. Never a suffix search or a glob."""
    from .engine.formats import EXTENSIONS
    token = record['token']
    paths = record.get('paths') or []
    sources = [p for p in paths if isinstance(p, str) and p.startswith('sources/')]
    if not sources:
        return 'sources/' + token + '.pdf'
    stem, dot, ext = sources[0].removeprefix('sources/').partition('.')
    if len(sources) != 1 or stem != token or not dot or ext not in EXTENSIONS:
        raise ValueError('Invalid upload reservation source')
    return sources[0]


def recover(storage, workers=False):
    """Caller holds admission lock; live flock owners are never collected."""
    for path in sorted((storage.root / 'operations').iterdir()):
        name = path.name
        stem, dot, suffix = name.partition('.')
        token = stem.removeprefix('lease-')
        if (not stem.startswith('lease-') or len(token) != 32
                or any(c not in '0123456789abcdef' for c in token)
                or suffix not in {'json', 'pending'}):
            raise ValueError('Unrecognized capacity operation')
        with open_file(storage.root, path.relative_to(storage.root).as_posix(), 'r+b') as stream:
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if os.fstat(stream.fileno()).st_uid != os.getuid():
                raise ValueError('Capacity owner mismatch')
            if suffix == 'pending':
                # No writer may create its owned paths until this record has
                # been fsynced and renamed to .json under admission.lock.
                path.unlink()
                continue
            record = decode_json(stream.read(1048577))
            # An orphan conversion may still have a child. Only the worker,
            # after PID/starttime reconciliation under worker.lock, can release it.
            if record['kind'] == 'worker' and (not workers or
                    workers is not True and record['token'] not in workers):
                continue
            cleanup(storage, record)
            path.unlink()
    sync_directory(storage.root / 'operations')


def live_workers(storage):
    """Caller holds admission.lock; identify live commitments without collecting them."""
    tokens = set()
    for path in (storage.root / 'operations').glob('*.json'):
        with open_file(storage.root, path.relative_to(storage.root).as_posix()) as stream:
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                record = decode_json(stream.read(1048577))
                if record['kind'] == 'worker':
                    tokens.add(record['token'])
    return tokens


def dead_workers(storage):
    """Caller holds admission.lock; the tokens of the `worker` commitments whose owner is not alive: the
    complement of `live_workers`. Nothing is collected."""
    tokens = set()
    for path in (storage.root / 'operations').glob('*.json'):
        with open_file(storage.root, path.relative_to(storage.root).as_posix()) as stream:
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            record = decode_json(stream.read(1048577))
            if record['kind'] == 'worker':
                tokens.add(record['token'])
    return tokens


def records(storage):
    """The records of the commitments in `operations/` (live or not yet collected), as `capacity` counts them."""
    return [read_json(storage.root, name.relative_to(storage.root).as_posix())
            for name in sorted((storage.root / 'operations').glob('*.json'))]


def owners(storage, found, found_records):
    """{path: user or None} for every path of `found` (MFL053, E2, plan r2 App. F.1): each file has one owner, from
    the first two components of its path. A source is of the user of its document; `attempts/<a>`, `results/<a>`
    and `downloads/<a>.{zip,json,part}` of the user of the run of the attempt `a`; any other path a commitment
    names (`staging/upload-*` included) of the user of that commitment; the rest (the database and its journal,
    the identity, `operations/`, the probes of the worker, the locks) of the system (None). A record without the
    field `owner`, of the code of before, is of the system."""
    with storage.connect() as conn:
        sources = dict(conn.execute("SELECT source_path, owner FROM documents"))
        attempts = dict(conn.execute("SELECT attempt_id, owner FROM runs"))
    named = [(p, record.get('owner')) for record in found_records for p in record['paths']]
    out = {}
    for path in found:
        parts = path.split('/')
        if parts[0] == 'sources' and path in sources:
            out[path] = sources[path]
            continue
        if parts[0] in ('attempts', 'results') and len(parts) > 1 and parts[1] in attempts:
            out[path] = attempts[parts[1]]
            continue
        if parts[0] == 'downloads' and len(parts) == 2:
            stem, dot, suffix = parts[1].partition('.')
            if stem in attempts and '.' + suffix in DOWNLOADS:
                out[path] = attempts[stem]
                continue
        out[path] = next((user for p, user in named if path == p or path.startswith(p + '/')), None)
    return out


def user_quota(storage, user):
    """The quota of `user` (E2): `users.storage_mib`, else `MDF_USER_STORAGE_MIB` when it is more than 0, else
    `MDF_STORAGE_MIB`; never more than the quota of the archive. `limit`: `user` when the quota of the user is
    under the one of the archive, else `archive`. None for a user the archive does not have."""
    with storage.connect() as conn:
        row = conn.execute("SELECT storage_mib FROM users WHERE id=?", (user,)).fetchone()
    if row is None:
        return None
    settings = storage.settings
    default = settings.user_storage_mib or settings.storage_mib
    quota = row[0] if row[0] is not None else default
    return {"storage_mib": row[0], "default_mib": default, "effective_mib": min(quota, settings.storage_mib),
            "limit": "user" if quota < settings.storage_mib else "archive", "global_mib": settings.storage_mib}


def usage(storage, user=None, found=None):
    """(bytes of `user`, bytes of the archive): the files of the user plus what its commitments have still to write,
    and all the bytes plus all the commitments, as the two checks of `capacity` count them."""
    found = archive_sizes(storage) if found is None else found
    found_records = records(storage)
    remaining = mine = 0
    for record in found_records:
        left = max(0, record['budget'] - sum(size for path, size in found.items()
                                             if any(path == p or path.startswith(p + '/') for p in record['paths'])))
        remaining += left
        if user is not None and record.get('owner') == user:
            mine += left
    used = 0
    if user is not None:
        of = owners(storage, found, found_records)
        used = sum(size for path, size in found.items() if of[path] == user) + mine
    return used, sum(found.values()) + remaining


def sized(value, unit):
    return '%.1f %s' % (value / (GIB if unit == 'GiB' else MIB), unit)


def needed(what, need, room):
    """The clause of the operation of a refused request, the space of one conversion included when it is checked."""
    parts = (['%d MiB' % -(-need // MIB)] if need else []) + (
        ['the room of one conversion (%d MiB)' % -(-room // MIB)] if room else [])
    return '; this %s needs %s' % (what, ' and '.join(parts)) if parts else ''


def capacity(storage, required=0, found=None, owner=None, room=0, settle=None, what='operation'):
    """Check that `required` bytes more fit: first in the quota of the archive (all the bytes, the database and its
    journal included, plus what every commitment has still to write, `StorageQuotaError`), then on the disk, then,
    with `owner`, in the quota of that user (`UserQuotaError`, MFL053 E2). `room` is part of `required`: the space
    of one conversion, checked and never committed (the commitment of a conversion is taken when the worker claims
    it). The commitment of `settle` (an upload being admitted) counts its bytes only. Returns the bytes found."""
    from .storage import CapacityError, StorageQuotaError, UserQuotaError
    found = archive_sizes(storage) if found is None else found
    found_records = records(storage)
    remaining = mine = 0
    for record in found_records:
        owned = sum(size for path, size in found.items()
                    if any(path == p or path.startswith(p + '/') for p in record['paths']))
        if owned > record['budget']:
            raise CapacityError('Operation exceeded its space commitment')
        left = 0 if settle is not None and record['token'] == settle else record['budget'] - owned
        remaining += left
        if owner is not None and record.get('owner') == owner:
            mine += left
    committed = required + remaining + CONTROL
    total = sum(found.values())
    limit = storage.settings.storage_mib * MIB
    if total + committed > limit:
        unit = 'GiB' if limit >= GIB else 'MiB'
        raise StorageQuotaError(
            'Storage quota of the archive: %s of %s used (the database and its journal included)%s. Free space '
            'with mdf delete or mdf unpin, or raise MDF_STORAGE_MIB with mdf configure, with the product stopped'
            % (sized(total + remaining + CONTROL, unit).split(' ')[0], sized(limit, unit),
               needed(what, required - room, room)))
    if shutil.disk_usage(storage.root).free < committed + storage.settings.reserve_mib * MIB:
        raise CapacityError('Insufficient free disk space; archive preserved')
    if owner is not None:
        quota = user_quota(storage, owner)
        if quota is None:
            from .services import Refused
            raise Refused('user_unknown')
        of = owners(storage, found, found_records)
        used = sum(size for path, size in found.items() if of[path] == owner) + mine
        limit = quota['effective_mib'] * MIB
        if used + required > limit:
            unit = 'GiB' if limit >= GIB else 'MiB'
            raise UserQuotaError(
                'Archive quota of the user %s: %s of %s used%s. Free space with mdf delete or mdf unpin%s'
                % (owner, sized(used, unit).split(' ')[0], sized(limit, unit), needed(what, required - room, room),
                   ', or raise it with mdf quota --storage-mib N' if quota['limit'] == 'user' else ''))
    return total


@contextmanager
def reserve(storage, kind, budget, token=None, paths=(), owner=None, room=0):
    """A commitment of `budget` bytes for `paths`, of the user `owner` (None: of the system: the probe, `configure`,
    a diagnosis). `room`: the space of one conversion, checked with it and never committed (MFL053, E2)."""
    token = token or uuid.uuid4().hex
    name = 'operations/lease-' + uuid.uuid4().hex + '.json'
    pending = name.removesuffix('.json') + '.pending'
    fd = None
    with storage.lock('admission.lock'):
        recover(storage)
        found = archive_sizes(storage)
        owned = sum(size for path, size in found.items()
                    if any(path == p or path.startswith(p + '/') for p in paths))
        if owned > budget:
            from .storage import CapacityError
            raise CapacityError('Operation already exceeds space commitment')
        capacity(storage, budget - owned + 4096 + room, found=found, owner=owner, room=room,
                 what=WHAT.get(kind, 'operation'))
        record = dict(token=token, kind=kind, budget=budget, paths=list(paths), owner=owner)
        try:
            with open_file(storage.root, pending, 'xb') as stream:
                fd = os.dup(stream.fileno())
                fcntl.flock(fd, fcntl.LOCK_EX)
                stream.write((json.dumps(record) + '\n').encode())
                stream.flush()
                os.fsync(fd)
            rename(storage.root, pending, name)
        except BaseException:
            if fd is not None:
                os.close(fd)
            (storage.root / pending).unlink(missing_ok=True)
            (storage.root / name).unlink(missing_ok=True)
            raise
    lease = Lease(storage, record, fd, name)
    try:
        yield lease
    finally:
        lease.close()
