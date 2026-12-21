"""`mdf config put FILE` and `mdf config get NAME --out FILE` (MFL053, D1, E14): the files of `config/` in the state
volume, `servers.json` and the CA files of the GPU servers of the user (`*.pem`), until MFL052 makes servers.json from
the env file. The state is a named volume (`<p>_mdf-state`): these are the only ways in and out, behind the thin
recipes `make config-put FILE=...` and `make config-get NAME=... OUT=...`, which mount the one file or folder of the
call in a one-off container without network or key.

`put` reads the file without following a link (a regular file of at most 1 MiB), refuses a private key in it (a CA
file holds a certificate, never a key), validates `servers.json` with the reader of the worker (the shape of its
document with `engine.servers.shape`, then `engine.servers.load` for its default and each endpoint, as a container of
the product reads it: no endpoint on the loopback of the host; a table without entries passes), writes
`config/.<name>.tmp` with mode 0600, syncs it and renames it over `config/<name>`. `get` writes a new file 0600 that
must not exist. Neither prints a content; the effect comes with `make restart`.
"""
import os
from pathlib import Path
import re
import stat
import sys

from .files import directory

NAME_RE = re.compile(r"(?:servers\.json|[A-Za-z0-9][A-Za-z0-9._-]*\.pem)\Z")
MAX_BYTES = 1 << 20


class ConfigError(ValueError):
    pass


def checked_name(name):
    if not isinstance(name, str) or not NAME_RE.match(name) or len(name) > 255:
        raise ConfigError("the name of a file of config/ is servers.json or <name>.pem ([A-Za-z0-9._-], not starting "
                          "with a dot)")
    return name


def _read(path):
    """The bytes of the regular file `path`, opened without following a link, at most MAX_BYTES."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError as exc:
        raise ConfigError("%s cannot be opened (a link, or not there): %s" % (Path(path).name, exc.strerror)) from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ConfigError("%s is not a regular file" % Path(path).name)
        chunks, size = [], 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_BYTES:
                raise ConfigError("%s is larger than 1 MiB" % Path(path).name)
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def validate(name, data, path):
    """A private key is refused in any file; a `.pem` holds a certificate; `servers.json` is read by the reader of the
    worker, every endpoint as a container of the product reads it. `path`: the file with these bytes."""
    if b"PRIVATE KEY" in data:
        raise ConfigError("%s holds a private key: it never goes into the state (a CA file holds the certificate "
                          "alone)" % name)
    if name.endswith(".pem"):
        if b"-----BEGIN CERTIFICATE-----" not in data:
            raise ConfigError("%s holds no certificate (-----BEGIN CERTIFICATE-----)" % name)
        return
    import json
    from .engine import servers
    from .engine.codes import EngineError
    from .gpu import presets
    table = presets.endpoint_table()
    try:
        try:
            doc = json.loads(data)
        except ValueError:
            servers.load(path, None, presets=table, host_loopback=False)      # refuses it: not JSON
            raise
        # the shape of the document always (C-CONFIG), also for a table without entries, which is accepted
        servers.shape(doc)
        for endpoint in ([None] if "default" in doc else []) + list(doc["servers"]):
            servers.load(path, endpoint, presets=table, host_loopback=False)
    except EngineError as exc:
        raise ConfigError("servers.json is refused by the reader of the worker: %s" % (exc.detail or exc.code.value)) \
            from None


def put(source, state="/state"):
    """Writes `config/<name of source>` of the state. Returns the line to print."""
    name = checked_name(Path(source).name)
    data = _read(source)
    if b"PRIVATE KEY" in data:                       # before anything is written
        validate(name, data, None)
    with directory(Path(state) / "config", create=True) as fd:
        if os.fstat(fd).st_uid != os.getuid():
            raise ConfigError("config/ of the state is not a folder of this user")
        temporary = "." + name + ".tmp"
        out = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600,
                      dir_fd=fd)
        try:
            os.fchmod(out, 0o600)
            view = memoryview(data)
            while view:
                view = view[os.write(out, view):]
            os.fsync(out)
        finally:
            os.close(out)
        try:
            validate(name, data, Path(state) / "config" / temporary)
            os.replace(temporary, name, src_dir_fd=fd, dst_dir_fd=fd)
        except BaseException:
            os.unlink(temporary, dir_fd=fd)
            raise
        os.fsync(fd)
    return "config: %s written (%d B): make restart applies it" % (name, len(data))


def get(name, out, state="/state"):
    """Writes the file `config/<name>` of the state into `out`, a new file 0600. Returns its size."""
    name = checked_name(name)
    data = _read(Path(state) / "config" / name)
    out = Path(out)
    with directory(out.parent) as fd:
        try:
            target = os.open(out.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600,
                             dir_fd=fd)
        except FileExistsError:
            raise ConfigError("%s is already there: it is never overwritten" % out.name) from None
        try:
            os.fchmod(target, 0o600)
            view = memoryview(data)
            while view:
                view = view[os.write(target, view):]
            os.fsync(target)
        finally:
            os.close(target)
        os.fsync(fd)
    return len(data)


def main(args):
    try:
        if args.action == "put":
            print(put(args.file, args.state))
        else:
            get(args.name, args.out, args.state)
        return 0
    except (ValueError, OSError) as exc:
        print("config: %s" % exc, file=sys.stderr)
        return 1
