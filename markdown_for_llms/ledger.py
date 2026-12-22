"""The spend ledgers with a cap in a folder of the host (MFL067 B, INF176): the side of the containers.

The two ledgers that carry a cap, `gpu-ledger/` (the rented GPUs) and `bench/runs/` (the bench), are the folder
MDF_COMPOSE_LEDGER_DIR of the host, bind-mounted on /state/gpu-ledger and /state/bench/runs of `worker` and `cli`
(compose.yaml): the backup of the home takes them while the product runs, which it never does for the volumes of
rootless Docker. The host (scripts/env-preflight.sh) checks the folder before every command that mounts it, and makes
it only aside, in a sibling `.<name>.<kind>-partial` published by one rename, its `receipt` written last. These
commands run in the one-off containers of the profile `admin` (no network, no key, no socket), the product stopped:

  mdf ledger move --into /ledger --from LABEL
      the two trees of the state volume (/state, read-only) copied into the sibling /ledger: files 0600, folders 0700,
      the empty ones too, bench/runs always; the manifest of the move (`moved-from-volume.sha256`, the lines of the
      fingerprint) and the receipt `made=moved`, everything synced. LABEL is `<project>_mdf-state@<ID of the daemon>`.
  mdf ledger clean --ledger /ledger --confirm F --from LABEL --check
      read only: the copy left in the volume is still the one moved (fingerprint F), and the folder holds every file
      of the manifest, the same or, for a `spend.jsonl*`, extended. It prints the lines of the mark of a cleaning
      (`spend=<bytes> state/<path>`), which the host writes into the folder (`cleaning`) before anything is removed.
      A folder the product has used since the move may not hold a receipt, a lock or a report as it was: it stops all
      the same, and the message gives the two ways out (`check_held`).
  mdf ledger clean --ledger /ledger --confirm F --from LABEL
      with the mark there (Q1): what is left in the volume is a part of the manifest, each file with its hash, and the
      folder still holds the files of the manifest; then gpu-ledger/ and bench/runs/ of the volume are emptied, the
      two mount points kept. A stop in the middle leaves the mark: the same command resumes.

The fingerprint F is one formula (E3): a line `<sha256>  state/<tree>/<path>` for every regular file of gpu-ledger/
and bench/runs/, sorted by path (bytes, as `LC_ALL=C sort -k2`), and F the SHA-256 of the lines; the same in the
volume, in the folder and in SHA256SUMS of a backup (`grep -E '  state/(gpu-ledger|bench/runs)/' SHA256SUMS |
LC_ALL=C sort -k2 | sha256sum`). A name with a backslash or a line break is refused (`archive_backup.checked`): it
would change the line of `sha256sum`.
"""
from datetime import datetime, timezone
import hashlib
import os
import re
import shutil
import stat
import sys

from . import archive_backup as ab
from .storage import StorageError

TREES = ("gpu-ledger", "bench/runs")
RECEIPT, MANIFEST, CLEANING, OPERATION = "receipt", "moved-from-volume.sha256", "cleaning", "operation"
EMPTY = hashlib.sha256(b"").hexdigest()
LABEL_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,127}_mdf-state@[A-Za-z0-9][A-Za-z0-9:-]{0,127}\Z")
LINE_RE = re.compile(r"([0-9a-f]{64})  state/(.+)\Z")
SPEND_RE = re.compile(r"spend=([0-9]{1,15}) state/(.+)\Z")
MADE = ("moved", "new", "restored")


class LedgerError(StorageError):
    """A ledger operation that stops: the message says what is left and how to go on."""


def in_trees(rel):
    return any(rel == tree or rel.startswith(tree + "/") for tree in TREES)


def is_spend(rel):
    """A ledger of spend (`spend.jsonl`, and the files next to it whose name starts so): appended to, never rewritten."""
    return rel.rpartition("/")[2].startswith("spend.jsonl")


def _key(rel):
    return rel.encode("utf-8", "surrogateescape")


# --- the trees and their fingerprint ---------------------------------------------------------------------------

def scan(root_fd):
    """The regular files of the two trees under `root_fd` ({path: (sha256, bytes)}) and their folders (the two roots
    of the trees always counted, `bench` never). A link or a special file, a name `checked` refuses, an entry of
    another user stop."""
    files, folders = {}, set(TREES)
    for tree in TREES:
        if not ab._exists(root_fd, tree):
            continue
        parent, _, leaf = tree.rpartition("/")
        pfd = ab._open_dir(root_fd, parent)
        try:
            if ab._kind(pfd, leaf, tree) != "dir":
                raise LedgerError("%s is not a folder" % tree)
        finally:
            os.close(pfd)
        found, dirs = [], []
        ab._tree(root_fd, tree, found, dirs)
        folders.update(dirs)
        for rel in found:
            digest, size, _ = ab._read(root_fd, rel)
            files[rel] = (digest, size)
    return files, folders


def lines(files):
    """The lines of the fingerprint, sorted by path as `LC_ALL=C sort -k2` sorts them."""
    return ["%s  state/%s\n" % (files[rel][0] if isinstance(files[rel], tuple) else files[rel], rel)
            for rel in sorted(files, key=_key)]


def fingerprint(files):
    return hashlib.sha256("".join(lines(files)).encode("utf-8", "surrogateescape")).hexdigest()


# --- the files of the folder -----------------------------------------------------------------------------------

def _small(root_fd, rel, limit=1 << 20):
    try:
        return ab._bytes(root_fd, rel, limit).decode("utf-8")
    except UnicodeDecodeError:
        raise LedgerError("%s is not text" % rel) from None


def fields(text, what):
    """`key=value` lines, each key once."""
    found = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if not sep or key in found:
            raise LedgerError("%s: a line is not key=value, or a key is twice in it" % what)
        found[key] = value
    return found


def read_receipt(root_fd):
    if not ab._exists(root_fd, RECEIPT):
        raise LedgerError("the ledger folder has no receipt: it was not made by make (ledger-move, up LEDGER=new or "
                          "restore LEDGER=new)")
    doc = fields(_small(root_fd, RECEIPT), RECEIPT)
    if doc.get("made") not in MADE or not ab.SHA_RE.match(doc.get("fingerprint", "")) \
            or not re.fullmatch(r"[0-9]{1,9}", doc.get("files", "")):
        raise LedgerError("the receipt of the ledger folder is not one (made, files, fingerprint): look at it")
    return doc


def read_manifest(root_fd, receipt):
    """The manifest of the move ({path: sha256}); its fingerprint is the one of the receipt."""
    if not ab._exists(root_fd, MANIFEST):
        raise LedgerError("the manifest of the move (%s) is missing in the ledger folder: look at it" % MANIFEST)
    files = {}
    for line in _small(root_fd, MANIFEST, 64 << 20).splitlines():
        match = LINE_RE.match(line)
        if not match or not in_trees(ab.checked(match.group(2))) or match.group(2) in files:
            raise LedgerError("%s: a line is not `<sha256>  state/<path>` of a ledger, or a path is twice" % MANIFEST)
        files[match.group(2)] = match.group(1)
    if fingerprint(files) != receipt["fingerprint"] or len(files) != int(receipt["files"]):
        raise LedgerError("the manifest of the move does not give the fingerprint of the receipt: look at the folder")
    return files


def read_mark(root_fd):
    """The mark of a cleaning begun (Q1), or None: its fingerprint, its volume and the bytes of the spend files."""
    if not ab._exists(root_fd, CLEANING):
        return None
    head, sizes = [], {}
    for line in _small(root_fd, CLEANING).splitlines():
        match = SPEND_RE.match(line)
        if match:
            sizes[ab.checked(match.group(2))] = int(match.group(1))
        else:
            head.append(line)
    doc = fields("\n".join(head), CLEANING)
    if not ab.SHA_RE.match(doc.get("fingerprint", "")) or not LABEL_RE.match(doc.get("volume", "")):
        raise LedgerError("the mark of a cleaning (%s) is not one: look at it" % CLEANING)
    doc["sizes"] = sizes
    return doc


def _prefix(root_fd, rel, size):
    """The SHA-256 of the first `size` bytes of the file `rel`, or None when it is shorter."""
    digest, seen = hashlib.sha256(), [0]

    def sink(chunk):
        room = size - seen[0]
        if room > 0:
            digest.update(chunk[:room])
        seen[0] += len(chunk)
    ab._read(root_fd, rel, sink)
    return digest.hexdigest() if seen[0] >= size else None


def held(root_fd, manifest, sizes):
    """Every file of the manifest is in the folder: the same, or for a `spend.jsonl*` extended (its first bytes, as
    many as the copy moved, have the hash of the manifest)."""
    for rel in sorted(manifest, key=_key):
        if not ab._exists(root_fd, rel):
            raise LedgerError("%s is missing in the ledger folder: stopped, nothing was removed" % rel)
        digest, size, _ = ab._read(root_fd, rel)
        if digest == manifest[rel]:
            continue
        if is_spend(rel) and rel in sizes and size > sizes[rel] and _prefix(root_fd, rel, sizes[rel]) == manifest[rel]:
            continue
        raise LedgerError("%s in the ledger folder differs from the copy moved: stopped, nothing was removed" % rel)


def check_held(root_fd, manifest, sizes, label):
    """`held` before a cleaning begins, with what to do when it stops. The ledgers of the spend first, whatever comes
    first by name: one that is cut, changed or missing has no way out to suggest, since the copy in the volume may be
    the good one. Any other file (a receipt of a volume, the lock of a session, a report) changes with an ordinary use
    of the product after the move: nothing is lost, and there are two ways out."""
    spend = {rel: digest for rel, digest in manifest.items() if is_spend(rel) and not rel.endswith(".lock")}
    try:
        held(root_fd, spend, sizes)
    except LedgerError as exc:
        raise LedgerError("%s. It is a ledger of the spend, which the product only appends to: look at the two files, "
                          "the one of the folder and the copy in the volume, and remove neither" % exc) from None
    try:
        held(root_fd, manifest, sizes)
    except LedgerError as exc:
        raise LedgerError(
            "%s. The product, used after make ledger-move, can change or remove a receipt, a lock or a report; the "
            "ledgers of the spend are whole. Two ways:\n"
            "  1. leave the copy in the volume: it is harmless, and each start says that it is there;\n"
            "  2. make backup, then make clean-archive CONFIRM=<id of the archive> and docker volume rm %s, then make "
            "restore BACKUP=<that backup>: the ledger folder stays as it is, the cache of the bench is lost.\n"
            "See docs/how-to/run-in-containers.md, \"The spend ledgers on the host\""
            % (exc, label.partition("@")[0])) from None


# --- writing into a sibling ------------------------------------------------------------------------------------

def empty_staging(path):
    """The sibling of an operation emptied for a resume, its `operation` kept (the host checked whose it is, Q7)."""
    with ab._root(path, writable=True) as fd:
        names = ab._entries(fd)
    for name in names:
        if name == OPERATION:
            continue
        entry = os.path.join(path, name)
        info = os.lstat(entry)
        if stat.S_ISDIR(info.st_mode):
            shutil.rmtree(entry)
        else:
            os.unlink(entry)


def make_trees(root_fd, folders=()):
    for rel in ("gpu-ledger", "bench", "bench/runs") + tuple(sorted(folders, key=_key)):
        ab._close(ab._open_dir(root_fd, rel, create=True))


def write_receipt(root_fd, made, origin, files):
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    body = ("made=%s\nat=%s\nfrom=%s\nfiles=%d\nfingerprint=%s\n" % (made, now, origin, len(files), fingerprint(files)))
    data = body.encode("utf-8")
    ab._write(root_fd, RECEIPT, lambda sink: sink(data), replace=True)


def sync_all(root_fd, files, folders):
    ab._sync_folders(root_fd, [""] + ["gpu-ledger", "bench", "bench/runs"] + list(folders)
                     + [rel.rpartition("/")[0] for rel in files])


def check_copy(root_fd, want, folders, what):
    """The copy aside read back: the same files with the same hashes, the same folders (E2, Q6)."""
    files, dirs = scan(root_fd)
    if {rel: v[0] for rel, v in files.items()} != {rel: (v[0] if isinstance(v, tuple) else v) for rel, v in want.items()}:
        raise LedgerError("the copy of the ledgers differs from %s: stopped; the folder made aside is not published" % what)
    if dirs != set(folders) | set(TREES):
        raise LedgerError("the folders of the copy of the ledgers differ from %s: stopped" % what)
    return files


# --- the commands ----------------------------------------------------------------------------------------------

def move(state, into, label):
    """`mdf ledger move`: the ledgers of the state volume into the sibling `into`. Returns (files, fingerprint)."""
    if not LABEL_RE.match(label or ""):
        raise LedgerError("--from is <project>_mdf-state@<ID of the daemon>")
    with ab._root(state) as state_fd:
        files, folders = scan(state_fd)
        if not files:
            raise LedgerError("the state volume holds no spend ledger: nothing to move (make up LEDGER=new makes an "
                              "empty folder)")
        before = fingerprint(files)
        empty_staging(into)
        with ab._root(into, writable=True) as dst:
            make_trees(dst, folders)
            for rel in sorted(files, key=_key):
                found = ab._copy(state_fd, rel, dst, rel)
                if found[:2] != files[rel]:
                    raise LedgerError("%s changed in the state volume during the move: stopped (make ledger-move "
                                      "again)" % rel)
            manifest = "".join(lines(files)).encode("utf-8", "surrogateescape")
            ab._write(dst, MANIFEST, lambda sink: sink(manifest), replace=True)
            check_copy(dst, files, folders, "the state volume")
            again, _ = scan(state_fd)
            if fingerprint(again) != before:
                raise LedgerError("the state volume changed during the move: stopped (make ledger-move again, with "
                                  "the product stopped)")
            sync_all(dst, files, folders)
            write_receipt(dst, "moved", label, files)
            os.fsync(dst)
    return len(files), before


def clean(state, ledger, confirm, label, check):
    """`mdf ledger clean` (Q1). With `check`: the conditions, read only, and the lines of the mark. Without: the mark
    there, the residue a part of the manifest, the folder holding it; then the volume emptied. Returns the lines."""
    if not LABEL_RE.match(label or ""):
        raise LedgerError("--from is <project>_mdf-state@<ID of the daemon>")
    with ab._root(ledger) as lfd:
        receipt = read_receipt(lfd)
        if receipt["made"] != "moved" or receipt.get("from") != label:
            raise LedgerError("the ledger folder was not moved from this state volume (%s): nothing to empty" % label)
        if confirm != receipt["fingerprint"]:
            raise LedgerError("CONFIRM is not the fingerprint of the move (%s)" % receipt["fingerprint"])
        manifest = read_manifest(lfd, receipt)
        mark = read_mark(lfd)
        with ab._root(state, writable=not check) as sfd:
            files, folders = scan(sfd)
            if check:
                if mark is not None:
                    raise LedgerError("a cleaning has begun (the mark %s is in the folder): the same command "
                                      "resumes it" % CLEANING)
                if fingerprint(files) != confirm:
                    raise LedgerError("the copy in the state volume is not the one moved (its fingerprint is %s): "
                                      "stopped, nothing was removed" % fingerprint(files))
                sizes = {rel: files[rel][1] for rel in manifest if is_spend(rel)}
                check_held(lfd, manifest, sizes, label)
                return (["files=%d" % len(files), "fingerprint=%s" % confirm]
                        + ["spend=%d state/%s" % (sizes[rel], rel) for rel in sorted(sizes, key=_key)])
            if mark is None or mark["fingerprint"] != confirm or mark["volume"] != label:
                raise LedgerError("no mark of a cleaning of this volume and fingerprint in the folder: stopped")
            for rel, (digest, _) in files.items():
                if manifest.get(rel) != digest:
                    raise LedgerError("%s in the state volume is not a file of the manifest with its hash: stopped, "
                                      "look at it" % rel)
            held(lfd, manifest, mark["sizes"])
            return ["emptied=%d" % empty_trees(sfd, files, folders)]


def _remove(root_fd, rel, remove):
    """`remove` (os.unlink or os.rmdir) of `rel`, its folder synced. A refusal of the system names `rel`: left to go up,
    it would be said of the root of the volume, which opened well (`archive_backup._root`)."""
    folder, _, name = rel.rpartition("/")
    try:
        fd = ab._open_dir(root_fd, folder)
        try:
            remove(name, dir_fd=fd)
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError as exc:
        raise LedgerError("%s in the state volume cannot be removed: %s" % (rel, exc.strerror)) from None


def empty_trees(root_fd, files, folders):
    """The files of the two trees removed, then their folders from the bottom up; the two mount points stay."""
    removed = 0
    for rel in sorted(files, key=_key):
        _remove(root_fd, rel, os.unlink)
        removed += 1
    for rel in sorted(set(folders) - set(TREES), key=lambda r: (-r.count("/"), _key(r))):
        _remove(root_fd, rel, os.rmdir)
    left, _ = scan(root_fd)
    if left:
        raise LedgerError("the state volume still holds %d spend-ledger files after the cleaning: stopped" % len(left))
    return removed


# --- the command line ------------------------------------------------------------------------------------------

def main(args):
    """`mdf ledger move|clean` (cli.py hands them here, before any setting is read): `key=value` lines on stdout, the
    reason of a stop on stderr; exit 0, or 1 for a stop. What it writes is private to the user (umask 077)."""
    previous = os.umask(0o077)
    try:
        if args.action == "move":
            count, value = move(args.state, args.into, args.origin)
            print("files=%d\nfingerprint=%s" % (count, value))
        else:
            print("\n".join(clean(args.state, args.ledger, args.confirm, args.origin, args.check)))
        return 0
    except (StorageError, ValueError, OSError) as exc:
        print("ledger %s: %s" % (args.action, exc), file=sys.stderr)
        return 1
    finally:
        os.umask(previous)
