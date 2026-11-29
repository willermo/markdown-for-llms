#!/usr/bin/env python3
"""The start of a RunPod worker of a preset on a global volume (MFL056, plan r3.2 §4, §5 and App. C).

Runs inside the container as `/tmp/mdf-boot.py`, written with `/tmp/mdf-watchdog.py` by the entrypoint of the endpoint
from two compressed values of its env, each checked against its SHA-256 (`providers.global_entrypoint`). It loads the
watchdog unchanged, as a library, as `modal_app.py` and `snapshot.py` do, and repeats the sequence of
`watchdog.start()` with two steps more: the gate of the data center before anything else, and the volume between the
proxy and vLLM. Standard library only, like the watchdog. Only this module touches the volume; vLLM never receives a
path of it: the weights and the archives of the cache are copied to the disk of the container, `HF_HOME=/tmp/hf`, and
the variables of this bootstrap leave the environment before the watchdog builds the one of vLLM from it.

1. The variables of the bootstrap (`BOOT_ENV`) are read and removed from `os.environ`; a fault of this module in
   `MDF_FAULT` (`BOOT_FAULTS`) too, so that the watchdog never sees it.
2. The gate, before any socket: the data center of the worker (`RUNPOD_DC_ID`) among those the arm admitted
   (`MDF_DATA_CENTERS`). A line `mdf_placement` (the data center, whether it is admitted, the number of the admitted, the
   names of the `RUNPOD_*` variables, never their values but the data center's). A data center missing, empty or not
   admitted, or a fault `placement-refused-*`, is a line `mdf_placement_refused` with its closed code, and then no
   watchdog, no server, no port, no access to the volume, no vLLM: with `MDF_REFUSED_WORKER` `exit` the process sleeps
   REFUSED_EXIT_S (so that a live client reads the line), writes `mdf_placement_exit` and exits with 1; with `stay` it
   sleeps and never opens a port. A container started again goes through the gate again.
3. The watchdog: `config`, `Watchdog`, `serve`, `start_line`, `loops` (health 204, W1 runs from here), then the GPU
   (`gpu_names`, `cfg["gpu_names"]`, `mdf_gpu`).
4. The volume (`mdf_volume` lines, each with its `phase`): without a download, the sentinel equal to the SHA-256 of the
   manifest, no file outside the manifest, the archives and the sentinel under `mdf/v1/`, each file copied to the disk
   of the container with its SHA-256 computed in the same reading, the archives of the cache named by the levers copied
   the same way; with the populate (`MDF_ALLOW_DOWNLOAD=1` and the lever `compile-cache-populate`) the sentinel removed
   first, the files outside removed, each file kept, resumed with `curl -C -` (once, then a whole download) or
   downloaded, read again with its SHA-256, the sentinel written last, then the copy. A failed check is the inert mode
   of the watchdog with a closed code (`INERT_CODES`); the proxy answers 503 and the provider stops the idle worker.
5. `watchdog.boot`: the weights on the disk of the container, `use_cache`, vLLM.
6. With `compile-cache-populate`: the archive the watchdog writes on the disk of the container once vLLM is ready is
   copied to the volume under its final name, read again, and its SHA-256 is a line `mdf_volume` `phase` `cache`.

The rule of the inert mode: before every step, every file and at intervals inside every copy the module looks at
`wd.inert`; once a trip of W1 has come it stops. It sets an inert mode of its own under `wd.lock` and only while
`wd.inert` is None, so a code of this module never covers the `mdf_inert` of a trip. A download registers its process
in `wd.download_proc` under the lock, as `watchdog.download` does, so a trip kills it.

Global volumes do not support file locking, atomic rename or hard links (`runpod.storage.0007` of the GPU corpus):
every file is written under its final name, and the sentinel, written last, says the tree is complete.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time

ROOT = "/runpod-volume/mdf/v1"
MOUNT = "/runpod-volume"
WATCHDOG_PATH = "/tmp/mdf-watchdog.py"
SENTINEL = "READY.json"
WEIGHTS_DIR = "weights"
CACHE_DIR = "compile-cache"
ARCHIVE = re.compile(r"torch-compile-[0-9a-f]{64}\.tar")
# the variables of this bootstrap: read here, then out of the environment that the watchdog gives to vLLM
BOOT_ENV = ("MDF_VOLUME", "MDF_WEIGHTS", "MDF_DATA_CENTERS", "MDF_REFUSED_WORKER", "MDF_WATCHDOG_Z", "MDF_BOOT_Z",
            "MDF_BOOT_SHA256")
BOOT_FAULTS = ("placement-refused-exit", "placement-refused-stay", "slow-download")
REFUSED = ("exit", "stay")
REFUSED_EXIT_S = 30
REFUSED_CODES = ("mdf_data_center_unknown", "mdf_outside_data_centers", "mdf_refused_by_fault")
INERT_CODES = ("mdf_volume_missing", "mdf_volume_unverified", "mdf_volume_corrupt", "mdf_volume_write_failed",
               "mdf_download_failed")
BLOCK = 8 << 20                 # the block of every reading and copy: the inert mode is looked at between blocks
FETCH_TICK_S = 10
CURL = ["curl", "-fL", "--retry", "0", "--connect-timeout", "30", "--speed-limit", "1024", "--speed-time", "60",
        "--silent", "--show-error"]
SLOW_RATE = "2M"                # the fault slow-download (P2a): on 22/11 the whole download took 5.3 s
URL = "https://huggingface.co/%s/resolve/%s/%s"


class Stopped(Exception):
    """The inert mode came (a trip of W1, or a code of this module): the preparation stops."""


def manifest_sha256(text):
    """The SHA-256 of the manifest as the env carries it (`MDF_WEIGHTS`, compact JSON): what the sentinel holds."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def manifest_text(doc):
    """The compact JSON of the manifest (`MDF_WEIGHTS`), the same bytes on the laptop and in the worker."""
    return json.dumps(doc, sort_keys=True, separators=(",", ":"))


def load_watchdog(path=WATCHDOG_PATH):
    """The watchdog as a module: the import starts nothing (its `main` runs only as a script)."""
    spec = importlib.util.spec_from_file_location("mdf_watchdog", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def take_boot_env(environ):
    """The variables of the bootstrap and a fault of this module, removed from `environ` (step 1)."""
    boot = {k: environ.pop(k, None) for k in BOOT_ENV}
    fault = environ.get("MDF_FAULT", "")
    if fault in BOOT_FAULTS:
        environ.pop("MDF_FAULT", None)
        boot["fault"] = fault
    else:
        boot["fault"] = ""
    return boot


def placement(environ, boot, log):
    """Step 2, the gate: None when the worker is admitted, else (code, behaviour). Never opens anything."""
    admitted = [x for x in (boot.get("MDF_DATA_CENTERS") or "").split(",") if x]
    dc = environ.get("RUNPOD_DC_ID")
    names = sorted(k for k in environ if k.startswith("RUNPOD_"))
    ok = bool(dc) and dc in admitted
    log("mdf_placement", data_center=dc, admitted=ok, admitted_count=len(admitted), runpod_variables=names)
    behaviour = boot.get("MDF_REFUSED_WORKER") if boot.get("MDF_REFUSED_WORKER") in REFUSED else "stay"
    if boot["fault"] in ("placement-refused-exit", "placement-refused-stay"):
        code, behaviour = "mdf_refused_by_fault", boot["fault"].rpartition("-")[2]
    elif not dc:
        code = "mdf_data_center_unknown"
    elif not ok:
        code = "mdf_outside_data_centers"
    else:
        return None
    log("mdf_placement_refused", code=code, data_center=dc, behaviour=behaviour)
    return code, behaviour


def refused(behaviour, log, sleep=time.sleep, exit=sys.exit):
    """The refused branch: no socket, no volume, no vLLM; `exit` after REFUSED_EXIT_S, `stay` for ever."""
    if behaviour == "exit":
        sleep(REFUSED_EXIT_S)
        log("mdf_placement_exit", code=1, after_s=REFUSED_EXIT_S)
        exit(1)
        return
    while True:
        sleep(3600)


class Volume:
    """The preparation of the volume for one start (App. C.3, C.4): its lines, its inert mode, its copies."""

    def __init__(self, wd, wdm, cfg, boot, root=ROOT, mount=MOUNT, mounts="/proc/mounts", curl=None,
                 clock=time.monotonic, url=URL):
        self.wd, self.wdm, self.cfg, self.boot = wd, wdm, cfg, boot
        self.root, self.mount, self.mounts = Path(root), Path(mount), mounts
        self.curl = list(CURL if curl is None else curl)
        self.clock, self.url = clock, url
        self.text = boot.get("MDF_WEIGHTS") or ""
        self.manifest = json.loads(self.text)
        self.sha = manifest_sha256(self.text)
        self.weights = self.root / WEIGHTS_DIR / self.manifest["revision"]
        self.caches = self.root / CACHE_DIR
        self.local = wdm.snapshot(cfg["hf_home"])
        self.local_cache = wdm.cache_root(cfg)

    # --- lines and the inert mode ------------------------------------------------------------------
    def line(self, phase, **fields):
        self.wdm.log("mdf_volume", phase=phase, since_start=self.wd.since_start(), **fields)

    def check(self):
        if self.wd.inert is not None:
            raise Stopped(self.wd.inert)

    def inert(self, code, **fields):
        """The inert mode of this module, only while none is set (a trip of W1 is never covered)."""
        with self.wd.lock:
            if self.wd.inert is not None:
                raise Stopped(self.wd.inert)
            self.wd.inert, self.wd.ready = code, True
        self.wdm.log("mdf_inert", code=code, since_start=self.wd.since_start(), **fields)
        raise Stopped(code)

    # --- reading the tree ------------------------------------------------------------------------------
    def mount_line(self):
        found = None
        try:
            for raw in Path(self.mounts).read_text().splitlines():
                parts = raw.split()
                if len(parts) >= 4 and (str(self.mount) == parts[1] or str(self.root).startswith(parts[1] + "/")):
                    if found is None or len(parts[1]) > len(found[1]):
                        found = parts
        except OSError:
            found = None
        exists = self.mount.is_dir()
        self.line("mount", exists=exists, mount_point=None if found is None else found[1],
                  fs_type=None if found is None else found[2], options=None if found is None else found[3])
        return exists

    def allowed(self, rel):
        """A path under the root of the volume that the tree may hold: the files of the manifest, an archive of the
        cache, the sentinel, and their directories."""
        parts = rel.split("/")
        names = {f["name"] for f in self.manifest["files"]}
        if rel == SENTINEL:
            return "file"
        if parts[0] == WEIGHTS_DIR:
            if len(parts) == 1 or (len(parts) == 2 and parts[1] == self.manifest["revision"]):
                return "dir"
            if len(parts) == 3 and parts[1] == self.manifest["revision"] and parts[2] in names:
                return "file"
        if parts[0] == CACHE_DIR:
            if len(parts) == 1:
                return "dir"
            if len(parts) == 2 and ARCHIVE.fullmatch(parts[1]):
                return "file"
        return None

    def walk(self):
        """(entries, extraneous): every entry under the root, `rel` -> (kind, bytes); the extraneous ones apart."""
        entries, extra = {}, []
        if not self.root.is_dir():
            return entries, extra
        for parent, dirs, files in os.walk(self.root, followlinks=False):
            for name in sorted(dirs) + sorted(files):
                path = Path(parent) / name
                rel = path.relative_to(self.root).as_posix()
                try:
                    info = os.lstat(path)
                except OSError:
                    continue
                kind = "dir" if stat.S_ISDIR(info.st_mode) else "file" if stat.S_ISREG(info.st_mode) else "other"
                entries[rel] = (kind, info.st_size if kind == "file" else 0)
                if self.allowed(rel) != kind:
                    extra.append(rel)
        return entries, extra

    def tree_line(self):
        entries, extra = self.walk()
        files = sorted((rel, size) for rel, (kind, size) in entries.items() if kind == "file")
        inventory = "".join("%s %d\n" % (rel, size) for rel, size in files).encode("utf-8")
        self.line("tree", files=len(files), bytes=sum(s for _, s in files),
                  inventory_sha256=hashlib.sha256(inventory).hexdigest(), extraneous=len(extra))
        return extra

    # --- reading and copying, with the SHA-256 of the same reading ---------------------------------------
    def digest(self, path):
        h, size = hashlib.sha256(), 0
        with open(path, "rb") as fh:
            while True:
                self.check()
                block = fh.read(BLOCK)
                if not block:
                    break
                h.update(block)
                size += len(block)
        return h.hexdigest(), size

    def copy(self, src, dest):
        """`src` to `dest` (the disk of the container), its SHA-256 and size computed in the same reading."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        h, size = hashlib.sha256(), 0
        with open(src, "rb") as fi, open(dest, "wb") as fo:
            while True:
                self.check()
                block = fi.read(BLOCK)
                if not block:
                    break
                h.update(block)
                size += len(block)
                fo.write(block)
        return h.hexdigest(), size

    def write_volume(self, src, dest):
        """`src` (the disk of the container) to `dest` on the volume under its final name: written, fsync, closed."""
        h, size = hashlib.sha256(), 0
        with open(src, "rb") as fi, open(dest, "wb") as fo:
            while True:
                self.check()
                block = fi.read(BLOCK)
                if not block:
                    break
                h.update(block)
                size += len(block)
                fo.write(block)
            fo.flush()
            os.fsync(fo.fileno())
        return h.hexdigest(), size

    # --- the sentinel -------------------------------------------------------------------------------------
    def sentinel_state(self):
        path = self.root / SENTINEL
        try:
            doc = json.loads(path.read_text())
        except FileNotFoundError:
            return "absent"
        except (OSError, ValueError):
            return "differs"
        return "ok" if isinstance(doc, dict) and doc.get("manifest_sha256") == self.sha else "differs"

    def write_sentinel(self):
        path = self.root / SENTINEL
        data = json.dumps({"manifest_sha256": self.sha, "revision": self.manifest["revision"],
                           "files": len(self.manifest["files"]),
                           "bytes": sum(f["bytes"] for f in self.manifest["files"])}, sort_keys=True).encode("utf-8")
        with open(path, "wb") as fo:
            fo.write(data)
            fo.flush()
            os.fsync(fo.fileno())
        if self.sentinel_state() != "ok":
            raise OSError("the sentinel read back differs")

    # --- a start without a download (a conversion, verify-volume) ------------------------------------------
    def verify_and_copy(self):
        state = self.sentinel_state()
        self.line("sentinel", state=state)
        if state != "ok":
            self.inert("mdf_volume_unverified", why="sentinel " + state)
        extra = self.tree_line()
        if extra:
            self.inert("mdf_volume_unverified", why="extraneous", extraneous=len(extra))
        t0, total = self.clock(), 0
        for f in self.manifest["files"]:
            self.check()
            src, dest = self.weights / f["name"], self.local / f["name"]
            t1 = self.clock()
            try:
                sha, size = self.copy(src, dest)
            except FileNotFoundError:
                self.remove(dest)
                self.inert("mdf_volume_corrupt", file=f["name"], why="absent")
            if size != f["bytes"] or sha != f["sha256"]:
                self.remove(dest)
                self.inert("mdf_volume_corrupt", file=f["name"], bytes=size, expected=f["bytes"],
                           why="size" if size != f["bytes"] else "sha256")
            total += size
            self.line("copy", file=f["name"], bytes=size, seconds=round(self.clock() - t1, 1))
        self.line("verify", ok=True, manifest_sha256=self.sha, files=len(self.manifest["files"]), bytes=total,
                  seconds=round(self.clock() - t0, 1))
        self.copy_caches()

    def copy_caches(self):
        """The archives named by the lever `compile-cache` copied to the disk of the container, each with its SHA-256:
        one that is absent or differs is not used (vLLM compiles, as today), the start goes on."""
        for sha in self.wdm.cache_shas(self.cfg.get("levers")):
            self.check()
            name = "torch-compile-%s.tar" % sha
            src, dest, t1 = self.caches / name, self.local_cache / name, self.clock()
            try:
                got, size = self.copy(src, dest)
            except FileNotFoundError:
                self.line("cache", ok=False, sha256=sha, reason="absent")
                continue
            if got != sha:
                self.remove(dest)
                self.line("cache", ok=False, sha256=sha, reason="sha256_differs", bytes=size)
                continue
            self.line("cache", ok=True, use=True, sha256=sha, bytes=size, seconds=round(self.clock() - t1, 1))

    @staticmethod
    def remove(path):
        try:
            Path(path).unlink()
        except OSError:
            pass

    # --- the populate ----------------------------------------------------------------------------------------
    def populate(self):
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            sentinel = self.root / SENTINEL
            if sentinel.exists():
                sentinel.unlink()
                self.line("sentinel", state="removed")
            else:
                self.line("sentinel", state="absent")
            _, extra = self.walk()
            for rel in sorted(extra, key=lambda r: -r.count("/")):
                path = self.root / rel
                if path.is_dir() and not path.is_symlink():
                    try:
                        path.rmdir()
                    except OSError:
                        continue
                else:
                    path.unlink()
                self.line("extraneous", path=rel, removed=True)
            self.weights.mkdir(parents=True, exist_ok=True)
            self.caches.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.inert("mdf_volume_write_failed", error=type(exc).__name__)
        for f in self.manifest["files"]:
            self.check()
            self.fetch_file(f)
        t0, total = self.clock(), 0
        for f in self.manifest["files"]:
            sha, size = self.digest(self.weights / f["name"])
            if size != f["bytes"] or sha != f["sha256"]:
                self.inert("mdf_download_failed", file=f["name"], why="read back")
            total += size
        self.line("verify", ok=True, manifest_sha256=self.sha, files=len(self.manifest["files"]), bytes=total,
                  seconds=round(self.clock() - t0, 1))
        try:
            self.write_sentinel()
        except OSError as exc:
            self.inert("mdf_volume_write_failed", error=type(exc).__name__, file=SENTINEL)
        self.line("sentinel", state="written")
        self.tree_line()
        t0 = self.clock()
        for f in self.manifest["files"]:
            t1 = self.clock()
            sha, size = self.copy(self.weights / f["name"], self.local / f["name"])
            if size != f["bytes"] or sha != f["sha256"]:
                self.remove(self.local / f["name"])
                self.inert("mdf_volume_corrupt", file=f["name"], why="copy")
            self.line("copy", file=f["name"], bytes=size, seconds=round(self.clock() - t1, 1))

    def size_of(self, path):
        try:
            return os.lstat(path).st_size
        except FileNotFoundError:
            return None

    def right(self, path, f):
        if self.size_of(path) != f["bytes"]:
            return False
        return self.digest(path)[0] == f["sha256"]

    def fetch_file(self, f):
        """One file of the manifest (App. C.3, step 2): its size found goes to the log before any curl."""
        path = self.weights / f["name"]
        found = self.size_of(path)
        if found == f["bytes"] and self.right(path, f):
            action = "keep"
        elif found is not None and 0 < found < f["bytes"]:
            action = "resume"
        elif found is None or found == 0:
            action = "fetch"
        else:
            action = "replace"
        self.line("file", file=f["name"], expected=f["bytes"], found=found, action=action)
        if action == "keep":
            return
        if action == "resume":
            before = found
            code = self.curl_run(f, path, resume=True)
            after = self.size_of(path)
            ok = code == 0 and self.right(path, f)
            self.line("resume", file=f["name"], resume_ok=ok, exit=code, bytes_before=before, bytes_after=after)
            if ok:
                return
        self.remove(path)
        code = self.curl_run(f, path, resume=False)
        if code != 0 or not self.right(path, f):
            self.inert("mdf_download_failed", file=f["name"], exit=code)

    def curl_run(self, f, path, resume):
        """curl in a group of its own, registered in `wd.download_proc` (a trip kills it), `fetch` lines."""
        argv = list(self.curl)
        if resume:
            argv += ["-C", "-"]
        if self.boot.get("fault") == "slow-download":
            argv += ["--limit-rate", SLOW_RATE]
        argv += ["-o", str(path), self.url % (self.manifest["model"], self.manifest["revision"], f["name"])]
        t0 = self.clock()
        with self.wd.lock:
            if self.wd.inert is not None:
                raise Stopped(self.wd.inert)
            proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, start_new_session=True)
            self.wd.download_proc = proc
        self.line("fetch", step="start", file=f["name"], resume=resume, bytes=self.size_of(path) or 0)
        try:
            while True:
                try:
                    proc.wait(timeout=FETCH_TICK_S)
                    break
                except subprocess.TimeoutExpired:
                    pass
                self.line("fetch", step="progress", file=f["name"], bytes=self.size_of(path) or 0,
                          seconds=round(self.clock() - t0, 1))
        finally:
            with self.wd.lock:
                self.wd.download_proc = None
        self.line("fetch", step="end", file=f["name"], exit=proc.returncode, bytes=self.size_of(path) or 0,
                  seconds=round(self.clock() - t0, 1))
        self.check()
        return proc.returncode

    # --- the cache written by the watchdog, copied to the volume (App. C.5) ------------------------------------
    def keep_cache(self, sha):
        t0 = self.clock()
        if sha is None:
            self.line("cache", ok=False, reason="populate_failed", seconds=0.0)
            return None
        name = "torch-compile-%s.tar" % sha
        try:
            self.caches.mkdir(parents=True, exist_ok=True)
            got, size = self.write_volume(self.local_cache / name, self.caches / name)
            back, back_size = self.digest(self.caches / name)
        except Stopped:
            self.line("cache", ok=False, sha256=sha, reason="inert")
            return None
        except OSError as exc:
            self.line("cache", ok=False, sha256=sha, reason=type(exc).__name__)
            return None
        ok = got == sha and back == sha and back_size == size
        self.line("cache", ok=ok, sha256=sha, bytes=size, gpu=self.cfg.get("gpu_names"),
                  seconds=round(self.clock() - t0, 1), reason=None if ok else "read back")
        return sha if ok else None


def with_cache_on_volume(wdm, volume):
    """The populate of the cache of the watchdog (`populate_cache`, started by its supervisor once vLLM is ready),
    followed by the copy of its archive to the volume. The watchdog finds the function by its module name, so the
    module attribute is replaced; the watchdog's file is unchanged."""
    original = wdm.populate_cache

    def populate_and_keep(cfg, *args, **kwargs):
        sha = original(cfg, *args, **kwargs)
        volume.keep_cache(sha)
        return sha
    wdm.populate_cache = populate_and_keep
    return populate_and_keep


def start(environ=None, wdm=None, sleep=time.sleep, exit=sys.exit, volume_kw=None, boot_kw=None):
    """Steps 1-6 of the module docstring; returns the watchdog, or None when the gate refused (`stay` never
    returns, `exit` exits). Nothing here exits after the gate: an error gives the inert mode."""
    environ = os.environ if environ is None else environ
    boot = take_boot_env(environ)
    wdm = load_watchdog() if wdm is None else wdm
    gate = placement(environ, boot, wdm.log)
    if gate is not None:
        refused(gate[1], wdm.log, sleep=sleep, exit=exit)
        return None
    cfg = wdm.config(environ)
    wd = wdm.Watchdog(cfg)
    wd.serve()
    wdm.start_line(wd, cfg, boot="global-volume")
    wd.loops()
    gpu = wdm.gpu_names()
    cfg["gpu_names"] = gpu["names"]
    wdm.log("mdf_gpu", **gpu, since_start=wd.since_start())
    populating = cfg["allow_download"] and "compile-cache-populate" in (cfg.get("levers") or ())
    try:
        vol = Volume(wd, wdm, cfg, boot, **(volume_kw or {}))
        if not vol.mount_line():
            vol.inert("mdf_volume_missing")
        if populating:
            vol.populate()
            with_cache_on_volume(wdm, vol)
        else:
            vol.verify_and_copy()
    except Stopped:
        return wd
    except Exception as exc:                              # an exit would be a crash for the provider
        wdm.log("mdf_error", where="volume", error=type(exc).__name__)
        with wd.lock:
            if wd.inert is None:
                wd.inert, wd.ready = "mdf_volume_unverified", True
                wdm.log("mdf_inert", code="mdf_volume_unverified", since_start=wd.since_start())
        return wd
    if wd.inert is not None:
        return wd
    cfg["allow_download"] = False                         # the watchdog never downloads on a global volume
    wdm.boot(wd, cfg, **(boot_kw or {}))
    return wd


def main():
    start()
    while True:                                           # never exits by itself, as the watchdog
        time.sleep(3600)


if __name__ == "__main__":
    main()
