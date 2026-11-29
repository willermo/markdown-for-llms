"""Support of the tests of `gpu/volume_boot.py` (MFL056): a small synthetic manifest with its files, the environment of a
worker, a recording stand-in of the watchdog module (its pure functions are the real ones; the server, the loops, the
GPU and `boot` record their call), and the fake curl. No network, no socket."""
import hashlib
import json
import os
from pathlib import Path
import sys
import threading

from markdown_for_llms.gpu import watchdog

HERE = Path(__file__).resolve().parent
FAKE_CURL = [sys.executable, "-I", "-B", str(HERE / "fake_curl.py")]


def files(sizes=(("config.json", 300), ("tokenizer.json", 2000), ("model.safetensors", 50000))):
    """{name: bytes} of a synthetic model, deterministic."""
    out = {}
    for n, (name, size) in enumerate(sizes):
        seed = hashlib.sha256(name.encode()).digest()
        out[name] = (seed * (size // len(seed) + 1))[:size]
    return out


def manifest(data):
    return {"schema": 1, "model": watchdog.MODEL, "revision": watchdog.REVISION, "source": "synthetic",
            "files": [{"name": n, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()} for n, b in data.items()]}


def manifest_text(doc):
    return json.dumps(doc, sort_keys=True, separators=(",", ":"))


class Wd:
    """What the module needs of a Watchdog: the lock, the inert mode, the process of a download, the clock."""

    def __init__(self, cfg, calls):
        self.cfg, self.calls = cfg, calls
        self.lock = threading.Lock()
        self.inert, self.ready, self.download_proc, self.process = None, False, None, None
        calls.append(("Watchdog", None))

    def serve(self, *a, **k):
        self.calls.append(("serve", None))
        return 8000

    def loops(self):
        self.calls.append(("loops", None))

    def since_start(self):
        return 0.0


class FakeWatchdogModule:
    """The watchdog module as `volume_boot` uses it: `config`, `snapshot`, `cache_root`, `cache_shas`, `levers`, the
    real ones; `Watchdog`, `gpu_names`, `boot`, `start_line` and `log` record. `on_boot(wd, cfg)` runs in `boot`."""

    def __init__(self, gpu=("NVIDIA RTX A5000",), on_boot=None):
        self.calls, self.lines, self.gpu, self.on_boot = [], [], list(gpu), on_boot
        self.config, self.snapshot, self.cache_root = watchdog.config, watchdog.snapshot, watchdog.cache_root
        self.cache_shas, self.levers = watchdog.cache_shas, watchdog.levers
        self.populate_cache = lambda cfg, *a, **k: None
        self.wd = None

    def Watchdog(self, cfg):
        self.wd = Wd(cfg, self.calls)
        return self.wd

    def start_line(self, wd, cfg, **extra):
        self.calls.append(("start_line", extra))

    def gpu_names(self):
        self.calls.append(("gpu_names", None))
        return {"names": list(self.gpu), "uuids": ["GPU-0"], "source": "fake"}

    def boot(self, wd, cfg, **kw):
        self.calls.append(("boot", dict(cfg)))
        if self.on_boot is not None:
            self.on_boot(wd, cfg)

    def log(self, event, **fields):
        self.lines.append(dict(fields, event=event))

    def events(self, event, **match):
        return [x for x in self.lines if x["event"] == event and all(x.get(k) == v for k, v in match.items())]


def environ(tmp, data, dc="CA-MTL-1", admitted="CA-MTL-1,EU-SE-1", refused="exit", populate=False, levers="",
            fault=""):
    """The environment of a worker of the preset: that of `providers.global_env`, with a synthetic manifest."""
    env = {"PATH": os.environ.get("PATH", "/usr/bin"), "PORT": "8000", "HF_HOME": str(Path(tmp) / "hf"),
           "HF_HUB_OFFLINE": "1", "TMPDIR": str(tmp), "VLLM_CACHE_ROOT": str(Path(tmp) / "vllm"),
           "MDF_PROVIDER": "runpod", "MDF_ALLOW_DOWNLOAD": "1" if populate else "0",
           "MDF_WATCHDOG_SHA256": "0" * 64, "MDF_WATCHDOG_Z": "z", "MDF_BOOT_Z": "z", "MDF_BOOT_SHA256": "0" * 64,
           "MDF_VOLUME": str(Path(tmp) / "volume" / "mdf" / "v1"), "MDF_WEIGHTS": manifest_text(manifest(data)),
           "MDF_DATA_CENTERS": admitted, "MDF_REFUSED_WORKER": refused,
           "RUNPOD_POD_ID": "synthetic-pod", "RUNPOD_ENDPOINT_ID": "synthetic-endpoint"}
    if dc is not None:
        env["RUNPOD_DC_ID"] = dc
    lev = ",".join(x for x in (levers, "compile-cache-populate" if populate else "") if x)
    if lev:
        env["MDF_LEVERS"] = lev
    if fault:
        env["MDF_FAULT"] = fault
    return env


def volume_kw(tmp, src, curl_log, mode=""):
    """The keywords of `volume_boot.Volume` for a test: the root under `tmp`, a mounts table that names it, the fake
    curl reading `src`."""
    tmp = Path(tmp)
    mount = tmp / "volume"
    mount.mkdir(exist_ok=True)
    mounts = tmp / "mounts"
    mounts.write_text("fuse.globalfs %s fuse rw,nosuid,nodev 0 0\n" % mount)
    os.environ["FAKE_CURL_SRC"], os.environ["FAKE_CURL_LOG"], os.environ["FAKE_CURL_MODE"] = str(src), str(curl_log), mode
    return {"root": str(mount / "mdf" / "v1"), "mount": str(mount), "mounts": str(mounts), "curl": FAKE_CURL}


def tree(root):
    """{relative path: sha256} of the files under `root`."""
    root = Path(root)
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}
