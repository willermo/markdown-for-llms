"""The volume of a worker of a RunPod preset on a global volume (MFL056, D.1 of the plan, row «Avvio e volume»;
App. C.2-C.5): the populate from an empty volume; interrupted and resumed with the same tree and the same SHA-256; a
resume that fails (exit, bytes, SHA-256) with `resume_ok: false`, one whole download and the right outcome; resume
and download failed (`mdf_download_failed`); a partial file gone, downloaded whole without a `resume` line; a file
corrupt of the same size; the sentinel missing, cut or of another manifest; a file outside the manifest; a file too
long; W1 tripping during the download and during the copy (curl killed, no code of the module over `mdf_inert`, vLLM
not started); `cfg["gpu_names"]` and the cache used; a cache of another SHA-256 not used; the cache copied to the
volume, read back, its line; the environment of vLLM without the root of the volume nor the variables of the
bootstrap; the guard against the drift from `watchdog.start`; the inventory. Synthetic files, a fake curl (no
network: a server with `Range` would need a socket, which the suite forbids), a recording watchdog module."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

try:                                    # MFL056: a module of the run; on its base the tests fail, never the collection
    from markdown_for_llms.gpu import volume_boot as vb
except ImportError:
    vb = None
from markdown_for_llms.gpu import watchdog

sys.path.insert(0, str(Path(__file__).resolve().parent))
import volume_boot_support as sup  # noqa: E402


class Case(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(vb, "gpu/volume_boot.py does not exist")
        self.tmp = Path(tempfile.mkdtemp(prefix="mdf-vb-", dir=os.environ.get("TMPDIR")))
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)
        self.data = sup.files()
        self.src = self.tmp / "src"
        self.src.mkdir()
        for name, data in self.data.items():
            (self.src / name).write_bytes(data)
        self.log = self.tmp / "curl.jsonl"
        self.log.write_text("")
        patcher = mock.patch.dict(os.environ, {})
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_start(self, populate=False, mode="", levers="", wdm=None, fault="", env_extra=None, **start_kw):
        wdm = wdm or sup.FakeWatchdogModule()
        env = sup.environ(self.tmp, self.data, populate=populate, levers=levers, fault=fault)
        env.update(env_extra or {})
        kw = sup.volume_kw(self.tmp, self.src, self.log, mode)
        self.root = Path(kw["root"])
        wd = vb.start(env, wdm=wdm, volume_kw=kw, **start_kw)
        return wdm, wd, env

    def curls(self):
        return [json.loads(x) for x in self.log.read_text().splitlines()]

    def weights(self):
        return self.root / "weights" / watchdog.REVISION

    def local(self):
        return watchdog.snapshot(str(self.tmp / "hf"))

    def expected_tree(self):
        out = {"weights/%s/%s" % (watchdog.REVISION, n): hashlib.sha256(b).hexdigest() for n, b in self.data.items()}
        return out

    def assert_complete(self, wdm, wd):
        self.assertIsNone(wd.inert, wdm.events("mdf_inert"))
        tree = sup.tree(self.root)
        sentinel = tree.pop("READY.json")
        self.assertEqual(tree, self.expected_tree())
        self.assertTrue(sentinel)
        self.assertEqual(sup.tree(self.local()), {n: hashlib.sha256(b).hexdigest() for n, b in self.data.items()})
        self.assertEqual([c[0] for c in wdm.calls][-1], "boot")


class PopulateTests(Case):
    def test_the_populate_from_an_empty_volume(self):
        wdm, wd, _ = self.run_start(populate=True)
        self.assert_complete(wdm, wd)
        files = wdm.events("mdf_volume", phase="file")
        self.assertEqual([(f["file"], f["found"], f["action"]) for f in files],
                         [(n, None, "fetch") for n in self.data])
        self.assertEqual([c["resume"] for c in self.curls()], [False] * 3)
        self.assertTrue(wdm.events("mdf_volume", phase="verify", ok=True))
        self.assertEqual(wdm.events("mdf_volume", phase="sentinel")[-1]["state"], "written")
        sentinel = json.loads((self.root / "READY.json").read_text())
        self.assertEqual(sentinel["manifest_sha256"], vb.manifest_sha256(sup.manifest_text(sup.manifest(self.data))))
        # the size found is in the log before any curl (B2)
        order = [x["event"] + ":" + str(x.get("phase") or x.get("step")) for x in wdm.lines]
        self.assertLess(order.index("mdf_volume:file"), order.index("mdf_volume:fetch"))

    def test_interrupted_and_resumed_gives_the_same_tree(self):
        first, wd, _ = self.run_start(populate=True, mode="model.safetensors=cut=20000")
        self.assertEqual(wd.inert, "mdf_download_failed")
        self.assertEqual(first.calls[-1][0], "gpu_names")           # vLLM never started
        self.assertFalse((self.root / "READY.json").exists())
        partial = (self.weights() / "model.safetensors").stat().st_size
        self.assertEqual(partial, 20000)                             # the partial stays under its final name
        self.assertEqual((self.weights() / "model.safetensors").read_bytes(), self.data["model.safetensors"][:20000])
        again, wd, _ = self.run_start(populate=True)
        self.assert_complete(again, wd)
        f = again.events("mdf_volume", phase="file", file="model.safetensors")[0]
        self.assertEqual((f["found"], f["action"]), (20000, "resume"))
        r = again.events("mdf_volume", phase="resume")[0]
        self.assertEqual((r["resume_ok"], r["bytes_before"], r["bytes_after"]), (True, 20000, 50000))
        self.assertEqual([c["resume"] for c in self.curls()[-1:]], [True])

    def test_a_resume_that_fails_falls_back_to_one_whole_download(self):
        for mode in ("model.safetensors=fail-resume", "model.safetensors=wrong-resume"):
            with self.subTest(mode=mode):
                self.setUp()
                self.weights().mkdir(parents=True, exist_ok=True) if hasattr(self, "root") else None
                kw_root = self.tmp / "volume" / "mdf" / "v1" / "weights" / watchdog.REVISION
                kw_root.mkdir(parents=True)
                (kw_root / "model.safetensors").write_bytes(self.data["model.safetensors"][:1000])
                wdm, wd, _ = self.run_start(populate=True, mode=mode)
                self.assert_complete(wdm, wd)
                r = wdm.events("mdf_volume", phase="resume")
                self.assertEqual(len(r), 1)
                self.assertFalse(r[0]["resume_ok"])
                calls = [c for c in self.curls() if c["file"] == "model.safetensors"]
                self.assertEqual([c["resume"] for c in calls], [True, False])

    def test_resume_and_whole_download_failed(self):
        root = self.tmp / "volume" / "mdf" / "v1" / "weights" / watchdog.REVISION
        root.mkdir(parents=True)
        (root / "model.safetensors").write_bytes(self.data["model.safetensors"][:1000])
        wdm, wd, _ = self.run_start(populate=True, mode="model.safetensors=wrong-resume,model.safetensors=garbage")
        self.assertEqual(wd.inert, "mdf_download_failed")
        self.assertEqual(len([c for c in self.curls() if c["file"] == "model.safetensors"]), 2)
        self.assertNotIn("boot", [c[0] for c in wdm.calls])

    def test_a_partial_file_gone_is_downloaded_whole_without_a_resume_line(self):
        wdm, wd, _ = self.run_start(populate=True)
        (self.weights() / "tokenizer.json").unlink()
        again, wd, _ = self.run_start(populate=True)
        self.assert_complete(again, wd)
        self.assertFalse(again.events("mdf_volume", phase="resume"))
        f = again.events("mdf_volume", phase="file", file="tokenizer.json")[0]
        self.assertEqual((f["found"], f["action"]), (None, "fetch"))
        self.assertEqual([f["action"] for f in again.events("mdf_volume", phase="file")], ["keep", "fetch", "keep"])

    def test_a_file_too_long_or_of_another_sha_is_replaced(self):
        self.run_start(populate=True)
        (self.weights() / "config.json").write_bytes(self.data["config.json"] + b"more")
        data = bytearray(self.data["tokenizer.json"])
        data[5] ^= 1
        (self.weights() / "tokenizer.json").write_bytes(bytes(data))
        again, wd, _ = self.run_start(populate=True)
        self.assert_complete(again, wd)
        self.assertEqual({f["file"]: f["action"] for f in again.events("mdf_volume", phase="file")},
                         {"config.json": "replace", "tokenizer.json": "replace", "model.safetensors": "keep"})

    def test_the_populate_removes_the_sentinel_first_and_the_files_outside(self):
        self.run_start(populate=True)
        (self.root / "notes.txt").write_text("x")
        (self.root / "weights" / "other").mkdir()
        (self.root / "weights" / "other" / "a.bin").write_bytes(b"1")
        again, wd, _ = self.run_start(populate=True)
        self.assert_complete(again, wd)
        self.assertEqual(again.events("mdf_volume", phase="sentinel")[0]["state"], "removed")
        removed = sorted(x["path"] for x in again.events("mdf_volume", phase="extraneous"))
        self.assertEqual(removed, ["notes.txt", "weights/other", "weights/other/a.bin"])

    def test_the_slow_download_fault_limits_the_rate(self):
        exits = []
        wdm, wd, _ = self.run_start(populate=True, fault="placement-refused-exit", sleep=lambda s: None,
                                    exit=exits.append)
        self.assertEqual((wd, wdm.wd, exits), (None, None, [1]))     # refused at the gate: no watchdog at all
        wdm, wd, env = self.run_start(populate=True, fault="slow-download")
        self.assert_complete(wdm, wd)
        self.assertEqual({c["rate"] for c in self.curls()[-3:]}, {"2M"})
        self.assertNotIn("MDF_FAULT", env)                           # a fault of the module never reaches the watchdog


class VerifyTests(Case):
    def populated(self):
        self.run_start(populate=True)
        self.log.write_text("")

    def test_a_start_without_download_copies_with_the_sha(self):
        self.populated()
        __import__("shutil").rmtree(self.tmp / "hf")
        wdm, wd, _ = self.run_start()
        self.assert_complete(wdm, wd)
        self.assertEqual(self.curls(), [])                           # never a download
        self.assertEqual([x["file"] for x in wdm.events("mdf_volume", phase="copy")], list(self.data))
        self.assertTrue(wdm.events("mdf_volume", phase="verify", ok=True))
        t = wdm.events("mdf_volume", phase="tree")[0]
        self.assertEqual((t["files"], t["extraneous"]), (4, 0))

    def test_a_corrupt_file_of_the_same_size(self):
        self.populated()
        data = bytearray(self.data["model.safetensors"])
        data[-1] ^= 1
        (self.weights() / "model.safetensors").write_bytes(bytes(data))
        wdm, wd, _ = self.run_start()
        self.assertEqual(wd.inert, "mdf_volume_corrupt")
        self.assertFalse((self.local() / "model.safetensors").exists())     # the local copy removed
        self.assertNotIn("boot", [c[0] for c in wdm.calls])

    def test_the_sentinel_missing_cut_or_of_another_manifest(self):
        for change in (lambda p: p.unlink(), lambda p: p.write_text(p.read_text()[:10]),
                       lambda p: p.write_text(json.dumps({"manifest_sha256": "0" * 64}))):
            with self.subTest(change=change):
                self.setUp()
                self.populated()
                change(self.root / "READY.json")
                wdm, wd, _ = self.run_start()
                self.assertEqual(wd.inert, "mdf_volume_unverified")
                self.assertIn(wdm.events("mdf_volume", phase="sentinel")[0]["state"], ("absent", "differs"))
                self.assertNotIn("boot", [c[0] for c in wdm.calls])

    def test_a_file_outside_the_manifest(self):
        for rel in ("extra.bin", "compile-cache/notes.txt", "weights/%s/extra.json" % watchdog.REVISION):
            with self.subTest(rel=rel):
                self.setUp()
                self.populated()
                (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
                (self.root / rel).write_bytes(b"x")
                wdm, wd, _ = self.run_start()
                self.assertEqual(wd.inert, "mdf_volume_unverified")
                self.assertEqual(wdm.events("mdf_volume", phase="tree")[0]["extraneous"], 1)

    def test_a_volume_not_mounted(self):
        kw_env = sup.environ(self.tmp, self.data)
        wdm = sup.FakeWatchdogModule()
        kw = sup.volume_kw(self.tmp, self.src, self.log)
        kw["mount"] = str(self.tmp / "nowhere")
        wd = vb.start(kw_env, wdm=wdm, volume_kw=kw)
        self.assertEqual(wd.inert, "mdf_volume_missing")

    def test_the_inventory_does_not_change_between_starts(self):
        self.populated()
        a, _, _ = self.run_start()
        b, _, _ = self.run_start()
        self.assertEqual(a.events("mdf_volume", phase="tree")[0]["inventory_sha256"],
                         b.events("mdf_volume", phase="tree")[0]["inventory_sha256"])


class CacheTests(Case):
    def test_gpu_names_and_a_cache_used_or_not(self):
        self.run_start(populate=True)
        good = b"synthetic archive"
        sha = hashlib.sha256(good).hexdigest()
        (self.root / "compile-cache" / ("torch-compile-%s.tar" % sha)).write_bytes(good)
        bad = "b" * 64
        (self.root / "compile-cache" / ("torch-compile-%s.tar" % bad)).write_bytes(b"not it")
        wdm, wd, _ = self.run_start(levers="compile-cache:%s,compile-cache:%s" % (sha, bad))
        self.assertIsNone(wd.inert)
        boot_cfg = [c[1] for c in wdm.calls if c[0] == "boot"][0]
        self.assertEqual(boot_cfg["gpu_names"], ["NVIDIA RTX A5000"])
        caches = {x["sha256"]: x for x in wdm.events("mdf_volume", phase="cache")}
        self.assertTrue(caches[sha]["ok"])
        self.assertEqual((caches[bad]["ok"], caches[bad]["reason"]), (False, "sha256_differs"))
        local = watchdog.cache_root(boot_cfg)
        self.assertEqual(sorted(p.name for p in local.iterdir()), ["torch-compile-%s.tar" % sha])
        self.assertEqual(str(local), str(self.tmp / "mdf-compile-cache"))     # on the disk of the container

    def test_the_cache_written_is_copied_to_the_volume_and_read_back(self):
        written = {}

        def on_boot(wd, cfg):
            data = b"archive of the compile cache"
            sha = hashlib.sha256(data).hexdigest()
            root = watchdog.cache_root(cfg)
            root.mkdir(parents=True, exist_ok=True)
            (root / ("torch-compile-%s.tar" % sha)).write_bytes(data)
            written["sha"] = sha
            written["result"] = wdm.populate_cache(cfg)               # what the supervisor of the watchdog calls

        wdm = sup.FakeWatchdogModule(on_boot=on_boot)
        wdm.populate_cache = lambda cfg, *a, **k: written["sha"]
        _, wd, _ = self.run_start(populate=True, wdm=wdm)
        self.assertIsNone(wd.inert)
        line = wdm.events("mdf_volume", phase="cache")[-1]
        self.assertEqual((line["ok"], line["sha256"], line["gpu"]), (True, written["sha"], ["NVIDIA RTX A5000"]))
        self.assertTrue((self.root / "compile-cache" / ("torch-compile-%s.tar" % written["sha"])).is_file())
        self.assertEqual(written["result"], written["sha"])

    def test_a_populate_of_the_cache_that_failed_is_said(self):
        def on_boot(wd, cfg):
            wdm.populate_cache(cfg)
        wdm = sup.FakeWatchdogModule(on_boot=on_boot)
        _, wd, _ = self.run_start(populate=True, wdm=wdm)
        line = wdm.events("mdf_volume", phase="cache")[-1]
        self.assertEqual((line["ok"], line["reason"]), (False, "populate_failed"))


class TripTests(Case):
    def test_w1_during_the_download_kills_curl_and_vllm_never_starts(self):
        wdm = sup.FakeWatchdogModule()

        def trip():
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                wd = wdm.wd
                if wd is not None and wd.download_proc is not None:
                    with wd.lock:
                        wd.inert = "mdf_inert"
                        proc = wd.download_proc
                    os.killpg(proc.pid, 9)                          # what `Watchdog.trip` does to a download
                    return
                time.sleep(0.01)
        t = threading.Thread(target=trip)
        t.start()
        _, wd, _ = self.run_start(populate=True, wdm=wdm, mode="*=slow=30")
        t.join()
        self.assertEqual(wd.inert, "mdf_inert")                      # never covered by a code of the module
        self.assertFalse(wdm.events("mdf_inert"))
        self.assertNotIn("boot", [c[0] for c in wdm.calls])

    def test_w1_during_the_copy(self):
        self.run_start(populate=True)
        wdm = sup.FakeWatchdogModule()
        real = vb.Volume.copy
        count = {"n": 0}

        def copy(self_, src, dest):
            count["n"] += 1
            if count["n"] == 2:
                with self_.wd.lock:
                    self_.wd.inert = "mdf_inert"
            return real(self_, src, dest)
        with mock.patch.object(vb.Volume, "copy", copy):
            _, wd, _ = self.run_start(wdm=wdm)
        self.assertEqual(wd.inert, "mdf_inert")
        self.assertFalse(wdm.events("mdf_inert"))
        self.assertNotIn("boot", [c[0] for c in wdm.calls])

    def test_the_inert_mode_of_the_module_never_covers_a_trip(self):
        wdm = sup.FakeWatchdogModule()
        wd = sup.Wd({}, [])
        wd.inert = "mdf_inert"
        vol = vb.Volume.__new__(vb.Volume)
        vol.wd, vol.wdm = wd, wdm
        with self.assertRaises(vb.Stopped):
            vol.inert("mdf_volume_corrupt")
        self.assertEqual(wd.inert, "mdf_inert")
        self.assertFalse(wdm.events("mdf_inert"))


class EnvironmentTests(Case):
    def test_vllm_gets_no_path_of_the_volume_and_no_variable_of_the_bootstrap(self):
        self.run_start(populate=True)
        env = sup.environ(self.tmp, self.data, levers="compile-cache:" + "a" * 64)
        seen = {}

        def boot(wd, cfg, **kw):
            seen["cfg"] = dict(cfg)
            seen["env"] = dict(env)
        wdm = sup.FakeWatchdogModule()
        wdm.boot = boot
        vb.start(env, wdm=wdm, volume_kw=sup.volume_kw(self.tmp, self.src, self.log))
        root = str(self.tmp / "volume")
        self.assertFalse(set(vb.BOOT_ENV) & set(seen["env"]))
        self.assertFalse([k for k, v in seen["env"].items() if root in str(v)])
        self.assertEqual(seen["cfg"]["hf_home"], str(self.tmp / "hf"))
        self.assertFalse(seen["cfg"]["allow_download"])
        argv = watchdog.vllm_argv(seen["cfg"], False)
        self.assertFalse([a for a in argv if root in a])
        env_of_vllm = watchdog.vllm_env(seen["env"], HF_HOME=seen["cfg"]["hf_home"], HF_HUB_OFFLINE="1")
        self.assertFalse([k for k, v in env_of_vllm.items() if root in str(v)])

    def test_the_curl_of_the_module(self):
        self.assertEqual(vb.CURL[:10], ["curl", "-fL", "--retry", "0", "--connect-timeout", "30", "--speed-limit",
                                        "1024", "--speed-time", "60"])
        self.assertEqual(vb.URL % (watchdog.MODEL, watchdog.REVISION, "config.json"),
                         "https://huggingface.co/datalab-to/surya-ocr-2.5/resolve/%s/config.json" % watchdog.REVISION)

    def test_the_manifest_of_the_package_is_coherent_with_the_watchdog(self):
        doc = json.loads((Path(vb.__file__).parent / "data" / "surya-weights.json").read_text())
        self.assertEqual((doc["model"], doc["revision"]), (watchdog.MODEL, watchdog.REVISION))
        names = [f["name"] for f in doc["files"]]
        self.assertEqual(sorted(names), sorted(list(watchdog.FILES) + [watchdog.WEIGHT[0]]))
        weight = [f for f in doc["files"] if f["name"] == watchdog.WEIGHT[0]][0]
        self.assertEqual((weight["bytes"], weight["sha256"]), watchdog.WEIGHT[1:])
        self.assertTrue(all(len(f["sha256"]) == 64 and f["bytes"] > 0 for f in doc["files"]))


class DriftTests(unittest.TestCase):
    """The guard against the drift (prescription of Sol, App. C.2): `watchdog.start` and the module, with the same fake
    dependencies, start the proxy, the controller and supervisor, the identity of the GPU and the boot in the same order
    and with the same configuration; the module adds the gate before and the volume before the boot."""

    def order(self, run):
        calls = []

        class W(watchdog.Watchdog):
            def serve(self, *a, **k):
                calls.append("serve")

            def loops(self):
                calls.append("loops")
        with mock.patch.object(watchdog, "Watchdog", W), \
                mock.patch.object(watchdog, "gpu_names", lambda: calls.append("gpu_names") or {"names": ["G"]}), \
                mock.patch.object(watchdog, "boot", lambda wd, cfg, *a, **k: calls.append(("boot", cfg["gpu_names"],
                                                                                            cfg["port"]))), \
                mock.patch.object(watchdog, "start_line", lambda wd, cfg, **e: calls.append("start_line")), \
                mock.patch.object(watchdog, "log", lambda *a, **k: None):
            run()
        return calls

    def setUp(self):
        self.assertIsNotNone(vb, "gpu/volume_boot.py does not exist")

    def test_the_same_order_and_configuration(self):
        env = {"PORT": "8000", "MDF_PROVIDER": "runpod", "HF_HOME": "/tmp/hf-drift"}
        today = self.order(lambda: watchdog.start(watchdog.config(env)))
        with tempfile.TemporaryDirectory() as tmp:
            data = sup.files()
            benv = sup.environ(tmp, data)
            benv.update(env, HF_HOME=str(Path(tmp) / "hf"))
            ours = self.order(lambda: vb.start(benv, wdm=watchdog, volume_kw={"mount": str(Path(tmp) / "none")}))
        self.assertEqual(today, ["serve", "start_line", "loops", "gpu_names", ("boot", ["G"], 8000)])
        self.assertEqual(ours, ["serve", "start_line", "loops", "gpu_names"])     # the volume is missing: no boot

    def test_a_copy_that_blocks_does_not_delay_w1(self):
        """W1 counts from the construction of the watchdog, before the volume: a long copy is inside W1."""
        rules = watchdog.Rules(dict(watchdog.RULES, **watchdog.DEFAULTS["runpod"]), 100.0)
        self.assertEqual(rules.t0, 100.0) if hasattr(rules, "t0") else None
        src = Path(vb.__file__).read_text()
        start = src[src.index("def start("):]
        self.assertLess(start.index("wdm.Watchdog(cfg)"), start.index("Volume("))
        self.assertLess(start.index("wd.loops()"), start.index("Volume("))


class DriftSuccessTests(Case):
    """SOL-DIFF-C3: the guard against the drift on the path that succeeds. A valid volume, the real module of the
    watchdog (only `serve`, `loops`, `gpu_names`, `boot`, `start_line` and `log` record), the copy blocked while W1
    counts: the module reaches `boot` in the order of `watchdog.start`, with the same arguments and configuration, the
    volume between the identity of the GPU and the boot."""

    def record(self, run, block=None):
        calls, now = [], [1000.0]
        boots, built = [], []

        class W(watchdog.Watchdog):
            def __init__(self, cfg):
                super().__init__(cfg, clock=lambda: now[0])
                calls.append("Watchdog")
                built.append(self)

            def serve(self, *a, **k):
                calls.append("serve")

            def loops(self):
                calls.append("loops")

        def boot(*args, **kwargs):
            bound = __import__("inspect").signature(real_boot).bind(*args, **kwargs)
            bound.apply_defaults()
            got = dict(bound.arguments)
            calls.append("boot")
            boots.append({"cfg": dict(got.pop("cfg")), "wd": got.pop("wd"), "rest": got})
        real_boot = watchdog.boot
        real_copy = vb.Volume.copy

        def copy(self_, src, dest):
            calls.append("copy")
            if block is not None and not block["done"]:
                block["done"] = True
                block["in_copy"].set()
                if not block["release"].wait(20):
                    raise AssertionError("the copy was never released")
            return real_copy(self_, src, dest)
        with mock.patch.object(watchdog, "Watchdog", W), \
                mock.patch.object(watchdog, "gpu_names", lambda: calls.append("gpu_names") or {"names": ["G"]}), \
                mock.patch.object(watchdog, "boot", boot), \
                mock.patch.object(watchdog, "start_line", lambda wd, cfg, **e: calls.append(("start_line", e))), \
                mock.patch.object(watchdog, "log", lambda *a, **k: None), \
                mock.patch.object(vb.Volume, "copy", copy):
            result = {}
            t = threading.Thread(target=lambda: result.update(wd=run()))
            t.start()
            if block is not None:
                self.assertTrue(block["in_copy"].wait(20), "the copy never started")
                block["check"](calls, built[0], now)
                block["release"].set()
            t.join(30)
            self.assertFalse(t.is_alive())
        return calls, boots, result.get("wd")

    def test_the_successful_start_reaches_boot_as_the_watchdog_does(self):
        self.run_start(populate=True)                             # the volume, populated and sealed
        __import__("shutil").rmtree(self.tmp / "hf")
        env = sup.environ(self.tmp, self.data)
        kw = sup.volume_kw(self.tmp, self.src, self.log)
        plain = {k: v for k, v in env.items() if k not in vb.BOOT_ENV}   # what the watchdog would see alone
        seen = {}

        def during_the_copy(calls, wd, now):
            """W1 is active: it counts from the construction of the watchdog, before the volume, and covers the copy."""
            seen["calls"] = list(calls)
            self.assertEqual(wd.rules.t0, wd.t_start)
            w1 = wd.cfg["w1_s"]
            now[0] = wd.t_start + w1 - 1
            self.assertIsNone(wd.rules.step(now[0], False, {}, 0))
            self.assertEqual(wd.rules.step(wd.t_start + w1, False, {}, 0), "W1")
            self.assertIsNone(wd.inert)
            now[0] = wd.t_start + 1
        block = {"done": False, "in_copy": threading.Event(), "release": threading.Event(), "check": during_the_copy}
        ours, ours_boot, wd = self.record(lambda: vb.start(env, wdm=watchdog, volume_kw=kw), block=block)
        today, today_boot, _ = self.record(lambda: watchdog.start(watchdog.config(dict(plain))))
        self.assertEqual(seen["calls"], ["Watchdog", "serve", ("start_line", {"boot": "global-volume"}), "loops",
                                         "gpu_names", "copy"])
        self.assertIsNone(wd.inert)
        self.assertEqual(today, ["Watchdog", "serve", ("start_line", {}), "loops", "gpu_names", "boot"])
        self.assertEqual([("start_line", {}) if isinstance(c, tuple) else c for c in ours if c != "copy"], today)
        self.assertEqual(ours.index("copy"), ours.index("gpu_names") + 1)
        self.assertEqual(ours.count("copy"), len(self.data))
        self.assertEqual(len(ours_boot), 1)
        self.assertIs(ours_boot[0]["wd"], wd)
        self.assertEqual(ours_boot[0]["rest"], today_boot[0]["rest"])                # argv and download_argv
        self.assertEqual(ours_boot[0]["cfg"], today_boot[0]["cfg"])                  # the whole configuration
        self.assertEqual((ours_boot[0]["cfg"]["gpu_names"], ours_boot[0]["cfg"]["allow_download"]), (["G"], False))
        self.assertEqual(sup.tree(self.local()), {n: hashlib.sha256(b).hexdigest() for n, b in self.data.items()})
        self.assertFalse([k for k in vb.BOOT_ENV if k in env])                     # out of what vLLM inherits


if __name__ == "__main__":
    unittest.main()
