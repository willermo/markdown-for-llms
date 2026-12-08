"""The GPU presets (MFL023 A3): the versioned file and its closed schema, the values equal to the constants of the
session code, the presets an instance may enable, and the file in the wheel. MFL051 B: the presets of a GPU of the
user (`gpu-local`, `gpu-remote`), without rate, volume, data center or lever, and the pure table of the traits.
MFL056: the schema 2 (`data_centers`, `refused_worker`), the two RunPod presets on a global volume born `designed`, the
status `designed` never enabled, `experimental` enabled."""
import ast
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from markdown_for_llms.gpu import codes, presets
from markdown_for_llms.gpu import providers as pv
from markdown_for_llms.gpu import watchdog

ROOT = Path(__file__).resolve().parents[3]
GPU = ROOT / "markdown_for_llms" / "gpu"


def constant(module, name):
    """A constant of a module of the package read from its source, never imported (`modal_app` imports the SDK of
    Modal, `drivers` the measurement tools)."""
    tree = ast.parse((GPU / (module + ".py")).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError("%s.%s not found" % (module, name))


class Base(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads(presets.PATH.read_text(encoding="utf-8"))

    def refused(self, doc, code=codes.GPU_PRESET_INVALID):
        with self.assertRaises(codes.GpuError) as ctx:
            presets.check(doc)
        self.assertEqual(ctx.exception.code, code)
        return ctx.exception

    def changed(self, name, change):
        doc = copy.deepcopy(self.doc)
        change(doc["presets"][name])
        return doc

    def rented(self):
        return [n for n, p in self.doc["presets"].items() if p["provider"] in ("runpod", "modal")]


class TheFileTests(Base):
    def test_the_presets_of_mfl023(self):
        found = presets.load()
        self.assertEqual(sorted(found), ["gpu-local", "gpu-remote", "modal-base", "runpod-serverless-global",
                                         "runpod-serverless-global-wide", "runpod-serverless-volume-dc",
                                         "runpod-serverless-volume-eu-se-1"])
        self.assertEqual({n: p["status"] for n, p in found.items()}, {
            "modal-base": "supported", "runpod-serverless-volume-dc": "superseded",
            "runpod-serverless-volume-eu-se-1": "superseded", "gpu-local": "supported", "gpu-remote": "supported",
            "runpod-serverless-global": "supported", "runpod-serverless-global-wide": "designed"})
        old = found["runpod-serverless-volume-eu-se-1"]
        self.assertEqual(old["superseded_by"], "runpod-serverless-volume-dc")
        # MFL058 (App. F.3 of the plan): the global preset met the criteria C1-C7; Montréal "to be retired" until the
        # deletion of its resources is attested (App. H), never "removed" here
        self.assertEqual((found["runpod-serverless-volume-dc"]["superseded_by"],
                          found["runpod-serverless-volume-dc"]["reason"]),
                         ("runpod-serverless-global", "the global preset met the criteria of the live tests of November "
                          "and December 2026; the network volume of CA-MTL-1 is to be retired"))
        self.assertEqual((old["data_center"], old["volume"]["class"]), ("EU-SE-1", "STANDARD"))
        dc = found["runpod-serverless-volume-dc"]
        self.assertEqual((dc["data_center"], dc["volume"]["class"], dc["volume"]["size_gb"]),
                         ("CA-MTL-1", "HIGH_PERFORMANCE", 10))
        self.assertEqual((dc["levers"]["arm_ahead_s"], found["modal-base"]["levers"]["arm_ahead_s"]), (420, None))
        self.assertEqual((found["modal-base"]["seconds"]["ready_within"], found["modal-base"]["seconds"]["cold_start_s"]),
                         (900, 480))

    def test_the_values_equal_the_constants_of_the_session_code(self):
        image = constant("modal_app", "IMAGE")
        for name, p in presets.load().items():
            with self.subTest(preset=name):
                self.assertEqual(p["image"], pv.IMAGE)
                self.assertEqual(p["image"], image)
                self.assertEqual(p["model"]["id"], watchdog.MODEL)
                self.assertEqual(p["model"]["revision"], watchdog.REVISION)
                self.assertEqual(p["model"]["vllm"], constant("drivers", "VLLM_VERSION"))
                if p["provider"] in ("local", "remote"):
                    # MFL051 B: the same image and model as the rented GPUs, nothing rented
                    self.assertEqual((p["volume"], p["rate"], p["data_center"], p["mode"]), (None, None, None, "server"))
                    continue
                self.assertEqual(p["rate"]["usd_per_s"], str(pv.RATES[p["provider"]]))
                if presets.is_global(p):
                    # MFL056: the global volume of the presets, no class and no size (`GlobalVolume` of the schema)
                    self.assertEqual((p["volume"]["name"], p["volume"]["size_gb"], p["gpu"]["group"]),
                                     ("mdf-surya-weights-global", None, pv.POOL))
                    continue
                self.assertEqual(p["volume"]["name"], pv.VOLUME)
                if p["provider"] == "runpod":
                    self.assertEqual((p["gpu"]["group"], p["volume"]["size_gb"]), (pv.POOL, pv.VOLUME_GB))
                else:
                    self.assertEqual(p["gpu"]["group"], list(pv.MODAL_GPUS))

    def test_the_compile_caches_of_the_supported_presets_are_the_levers_adopted(self):
        """MFL049 (d): the SHA-256 of the caches live in the presets; the levers of an arm without `--levers` are those
        of the supported presets. MFL058: 4a4e4b48 for RunPod, the archive of the global volume (MFL056 P2b), since
        the global preset is the supported one; 6222ea36 (CA-MTL-1) and d3818054 (EU-SE-1, deleted) stay in their
        superseded presets."""
        self.assertEqual(watchdog.cache_shas(watchdog.levers(pv.DEFAULT_LEVERS)), sorted(presets.compile_caches()))
        self.assertIn("4a4e4b489b7c16c148646da1c80506c926b17326723def433a050bcbbafa8911", pv.DEFAULT_LEVERS)
        self.assertNotIn("6222ea36b0e660ccbd89b25386a30aab3dbaec14231bd36e7aae4f3b9751e7f4", pv.DEFAULT_LEVERS)
        self.assertNotIn("d38180544831bf3c0d1a45712e25f125ff4d18a9929012376f844a2224e0ff73", pv.DEFAULT_LEVERS)
        self.assertEqual(pv.levers_text(pv.DEFAULT_LEVERS), pv.DEFAULT_LEVERS)

    def test_the_endpoint_fields_of_a_preset(self):
        fields = presets.endpoint_fields(presets.load()["modal-base"])
        self.assertEqual(fields, {
            "server": "vllm", "model": "datalab-to/surya-ocr-2.5", "revision": watchdog.REVISION,
            "pins": {"vllm": "0.25.1"}, "parallel": 32, "gpu": "L4,A10G", "rate_usd_per_s": "0.00036772",
            "rate_source": "https://modal.com/pricing (A10G, 2 cores, 16 GiB)", "rate_date": "2026-11-20",
            "ready_within": 900, "read_timeout": 140, "page_seconds": 30, "cold_start_s": 480, "w1_s": 900,
            "tail_idle_s": 90, "tail_fault_s": 225})
        table = presets.endpoint_table()
        self.assertEqual(table["runpod-serverless-global"]["fields"]["gpu"], "AMPERE_24")
        self.assertEqual({n: e["refusal"] for n, e in table.items()}, {
            "modal-base": None, "runpod-serverless-volume-dc": codes.GPU_PRESET_SUPERSEDED, "gpu-local": None,
            "gpu-remote": None, "runpod-serverless-volume-eu-se-1": codes.GPU_PRESET_SUPERSEDED,
            "runpod-serverless-global": None,
            "runpod-serverless-global-wide": codes.GPU_PRESET_UNVERIFIED})
        self.assertEqual({n: (e["kind"], e["key_env"]) for n, e in table.items()}, {
            "modal-base": ("modal", ["MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET"]),
            "runpod-serverless-volume-dc": ("runpod", ["RUNPOD_API_KEY"]),
            "runpod-serverless-volume-eu-se-1": ("runpod", ["RUNPOD_API_KEY"]),
            "runpod-serverless-global": ("runpod", ["RUNPOD_API_KEY"]),
            "runpod-serverless-global-wide": ("runpod", ["RUNPOD_API_KEY"]),
            "gpu-local": ("gpu", []), "gpu-remote": ("user", ["GPU_SERVER_KEY"])})

    def test_the_endpoint_fields_of_a_gpu_of_the_user(self):
        """MFL051 B: no rate and none of the seconds that bound a spend; the seconds of a conversion stay."""
        fields = presets.endpoint_fields(presets.load()["gpu-local"])
        self.assertEqual(fields, {
            "server": "vllm", "model": "datalab-to/surya-ocr-2.5", "revision": watchdog.REVISION,
            "pins": {"vllm": "0.25.1"}, "parallel": 32, "gpu": "NVIDIA 24 GB, CUDA 13", "rate_usd_per_s": None,
            "rate_source": None, "rate_date": None, "ready_within": 900, "read_timeout": 300, "page_seconds": 30,
            "cold_start_s": None, "w1_s": None, "tail_idle_s": None, "tail_fault_s": None})
        self.assertEqual(presets.endpoint_fields(presets.load()["gpu-remote"]), fields)

    def test_the_traits_of_the_providers(self):
        """MFL051 B (App. A, rilievo H): a pure table; only a rented GPU costs and arms; only the local GPU keeps the
        page images on this machine."""
        found = presets.load()
        self.assertEqual({n: presets.traits(p) for n, p in found.items() if p["status"] == "supported"}, {
            "modal-base": {"costs": True, "arms": True, "leaves_machine": True},
            "runpod-serverless-global": {"costs": True, "arms": True, "leaves_machine": True},
            "gpu-local": {"costs": False, "arms": False, "leaves_machine": False},
            "gpu-remote": {"costs": False, "arms": False, "leaves_machine": True}})
        self.assertEqual(set(presets.TRAITS), set(presets.PROVIDERS))
        self.assertEqual((presets.costs(found["gpu-remote"]), presets.leaves_machine(found["gpu-remote"])),
                         (False, True))


class TheSchemaTests(Base):
    def test_a_field_more_or_less_refuses_the_file(self):
        for name in self.rented():
            for change in (lambda p: p.update(extra=1), lambda p: p.pop("measures"),
                           lambda p: p["volume"].update(extra=1), lambda p: p["seconds"].pop("idle_s"),
                           lambda p: p["model"].pop("vllm"), lambda p: p["rate"].update(currency="USD")):
                with self.subTest(preset=name, change=change):
                    self.refused(self.changed(name, change))
        self.refused(dict(self.doc, schema=1))           # MFL056: the schema 2; a file of the schema 1 or 3 is refused
        self.refused(dict(self.doc, schema=3))
        self.refused(dict(self.doc, extra=1))
        self.refused({"schema": 2, "presets": {}})
        for name in ("gpu-local", "gpu-remote"):
            for change in (lambda p: p.update(extra=1), lambda p: p.pop("measures"),
                           lambda p: p["seconds"].pop("idle_s"), lambda p: p["model"].pop("vllm")):
                with self.subTest(preset=name, change=change):
                    self.refused(self.changed(name, change))

    def test_a_gpu_of_the_user_rents_nothing(self):
        """MFL051 B: a rate, a volume, a data center, a lever or a second that bounds a spend refuses the file, and so
        does the mode of a rented GPU."""
        rp = self.doc["presets"]["runpod-serverless-volume-dc"]
        for name in ("gpu-local", "gpu-remote"):
            for change in (lambda p: p.update(rate=copy.deepcopy(rp["rate"])),
                           lambda p: p.update(volume=copy.deepcopy(rp["volume"])),
                           lambda p: p.update(data_center="CA-MTL-1"), lambda p: p.update(mode="serverless"),
                           lambda p: p["levers"].update(arm_ahead_s=420),
                           lambda p: p["levers"].update(compile_cache=list(rp["levers"]["compile_cache"])),
                           lambda p: p["seconds"].update(idle_s=60), lambda p: p["seconds"].update(w1_s=900),
                           lambda p: p["seconds"].update(ready_within=None)):
                with self.subTest(preset=name, change=change):
                    self.refused(self.changed(name, change))
        self.refused(self.changed("modal-base", lambda p: p.update(mode="server")))
        self.refused(self.changed("modal-base", lambda p: p.update(rate=None)))
        self.refused(self.changed("runpod-serverless-volume-dc", lambda p: p.update(volume=None)))

    def test_the_nullable_fields(self):
        modal = "modal-base"
        self.refused(self.changed(modal, lambda p: p["volume"].update({"class": "STANDARD"})))
        self.refused(self.changed(modal, lambda p: p["volume"].update(size_gb=10)))
        self.refused(self.changed(modal, lambda p: p.update(data_center="EU-SE-1")))
        rp = "runpod-serverless-volume-dc"
        # MFL058 (D3): the rules of a network volume on Montréal made supported in a test document (superseded in the
        # file since MFL058: a supported preset has neither superseded_by nor reason)
        self.doc["presets"][rp].update(status="supported", superseded_by=None, reason=None)
        self.assertEqual(presets.check(self.doc)[rp]["status"], "supported")
        for change in (lambda p: p["volume"].update({"class": None}), lambda p: p["volume"].update(size_gb=None),
                       lambda p: p.update(data_center=None), lambda p: p["volume"].update({"class": "FAST"})):
            with self.subTest(change=change):
                self.refused(self.changed(rp, change))
        self.refused(self.changed(rp, lambda p: p.update(superseded_by="modal-base")))
        self.refused(self.changed(rp, lambda p: p.update(reason="old")))
        old = "runpod-serverless-volume-eu-se-1"
        self.refused(self.changed(old, lambda p: p.update(superseded_by=None)))
        self.refused(self.changed(old, lambda p: p.update(superseded_by="nope")))
        self.refused(self.changed(old, lambda p: p.update(reason=None)))
        self.assertEqual(len(presets.check(self.changed(rp, lambda p: p["levers"].update(arm_ahead_s=None)))), 7)

    def test_no_experimental_lever_in_a_preset(self):
        for lever in ("snapshot", "flashboot", "skip_mm_profiling"):
            with self.subTest(lever=lever):
                self.refused(self.changed("modal-base", lambda p: p["levers"].update({lever: True})))
        self.refused(self.changed("modal-base", lambda p: p["levers"].update(compile_cache=["nope"])))
        self.refused(self.changed("modal-base", lambda p: p["levers"].update(compile_cache="29012f5b")))

    def test_values_outside_their_form(self):
        rp = "runpod-serverless-volume-dc"
        for change in (lambda p: p.update(status="beta"), lambda p: p.update(provider="aws"),
                       lambda p: p.update(mode="pod"), lambda p: p.update(server="llamacpp"),
                       lambda p: p.update(parallel=0), lambda p: p.update(image="vllm/vllm-openai:latest"),
                       lambda p: p["model"].update(revision="main"), lambda p: p["rate"].update(usd_per_s=0.0002),
                       lambda p: p["rate"].update(usd_per_s="1.5"), lambda p: p["rate"].update(date="22/11/2026"),
                       lambda p: p["seconds"].update(ready_within=600), lambda p: p["seconds"].update(w1_s=True),
                       lambda p: p["gpu"].update(group=[]), lambda p: p["volume"].update(type="local"),
                       lambda p: p["measures"].append({"what": "x"})):
            with self.subTest(change=change):
                self.refused(self.changed(rp, change))

    def test_a_global_volume_is_valid_on_runpod_and_refused_on_modal(self):
        """MFL056 (rewritten by decision, D.3 of the plan): RunPod on a global volume is a valid preset; Modal on a global
        volume stays recognized and refused (`gpu_volume_unsupported`)."""
        found = presets.load()
        self.assertTrue(presets.is_global(found["runpod-serverless-global"]))
        self.assertIsNone(presets.refusal(dict(found["runpod-serverless-global"], status="experimental")))
        doc = self.changed("modal-base", lambda p: p["volume"].update(type="global"))
        self.assertEqual(presets.refusal(presets.check(doc)["modal-base"]), codes.GPU_VOLUME_UNSUPPORTED)
        self.assertFalse(presets.is_global(presets.check(doc)["modal-base"]))

    def test_the_file_unreadable(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "presets.json"
            bad.write_text("{not json")
            with self.assertRaises(codes.GpuError) as ctx:
                presets.load(bad)
            self.assertEqual(ctx.exception.code, codes.GPU_PRESET_INVALID)
            with self.assertRaises(codes.GpuError):
                presets.load(Path(tmp) / "missing.json")


class EnableTests(Base):
    def test_supported_and_experimental_presets_are_enabled(self):
        """MFL056 (rewritten by decision, D.3 of the plan, D5): `supported` and `experimental` presets are enabled,
        `designed` (`gpu_preset_unverified`) and `superseded` are not."""
        found = presets.load()
        self.assertEqual(presets.enable(["modal-base", "runpod-serverless-global"], found),
                         ["modal-base", "runpod-serverless-global"])
        self.assertEqual(presets.enable(["gpu-local", "gpu-remote"], found), ["gpu-local", "gpu-remote"])
        self.assertEqual(presets.enable([], found), [])
        experimental = presets.check(self.changed("runpod-serverless-global", lambda p: p.update(status="experimental")))
        self.assertEqual(presets.enable(["runpod-serverless-global"], experimental), ["runpod-serverless-global"])
        glob = presets.check(self.changed("modal-base", lambda p: p["volume"].update(type="global")))
        for names, table, code in (
                (["runpod-serverless-volume-eu-se-1"], found, codes.GPU_PRESET_SUPERSEDED),
                (["nope"], found, codes.GPU_PRESET_UNKNOWN),
                (["modal-base", "modal-base"], found, codes.GPU_PRESET_INVALID),
                (["runpod-serverless-global-wide"], found, codes.GPU_PRESET_UNVERIFIED),
                (["runpod-serverless-global-wide"], experimental, codes.GPU_PRESET_UNVERIFIED),
                (["modal-base"], glob, codes.GPU_VOLUME_UNSUPPORTED)):
            with self.subTest(names=names, code=code):
                with self.assertRaises(codes.GpuError) as ctx:
                    presets.enable(names, table)
                self.assertEqual(ctx.exception.code, code)

    def test_the_superseded_preset_of_mfl058_is_refused(self):
        """MFL058 (D3): the preset of the network volume of CA-MTL-1, superseded by the global one, is never enabled,
        alone or with others; a test table where it is supported enables it (the twins of the network profile)."""
        found = presets.load()
        self.assertEqual(presets.refusal(found["runpod-serverless-volume-dc"]), codes.GPU_PRESET_SUPERSEDED)
        for names in (["runpod-serverless-volume-dc"], ["modal-base", "runpod-serverless-volume-dc"],
                      ["runpod-serverless-global", "runpod-serverless-volume-dc"]):
            with self.subTest(names=names):
                with self.assertRaises(codes.GpuError) as ctx:
                    presets.enable(names, found)
                self.assertEqual(ctx.exception.code, codes.GPU_PRESET_SUPERSEDED)
                self.assertIn("runpod-serverless-volume-dc", str(ctx.exception))
        test_table = presets.check(self.changed("runpod-serverless-volume-dc", lambda p: p.update(
            status="supported", superseded_by=None, reason=None)))
        self.assertEqual(presets.enable(["runpod-serverless-volume-dc"], test_table), ["runpod-serverless-volume-dc"])

    def test_the_codes_are_closed(self):
        self.assertEqual(len(set(codes.CODES)), 13)                 # MFL056: three more
        with self.assertRaises(ValueError):
            codes.GpuError("something_else")
        from markdown_for_llms.engine.codes import Code
        self.assertFalse((set(codes.CODES) - {codes.PROVIDER_NOT_IDLE}) & {c.value for c in Code})


class GlobalPresetTests(Base):
    """MFL056 (D.1 of the plan, row Preset): the two presets on a global volume and their closed fields."""

    SAME = ("provider", "mode", "image", "model", "server", "parallel", "rate", "seconds")

    def test_the_three_runpod_presets_differ_only_by_volume_and_placement(self):
        """D4: the same provider, GPU group, image, model, rate, seconds and arm ahead; they differ only by the volume,
        the data center(s), the refused branch, the status, the cache, the measures and the GPU observed."""
        found = presets.load()
        today = found["runpod-serverless-volume-dc"]
        for name in ("runpod-serverless-global", "runpod-serverless-global-wide"):
            with self.subTest(preset=name):
                p = found[name]
                for key in self.SAME:
                    self.assertEqual(p[key], today[key], key)
                self.assertEqual((p["gpu"]["group"], p["gpu"]["memory_gb"]), (today["gpu"]["group"], 24))
                self.assertEqual(p["levers"]["arm_ahead_s"], today["levers"]["arm_ahead_s"])
                self.assertEqual((p["data_center"], p["volume"]), (None, {"type": "global", "class": None,
                                                                          "name": "mdf-surya-weights-global",
                                                                          "size_gb": None}))
                self.assertEqual(p["refused_worker"], "exit")
        # MFL056 M6: the commit of data after P2v (P2g accepted on the billed spend, E-4): the GPU seen, the compile
        # cache of P2b verified by P2v; MFL058: its measures (`MeasuresTests`) and, with C1-C7 true, supported; the
        # wide one stays designed
        state = {n: (found[n]["status"], found[n]["levers"]["compile_cache"], found[n]["measures"],
                     found[n]["gpu"]["observed"]) for n in ("runpod-serverless-global", "runpod-serverless-global-wide")}
        self.assertEqual(state, {
            "runpod-serverless-global": ("supported",
                                         ["4a4e4b489b7c16c148646da1c80506c926b17326723def433a050bcbbafa8911"],
                                         MeasuresTests.GLOBAL, ["NVIDIA RTX A5000"]),
            "runpod-serverless-global-wide": ("designed", [], [], [])})
        self.assertEqual(found["runpod-serverless-global"]["data_centers"], ["CA-MTL-1", "EU-SE-1", "US-CA-2", "US-IL-1"])
        self.assertLess(set(found["runpod-serverless-global"]["data_centers"]),
                        set(found["runpod-serverless-global-wide"]["data_centers"]))
        for name, p in found.items():
            if not presets.is_global(p):
                self.assertEqual((p["data_centers"], p["refused_worker"]), (None, None), name)

    def test_the_rules_of_data_centers_and_refused_worker(self):
        g = "runpod-serverless-global"
        for change in (lambda p: p.update(data_centers=None), lambda p: p.update(data_centers=[]),
                       lambda p: p.update(data_centers=["CA-MTL-1", "CA-MTL-1"]),
                       lambda p: p.update(data_centers="CA-MTL-1"), lambda p: p.update(data_centers=["ca mtl"]),
                       lambda p: p.update(data_centers=[1]), lambda p: p.update(refused_worker=None),
                       lambda p: p.update(refused_worker="restart"), lambda p: p.update(data_center="CA-MTL-1"),
                       lambda p: p["volume"].update({"class": "STANDARD"}), lambda p: p["volume"].update(size_gb=10)):
            with self.subTest(change=change):
                self.refused(self.changed(g, change))
        self.assertEqual(presets.check(self.changed(g, lambda p: p.update(refused_worker="stay")))[g]["refused_worker"],
                         "stay")
        for name in ("runpod-serverless-volume-dc", "modal-base", "gpu-local"):
            for change in (lambda p: p.update(data_centers=["CA-MTL-1"]), lambda p: p.update(refused_worker="exit")):
                with self.subTest(preset=name, change=change):
                    self.refused(self.changed(name, change))

    def test_a_designed_preset_is_listed_and_never_enabled(self):
        found = presets.load()
        for name in ("runpod-serverless-global-wide",):
            self.assertEqual(presets.refusal(found[name]), codes.GPU_PRESET_UNVERIFIED)
            with self.assertRaises(codes.GpuError) as ctx:
                presets.enable([name], found)
            self.assertEqual(ctx.exception.code, codes.GPU_PRESET_UNVERIFIED)
        # MFL058: the restricted one is supported in the file, so it is enabled as it is
        self.assertIsNone(presets.refusal(found["runpod-serverless-global"]))
        self.assertEqual(presets.enable(["runpod-serverless-global"], found), ["runpod-serverless-global"])
        # an experimental preset is enabled; the compile caches of the levers adopted stay those of the supported ones
        doc = self.changed("runpod-serverless-global", lambda p: p.update(status="experimental"))
        doc["presets"]["runpod-serverless-global"]["levers"]["compile_cache"] = ["a" * 64]
        table = presets.check(doc)
        self.assertEqual(presets.enable(["runpod-serverless-global"], table), ["runpod-serverless-global"])
        self.assertNotIn("a" * 64, presets.compile_caches(table))

    def test_the_codes_of_mfl056(self):
        self.assertEqual((codes.GPU_PRESET_UNVERIFIED, codes.GPU_VOLUME_UNVERIFIED, codes.WORKER_OUTSIDE_DATA_CENTERS),
                         ("gpu_preset_unverified", "gpu_volume_unverified", "worker_outside_data_centers"))
        self.assertEqual(presets.STATUSES, ("supported", "experimental", "designed", "superseded"))
        self.assertEqual((presets.SCHEMA, self.doc["schema"]), (2, 2))


class MeasuresTests(unittest.TestCase):
    """MFL058 (App. F.1 of the plan, corrections of F2): the measures of the live tests of 2026-11-30 and 2026-12-01,
    ranges rounded outward from the raw values, each with the last day it was taken; the GPU billed as GPU seconds and
    their cost at the list price with its source and date, never an amount of the bill of the account."""

    A5000 = "NVIDIA RTX A5000"
    G, M = "MFL058, colds on a global volume", "MFL058, colds in CA-MTL-1"
    BILLED = ("GPU seconds billed for a cold session with D19, and their cost at the list price of 0.75 $/h (RunPod "
              "catalogue, 2026-11-30)")
    GLOBAL = [
        {"what": "readiness from the request, cold, D19, on 2026-11-30 and 2026-12-01",
         "value": "409.6-624.4 s (6 colds)", "date": "2026-12-01", "hardware": A5000, "source": G},
        {"what": "D19 (7 pages) converted, cold", "value": "435.3-648.8 s (6 colds)", "date": "2026-12-01",
         "hardware": A5000, "source": G},
        {"what": "copy and verification of the weights from the global volume", "value": "9.2-40.1 s (7 workers)",
         "date": "2026-12-01", "hardware": A5000, "source": G},
        {"what": "32 concurrent pages (CA-MTL-1)", "value": "12.1 s", "date": "2026-11-30", "hardware": A5000,
         "source": G},
        {"what": BILLED, "value": "244.0-307.0 s, 5.08-6.40 cents (6 colds)", "date": "2026-12-01",
         "hardware": A5000, "source": G}]
    MONTREAL = [
        {"what": "readiness from the request, cold, with the engine (D18)", "value": "349.8-704.8 s",
         "date": "2026-11-22", "hardware": A5000, "source": "MFL045, colds in CA-MTL-1"},
        {"what": "32 concurrent pages (EU-SE-1)", "value": "14.35 s", "date": "2026-11-21", "hardware": A5000,
         "source": "MFL033 N5b"},
        {"what": "readiness from the request, cold, D19, in the hours of the global preset",
         "value": "486.9-672.0 s (3 colds)", "date": "2026-12-01", "hardware": A5000, "source": M},
        {"what": "D19 (7 pages) converted, cold", "value": "510.6-695.6 s (3 colds)", "date": "2026-12-01",
         "hardware": A5000, "source": M}]

    def test_the_measures_of_mfl058(self):
        found = presets.load()
        self.assertEqual(found["runpod-serverless-global"]["measures"], self.GLOBAL)
        self.assertEqual(found["runpod-serverless-volume-dc"]["measures"], self.MONTREAL)
        self.assertEqual(found["runpod-serverless-global-wide"]["measures"], [])
        # the days of the live tests only; the load ran on 2026-11-30 alone
        days = {m["date"] for p in found.values() for m in p["measures"] if m["source"].startswith("MFL058")}
        self.assertEqual(days, {"2026-11-30", "2026-12-01"})

    def test_the_gpu_billed_is_seconds_and_their_cost_at_the_list_price(self):
        """The cents follow from the seconds at 0.75 $/h, rounded outward (down at the low end, up at the high end):
        the value is a list price applied to billed seconds, not an amount read from the bill."""
        from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
        import re
        billed, = [m for m in presets.load()["runpod-serverless-global"]["measures"] if m["what"] == self.BILLED]
        lo, hi, c_lo, c_hi = re.fullmatch(r"(\d+\.\d)-(\d+\.\d) s, (\d+\.\d\d)-(\d+\.\d\d) cents \(6 colds\)",
                                          billed["value"]).groups()
        cents = lambda s, how: str((Decimal(s) * Decimal("0.75") / 36).quantize(Decimal("0.01"), rounding=how))  # noqa
        self.assertEqual((cents(lo, ROUND_FLOOR), cents(hi, ROUND_CEILING)), (c_lo, c_hi))
        self.assertNotIn("invoice", json.dumps(self.GLOBAL + self.MONTREAL))


class TheWheelTests(unittest.TestCase):
    def test_the_catalog_loads_from_the_installed_package(self):
        """`package-data` of the wheel (SOL-R6 = C-NB1 of the plan r1): an isolated process started outside the checkout
        loads the presets from the installed package. Green once the full check has installed the canonical wheel."""
        code = ("import json; from markdown_for_llms.gpu import presets; "
                "print(json.dumps([str(presets.PATH), sorted(presets.load())]))")
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True, cwd=tmp,
                                 timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        path, names = json.loads(out.stdout)
        self.assertIn("site-packages", Path(path).parts)
        self.assertEqual(names, sorted(presets.load()))


if __name__ == "__main__":
    unittest.main()
