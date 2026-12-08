"""The pins of a RunPod preset on a global volume (MFL056, D.1 of the plan, row «Pin, corpi, insieme ammesso»; the twin of
`test_gpu_preset_pins.py`): the pins on the facts read, for the two presets; the set admitted at an arm (the list of
the preset within the Secure reading, less the Community one; a reading failed or of another form, an empty set); an
endpoint outside the preset never armed; the arm with its PATCH and read-back, `MDF_DATA_CENTERS` equal to the
admitted; `create_body`; the pins of the compressed modules by their content (another zlib passes, an altered content
fails); the largest PATCH under 94,208 bytes; and the profile of today unchanged (golden values computed on 21f7bf1
with `preset=None`). No network: `httpx.MockTransport`."""
import base64
import copy
import gzip
import hashlib
import json
from pathlib import Path
import sys
import unittest
import zlib

from markdown_for_llms.gpu import presets
from markdown_for_llms.gpu import providers as pv

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runpod_global_fake as rf  # noqa: E402

ALIGNABLE_GLOBAL = {"watchdog_sha256", "watchdog_z", "boot_sha256", "boot_z", "env", "workers", "gpu", "flashboot"}


def golden(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


class GlobalPinTests(unittest.TestCase):
    def test_the_pins_on_the_facts_read_for_the_two_presets(self):
        for name in ("runpod-serverless-global", "runpod-serverless-global-wide"):
            with self.subTest(preset=name):
                fake = rf.FakeGlobal(rf.preset(name))
                checks = pv.pin_checks(fake.ep, *fake.facts(), preset=fake.preset)
                self.assertTrue(all(checks.values()), checks)
                self.assertEqual(set(checks), {"image", "entrypoint", "type", "scaling", "flashboot", "ports", "volume",
                                               "data_centers", "secure", "rate", "pool", "watchdog_sha256",
                                               "watchdog_z", "boot_sha256", "boot_z", "env", "workers", "gpu",
                                               "preset_volume"})
                self.assertEqual(fake.ep["entrypoint"], pv.GLOBAL_ENTRYPOINT)
                self.assertNotIn("MDF_WATCHDOG_B64", fake.ep["env"])

    def test_an_endpoint_of_the_profile_of_today_fails_the_global_pins(self):
        """`align` without `--preset` on a global endpoint would see its volume, its data centers and its cloud as
        false: invariant pins, so it refuses before any PATCH (CARBON-R3-C2)."""
        fake = rf.FakeGlobal()
        today = pv.pin_checks(fake.ep, *fake.facts()[:3])
        self.assertLessEqual({"volume", "data_centers", "secure", "entrypoint"}, set(pv.invariant_failures(today)))

    def test_the_invariant_pins_of_the_global_profile(self):
        for change, pin in (
                (lambda f: f.volumes.append(dict(f.volumes[0], id="gv9")), "volume"),
                (lambda f: f.volumes.clear(), "volume"),
                (lambda f: f.ep["mounts"].update(network=[{"volumeId": "nv1"}]), "volume"),
                (lambda f: f.ep["mounts"].update({"global": [{"volumeId": "gv9"}]}), "volume"),
                (lambda f: f.ep.update(dataCenterIds=["CA-MTL-1"]), "data_centers"),
                (lambda f: f.ep.update(dataCenterIds=f.preset["data_centers"] + ["EU-RO-1"]), "data_centers"),
                (lambda f: f.secure[2].update(secure=False), "secure"),
                (lambda f: f.community[2]["dataCenters"].extend(
                    {"id": d, "name": d} for d in ("CA-MTL-1", "EU-SE-1", "US-CA-2", "US-IL-1")), "secure"),
                (lambda f: f.ep.update(entrypoint=pv.ENTRYPOINT), "entrypoint"),
                (lambda f: f.ep.update(image="vllm/vllm-openai:latest"), "image")):
            with self.subTest(pin=pin):
                fake = rf.FakeGlobal()
                change(fake)
                failed = pv.invariant_failures(pv.pin_checks(fake.ep, *fake.facts(), preset=fake.preset))
                self.assertIn(pin, failed)
        self.assertTrue(ALIGNABLE_GLOBAL <= set(pv.ALIGNABLE))
        self.assertFalse({"volume", "data_centers", "secure", "preset_volume"} & set(pv.ALIGNABLE))

    def test_the_data_centers_as_a_set_of_the_same_length(self):
        fake = rf.FakeGlobal()
        fake.ep["dataCenterIds"] = list(reversed(fake.preset["data_centers"]))
        self.assertTrue(pv.pin_checks(fake.ep, *fake.facts(), preset=fake.preset)["data_centers"])


class AdmittedTests(unittest.TestCase):
    def admitted(self, secure, community, p=None):
        return pv.admitted_set(p or rf.preset(), secure, community)

    def test_the_intersection_and_the_subtraction(self):
        got = self.admitted(rf.secure_reading(), rf.community_reading())
        self.assertEqual(got, {"complete": True, "admitted": ["CA-MTL-1", "EU-SE-1", "US-CA-2", "US-IL-1"],
                               "community": [], "unknown": []})
        wide = self.admitted(rf.secure_reading(), rf.community_reading(("US-IL-1", "EUR-IS-2")),
                             rf.preset("runpod-serverless-global-wide"))
        self.assertEqual(wide["admitted"], ["CA-MTL-1", "EU-SE-1", "US-CA-2", "US-NE-1", "US-WA-1"])
        self.assertEqual(wide["community"], ["EUR-IS-2", "US-IL-1"])

    def test_a_data_center_of_the_list_also_in_community_leaves_the_set(self):
        got = self.admitted(rf.secure_reading(), rf.community_reading(("EU-SE-1",)))
        self.assertEqual((got["admitted"], got["community"]), (["CA-MTL-1", "US-CA-2", "US-IL-1"], ["EU-SE-1"]))

    def test_a_data_center_the_catalogue_does_not_list_now_is_unknown(self):
        secure = rf.secure_reading()
        secure[2]["dataCenters"] = [d for d in secure[2]["dataCenters"] if d["id"] != "US-CA-2"]
        got = self.admitted(secure, rf.community_reading())
        self.assertEqual((got["admitted"], got["unknown"]), (["CA-MTL-1", "EU-SE-1", "US-IL-1"], ["US-CA-2"]))

    def test_an_empty_set_or_a_reading_failed_or_incomplete_admits_nothing(self):
        everywhere = rf.community_reading(("CA-MTL-1", "EU-SE-1", "US-CA-2", "US-IL-1"))
        self.assertEqual(self.admitted(rf.secure_reading(), everywhere)["admitted"], [])
        no_pool = [g for g in rf.secure_reading() if g["pool"] != pv.POOL]
        bad_form = rf.secure_reading()
        bad_form[2]["dataCenters"] = "CA-MTL-1"
        bad_item = rf.secure_reading()
        bad_item[2]["dataCenters"] = [{"name": "CA-MTL-1"}]
        for secure, community in ((None, rf.community_reading()), (rf.secure_reading(), None),
                                  ({"gpus": []}, rf.community_reading()), (no_pool, rf.community_reading()),
                                  (rf.secure_reading(), []), (bad_form, rf.community_reading()),
                                  (bad_item, rf.community_reading())):
            with self.subTest(secure=str(secure)[:40], community=str(community)[:40]):
                got = self.admitted(secure, community)
                self.assertEqual((got["complete"], got["admitted"]), (False, []))
                fake = rf.FakeGlobal()
                fake.secure, fake.community = secure, community
                self.assertIn("secure", pv.invariant_failures(pv.pin_checks(fake.ep, *fake.facts(), preset=fake.preset)))


class ArmTests(unittest.TestCase):
    def patches(self, fake):
        return [c for c in fake.calls if c[0] == "PATCH"]

    def test_the_arm_patches_once_with_the_admitted_and_reads_back(self):
        fake = rf.FakeGlobal()
        fake.community = rf.community_reading(("US-IL-1",))
        info = rf.runpod(fake).arm("", False, pv.DEFAULT_LEVERS, preset=fake.preset)
        self.assertEqual(fake.ep["workers"]["max"], 1)
        self.assertEqual(len(self.patches(fake)), 1)
        self.assertEqual(fake.ep["env"]["MDF_DATA_CENTERS"], "CA-MTL-1,EU-SE-1,US-CA-2")
        self.assertEqual(info["data_centers"], {"admitted": ["CA-MTL-1", "EU-SE-1", "US-CA-2"],
                                                "community": ["US-IL-1"], "unknown": []})
        reads = [c for c in fake.calls if c[1] == "/catalog/gpus"]
        self.assertEqual(sorted(c[2]["cloud"] for c in reads), ["COMMUNITY", "SECURE"])    # one reading per arm
        self.assertTrue(all(c[2]["include"] == "AVAILABILITY" and c[2]["product"] == "SERVERLESS" for c in reads))
        self.assertTrue([c for c in fake.calls if c[1] == "/global-volumes"])
        self.assertFalse([c for c in fake.calls if c[1] == "/network-volumes"])

    def test_the_preset_of_the_provider_is_the_default_of_the_arm(self):
        fake = rf.FakeGlobal()
        rf.runpod(fake).arm("", False, pv.DEFAULT_LEVERS)
        self.assertEqual(fake.ep["env"]["MDF_DATA_CENTERS"], ",".join(fake.preset["data_centers"]))

    def test_an_endpoint_outside_the_preset_is_never_armed(self):
        for change in (lambda f: f.volumes.clear(), lambda f: f.ep.update(dataCenterIds=["CA-MTL-1"]),
                       lambda f: setattr(f, "community", rf.community_reading(f.preset["data_centers"])),
                       lambda f: setattr(f, "secure", None),
                       lambda f: f.fail.update({("GET", "/catalog/gpus"): 500})):
            with self.subTest(change=change):
                fake = rf.FakeGlobal()
                change(fake)
                with self.assertRaises(pv.ProviderError):
                    rf.runpod(fake).arm("", False, pv.DEFAULT_LEVERS, preset=fake.preset)
                self.assertFalse(self.patches(fake))

    def test_a_read_back_that_differs_is_refused(self):
        fake = rf.FakeGlobal()
        fake.read_back = lambda ep: ep.get("env", {}).pop("MDF_DATA_CENTERS", None) if ep["workers"]["max"] else None
        with self.assertRaises(pv.ProviderError):
            rf.runpod(fake).arm("", False, pv.DEFAULT_LEVERS, preset=fake.preset)


class BodyTests(unittest.TestCase):
    def test_the_create_body_of_a_global_preset(self):
        p = rf.preset()
        body = pv.create_body("mdf-surya-global-0a1b2c", "gv1", None, preset=p)
        self.assertEqual(body["mounts"], {"global": [{"volumeId": "gv1"}]})
        self.assertEqual(body["dataCenterIds"], p["data_centers"])
        self.assertEqual((body["workers"]["max"], body["flashboot"], body["type"]), (0, "OFF", "LOAD_BALANCER"))
        env = body["env"]
        self.assertEqual((env["HF_HOME"], env["MDF_VOLUME"], env["MDF_REFUSED_WORKER"]),
                         ("/tmp/hf", "/runpod-volume/mdf/v1", "exit"))
        self.assertEqual(env["MDF_DATA_CENTERS"], ",".join(p["data_centers"]))
        self.assertEqual(json.loads(env["MDF_WEIGHTS"]), json.loads(pv.WEIGHTS_MANIFEST.read_text()))
        self.assertFalse([k for k, v in env.items() if v == ""])
        self.assertFalse([v for k, v in env.items() if "/runpod-volume" in v and k != "MDF_VOLUME"])

    def test_the_largest_patch_of_an_arm_stays_under_the_limit(self):
        limit = pv.RUNPOD_REQUEST_MAX - pv.RUNPOD_REQUEST_MARGIN
        for name in ("runpod-serverless-global", "runpod-serverless-global-wide"):
            p = rf.preset(name)
            env = pv.global_env(p, "placement-refused-stay", True, pv.DEFAULT_LEVERS, data_centers=p["data_centers"])
            body = {"workers": pv.workers_block(1, True), "env": env, "gpu": {"minCudaVersion": pv.CUDA_MIN},
                    "flashboot": "FLASHBOOT"}
            self.assertLess(len(json.dumps(body)), limit, name)


class CompressedPinTests(unittest.TestCase):
    def test_another_zlib_passes_and_an_altered_content_fails_both(self):
        fake = rf.FakeGlobal()
        # a whole stream of another level: other bytes, the same content
        stream = zlib.compressobj(1, zlib.DEFLATED, 31)
        other = base64.b64encode(stream.compress(pv.watchdog_bytes()) + stream.flush()).decode()
        self.assertNotEqual(other, fake.ep["env"]["MDF_WATCHDOG_Z"])
        fake.ep["env"]["MDF_WATCHDOG_Z"] = other
        checks = pv.pin_checks(fake.ep, *fake.facts(), preset=fake.preset)
        self.assertTrue(checks["watchdog_z"] and checks["env"], checks)
        altered = base64.b64encode(gzip.compress(pv.watchdog_bytes() + b"# altered\n", 9, mtime=0)).decode()
        fake.ep["env"]["MDF_WATCHDOG_Z"] = altered
        checks = pv.pin_checks(fake.ep, *fake.facts(), preset=fake.preset)
        self.assertEqual((checks["watchdog_z"], checks["env"]), (False, False))
        fake = rf.FakeGlobal()
        fake.ep["env"]["MDF_BOOT_Z"] = base64.b64encode(gzip.compress(b"print(1)\n", 9, mtime=0)).decode()
        checks = pv.pin_checks(fake.ep, *fake.facts(), preset=fake.preset)
        self.assertEqual((checks["boot_z"], checks["env"]), (False, False))

    def test_a_value_that_is_not_one_stream_or_over_the_limit_is_refused(self):
        data = pv.watchdog_bytes()
        good = pv.gzip_b64(data)
        self.assertEqual(pv.unzip_b64(good), data)
        self.assertIsNone(pv.unzip_b64(good[:-8]))
        self.assertIsNone(pv.unzip_b64("not base64 !"))
        self.assertIsNone(pv.unzip_b64(base64.b64encode(gzip.compress(data) + b"x").decode()))
        self.assertIsNone(pv.unzip_b64(pv.gzip_b64(b"\0" * (pv.ZLIB_LIMIT + 1))))
        self.assertIsNone(pv.unzip_b64(None))


class TodayTests(unittest.TestCase):
    """The profile of today with `preset=None`: the values of 21f7bf1 byte for byte (golden values computed there).
    A guard of the profile of today: green on the base by construction, red on any change of it."""

    def test_the_golden_values_of_today(self):
        self.assertEqual(golden(pv.create_body("mdf-surya", "vol1", "CA-MTL-1")),
                         "64bb4b28b329dd6ba102f2a6c2b48b3b46685ab47597c705e63c2d6ca756a668")
        self.assertEqual(golden(pv.base_env()), "dfbfccc3790889fa486a4800069dcdba97f556724d1514bfd9a475fbef316120")
        # MFL058: DEFAULT_LEVERS carries the cache of the global volume (4a4e4b48) in place of 6222ea36; the env of an
        # endpoint (`base_env()` alone, above) does not change, so no pin of the endpoints does
        self.assertEqual(golden(pv.base_env("crash-after-first", True, pv.DEFAULT_LEVERS)),
                         "1ba966e10ecb9c0633ea0b308fdd7d65d7393c52ca110923a23e0e7f1371097b")
        ep = {"id": "ep1", "image": pv.IMAGE, "entrypoint": pv.ENTRYPOINT, "env": pv.base_env(),
              "workers": pv.workers_block(0), "type": "LOAD_BALANCER",
              "scaling": {"type": "REQUEST_COUNT", "requestCount": 32}, "flashboot": "OFF", "ports": ["8000/http"],
              "dataCenterIds": ["CA-MTL-1"], "mounts": {"network": [{"volumeId": "vol1"}]},
              "gpu": {"pools": [pv.POOL], "minCudaVersion": pv.CUDA_MIN}}
        facts = ([{"id": "vol1", "name": pv.VOLUME, "dataCenter": "CA-MTL-1", "type": "HIGH_PERFORMANCE", "size": 10}],
                 [{"id": "NVIDIA RTX A5000", "pool": pv.POOL, "secure": True, "price": {"serverless": 0.75}}],
                 [{"id": "CA-MTL-1", "networkVolumeTypes": ["HIGH_PERFORMANCE"]}])
        self.assertEqual(golden(pv.pin_checks(ep, *copy.deepcopy(facts))),
                         "bdd538bd2f880ae7156ebc093e03a31def2896afd68398a3630943e4a9e0baf8")
        self.assertEqual(golden(pv.pin_checks(ep, *copy.deepcopy(facts),
                                              preset=presets.load()["runpod-serverless-volume-dc"])),
                         "1f42763b0728b4f23ddd8506e1c147a4e28b22c7d332ac5036f6a3a63acd3caf")
        self.assertEqual(pv.PIN_ALIGNABLE, ("watchdog_sha256", "watchdog_b64", "env", "workers", "gpu", "flashboot"))


if __name__ == "__main__":
    unittest.main()
