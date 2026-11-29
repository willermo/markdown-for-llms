"""The driver `runpod_endpoint.py` with a RunPod preset on a global volume (MFL056, D.1 of the plan, row «Driver»):
`create --preset` (volume absent, present, two; `--dry-run`) and the names with the suffix; `delete` with and without
`templateId`, never a list of the templates, never a DELETE of a volume; `delete-volume` (the confirmation, a volume
mounted, the receipt removed); `populate` (B1): not out at the first 200, never 60 s without a request on the fake
clock, positive only with the line of the cache, the negative outcomes, its deadline, `--interrupt-after-bytes`, an
extra worker INITIALIZING during the wait a fact and not an exit 6; `verify-volume`: a receipt only with `verify` and
`tree`, never with a log absent, a cache in the receipt only verified on its content; `billing`; `align --preset` and
`verify-pins --preset`, and `align` without `--preset` refusing before any PATCH (CARBON-R3-C2). No network."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import httpx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "unit" / "gpu"))
import placement_fake as pf  # noqa: E402
import runpod_global_fake as rf  # noqa: E402

from markdown_for_llms.gpu import providers as pv  # noqa: E402
from markdown_for_llms.gpu import runpod_endpoint as rpe  # noqa: E402

PRESET = "runpod-serverless-global"


def run(fn):
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = fn()
    return code, [json.loads(x) for x in buf.getvalue().splitlines() if x.startswith("{")]


class Base(unittest.TestCase):
    def setUp(self):
        self.assertTrue(hasattr(rpe, "PlacementJudge"), "the driver of MFL056 does not exist")
        self.tmp = tempfile.mkdtemp(prefix="mdf-rpeg-")
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)
        self.env = pf.env_file(self.tmp)

    def main(self, fake, *argv):
        return run(lambda: rpe.main(["--env-file", str(self.env)] + list(argv), transport=httpx.MockTransport(fake)))


class CreateTests(Base):
    def test_create_with_the_volume_absent_present_or_two(self):
        fake = rf.FakeGlobal(with_endpoint=False)
        fake.volumes = []
        code, lines = self.main(fake, "create", "--preset", PRESET, "--name", "mdf-surya-global")
        res = lines[-1]
        self.assertEqual((code, res["volume_created"], res["origin"]), (0, True, "image"))
        self.assertRegex(res["create"], r"^mdf-surya-global-[0-9a-f]{6}$")
        self.assertEqual(res["servers_json"], {"kind": "runpod", "preset": PRESET, "resource": res["create"],
                                               "url": "https://%s.api.runpod.ai" % res["endpoint"],
                                               "key_env": ["RUNPOD_API_KEY"]})
        posts = [c for c in fake.calls if c[0] == "POST"]
        self.assertEqual([c[1] for c in posts], ["/global-volumes", "/serverless"])
        self.assertEqual(posts[0][3], {"name": "mdf-surya-weights-global"})
        body = posts[1][3]
        self.assertEqual((body["mounts"], body["dataCenterIds"]),
                         ({"global": [{"volumeId": res["volume"]}]}, rf.preset()["data_centers"]))
        # present: reused; a second creation has another name
        code, again = self.main(fake, "create", "--preset", PRESET, "--name", "mdf-surya-global")
        self.assertEqual((code, again[-1]["volume_created"], again[-1]["volume"]), (0, False, res["volume"]))
        self.assertNotEqual(again[-1]["create"], res["create"])
        # two of the name: an error, nothing created
        fake.volumes.append(dict(fake.volumes[0], id="gv99"))
        n = len([c for c in fake.calls if c[0] == "POST"])
        code, lines = self.main(fake, "create", "--preset", PRESET, "--name", "mdf-surya-global")
        self.assertEqual((code, lines[-1]["code"]), (4, "provider_error"))
        self.assertEqual(len([c for c in fake.calls if c[0] == "POST"]), n)

    def test_create_dry_run_calls_no_post(self):
        fake = rf.FakeGlobal(with_endpoint=False)
        code, lines = self.main(fake, "create", "--preset", PRESET, "--name", "mdf-surya-global", "--dry-run")
        self.assertEqual((code, lines[-1]["dry_run"]), (0, True))
        self.assertFalse([c for c in fake.calls if c[0] != "GET"])

    def test_a_403_on_volumes_write_is_the_stop_of_d10(self):
        fake = rf.FakeGlobal(with_endpoint=False)
        fake.volumes = []
        fake.fail[("POST", "/global-volumes")] = 403
        code, lines = self.main(fake, "create", "--preset", PRESET, "--name", "mdf-surya-global")
        self.assertEqual((code, lines[-1]["http"]), (4, 403))
        self.assertIn("D10", lines[-1]["stop"])
        self.assertFalse([c for c in fake.calls if c[:2] == ("POST", "/serverless")])

    def test_without_a_preset_create_needs_its_data_center(self):
        code, lines = self.main(rf.FakeGlobal(), "create", "--name", "mdf-surya")
        self.assertEqual((code, lines[-1]["code"]), (2, "invalid_setting"))


class DeleteTests(Base):
    def test_delete_with_and_without_a_template(self):
        for template in (None, "tpl1"):
            with self.subTest(template=template):
                fake = rf.FakeGlobal()
                if template:
                    fake.ep["templateId"] = template
                code, lines = self.main(fake, "delete", "--name", fake.ep["name"], "--preset", PRESET)
                res = lines[-1]
                self.assertEqual(code, 0 if template is None else 4)       # the fake has no /templates route: 404
                self.assertEqual(res["origin"], "template" if template else "image")
                self.assertFalse([c for c in fake.calls if c[0] == "GET" and c[1].startswith("/templates")])
                self.assertFalse([c for c in fake.calls if c[0] == "DELETE" and "global-volumes" in c[1]])
                self.assertTrue(fake.volumes)

    def test_delete_volume_needs_its_name_no_endpoint_mounting_it_and_removes_the_receipt(self):
        fake = rf.FakeGlobal()
        receipts = Path(self.tmp) / "volumes"
        code, lines = self.main(fake, "delete-volume", "--preset", PRESET, "--confirm", "other", "--receipts-dir",
                                str(receipts))
        self.assertEqual((code, lines[-1]["code"]), (2, "invalid_setting"))
        code, lines = self.main(fake, "delete-volume", "--preset", PRESET, "--confirm", "mdf-surya-weights-global",
                                "--receipts-dir", str(receipts))
        self.assertEqual((code, lines[-1]["mounted_by"]), (6, [fake.ep["name"]]))
        self.assertFalse([c for c in fake.calls if c[0] == "DELETE"])
        del fake.endpoints["ep1"]
        doc = {k: "x" for k in pv.RECEIPT_FIELDS}
        doc["caches"] = []
        pv.write_receipt(receipts, rf.preset(), doc)
        code, lines = self.main(fake, "delete-volume", "--preset", PRESET, "--confirm", "mdf-surya-weights-global",
                                "--receipts-dir", str(receipts))
        self.assertEqual((code, lines[-1]["deleted"], lines[-1]["receipt_removed"]), (0, True, True))
        self.assertEqual(fake.volumes, [])

    def test_no_delete_of_a_volume_outside_delete_volume(self):
        """`delete`, `align`, the disarm and the recovery never delete a global volume."""
        import ast
        src = Path(rpe.__file__).read_text()
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and "/global-volumes/" in ast.unparse(node) and "DELETE" in \
                    ast.unparse(node):
                self.assertEqual(node.name, "delete_volume")
        for module in ("session", "providers", "lifecycle"):
            text = (Path(rpe.__file__).parent / (module + ".py")).read_text()
            self.assertNotIn('"DELETE", "/global-volumes', text, module)


class AlignTests(Base):
    def test_align_and_verify_pins_with_the_preset(self):
        fake = rf.FakeGlobal()
        fake.ep["env"] = dict(fake.ep["env"], MDF_REFUSED_WORKER="stay")
        code, lines = self.main(fake, "verify-pins", "--name", fake.ep["name"], "--preset", PRESET)
        self.assertEqual((code, lines[-1]["checks"]["env"], lines[-1]["outside_align"]), (6, False, []))
        code, lines = self.main(fake, "align", "--name", fake.ep["name"], "--preset", PRESET)
        self.assertEqual((code, lines[-1]["patched"]), (0, ["env"]))
        self.assertEqual(fake.ep["env"]["MDF_REFUSED_WORKER"], "exit")
        code, lines = self.main(fake, "verify-pins", "--name", fake.ep["name"], "--preset", PRESET)
        self.assertEqual(code, 0, lines[-1]["checks"])

    def test_align_without_the_preset_refuses_before_any_patch(self):
        fake = rf.FakeGlobal()
        code, lines = self.main(fake, "align", "--name", fake.ep["name"])
        self.assertEqual(code, 6)
        self.assertLessEqual({"volume", "data_centers", "entrypoint"}, set(lines[-1]["refused"]))
        self.assertFalse([c for c in fake.calls if c[0] == "PATCH"])


class PopulateTests(Base):
    def populate(self, lines, script=(), ready_at=100, extra=()):
        sc = pf.Scenario(self.tmp, script=[(5, "workers", [("w1", "RUNNING", "CA-MTL-1")])] + list(script),
                         lines=lines)
        sc.ready_at = ready_at
        d = pf.driver(sc, cmd="populate", extra=extra, allow_download=True, levers="compile-cache-populate")
        code, out = run(d.populate)
        return code, out[-1], sc

    def lines(self, cache_at=300, ok=True):
        out = pf.volume_lines(10)[:4] + [(20, "w1", "container", {"event": "mdf_volume", "phase": "fetch",
                                                                  "step": "end", "bytes": 5000, "file": "m"})]
        if cache_at is not None:
            out.append((cache_at, "w1", "container", {"event": "mdf_volume", "phase": "cache", "ok": ok,
                                                      "sha256": "a" * 64, "bytes": 9, "seconds": 2.0,
                                                      "reason": None if ok else "read back"}))
        return out

    def test_not_out_at_the_first_200_and_never_60_s_without_a_request(self):
        code, res, sc = self.populate(self.lines(cache_at=400))
        self.assertEqual((code, res["outcome"]), (0, "cache"))
        self.assertEqual(res["cache"]["sha256"], "a" * 64)
        after = [t for t in sc.url_requests if t >= 100]
        gaps = [b - a for a, b in zip(after, after[1:])]
        self.assertTrue(after and max(gaps) < 60, gaps)
        self.assertGreater(max(after), 370)                                     # until the line, at +400 s

    def test_the_negative_outcomes_and_the_deadline(self):
        code, res, _ = self.populate(self.lines(ok=False))
        self.assertEqual((code, res["outcome"]), (6, "negative"))
        code, res, _ = self.populate(self.lines(cache_at=None))
        self.assertEqual(code, 6)
        self.assertIn("no line of the cache", res["violation"])
        inert = self.lines(cache_at=None) + [(200, "w1", "container", {"event": "mdf_inert",
                                                                      "code": "mdf_download_failed"})]
        code, res, _ = self.populate(inert)
        self.assertEqual(code, 6)
        self.assertIn("mdf_download_failed", res["violation"])

    def test_interrupt_after_bytes(self):
        code, res, _ = self.populate(self.lines(cache_at=None), ready_at=None, extra=["--interrupt-after-bytes", "1000"])
        self.assertEqual((code, res["outcome"], res["interrupted"]["bytes"]), (0, "interrupted", 5000))

    def test_an_extra_worker_initializing_during_the_wait_is_a_fact(self):
        code, res, _ = self.populate(self.lines(cache_at=400), script=[
            (200, "workers", [("w1", "RUNNING", "CA-MTL-1"), ("x9", "INITIALIZING", "CA-MTL-1")])])
        self.assertEqual((code, res["outcome"]), (0, "cache"))

    def test_the_receipt_is_removed_at_the_start(self):
        receipts = Path(self.tmp) / "volumes"
        doc = {k: "x" for k in pv.RECEIPT_FIELDS}
        doc["caches"] = []
        pv.write_receipt(receipts, rf.preset(), doc)
        code, res, _ = self.populate(self.lines())
        self.assertTrue(res["receipt_removed"])
        self.assertFalse(pv.receipt_path(receipts, rf.preset()).exists())


class VerifyVolumeTests(Base):
    def verify(self, lines, levers="", ready_at=120, log=True):
        sc = pf.Scenario(self.tmp, script=[(5, "workers", [("w1", "RUNNING", "CA-MTL-1")])], lines=lines)
        sc.ready_at = ready_at
        d = pf.driver(sc, cmd="verify-volume", levers=levers, until_s=985)
        if not log:
            d.environ.pop("SESSION_WORKER_LOG")
        code, out = run(d.verify_volume)
        return code, out[-1], Path(self.tmp) / "volumes"

    def test_a_receipt_only_with_verify_and_tree_of_an_admitted_worker(self):
        cache = rf.preset()["levers"]["compile_cache"][0]                  # the cache of the preset (MFL056 M6)
        code, res, receipts = self.verify(pf.volume_lines(10, caches=[cache, "d" * 64]),
                                          levers="compile-cache:" + cache)
        self.assertEqual((code, res["outcome"]), (0, "verified"), res.get("violation"))
        doc = pv.read_receipt(receipts, rf.preset())
        self.assertEqual((doc["volume_id"], doc["manifest_sha256"], doc["caches"], doc["data_center"]),
                         ("gv1", pv.weights_sha256(), [cache], "CA-MTL-1"))    # only the cache of the levers
        self.assertEqual(oct(os.stat(pv.receipt_path(receipts, rf.preset())).st_mode & 0o777), "0o600")
        self.assertIsNone(pv.receipt_refusal(receipts, rf.preset(), "gv1"))

    def test_never_a_receipt_without_the_lines_or_without_the_log(self):
        for lines, kw in ((pf.volume_lines(10)[:5], {}), (pf.volume_lines(10, extraneous=1), {}),
                          (pf.volume_lines(10, corrupt=True), {}), (pf.volume_lines(10), {"log": False})):
            with self.subTest(n=len(lines), kw=kw):
                code, res, receipts = self.verify(lines, **kw)
                self.assertEqual((code, res["outcome"]), (6, "negative"))
                self.assertIsNone(pv.read_receipt(receipts, rf.preset()))

    def test_the_refusals_of_a_receipt(self):
        receipts = Path(self.tmp) / "r"
        p = rf.preset()
        self.assertIn("no valid verification", pv.receipt_refusal(receipts, p))
        doc = {"volume_id": "gv1", "volume_name": p["volume"]["name"], "manifest_sha256": pv.weights_sha256(),
               "caches": list(p["levers"]["compile_cache"]), "inventory_sha256": "e" * 64, "worker": "w1",
               "data_center": "CA-MTL-1", "gpu": ["G"], "arm_id": "a1", "verified_at": "2026-11-28T10:00:00Z"}
        pv.write_receipt(receipts, p, doc)
        self.assertIsNone(pv.receipt_refusal(receipts, p, "gv1"))
        self.assertIn("than the one mounted", pv.receipt_refusal(receipts, p, "gv2"))
        self.assertIn("compile cache", pv.receipt_refusal(receipts, dict(p, levers=dict(p["levers"],
                                                                                         compile_cache=["a" * 64]))))
        pv.write_receipt(receipts, p, dict(doc, manifest_sha256="0" * 64))
        self.assertIn("another manifest", pv.receipt_refusal(receipts, p))
        os.chmod(pv.receipt_path(receipts, p), 0o644)
        self.assertIn("no valid verification", pv.receipt_refusal(receipts, p))


class BillingTests(Base):
    def test_hours_decimals_no_record_and_the_residual(self):
        fake = rf.FakeGlobal()
        fake.billing["/billing/network-volumes"] = {"records": [
            {"startTime": "2026-11-27T10:00:00Z", "endTime": "2026-11-27T11:00:00Z", "totalAmount": 0.0019444,
             "standardAmount": 0, "highPerformanceAmount": 0.0019444, "networkVolumeId": "nv1"}]}
        fake.billing["/billing"] = {"records": [
            {"startTime": "2026-11-27T10:00:00Z", "endTime": "2026-11-27T11:00:00Z", "totalAmount": 0.01,
             "serverlessGpuAmount": 0.006, "storageHighPerformanceAmount": 0.0019444, "serverlessFeeAmount": 0}]}
        code, lines = self.main(fake, "billing", "--since", "2026-11-27T10:00:00Z", "--until", "2026-11-27T12:00:00Z",
                                "--endpoint", fake.ep["name"])
        res = lines[-1]
        self.assertEqual(code, 0)
        self.assertEqual(res["billing"]["closed_hours"], ["2026-11-27T10:00:00Z", "2026-11-27T11:00:00Z"])
        self.assertEqual(res["network_volumes"]["2026-11-27T11:00:00Z"], "no record")
        rec = res["network_volumes"]["2026-11-27T10:00:00Z"][0]
        self.assertEqual(rec["highPerformanceAmount"], "0.0019444")
        total = res["total"]["2026-11-27T10:00:00Z"][0]
        self.assertEqual((total["residual"], total["serverlessFeeAmount"]), ("0.0020556", "0"))
        params = [c[2] for c in fake.calls if c[1].startswith("/billing")]
        self.assertTrue(all(p["bucketSize"] == "hour" for p in params))
        self.assertFalse([c for c in fake.calls if c[0] != "GET"])


if __name__ == "__main__":
    unittest.main()
