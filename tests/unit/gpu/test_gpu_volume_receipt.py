"""The receipt of the global volume in the product (MFL056, D.1 of the plan, row «Prodotto»; App. C.5): absent, of another
volume or of another manifest, the session refuses before any child and any row (`gpu_volume_unverified`); the volume
mounted must be that of the receipt; the readiness says the route is not configured, with the command of
verify-volume; a saved worker log with an inert mode of the volume removes the receipt."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_harness import Instance  # noqa: E402

from markdown_for_llms.gpu import providers  # noqa: E402

try:
    from markdown_for_llms.gpu.lifecycle import Refusal, invalidates
except ImportError:                     # MFL056: on the base of the run the tests fail, never the collection
    Refusal, invalidates = Exception, None


class LogFollower:
    """A follower that writes the lines of a worker into the log of the session (the fake provider has no logs)."""

    def __init__(self, path, lines):
        self.path, self.lines = Path(path), lines

    def start(self):
        with open(self.path, "a") as fh:
            for line in self.lines:
                fh.write("2026-11-28T10:00:00.000Z\t+10.0\tw1\tcontainer\t\t%s\n" % json.dumps(line, sort_keys=True))
        return self

    def stop(self):
        return {"lines": len(self.lines)}


class ReceiptTests(unittest.TestCase):
    GPU_PROFILE = "runpod-global"

    def setUp(self):
        self.assertIsNotNone(invalidates, "the receipt of MFL056 does not exist in the product")

    def receipts(self, inst):
        return inst.ledger_dir / providers.RECEIPTS

    def refused(self, inst):
        w = inst.worker()
        with self.assertRaises(Refusal) as ctx:
            w.gpu.open(inst.preset_name, "job")
        return ctx.exception, w

    def test_absent_another_volume_or_another_manifest(self):
        for change in ("absent", "volume", "manifest"):
            with self.subTest(change=change):
                inst = Instance(self)
                path = providers.receipt_path(self.receipts(inst), {"volume": {"name": "mdf-surya-weights-global"}})
                if change == "absent":
                    path.unlink()
                else:
                    doc = json.loads(path.read_text())
                    doc["volume_name" if change == "volume" else "manifest_sha256"] = "other"
                    path.write_text(json.dumps(doc))
                exc, w = self.refused(inst)
                self.assertEqual(exc.code, "gpu_volume_unverified")
                self.assertEqual((inst.calls(), inst.sessions(), inst.rows()), ([], [], []))
                item = w.gpu.readiness()["presets"][inst.preset_name]
                self.assertEqual((item["available"], item["code"], item["preset_status"]),   # supported since MFL058
                                 (False, "gpu_volume_unverified", "supported"))

    def test_the_volume_mounted_is_that_of_the_receipt(self):
        inst = Instance(self, state={"endpoint": {"mounts": {"global": [{"volumeId": "gv1"}], "network": []}}})
        path = providers.receipt_path(self.receipts(inst), {"volume": {"name": "mdf-surya-weights-global"}})
        doc = json.loads(path.read_text())
        path.write_text(json.dumps(dict(doc, volume_id="gv7")))
        exc, _ = self.refused(inst)
        self.assertEqual(exc.code, "gpu_volume_unverified")
        self.assertEqual(inst.calls(), ["state"])                     # the reading at rest only: no arm, no row
        self.assertEqual((inst.sessions()[0]["state"] if inst.sessions() else None, inst.rows()), (None, []))

    def test_a_saved_log_with_the_volume_corrupt_removes_the_receipt(self):
        inst = Instance(self)
        lines = [{"event": "mdf_volume", "phase": "verify", "ok": True},
                 {"event": "mdf_inert", "code": "mdf_volume_corrupt"}]
        w = inst.worker(follower=lambda session, path: LogFollower(path, lines))
        s = w.gpu.open(inst.preset_name, "job")
        s.state.request_close("user_disarm")
        inst.settle(w)
        self.assertFalse(providers.receipt_path(self.receipts(inst), s.preset).exists())
        self.assertIn("volume-receipt-removed", [e["event"] for e in s.diary])

    def test_a_clean_log_keeps_it(self):
        inst = Instance(self)
        w = inst.worker(follower=lambda session, path: LogFollower(path, [{"event": "mdf_volume", "phase": "verify",
                                                                           "ok": True}]))
        s = w.gpu.open(inst.preset_name, "job")
        s.state.request_close("user_disarm")
        inst.settle(w)
        self.assertTrue(providers.receipt_path(self.receipts(inst), s.preset).exists())


if __name__ == "__main__":
    unittest.main()
