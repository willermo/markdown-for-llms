"""The data centers of the workers of a global volume, read every 30 s by the clock thread (MFL056, D.1 of the plan,
row «Prodotto»; §5 point 4, H.6): a worker outside the data centers admitted by the arm in the middle of a session, a
worker replaced by one outside, a worker RUNNING without a data center for two readings: the session closes within 30 s
of the fake clock, with the disarm, the zero, the code of the job and a window not clean; a failed reading closes
nothing. It detects; the gate of the boot module is what keeps a page off a worker outside."""
from pathlib import Path
import sys
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_harness import Instance, wait_for  # noqa: E402

try:
    from markdown_for_llms.gpu.lifecycle import PLACEMENT_EVERY_S
except ImportError:                     # MFL056: on the base of the run the tests fail, never the collection
    PLACEMENT_EVERY_S = None


class PlacementTests(unittest.TestCase):
    GPU_PROFILE = "runpod-global"

    def setUp(self):
        self.assertIsNotNone(PLACEMENT_EVERY_S, "the watch of the data centers of MFL056 does not exist")

    def opened(self, **state):
        inst = Instance(self, state=state or None)
        w = inst.worker()
        s = w.gpu.open(inst.preset_name, "job")
        self.assertEqual(s.admitted, ["CA-MTL-1", "EU-SE-1", "US-CA-2", "US-IL-1"])
        return inst, w, s

    def tick(self, inst, s, seconds=PLACEMENT_EVERY_S or 30):
        inst.clocks.advance(seconds + 1)
        time.sleep(0.2)

    def closed_by(self, inst, w, s, reason):
        wait_for(lambda: s.state.closing.is_set(), within=10, what="the close of the session")
        inst.settle(w)
        session, = inst.sessions()
        self.assertEqual((session["state"], session["reason"]), ("closed", reason))
        self.assertIn("disarm", inst.calls())
        window, = inst.summary()["windows"]
        self.assertNotEqual(window["status"], "clean")
        return session

    def test_a_worker_outside_the_admitted_closes_the_session(self):
        inst, w, s = self.opened()
        inst.change(workers=[{"id": "w1", "status": "RUNNING", "data_center": "CA-MTL-1"}])
        self.tick(inst, s)
        self.assertFalse(s.state.closing.is_set())                    # in a data center admitted: nothing
        inst.change(workers=[{"id": "w2", "status": "INITIALIZING", "data_center": "US-TX-3"}])  # replaced, outside
        self.tick(inst, s)
        self.closed_by(inst, w, s, "worker_outside_data_centers")
        self.assertIn("worker-outside-data-centers", [e["event"] for e in s.diary])

    def test_a_worker_running_without_a_data_center_for_two_readings(self):
        inst, w, s = self.opened()
        inst.change(workers=[{"id": "w1", "status": "RUNNING", "data_center": None}])
        self.tick(inst, s)
        self.assertFalse(s.state.closing.is_set())                    # one reading: a null is never a proof
        self.tick(inst, s)
        self.closed_by(inst, w, s, "worker_outside_data_centers")

    def test_a_failed_reading_closes_nothing(self):
        inst, w, s = self.opened()
        inst.change(fail={"state": 1})
        self.tick(inst, s)
        wait_for(lambda: "placement-read-failed" in [e["event"] for e in s.diary], within=10, what="the reading")
        self.assertFalse(s.state.closing.is_set())
        s.state.request_close("user_disarm")
        inst.settle(w)
        self.assertEqual(inst.sessions()[0]["reason"], "user_disarm")

    def test_the_code_of_the_job(self):
        from markdown_for_llms.gpu import codes, lifecycle
        self.assertEqual(lifecycle.JOB_CODES["worker_outside_data_centers"], codes.WORKER_OUTSIDE_DATA_CENTERS)
        self.assertNotIn("worker_outside_data_centers", lifecycle.ORDINARY)


if __name__ == "__main__":
    unittest.main()
