"""The gate of the data center and the refused branch of a worker of a RunPod preset on a global volume (MFL056, D.1 of
the plan, row «Cancello e cambio di worker», SOL-R1; App. C.2 step 2): a data center admitted, not admitted, absent,
empty; the two faults of P2g; after a refusal no socket, no opening of the volume, no vLLM; with `stay` the process
alive, with `exit` the line `mdf_placement_exit` and the exit 1 after REFUSED_EXIT_S on the fake clock; a container
started again goes through the gate again before any socket. The change of worker between the probe of readiness and
the request, with two real processes and a fake balancer that applies the contract of the health check
(`volume_boot_driver.py`, outside the pytest process): no byte of a body ever reaches the worker outside."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

try:                                    # MFL056: a module of the run; on its base the tests fail, never the collection
    from markdown_for_llms.gpu import volume_boot as vb
except ImportError:
    vb = None

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import volume_boot_support as sup  # noqa: E402


class Forever(Exception):
    """Breaks the endless sleep of `stay` after some turns of the fake clock."""


class GateTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(vb, "gpu/volume_boot.py does not exist")
        self.tmp = Path(tempfile.mkdtemp(prefix="mdf-vbp-", dir=os.environ.get("TMPDIR")))
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)
        self.data = sup.files()

    def start(self, max_sleeps=3, **env_kw):
        """`volume_boot.start` with a socket that refuses to be created, a Volume that refuses to be made, a fake clock;
        (wdm, outcome, sleeps, exits)."""
        env = sup.environ(self.tmp, self.data, **env_kw)
        wdm, sleeps, exits = sup.FakeWatchdogModule(), [], []

        def sleep(s):
            sleeps.append(s)
            if len(sleeps) >= max_sleeps:
                raise Forever()

        def no_socket(*a, **k):
            raise AssertionError("a socket before the gate")
        with mock.patch.object(socket, "socket", no_socket), \
                mock.patch.object(vb, "Volume", side_effect=AssertionError("the volume after a refusal")):
            try:
                outcome = vb.start(env, wdm=wdm, sleep=sleep, exit=exits.append)
            except Forever:
                outcome = "alive"
        return wdm, outcome, sleeps, exits

    def test_an_admitted_data_center_passes_the_gate(self):
        env = sup.environ(self.tmp, self.data, dc="EU-SE-1")
        wdm = sup.FakeWatchdogModule()
        kw = sup.volume_kw(self.tmp, self.tmp, self.tmp / "log")
        wd = vb.start(env, wdm=wdm, volume_kw=kw)
        line = wdm.events("mdf_placement")[0]
        self.assertEqual((line["data_center"], line["admitted"], line["admitted_count"]), ("EU-SE-1", True, 2))
        self.assertEqual(line["runpod_variables"], ["RUNPOD_DC_ID", "RUNPOD_ENDPOINT_ID", "RUNPOD_POD_ID"])
        self.assertNotIn("synthetic-pod", json.dumps(wdm.lines))          # names, never the values
        self.assertFalse(wdm.events("mdf_placement_refused"))
        self.assertEqual([c[0] for c in wdm.calls][:3], ["Watchdog", "serve", "start_line"])
        self.assertIsNotNone(wd)

    def test_the_refusals_and_their_codes(self):
        for kw, code in (({"dc": "US-TX-3"}, "mdf_outside_data_centers"), ({"dc": None}, "mdf_data_center_unknown"),
                         ({"dc": ""}, "mdf_data_center_unknown"), ({"admitted": ""}, "mdf_outside_data_centers"),
                         ({"fault": "placement-refused-exit"}, "mdf_refused_by_fault"),
                         ({"fault": "placement-refused-stay"}, "mdf_refused_by_fault")):
            with self.subTest(kw=kw):
                wdm, outcome, sleeps, exits = self.start(**kw)
                refused = wdm.events("mdf_placement_refused")
                self.assertEqual(refused[0]["code"], code)
                self.assertEqual(wdm.calls, [])                             # no watchdog, no server, no vLLM

    def test_exit_after_its_seconds_on_the_fake_clock(self):
        wdm, outcome, sleeps, exits = self.start(refused="exit", dc="US-TX-3")
        self.assertEqual((outcome, sleeps, exits), (None, [vb.REFUSED_EXIT_S], [1]))
        self.assertEqual(vb.REFUSED_EXIT_S, 30)
        events = [x["event"] for x in wdm.lines]
        self.assertEqual(events, ["mdf_placement", "mdf_placement_refused", "mdf_placement_exit"])
        self.assertEqual(wdm.events("mdf_placement_refused")[0]["behaviour"], "exit")

    def test_stay_stays_alive_and_never_exits(self):
        wdm, outcome, sleeps, exits = self.start(refused="stay", dc="US-TX-3", max_sleeps=5)
        self.assertEqual((outcome, exits), ("alive", []))
        self.assertFalse(wdm.events("mdf_placement_exit"))

    def test_the_faults_set_the_behaviour(self):
        wdm, outcome, sleeps, exits = self.start(refused="stay", fault="placement-refused-exit")
        self.assertEqual(exits, [1])
        wdm, outcome, sleeps, exits = self.start(refused="exit", fault="placement-refused-stay")
        self.assertEqual((outcome, exits), ("alive", []))

    def test_a_container_started_again_goes_through_the_gate_first(self):
        for _ in range(3):
            wdm, outcome, sleeps, exits = self.start(refused="exit", dc="US-TX-3")
            self.assertEqual([x["event"] for x in wdm.lines][:2], ["mdf_placement", "mdf_placement_refused"])
            self.assertEqual((wdm.calls, exits), ([], [1]))

    def test_the_variables_of_the_bootstrap_leave_the_environment(self):
        env = sup.environ(self.tmp, self.data, dc="US-TX-3", fault="slow-download")
        vb.start(env, wdm=sup.FakeWatchdogModule(), sleep=lambda s: None, exit=lambda c: None)
        self.assertFalse(set(vb.BOOT_ENV) & set(env))
        self.assertNotIn("MDF_FAULT", env)


class ChangeOfWorkerTests(unittest.TestCase):
    """SOL-R1: A ready, then B (outside) joins or replaces A between the probe of readiness and the request."""

    def test_no_byte_of_a_body_reaches_the_worker_outside(self):
        out = subprocess.run([sys.executable, "-I", "-B", str(HERE / "volume_boot_driver.py")], capture_output=True,
                             text=True, timeout=300, cwd=str(HERE.parents[2]))
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        variants = json.loads(out.stdout)["variants"]
        self.assertEqual(set(variants), {"joins", "replaces", "ignores_contract"})
        for name, v in variants.items():
            with self.subTest(variant=name):
                self.assertTrue(v["ready_a"])
                self.assertEqual(v["to_b"], 0)                        # in every variant
                self.assertTrue(v["b_alive"])                         # `stay`: alive, and
                self.assertFalse(v["b_listening"])                    # no process listening on its port
                self.assertTrue(v["outcome"])                         # the request has a declared outcome
        self.assertGreater(variants["joins"]["to_a"], 0)
        self.assertEqual(variants["joins"]["outcome"], "status 503")   # A inert (no volume): 503, never a page served
        self.assertEqual(variants["replaces"]["outcome"], "no worker available")
        self.assertTrue(variants["ignores_contract"]["outcome"].startswith("refused"))


if __name__ == "__main__":
    unittest.main()
