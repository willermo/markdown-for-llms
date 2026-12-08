"""The twins of the guarantees on the RunPod profile of a network volume (MFL056 criterion 4, D.2 of its plan; MFL058
D3). Since MFL058 the RunPod preset of the tests of the guarantees is `runpod-serverless-global`, supported
(`gpu_harness.Instance`); every test of the guarantees whose code receives the preset or the profile of the provider
runs again with `GPU_PROFILE = "runpod-network"`: the preset `runpod-serverless-volume-dc`, superseded in the versioned
file since MFL058 and made supported in the presets of this process only (`gpu_harness.network_table`), its endpoint,
facts and arm in the fake provider. The product never enables it (`gpu_preset_superseded`, `test_gpu_presets.py`); its
code stays covered here. The provider and the ledger stay `runpod`; the cases that cannot apply say why (`twin(...,
apart)`). The modules are imported by name, so that pytest never collects their classes twice.

Not twinned, with the reason (D.2): `test_gpu_heartbeat_exit.py` opens no session; `test_gpu_worker_log_temp.py`
reads the log of a worker, whatever the volume; the refused branch of the data centers belongs to the global profile
alone (`test_volume_boot_placement.py`, `test_probe_placement.py`, `test_gpu_placement_watch.py`)."""
from decimal import Decimal
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_gpu_lifecycle as lifecycle  # noqa: E402
import test_gpu_opening_disarm as opening_disarm  # noqa: E402
import test_gpu_readiness_open as readiness_open  # noqa: E402
import test_gpu_recover as recover  # noqa: E402
import test_gpu_session_close as session_close  # noqa: E402
import test_gpu_threads as threads  # noqa: E402
import test_gpu_worker_death as worker_death  # noqa: E402

from markdown_for_llms.gpu import providers  # noqa: E402

PROFILE = "runpod-network"


def twin(cls, name, apart=None):
    """A subclass of `cls` on the profile of a network volume; the tests of `apart` ({name: why}) are not twinned, each
    with its reason (they are replaced by a test that says it, never skipped)."""
    body = {"GPU_PROFILE": PROFILE, "__module__": __name__, "__qualname__": name}
    for test, why in (apart or {}).items():
        def not_twinned(self, why=why):
            self.assertTrue(why)
        not_twinned.__doc__ = "Not twinned: " + why
        body[test] = not_twinned
    return type(name, (cls,), body)


def the_window_of_the_network_preset(self):
    """`test_a_job_on_runpod_and_its_window` on the profile of a network volume: no reading of the data centers once
    armed, and the lever of the cache of that volume (MFL023 A3)."""
    inst = lifecycle.Instance(self)
    w = inst.worker()
    job = inst.submit()
    run = lifecycle.process(inst, w)
    self.assertEqual(run["state"], "completed", run["error"])
    self.assertEqual(inst.calls(), ["state", "arm"])
    arm, = inst.rows("arm")
    self.assertEqual((arm["a_cents"], arm["window_s"], arm["z_s"], arm["tail_s"]), ("40.00", 1703, 120, 30))
    self.assertEqual(arm["levers"], providers.levers_text("compile-cache:" + "6222ea36b0e660ccbd89b25386a30aab3dbaec14"
                                                          "231bd36e7aae4f3b9751e7f4", "runpod"))
    self.assertEqual(inst.provider_state()["levers"], arm["levers"])            # the levers of the preset only
    gpu = lifecycle.gpu_of(run)
    self.assertEqual((gpu["preset"], gpu["provider"], gpu["arm_id"], gpu["a_cents"], gpu["completed"]),
                     ("runpod-serverless-volume-dc", "runpod", arm["arm_id"], "40.00", True))
    self.assertEqual(inst.sessions()[0]["state"], "linger")
    self.close_idle(inst, w)
    self.assertEqual(inst.calls(), ["state", "arm", "disarm", "zero"])
    session, = inst.sessions()
    self.assertEqual((session["state"], session["reason"]), ("closed", "idle"))
    self.assertEqual([r["kind"] for r in inst.rows()], ["arm", "reserve", "complete", "disarm"])
    window, = inst.summary()["windows"]
    self.assertEqual(window["status"], "clean")
    self.assertLessEqual(Decimal(window["amount_cents"]), Decimal("40.00"))
    self.assertNoKey(inst, w)
    self.assertEqual(job["id"], run["id"])


def the_refusals_at_the_reading_of_the_network_preset(self):
    """`test_refusals_at_the_reading` on the profile of a network volume: the class and the data center of its volume
    in place of the data centers and the volume mounted of a global one."""
    for state, code in (({"armed": True}, "provider_not_idle"), ({"busy": True}, "provider_not_idle"),
                        ({"volume": {"type": "STANDARD"}}, "endpoint_out_of_pins"),
                        ({"volume": {"dataCenter": "EU-SE-1"}}, "endpoint_out_of_pins"),
                        ({"url": "https://ep9.api.runpod.ai"}, "server_not_configured"),
                        ({"fail": {"state": 1}}, "server_unavailable")):
        with self.subTest(state=state):
            inst = lifecycle.Instance(self, state=state)
            w = inst.worker()
            inst.submit()
            run = lifecycle.process(inst, w)
            self.assertEqual(run["state"], "failed")
            self.assertIn(code, run["error"])
            self.assertEqual((inst.calls(), inst.sessions(), inst.rows()), (["state"], [], []))
            self.assertNoKey(inst, w)


NetworkOpening = twin(lifecycle.TestOpening, "NetworkOpening")
NetworkOpening.test_refusals_at_the_reading = the_refusals_at_the_reading_of_the_network_preset
NetworkOpening.test_a_job_on_runpod_and_its_window = the_window_of_the_network_preset
NetworkArmAhead = twin(lifecycle.TestArmAhead, "NetworkArmAhead")
NetworkDisarm = twin(lifecycle.TestDisarm, "NetworkDisarm")
NetworkServicesOfTheApi = twin(lifecycle.TestTheServicesOfTheApi, "NetworkServicesOfTheApi")
NetworkTerm = twin(lifecycle.TestTheTerm, "NetworkTerm")
NetworkClosedFields = twin(lifecycle.TestClosedFields, "NetworkClosedFields")
NetworkStop = twin(lifecycle.TestStop, "NetworkStop")
NetworkIntervalNotObserved = twin(session_close.TestAnIntervalNotObserved, "NetworkIntervalNotObserved")
NetworkLateZero = twin(session_close.TestALateZero, "NetworkLateZero")
NetworkDisarmDuringTheOpening = twin(opening_disarm.TestADisarmDuringTheOpening, "NetworkDisarmDuringTheOpening")
NetworkRecovery = twin(recover.TestRecovery, "NetworkRecovery")
NetworkReadinessOfAnOpenSession = twin(
    readiness_open.TestTheReadinessOfAnOpenSession, "NetworkReadinessOfAnOpenSession",
    {"test_coinciding_caps_and_a_job_through_the_preset":
     "it goes through the conversion preset `batch` of the instance, which names runpod-serverless-global since MFL058"})
NetworkDeath = twin(worker_death.TestDeath, "NetworkDeath")
NetworkThreads = [twin(getattr(threads, n), "Network" + n) for n in dir(threads)
                  if n.startswith("Test") and isinstance(getattr(threads, n), type)]
for _cls in NetworkThreads:
    globals()[_cls.__name__] = _cls
del _cls


class TheProfileTests(unittest.TestCase):
    GPU_PROFILE = PROFILE

    def test_the_twin_runs_on_the_preset_of_a_network_volume(self):
        import gpu_harness
        inst = gpu_harness.Instance(self)
        self.assertEqual((inst.preset_name, inst.provider, inst.jobs["runpod"]["gpu_preset"]),
                         ("runpod-serverless-volume-dc", "runpod", "runpod-serverless-volume-dc"))
        import json
        from markdown_for_llms.gpu import presets
        self.assertEqual(presets.load()["runpod-serverless-volume-dc"]["status"], "supported")    # this process only
        versioned = presets.check(json.loads(presets.PATH.read_text()))
        self.assertEqual(versioned["runpod-serverless-volume-dc"]["status"], "superseded")
        self.assertEqual(inst.provider_state()["profile"], "network")
        self.assertFalse((inst.ledger_dir / providers.RECEIPTS).exists())


if __name__ == "__main__":
    unittest.main()
