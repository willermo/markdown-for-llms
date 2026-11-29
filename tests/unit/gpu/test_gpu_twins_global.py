"""The twins of the guarantees on the RunPod preset on a global volume (MFL056, criterion 4, D.2 of the plan): every
test of the guarantees of the preset of today whose code receives the preset or the profile of the provider runs
again with `GPU_PROFILE = "runpod-global"` (`gpu_harness.Instance`): the preset `runpod-serverless-global`, made
experimental in this process (the status of the commit of data after P2v), its endpoint, facts and arm in the fake
provider, a valid receipt of its volume. The provider and the ledger stay `runpod`; the cases that are of Modal only
that cannot apply say why (`twin(..., apart)`). The modules are imported by name, so that pytest never collects their classes twice.

Not twinned, with the reason (D.2): `test_gpu_heartbeat_exit.py` opens no session; the refused branch, which the profile
of today has not, has its own tests (`test_volume_boot_placement.py`, `test_probe_placement.py`)."""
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

PROFILE = "runpod-global"


def twin(cls, name, apart=None):
    """A subclass of `cls` on the global profile; the tests of `apart` ({name: why}) are not twinned, each with its
    reason (they are replaced by a test that says it, never skipped)."""
    body = {"GPU_PROFILE": PROFILE, "__module__": __name__, "__qualname__": name}
    for test, why in (apart or {}).items():
        def not_twinned(self, why=why):
            self.assertTrue(why)
        not_twinned.__doc__ = "Not twinned: " + why
        body[test] = not_twinned
    return type(name, (cls,), body)


def the_window_of_the_global_preset(self):
    """`test_a_job_on_runpod_and_its_window` on the global preset: the same window, with what the profile adds and
    changes: the readings `state` of the data centers every 30 s once armed (H.6) and the lever of its cache (the one
    of P2b, verified by P2v: MFL056 M6)."""
    from decimal import Decimal
    inst = lifecycle.Instance(self)
    w = inst.worker()
    job = inst.submit()
    run = lifecycle.process(inst, w)
    self.assertEqual(run["state"], "completed", run["error"])
    calls = inst.calls()
    self.assertEqual(calls[:2], ["state", "arm"])
    self.assertEqual(set(calls[2:]), {"state"})                   # the placement, read in a child, every 30 s
    arm, = inst.rows("arm")
    self.assertEqual((arm["a_cents"], arm["window_s"], arm["z_s"], arm["tail_s"], arm["levers"]),
                     ("40.00", 1703, 120, 30,
                      "compile-cache:4a4e4b489b7c16c148646da1c80506c926b17326723def433a050bcbbafa8911"))
    gpu = lifecycle.gpu_of(run)
    self.assertEqual((gpu["preset"], gpu["provider"], gpu["arm_id"], gpu["completed"]),
                     ("runpod-serverless-global", "runpod", arm["arm_id"], True))
    self.close_idle(inst, w)
    self.assertEqual([c for c in inst.calls() if c != "state"][-2:], ["disarm", "zero"])
    session, = inst.sessions()
    self.assertEqual((session["state"], session["reason"]), ("closed", "idle"))
    window, = inst.summary()["windows"]
    self.assertEqual(window["status"], "clean")
    self.assertLessEqual(Decimal(window["amount_cents"]), Decimal("40.00"))
    self.assertNoKey(inst, w)
    self.assertEqual(job["id"], run["id"])


def the_refusals_at_the_reading_of_the_global_preset(self):
    """`test_refusals_at_the_reading` on the global preset: the pins that the profile of a global volume reads (its data
    centers, the volume mounted) in place of the class and the data center of a network volume."""
    for state, code in (({"armed": True}, "provider_not_idle"), ({"busy": True}, "provider_not_idle"),
                        ({"endpoint": {"dataCenterIds": ["CA-MTL-1"]}}, "endpoint_out_of_pins"),
                        ({"endpoint": {"mounts": {"global": [{"volumeId": "gv9"}], "network": []}}},
                         "endpoint_out_of_pins"),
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


GlobalOpening = twin(lifecycle.TestOpening, "GlobalOpening")
GlobalOpening.test_refusals_at_the_reading = the_refusals_at_the_reading_of_the_global_preset
GlobalOpening.test_a_job_on_runpod_and_its_window = the_window_of_the_global_preset
GlobalArmAhead = twin(lifecycle.TestArmAhead, "GlobalArmAhead")
GlobalDisarm = twin(lifecycle.TestDisarm, "GlobalDisarm")
GlobalServicesOfTheApi = twin(lifecycle.TestTheServicesOfTheApi, "GlobalServicesOfTheApi")
GlobalTerm = twin(lifecycle.TestTheTerm, "GlobalTerm")
GlobalClosedFields = twin(lifecycle.TestClosedFields, "GlobalClosedFields")
GlobalStop = twin(lifecycle.TestStop, "GlobalStop")
GlobalIntervalNotObserved = twin(session_close.TestAnIntervalNotObserved, "GlobalIntervalNotObserved")
GlobalLateZero = twin(session_close.TestALateZero, "GlobalLateZero")
GlobalDisarmDuringTheOpening = twin(opening_disarm.TestADisarmDuringTheOpening, "GlobalDisarmDuringTheOpening")
GlobalRecovery = twin(recover.TestRecovery, "GlobalRecovery")
GlobalReadinessOfAnOpenSession = twin(readiness_open.TestTheReadinessOfAnOpenSession, "GlobalReadinessOfAnOpenSession",
                                      {"test_coinciding_caps_and_a_job_through_the_preset":
                                       "it goes through the conversion preset `batch` of the instance, which names the "
                                       "preset of today: the presets of the instance do not change until run 5 (H.4)"})
GlobalDeath = twin(worker_death.TestDeath, "GlobalDeath")
GlobalThreads = [twin(getattr(threads, n), "Global" + n) for n in dir(threads)
                 if n.startswith("Test") and isinstance(getattr(threads, n), type)]
for _cls in GlobalThreads:
    globals()[_cls.__name__] = _cls
del _cls


class TheProfileTests(unittest.TestCase):
    GPU_PROFILE = PROFILE

    def test_the_twin_runs_on_the_global_preset(self):
        import gpu_harness
        inst = gpu_harness.Instance(self)
        self.assertEqual((inst.preset_name, inst.provider, inst.jobs["runpod"]["gpu_preset"]),
                         ("runpod-serverless-global", "runpod", "runpod-serverless-global"))
        from markdown_for_llms.gpu import presets, providers
        self.assertEqual(presets.load()["runpod-serverless-global"]["status"], "experimental")
        self.assertIsNone(providers.receipt_refusal(inst.ledger_dir / providers.RECEIPTS,
                                                    presets.load()["runpod-serverless-global"], "gv1"))
        self.assertEqual(inst.provider_state()["profile"], "global")


if __name__ == "__main__":
    unittest.main()
