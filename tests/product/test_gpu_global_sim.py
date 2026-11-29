"""The simulation of the live tests P0-P4 of MFL056 (D.1 of the plan, row «Simulazione»; §9, App. E.4 with the erratum
E-1): the rule of the reserves before every arm, with the window of `session.window_seconds` and the bound of a window of
`serverspend.unclean_cents`; P2g-r only when P2g-u does not pass; P2a after two P2g when the ledger is at most 55 cents
(E-1); the commit of data n. 2 only with P2g passed; and the chain on the fake services: `create --preset`, the receipt of
`verify-volume`, then a command of the engine admitted by `session.py run --preset`. No network, no key of the user."""
from contextlib import redirect_stdout
from decimal import Decimal
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "unit" / "gpu"))
sys.path.insert(0, str(ROOT / "tests" / "unit" / "servers"))
import runpod_global_fake as rf  # noqa: E402

from markdown_for_llms.bench import serverspend  # noqa: E402
from markdown_for_llms.gpu import providers as pv  # noqa: E402
from markdown_for_llms.gpu import session  # noqa: E402

CAP = Decimal(200)                      # the cap of RunPod on the ledger, in cents (point 7)
RESERVE = {"P2g-u": 55, "P2g-r": 55, "P2a": 20, "P2b": 55, "P2v": 25, "P3": 45, "P3v": 25}
MANDATORY = ("P2g-u", "P2b", "P2v", "P3")
RATE = pv.RATES["runpod"]


def window(reserve_cents):
    return session.window_seconds(Decimal(reserve_cents), RATE, pv.ZERO_LATENCY_S["runpod"],
                                  tail=pv.BILLING_TAIL_S["runpod"])


def spent(zero_s):
    """The ledger of an unclean window whose session read its zero at `zero_s` from the arm (the tail of 30 s)."""
    arm = {"t_arm": 0, "rate": str(RATE), "tail_s": pv.BILLING_TAIL_S["runpod"]}
    return serverspend.unclean_cents(arm, {"t_zero": zero_s, "double_s": 0})


def admits(ledger, probe, todo):
    """The rule of the reserves (§9, E.4): the ledger, the reserve of the probe and those of the mandatory probes still to
    do within the cap."""
    rest = sum(RESERVE[p] for p in todo if p != probe and p in MANDATORY)
    return ledger + RESERVE[probe] + rest <= CAP


def run_plan(p2g):
    """P2g-u, P2g-r when needed, P2a, P2b, P2v, P3, P3v, with `p2g` {probe: (passed, zero_s)}; the others at their high
    estimate. Returns (done, ledger, stops, commit2)."""
    ledger, done, stops = Decimal(0), [], []
    todo = list(MANDATORY)
    passed = None

    def arm(probe, cents):
        nonlocal ledger
        if not admits(ledger, probe, todo):
            return False
        ledger += cents
        done.append(probe)
        if probe in todo:
            todo.remove(probe)
        return True
    ok, zero = p2g["P2g-u"]
    arm("P2g-u", spent(zero))
    passed = ok
    if not ok:
        if "P2g-r" in p2g and admits(ledger, "P2g-r", todo):
            ok_r, zero_r = p2g["P2g-r"]
            arm("P2g-r", spent(zero_r))
            passed = ok_r
        else:
            stops.append("plan incomplete: P2g-r does not fit")
    if not passed:
        stops.append("P2g without a positive outcome: designed, stop for Davide")
        return done, ledger, stops, False
    if ledger <= 55:
        arm("P2a", Decimal(13))
    for probe, cents in (("P2b", 27), ("P2v", 15), ("P3", 23)):
        if not arm(probe, Decimal(cents)):
            stops.append("plan incomplete: %s" % probe)
            return done, ledger, stops, False
    if ledger <= 175:
        arm("P3v", Decimal(15))
    return done, ledger, stops, True


class ReservesTests(unittest.TestCase):
    def test_the_windows_of_the_reserves(self):
        self.assertEqual({c: window(c) for c in (20, 25, 45, 55)}, {20: 746, 25: 985, 45: 1942, 55: 2420})
        self.assertEqual(window(55) - 600, 1820)                     # T0 of P2g by 1,820 s from the arm
        self.assertEqual(sum(RESERVE[p] for p in MANDATORY), 180)

    def test_p2g_r_enters_only_after_an_early_p2g_u(self):
        self.assertEqual(spent(926), Decimal("19.99"))
        self.assertEqual(spent(927), Decimal("20.02"))
        self.assertTrue(admits(spent(926), "P2g-r", ["P2b", "P2v", "P3"]))
        self.assertFalse(admits(spent(927), "P2g-r", ["P2b", "P2v", "P3"]))
        self.assertFalse(admits(spent(1820 + 30), "P2g-r", ["P2b", "P2v", "P3"]))   # negative at the deadline

    def test_a_positive_p2g_u_then_every_probe(self):
        done, ledger, stops, commit2 = run_plan({"P2g-u": (True, 1200)})
        self.assertEqual(done, ["P2g-u", "P2a", "P2b", "P2v", "P3", "P3v"])
        self.assertEqual((stops, commit2), ([], True))
        self.assertLessEqual(ledger, CAP)

    def test_a_negative_p2g_u_at_the_deadline_stops_the_plan(self):
        done, ledger, stops, commit2 = run_plan({"P2g-u": (False, 1850), "P2g-r": (True, 1000)})
        self.assertEqual(done, ["P2g-u"])
        self.assertFalse(commit2)
        self.assertIn("plan incomplete: P2g-r does not fit", stops)

    def test_e1_p2a_after_two_p2g_within_55_cents(self):
        """The counterexample of Sol (SOL-R3.2-C1): 17.36 + 35.13 = 52.49 cents before P2a."""
        done, ledger, stops, commit2 = run_plan({"P2g-u": (False, 800), "P2g-r": (True, 1650)})
        self.assertEqual(spent(800), Decimal("17.36"))
        self.assertEqual(spent(1650), Decimal("35.13"))
        self.assertEqual(done[:3], ["P2g-u", "P2g-r", "P2a"])
        self.assertTrue(commit2)

    def test_both_p2g_without_a_positive_outcome(self):
        done, ledger, stops, commit2 = run_plan({"P2g-u": (False, 400), "P2g-r": (False, 600)})
        self.assertEqual((done, commit2), (["P2g-u", "P2g-r"], False))
        self.assertIn("P2g without a positive outcome: designed, stop for Davide", stops)


class ChainTests(unittest.TestCase):
    """P2 on the fake services: create, the receipt, then the engine admitted by the session."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="mdf-sim-"))
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)
        self.env = self.tmp / "keys.env"
        self.env.write_text("RUNPOD_API_KEY=%s\n" % rf.KEY)
        os.chmod(self.env, 0o600)

    def test_create_then_the_receipt_then_a_command_of_the_engine(self):
        from markdown_for_llms.gpu import runpod_endpoint as rpe
        fake = rf.FakeGlobal(with_endpoint=False)
        fake.volumes = []
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = rpe.main(["--env-file", str(self.env), "create", "--preset", "runpod-serverless-global", "--name",
                             "mdf-surya-global"], transport=httpx.MockTransport(fake))
        created = json.loads(buf.getvalue().splitlines()[-1])
        self.assertEqual(code, 0)
        ledger = self.tmp / "spend.jsonl"
        receipts = self.tmp / pv.RECEIPTS
        mdf = ["mdf", "--keys-file", str(self.env), "convert", "x.pdf"]
        args = session.parser().parse_args(["run", "--provider", "runpod", "--name", created["create"], "--env-file",
                                            str(self.env), "--spend-ledger", str(ledger), "--spend-cap-usd", "2",
                                            "--cap-usd", "0.45", "--preset", "runpod-serverless-global", "--"] + mdf)
        args.command = args.command[1:] if args.command[:1] == ["--"] else args.command
        ses = session.Session(args, None)
        ses.preset, ses.levers = rf.preset(), ""
        with self.assertRaises(session.Refusal) as ctx:
            ses.preset_rules(mdf)
        self.assertEqual(ctx.exception.code, "gpu_volume_unverified")
        # P2v writes the receipt (as `verify-volume` does after `verify` and `tree`)
        pv.write_receipt(receipts, rf.preset(), {
            "volume_id": created["volume"], "volume_name": "mdf-surya-weights-global",
            "manifest_sha256": pv.weights_sha256(), "caches": list(rf.preset()["levers"]["compile_cache"]),
            "inventory_sha256": "e" * 64, "worker": "w1",
            "data_center": "CA-MTL-1", "gpu": ["NVIDIA RTX A5000"], "arm_id": "p2v", "verified_at": "2026-11-28T12:00:00Z"})
        ses.preset_rules(mdf)                                           # admitted: no refusal
        self.assertIsNone(pv.receipt_refusal(receipts, rf.preset(), created["volume"]))
        self.assertEqual(created["servers_json"]["preset"], "runpod-serverless-global")


if __name__ == "__main__":
    unittest.main()
