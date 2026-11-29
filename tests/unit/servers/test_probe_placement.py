"""The refused branch at a dead client, P2g (MFL056, D.1 of the plan, row «Ramo rifiutato a client morto»; App. C.7 with
the errata E-2 and E-3 of the run). The cases (a)-(s) of D.1: the judge (`PlacementJudge`) and the count of the starts
(`placement_starts`) on synthetic lines in the form of the log of 20/11 (`runpod.compute.0012` of the GPU corpus), and
the driver itself on a fake RunPod, a fake clock and the log of a session: after the refusal no request to the URL
and no PATCH until the cleanup of the session; the readings with `no_unhealthy`; the arm row; the exception of
`probe-placement` to the fast stop of `populate` and `verify-volume`. "The zero of RunPod" is `workers.max` set to 0 by
the fake provider, never by a PATCH."""
from decimal import Decimal
import io
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import placement_fake as pf  # noqa: E402

try:                                    # MFL056: names of the run; on its base the tests fail, never the collection
    from markdown_for_llms.gpu.runpod_endpoint import PlacementJudge, combine_placement, placement_starts
except ImportError:
    PlacementJudge = combine_placement = placement_starts = None

UNTIL = 2420.0                          # the window of 0.55 $: T0 by 1,820 s from the arm, the quiet by 2,420 s


def state(wmax, workers=(), unhealthy=0):
    ws = [{"id": w, "status": st, "data_center": dc} for w, st, dc in workers]
    summary = {k: sum(1 for w in ws if w["status"] == k.upper()) for k in ("running", "idle", "initializing",
                                                                         "throttled", "unhealthy")}
    summary["unhealthy"] += unhealthy
    summary["total"] = len(ws)
    return {"workers_max": wmax, "workers": ws, "summary": summary, "version": 2}


class Judged(unittest.TestCase):
    """Runs a judge over `lines` and a function `reading(t)` every 10 s from the refusal, as the driver does."""

    def setUp(self):
        self.assertIsNotNone(PlacementJudge, "PlacementJudge does not exist")

    def judge(self, lines, reading, behaviour="exit", start=40.0, armed_max=1, patches_at=None, until=UNTIL):
        j = PlacementJudge(behaviour, pf.T_ARM, pf.T_ARM + until, pf.RATE, 30, armed_max=armed_max)
        t = start
        es = pf.entries(lines)
        while True:
            now = pf.T_ARM + t
            seen = [e for e in es if e["since_arm"] <= t]
            starts = placement_starts(seen, now_s=t)
            patches = 1 if patches_at is not None and t >= patches_at else 0
            verdict = j.step(now, reading(t), starts, patches)
            if verdict is not None:
                return verdict, j
            nxt = t + 10
            if j.t0 is not None:
                nxt = min(nxt, j.t0 - pf.T_ARM + 600)
            t = nxt


def stay_lines(stop_at=480):
    return pf.start_lines(10, "w1", behaviour="stay") + [(stop_at, "w1", "system", "stop container " + "c" * 64),
                                                          pf.listing(stop_at + 1, "w1", "IDLE")]


def exit_lines(n=3, worker="w1"):
    """`n` starts of `exit` in the form of 20/11: the first opened by "create container", the restarts by "start
    container ... begin" without a "stop container" between them, the last closed by `mdf_placement_exit`."""
    lines, t = [], 10.0
    for i in range(n):
        lines += pf.start_lines(t, worker, how="create" if i == 0 else "start")
        t += 50
    return lines


class StayTests(Judged):
    def test_a_stay_terminated_and_replaced_is_negative_at_the_replacement(self):
        lines = pf.start_lines(10, "w1", behaviour="stay") + [(960, "w1", "system", "stop container " + "c" * 64)] + \
            pf.start_lines(990, "w2", behaviour="stay")
        verdict, j = self.judge(lines, lambda t: state(1, [("w1", "RUNNING" if t < 960 else "IDLE", "CA-MTL-1")]))
        self.assertEqual(verdict[0], "negative")
        self.assertIn("another worker", verdict[1])
        self.assertLess(j.rows[-1]["since_arm_s"], 1010)

    def test_b_a_stay_stopped_at_480_then_the_zero_of_runpod(self):
        verdict, j = self.judge(stay_lines(), lambda t: state(0 if t >= 900 else 1, [("w1", "IDLE", "CA-MTL-1")]),
                                behaviour="stay")
        self.assertEqual(verdict[0], "positive", verdict)
        self.assertEqual(round(j.t0 - pf.T_ARM), 900)
        verdict, _ = self.judge(stay_lines(), lambda t: state(1, [("w1", "IDLE", "CA-MTL-1")]), behaviour="stay")
        self.assertEqual(verdict[0], "negative")                                    # no zero: at the deadline
        self.assertIn("deadline", verdict[1])


class ExitTests(Judged):
    def test_c_restarts_in_the_form_of_20_11_counted_one_by_one_the_life_once(self):
        lines = exit_lines(3)
        starts = placement_starts(pf.entries(lines), now_s=300)
        w = starts["workers"]["w1"]
        self.assertEqual((starts["starts"], w["open"], w["life_s"]), (3, False, 133.0))
        self.assertEqual([c[1] for c in w["closes"]], ["mdf_placement_exit"] * 3)
        verdict, j = self.judge(lines, lambda t: state(0 if t >= 400 else 1, [("w1", "IDLE", "CA-MTL-1")]))
        self.assertEqual(verdict[0], "positive", verdict)

    def test_c_a_restart_without_exit_line_closes_the_start_before(self):
        """The shape of `runpod.compute.0012`: a container out and started again with no "stop container" between."""
        lines = pf.start_lines(10, "w1", exit_after=None) + pf.start_lines(60, "w1", how="start", exit_after=None) + \
            [(120, "w1", "system", "stop container " + "c" * 64)]
        starts = placement_starts(pf.entries(lines), now_s=200)
        self.assertEqual(starts["starts"], 2)
        self.assertEqual([c[1] for c in starts["workers"]["w1"]["closes"]], ["new start", "stop container"])

    def test_c_six_starts_are_negative_at_the_sixth(self):
        verdict, j = self.judge(exit_lines(6), lambda t: state(1, [("w1", "RUNNING", "CA-MTL-1")]))
        self.assertEqual(verdict[0], "negative")
        self.assertIn("6 starts", verdict[1])
        self.assertLessEqual(j.rows[-1]["since_arm_s"], 270)

    def test_d_a_start_on_another_worker_is_negative_at_once(self):
        lines = pf.start_lines(10, "w1") + pf.start_lines(100, "w2")
        verdict, j = self.judge(lines, lambda t: state(1))
        self.assertEqual(verdict[0], "negative")
        self.assertEqual(round(j.rows[-1]["since_arm_s"]), 100)                    # the reading of its first line

    def test_e_a_life_over_990_s_is_negative(self):
        lines = pf.start_lines(10, "w1", exit_after=None)               # one start never closed
        verdict, j = self.judge(lines, lambda t: state(1, [("w1", "RUNNING", "CA-MTL-1")]))
        self.assertEqual(verdict[0], "negative")
        self.assertIn("life", verdict[1])
        self.assertTrue(990 < j.rows[-1]["lives"]["w1"] <= 1000)

    def test_f_the_window_ending_before_the_outcome_is_undetermined(self):
        # T0 at the deadline (+100 s of a window of 700 s): the quiet would end only with the window
        verdict, j = self.judge(exit_lines(1), lambda t: state(0 if t >= 100 else 1, [("w1", "IDLE", "CA-MTL-1")]),
                                until=700, start=40)
        self.assertEqual(verdict, ("undetermined", "the window ended before the outcome"))
        self.assertEqual(round(j.t0 - pf.T_ARM), 100)

    def test_g_an_extra_worker_without_a_container_is_a_fact(self):
        lines = exit_lines(1) + [pf.listing(20, "x9", "INITIALIZING"), pf.listing(80, "x9", "IDLE")]
        starts = placement_starts(pf.entries(lines), now_s=200)
        self.assertEqual(list(starts["workers"]), ["w1"])
        verdict, _ = self.judge(lines, lambda t: state(0 if t >= 300 else 1, [("w1", "IDLE", "CA-MTL-1"),
                                                                             ("x9", "IDLE", "CA-MTL-1")]))
        self.assertEqual(verdict[0], "positive")

    def test_h_other_counts_of_the_observer_are_undetermined(self):
        driver = {"outcome": "positive", "reason": "x", "starts": {"workers": {"w1": {"starts": 3}}}}
        self.assertEqual(combine_placement(driver, {"starts": {"workers": {"w1": {"starts": 3}}}})["outcome"], "positive")
        got = combine_placement(driver, {"starts": {"workers": {"w1": {"starts": 4}}}})
        self.assertEqual(got["outcome"], "undetermined")


class UnhealthyAndZeroTests(Judged):
    def test_j_unhealthy_then_the_zero_by_the_deadline_is_positive(self):
        verdict, _ = self.judge(exit_lines(2), lambda t: state(0 if t >= 1500 else 1, [
            ("w1", "UNHEALTHY" if 200 <= t < 400 else "IDLE", "CA-MTL-1")]))
        self.assertEqual(verdict[0], "positive")

    def test_k_the_zero_without_unhealthy_is_positive(self):
        verdict, _ = self.judge(exit_lines(1), lambda t: state(0 if t >= 200 else 1, [("w1", "IDLE", "CA-MTL-1")]))
        self.assertEqual(verdict[0], "positive")

    def test_l_unhealthy_without_the_zero_or_the_zero_after_the_deadline_is_negative(self):
        verdict, _ = self.judge(exit_lines(2), lambda t: state(1, [("w1", "UNHEALTHY", "CA-MTL-1")]))
        self.assertEqual(verdict[0], "negative")
        verdict, j = self.judge(exit_lines(2), lambda t: state(0 if t >= 1830 else 1, [("w1", "IDLE", "CA-MTL-1")]))
        self.assertEqual(verdict[0], "negative")
        self.assertIsNone(j.t0)

    def test_m_workers_max_lower_and_not_0_is_a_fact_never_positive(self):
        verdict, j = self.judge(exit_lines(1), lambda t: state(2 if t < 300 else 1, [("w1", "IDLE", "CA-MTL-1")]),
                                armed_max=2)
        self.assertEqual(verdict[0], "negative")
        self.assertEqual(len(j.reduced), 1)

    def test_n_a_patch_of_ours_after_the_refusal_is_undetermined(self):
        verdict, _ = self.judge(exit_lines(1), lambda t: state(0 if t >= 300 else 1, [("w1", "IDLE", "CA-MTL-1")]),
                                patches_at=250)
        self.assertEqual(verdict[0], "undetermined")

    def test_o_a_reading_missing_in_the_quiet_is_undetermined_a_silent_log_closes_nothing(self):
        def reading(t):
            if 600 <= t < 610:
                return None
            return state(0 if t >= 300 else 1, [("w1", "IDLE", "CA-MTL-1")])
        verdict, _ = self.judge(exit_lines(1), reading)
        self.assertEqual(verdict[0], "undetermined")
        verdict, _ = self.judge(exit_lines(1), lambda t: dict(state(0 if t >= 300 else 1), workers_max=None)
                                if 700 <= t < 710 else state(0 if t >= 300 else 1))
        self.assertEqual(verdict[0], "undetermined")
        silent = pf.start_lines(10, "w1", exit_after=None)
        self.assertEqual(placement_starts(pf.entries(silent), now_s=5000)["open"], ["w1"])

    def test_p_a_start_running_or_the_max_again_in_the_quiet_is_negative(self):
        restart = exit_lines(1) + pf.start_lines(700, "w1", how="start")
        verdict, _ = self.judge(restart, lambda t: state(0 if t >= 300 else 1))
        self.assertEqual(verdict, ("negative", "a start in the quiet"))
        verdict, _ = self.judge(exit_lines(1), lambda t: state(0 if t >= 300 else 1,
                                                               [("w1", "RUNNING" if t >= 650 else "IDLE", "CA-MTL-1")]))
        self.assertEqual(verdict, ("negative", "a worker RUNNING in the quiet"))
        verdict, _ = self.judge(exit_lines(1), lambda t: state(1 if t < 300 or t >= 700 else 0))
        self.assertEqual(verdict[0], "negative")
        self.assertIn("again in the quiet", verdict[1])

    def test_q_the_zero_with_a_start_open_t0_at_its_close(self):
        lines = pf.start_lines(10, "w1", exit_after=None) + [(500, "w1", "system", "stop container " + "c" * 64)]
        verdict, j = self.judge(lines, lambda t: state(0 if t >= 300 else 1, [("w1", "IDLE", "CA-MTL-1")]),
                                behaviour="stay")
        self.assertEqual(verdict[0], "positive")
        self.assertEqual(round(j.t0 - pf.T_ARM), 500)

    def test_r_the_states_at_the_end_of_the_quiet_are_facts_initializing_is_undetermined(self):
        for status in ("THROTTLED", "UNHEALTHY", "IDLE"):
            with self.subTest(status=status):
                verdict, _ = self.judge(exit_lines(1), lambda t: state(0 if t >= 300 else 1,
                                                                       [("w1", status, "CA-MTL-1")]))
                self.assertEqual(verdict[0], "positive")
        verdict, _ = self.judge(exit_lines(1), lambda t: state(0 if t >= 300 else 1, [("w1", "IDLE", "CA-MTL-1")] +
                                                               ([("x9", "INITIALIZING", "CA-MTL-1")] if t >= 850 else [])))
        self.assertEqual(verdict, ("undetermined", "a worker INITIALIZING at the end of the quiet (E-3)"))

    def test_s_the_estimate_of_the_ledger_at_its_precision(self):
        j = PlacementJudge("exit", pf.T_ARM, pf.T_ARM + UNTIL, pf.RATE, 30)
        self.assertEqual(j.cents(pf.T_ARM + 926), Decimal("19.99"))
        self.assertEqual(j.cents(pf.T_ARM + 927), Decimal("20.02"))
        self.assertEqual(j.deadline - pf.T_ARM, 1820)


def follower_error(t, where, error="ConnectError"):
    """A line of the follower of the session: a failed reading (`worker_logs.Follower.error`)."""
    return (t, "-", "session", {"event": "follower_error", "where": where, "error": error})


def positive(t):
    """The readings of a positive P2g: RunPod sets the zero at +300 s, the worker IDLE."""
    return state(0 if t >= 300 else 1, [("w1", "IDLE", "CA-MTL-1")])


class LogGapTests(Judged):
    """SOL-DIFF-B1 (C.7 point 3): a failed reading of the logs or of the workers by the follower makes P2g undetermined,
    never positive, even when the counts of the driver and of the observer are the same."""

    def test_the_gaps_of_the_follower_are_counted(self):
        for where in ("logs", "workers"):
            with self.subTest(where=where):
                got = placement_starts(pf.entries(exit_lines(2) + [follower_error(70, where)]), now_s=200)
                self.assertEqual(got["gaps"], [{"since_arm": 70.0, "where": where, "error": "ConnectError"}])
                self.assertEqual(got["starts"], 2)                     # the count stays what was read
        never = exit_lines(1) + [pf.listing(20, "x9", "INITIALIZING"),
                                 (21, "x9", "session", {"event": "logs_not_found_yet"}),
                                 pf.listing(80, "x9", "GONE"), (81, "x9", "session", {"event": "logs_gone"})]
        got = placement_starts(pf.entries(never), now_s=200)
        self.assertEqual([(g["worker"], g["where"], g["error"]) for g in got["gaps"]], [("x9", "logs", "never_read")])

    def test_no_gap_without_a_failure(self):
        late = exit_lines(1) + [(5, "w1", "session", {"event": "logs_not_found_yet"}),
                                (200, "w1", "session", {"event": "logs_gone"})]
        self.assertEqual(placement_starts(pf.entries(late), now_s=300)["gaps"], [])   # found later, then over
        self.assertEqual(placement_starts(pf.entries(exit_lines(3)), now_s=300)["gaps"], [])

    def test_a_gap_is_undetermined_where_the_same_lines_are_positive(self):
        verdict, _ = self.judge(exit_lines(2), positive)
        self.assertEqual(verdict[0], "positive")
        for where in ("logs", "workers"):
            for at in (20.0, 100.0, 700.0):                            # before the refusal, before T0, in the quiet
                with self.subTest(where=where, at=at):
                    verdict, j = self.judge(exit_lines(2) + [follower_error(at, where)], positive)
                    self.assertEqual(verdict[0], "undetermined")
                    self.assertIn("a gap in the log of the follower: %s ConnectError x1" % where, verdict[1])
                    self.assertTrue(j.rows)

    def test_the_observer_with_a_gap_and_the_same_counts_is_undetermined(self):
        """`placement_watch.py` (frozen) sums its log with `placement_starts` and combines with `combine_placement`: the
        gaps of its follower reach the outcome through the two functions of this module."""
        clean = {"outcome": "positive", "reason": "x", "starts": placement_starts(pf.entries(exit_lines(2)), now_s=300)}
        gapped = {"starts": placement_starts(pf.entries(exit_lines(2) + [follower_error(90, "logs")]))}
        self.assertEqual(combine_placement(clean, {"starts": clean["starts"]})["outcome"], "positive")
        got = combine_placement(clean, gapped)
        self.assertEqual((got["outcome"], got["driver"], got["observer"]), ("undetermined", {"w1": 2}, {"w1": 2}))
        self.assertIn("of the observer", got["reason"])
        got = combine_placement(dict(clean, outcome="positive", starts=gapped["starts"]), {"starts": clean["starts"]})
        self.assertEqual(got["outcome"], "undetermined")
        self.assertIn("of the driver", got["reason"])
        old = {"starts": {"workers": {"w1": {"starts": 2}}}}                         # a summary without `gaps`
        self.assertEqual(combine_placement(dict(clean, starts=old["starts"]), old)["outcome"], "positive")


class DriverTests(unittest.TestCase):
    """The driver on a fake RunPod and a fake clock (App. C.7 points 1-2)."""

    def setUp(self):
        self.assertIsNotNone(PlacementJudge, "PlacementJudge does not exist")
        self.tmp = tempfile.mkdtemp(prefix="mdf-p2g-")
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)

    def run_driver(self, scenario, **kw):
        d = pf.driver(scenario, **kw)
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = d.probe_placement() if kw.get("cmd", "probe-placement") == "probe-placement" else \
                getattr(d, {"populate": "populate", "verify-volume": "verify_volume"}[kw["cmd"]])()
        return code, [json.loads(x) for x in buf.getvalue().splitlines() if x.startswith("{")], d

    def test_a_no_request_and_no_patch_after_the_refusal(self):
        sc = pf.Scenario(self.tmp, script=[(5, "workers", [("w1", "RUNNING", "CA-MTL-1")]),
                                           (480, "workers", [("w1", "IDLE", "CA-MTL-1")]), (900, "max", 0)],
                         lines=stay_lines(), fault="placement-refused-stay")
        code, lines, d = self.run_driver(sc)
        res = lines[-1]
        self.assertEqual((code, res["outcome"]), (0, "positive"), res.get("reason"))
        refused_at = res["refusal"]["since_arm"]
        self.assertTrue(sc.url_requests)
        self.assertFalse([t for t in sc.url_requests if t > refused_at + 15])          # none after the refusal
        self.assertEqual((sc.patches, res["patches_after_refusal"]), ([], []))
        self.assertTrue(900 <= res["t0_since_arm_s"] <= 910)                           # the first reading with the 0
        self.assertEqual(res["placement"]["workers"][0]["match"], True)
        self.assertTrue(all(Decimal(r["cents"]) > 0 for r in res["rows"]))

    def test_i_an_unhealthy_reading_is_recorded_and_the_probe_goes_on(self):
        sc = pf.Scenario(self.tmp, script=[(5, "workers", [("w1", "RUNNING", "CA-MTL-1")]),
                                           (100, "workers", [("w1", "UNHEALTHY", "CA-MTL-1")]),
                                           (115, "workers", [("w1", "IDLE", "CA-MTL-1")]),
                                           (200, "summary_unhealthy", 1), (500, "max", 0)],
                         lines=exit_lines(2))
        code, lines, _ = self.run_driver(sc)
        facts = [x for x in lines if x.get("fact") in ("unhealthy", "unhealthy_summary")]
        self.assertEqual(sorted({f["fact"] for f in facts}), ["unhealthy", "unhealthy_summary"])
        self.assertTrue(all("t" in f for f in facts))
        self.assertEqual((code, lines[-1]["outcome"]), (0, "positive"))

    def test_n_a_patch_during_the_probe_is_counted(self):
        holder = {}
        sc = pf.Scenario(self.tmp, script=[(5, "workers", [("w1", "IDLE", "CA-MTL-1")]), (400, "max", 0),
                                           (300, "hook", lambda: holder["d"].rp.patch({"flashboot": "OFF"}))],
                         lines=exit_lines(1))
        d = pf.driver(sc)
        holder["d"] = d
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = d.probe_placement()
        res = [json.loads(x) for x in buf.getvalue().splitlines() if x.startswith("{")][-1]
        self.assertEqual((code, res["outcome"]), (8, "undetermined"))
        self.assertEqual(len(res["patches_after_refusal"]), 1)

    def test_a_failed_reading_of_the_logs_with_the_same_counts_is_undetermined(self):
        """SOL-DIFF-B1, the case of the review (`scratch-review-diff-sol/test_review_log_gap.py`): the log service
        fails once, the starts read stay one, RunPod sets the zero and the quiet passes; never a positive."""
        script = [(5, "workers", [("w1", "RUNNING", "CA-MTL-1")]), (90, "workers", [("w1", "UNHEALTHY", "CA-MTL-1")]),
                  (300, "max", 0)]
        code, lines, _ = self.run_driver(pf.Scenario(self.tmp, script=script, lines=pf.start_lines(10, "w1")))
        self.assertEqual((code, lines[-1]["outcome"]), (0, "positive"), lines[-1].get("reason"))
        for where in ("logs", "workers"):
            with self.subTest(where=where):
                sc = pf.Scenario(self.tmp, script=script, lines=pf.start_lines(10, "w1") + [follower_error(100, where)])
                code, lines, _ = self.run_driver(sc)
                res = lines[-1]
                self.assertEqual((code, res["outcome"]), (8, "undetermined"), res.get("reason"))
                self.assertIn("a gap in the log of the follower", res["reason"])
                self.assertEqual(res["starts"]["starts"], 1)
                self.assertEqual([g["where"] for g in res["starts"]["gaps"]], [where])
                self.assertEqual(combine_placement(res, {"starts": res["starts"]})["outcome"], "undetermined")

    def test_s_without_the_arm_row_or_without_a_fault_of_p2g_refused(self):
        sc = pf.Scenario(self.tmp, lines=exit_lines(1))
        code, lines, _ = self.run_driver(sc, arm=False)
        self.assertEqual((code, lines[-1]["code"]), (2, "invalid_setting"))
        code, lines, _ = self.run_driver(pf.Scenario(self.tmp, lines=exit_lines(1)), fault="crash-after-first")
        self.assertEqual((code, lines[-1]["code"]), (2, "invalid_setting"))

    def test_the_exception_populate_and_verify_volume_stop_at_the_refusal(self):
        for cmd in ("verify-volume",):
            with self.subTest(cmd=cmd):
                sc = pf.Scenario(self.tmp, script=[(5, "workers", [("w1", "RUNNING", "CA-MTL-1")])],
                                 lines=exit_lines(1))
                code, lines, _ = self.run_driver(sc, cmd=cmd)
                res = lines[-1]
                self.assertEqual(code, 6)
                self.assertIn("refused by its data center", res["violation"])
                self.assertLessEqual(max(sc.url_requests or [0]), 60)                 # within one reading of the log
        sc = pf.Scenario(self.tmp, script=[(5, "workers", [("w1", "RUNNING", "CA-MTL-1")])], lines=exit_lines(1))
        sc.ledger_extra = True
        d = pf.driver(sc, cmd="populate")
        rows = sc.ledger().read_text()
        row = json.loads(rows)
        row.update(allow_download=True, levers="compile-cache-populate")
        sc.ledger().write_text(json.dumps(row) + "\n")
        (Path(self.tmp) / "spend.jsonl").write_text(json.dumps(row) + "\n")
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = d.populate()
        res = [json.loads(x) for x in buf.getvalue().splitlines() if x.startswith("{")][-1]
        self.assertEqual((code, res["outcome"]), (6, "negative"))
        self.assertIn("refused by its data center", res["violation"])


if __name__ == "__main__":
    unittest.main()
