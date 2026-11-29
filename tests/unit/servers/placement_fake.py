"""Support of the tests of P2g (MFL056, App. C.7): a scenario on a fake clock, with a RunPod whose `workers.max` and
workers follow a script, the log of the session written as the clock passes the times of its lines, the requests to
the URL of the endpoint and the PATCHes counted with their time. No network: `httpx.MockTransport`."""
import json
from datetime import datetime, timezone
import os
from pathlib import Path
import sys

import httpx

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests" / "unit" / "gpu"))
import runpod_global_fake as rf  # noqa: E402

T_ARM = 1_800_000_000.0
RATE = "0.0002090948"


def log_line(t, worker, source, line, ts=""):
    stamp = datetime.fromtimestamp(T_ARM + t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    text = line if isinstance(line, str) else json.dumps(line, sort_keys=True)
    return "%s\t+%.1f\t%s\t%s\t%s\t%s\n" % (stamp, t, worker, source, ts, text)


def listing(t, worker, status, dc="CA-MTL-1"):
    """A line of the follower: the worker as listed (the source `session`)."""
    return (t, worker, "session", {"event": "worker", "status": status, "gpu": "NVIDIA RTX A5000", "data_center": dc,
                                   "running": [worker] if status == "RUNNING" else []})


def start_lines(t, worker, how="create", behaviour="exit", exit_after=30, dc="CA-MTL-1", stop=False):
    """The lines of one start of the refused module: a system line, the gate, and with `exit` its exit 30 s later."""
    sysline = ("create container vllm/vllm-openai@sha256:" + "f" * 64 if how == "create"
               else "start container for vllm/vllm-openai@sha256:%s: begin" % ("f" * 64))
    out = [(t, worker, "system", sysline),
           (t + 3, worker, "container", {"event": "mdf_placement", "data_center": dc, "admitted": False,
                                         "admitted_count": 4, "runpod_variables": ["RUNPOD_DC_ID", "RUNPOD_POD_ID"]}),
           (t + 3, worker, "container", {"event": "mdf_placement_refused", "code": "mdf_refused_by_fault",
                                         "data_center": dc, "behaviour": behaviour})]
    if behaviour == "exit" and exit_after is not None:
        out.append((t + 3 + exit_after, worker, "container", {"event": "mdf_placement_exit", "code": 1,
                                                               "after_s": exit_after}))
    if stop:
        out.append((t + 4 + (exit_after or 0), worker, "system", "stop container " + "c" * 64))
    return out


def entries(lines):
    """The parsed entries of `lines` ((t, worker, source, line) tuples), as `worker_logs.parse` gives them."""
    from markdown_for_llms.gpu import worker_logs as wl
    return [wl.parse(log_line(*x).rstrip("\n")) for x in sorted(lines, key=lambda x: x[0])]


class Clock:
    def __init__(self, scenario):
        self.now, self.scenario = T_ARM + 1.0, scenario

    def __call__(self):
        return self.now

    def sleep(self, s):
        self.now += max(0.0, s) if s else 0.01
        self.scenario.advance(self.now - T_ARM)


class Scenario(rf.FakeGlobal):
    """`script`: (since_arm, what, value) with what "max" (RunPod sets workers.max), "workers" (the list from then on:
    [(id, status, dc)]), "summary_unhealthy" (that count in the summary for one reading), "fail" (the next reading of
    the workers fails), "hook" (a callable run then). `lines`: the lines of the log, (since_arm, worker, source, line)."""

    def __init__(self, tmp, script=(), lines=(), armed_max=1, fault="placement-refused-exit"):
        super().__init__()
        self.tmp = Path(tmp)
        self.script, self.lines = sorted(script, key=lambda x: x[0]), sorted(lines, key=lambda x: x[0])
        self.ep["workers"] = dict(self.ep["workers"], max=armed_max)
        self.clock = Clock(self)
        self.log = self.tmp / "worker-log.partial"
        self.log.write_text("")
        self.url_requests, self.patches, self.done_lines, self.done_script = [], [], 0, 0
        self.fail_next, self.summary_unhealthy = 0, 0
        self.listed = []
        self.fault = fault
        self.ready_at = None                    # since the arm: /v1/models answers 200 with the model from then on
        self.advance(1.0)

    def advance(self, t):
        while self.done_script < len(self.script) and self.script[self.done_script][0] <= t:
            _, what, value = self.script[self.done_script]
            self.done_script += 1
            if what == "max":
                self.ep["workers"] = dict(self.ep["workers"], max=value)
            elif what == "workers":
                self.listed = [{"id": w, "status": st, "dataCenterId": dc, "gpuCount": 1, "isStale": False,
                                "gpuTypeId": "NVIDIA RTX A5000", "version": 2} for w, st, dc in value]
            elif what == "summary_unhealthy":
                self.summary_unhealthy = value
            elif what == "fail":
                self.fail_next = value
            elif what == "hook":
                value()
        with open(self.log, "a") as fh:
            while self.done_lines < len(self.lines) and self.lines[self.done_lines][0] <= t:
                fh.write(log_line(*self.lines[self.done_lines]))
                self.done_lines += 1

    def __call__(self, request):
        host = request.url.host
        if host.endswith(".api.runpod.ai"):
            self.url_requests.append(round(self.clock.now - T_ARM, 1))
            if self.ready_at is not None and self.clock.now - T_ARM >= self.ready_at:
                return httpx.Response(200, json={"data": [{"id": "datalab-to/surya-ocr-2.5"}]},
                                      headers={"X-MDF-Proxy": "forwarded"})
            return httpx.Response(400, json={"error": "no workers available"})
        path = request.url.path.split("/v2", 1)[1]
        if request.method == "PATCH":
            self.patches.append(round(self.clock.now - T_ARM, 1))
        if path.endswith("/workers"):
            if self.fail_next:
                self.fail_next -= 1
                return httpx.Response(500, json={})
            summary = {k: sum(1 for w in self.listed if w["status"] == k.upper())
                       for k in ("running", "idle", "initializing", "throttled", "unhealthy")}
            summary["unhealthy"] += self.summary_unhealthy
            self.summary_unhealthy = 0
            summary["total"] = len(self.listed)
            return httpx.Response(200, json={"workers": self.listed, "summary": summary, "endpointVersion": 2})
        return super().__call__(request)

    def ledger(self, until_s=2420, fault=None, tail=30, **extra):
        path = self.tmp / "spend.jsonl"
        row = {"kind": "arm", "provider": "runpod", "arm_id": "a1", "endpoint": self.ep["name"],
               "url": "https://ep1.api.runpod.ai", "a_cents": "55.00", "until": T_ARM + until_s,
               "spend_cap_cents": "200.00", "rate": RATE, "t_arm": T_ARM, "fault": fault or self.fault,
               "at": "2026-11-28T10:00:00Z", "window_s": until_s, "z_s": 120, "tail_s": tail, "allow_download": False,
               "preset": "runpod-serverless-global"}
        row.update(extra)
        path.write_text(json.dumps(row) + "\n")
        return path


def env_file(tmp):
    path = Path(tmp) / "keys.env"
    path.write_text("RUNPOD_API_KEY=%s\n" % rf.KEY)
    os.chmod(path, 0o600)
    return path


def volume_lines(t, worker="w1", dc="CA-MTL-1", caches=(), corrupt=False, extraneous=0):
    """The lines of an admitted start without a download: the gate, the GPU, the volume verified and copied."""
    from markdown_for_llms.gpu import providers as pv
    sha = pv.weights_sha256()
    out = [(t, worker, "system", "create container vllm/vllm-openai@sha256:" + "f" * 64),
           (t + 2, worker, "container", {"event": "mdf_placement", "data_center": dc, "admitted": True,
                                         "admitted_count": 4, "runpod_variables": ["RUNPOD_DC_ID"]}),
           (t + 2, worker, "container", {"event": "mdf_gpu", "names": ["NVIDIA RTX A5000"]}),
           (t + 3, worker, "container", {"event": "mdf_volume", "phase": "mount", "exists": True}),
           (t + 3, worker, "container", {"event": "mdf_volume", "phase": "sentinel", "state": "ok"}),
           (t + 4, worker, "container", {"event": "mdf_volume", "phase": "tree", "files": 10, "bytes": 1,
                                         "inventory_sha256": "e" * 64, "extraneous": extraneous})]
    if corrupt:
        out.append((t + 30, worker, "container", {"event": "mdf_inert", "code": "mdf_volume_corrupt"}))
        return out
    out.append((t + 40, worker, "container", {"event": "mdf_volume", "phase": "verify", "ok": True,
                                              "manifest_sha256": sha, "files": 9, "bytes": 1, "seconds": 36.0}))
    for c in caches:
        out.append((t + 45, worker, "container", {"event": "mdf_volume", "phase": "cache", "ok": True, "use": True,
                                                  "sha256": c, "bytes": 10, "seconds": 1.0}))
    return out


def driver(scenario, cmd="probe-placement", extra=(), until_s=2420, fault=None, arm=True, **row):
    """A Driver of `runpod_endpoint.py` on the scenario, inside a fake session (its arm row and its log)."""
    from markdown_for_llms.gpu import runpod_endpoint as rpe
    from markdown_for_llms.gpu import worker_logs as wl
    from markdown_for_llms.bench import serverspend
    env = env_file(scenario.tmp)
    ledger = scenario.ledger(until_s, fault, **row) if arm else scenario.tmp / "none.jsonl"
    a = rpe.parser().parse_args(["--env-file", str(env), cmd, "--name", scenario.ep["name"], "--preset",
                                 "runpod-serverless-global", "--spend-ledger", str(ledger), "--receipts-dir",
                                 str(scenario.tmp / "volumes")] + list(extra))
    environ = {wl.LOG_ENV: str(scenario.log), serverspend.SESSION_ENV: "a1"}
    return rpe.Driver(a, clock=scenario.clock, sleep=scenario.clock.sleep, transport=httpx.MockTransport(scenario),
                      environ=environ)
