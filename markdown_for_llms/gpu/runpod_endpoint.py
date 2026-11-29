#!/usr/bin/env python3
"""RunPod endpoints of the marker-server route (MFL033; plan r2 §5.2, r3 §5.2, r4 §5.4, App. D and G).

    runpod_endpoint.py --env-file F catalog
    runpod_endpoint.py --env-file F create --name N --data-center DC [--dry-run]
    runpod_endpoint.py --env-file F align --name N
    runpod_endpoint.py --env-file F verify-pins --name N
    runpod_endpoint.py --env-file F {populate,probe-negative,probe-valid} --name N      (inside session.py)
    runpod_endpoint.py --env-file F fault-test --name N --phase {A,B,D,A-FB} [--observe-seconds S]  (inside session.py)
    runpod_endpoint.py --env-file F concurrency --name N --input PNG [--n 32] [--warmup 1] [--abandon 1]
                       [--probe-while-busy]                                             (inside session.py)
    runpod_endpoint.py --env-file F observe --name N --closed-utc-hours H (--read-only | --spend-ledger L
                       --spend-cap-usd C --cap-usd X)
    runpod_endpoint.py --env-file F fault-e --name N --input FILE --spend-ledger L --spend-cap-usd C --cap-usd X
    runpod_endpoint.py --env-file F read-history --name N --since ISO
    runpod_endpoint.py --env-file F releases --name N
    runpod_endpoint.py --env-file F delete --name N

MFL056 (plan r3.2 §3-§7, App. C, H.3), the RunPod presets on a global volume; `--preset NAME` (a preset of
`gpu/data/presets.json`, `designed` ones included: their first live run passes from here):

    runpod_endpoint.py --env-file F catalog --clouds
    runpod_endpoint.py --env-file F create --preset P --name BASE [--dry-run]       (BASE-<6 hex>, new at every creation)
    runpod_endpoint.py --env-file F {align,verify-pins} --name N [--preset P]
    runpod_endpoint.py --env-file F populate --name N --preset P [--interrupt-after-bytes B]   (inside session.py)
    runpod_endpoint.py --env-file F verify-volume --name N --preset P --receipts-dir D          (inside session.py)
    runpod_endpoint.py --env-file F probe-placement --name N --preset P                         (inside session.py)
    runpod_endpoint.py --env-file F delete-volume --preset P --confirm VOLUME --receipts-dir D
    runpod_endpoint.py --env-file F billing --since ISO --until ISO [--endpoint N ...]

`populate` on a global volume does not stop at the first 200 of `/v1/models`: it asks `/v1/models` every 15 s and
reads the log of the session until the `mdf_volume` line of the cache copied to the volume (`phase` `cache`), or a
negative outcome, within 900 s of readiness and 60 s before the end of the window. `verify-volume` is a cold start
without a download: it writes the receipt that lets the product arm for a conversion, only after the lines `verify`
and `tree` of an admitted worker and readiness. Both stop at the first `mdf_placement_refused` of the log;
`probe-placement` does not (App. C.7): it is the client that dies of P2g, and judges the refused branch by the starts
of the module (`placement_starts`), the readings every 10 s with `no_unhealthy` and the zero of `workers.max` that
RunPod sets by itself (`PlacementJudge`); a gap of the follower in the log (a failed reading of the logs or of the
workers) makes it undetermined, never positive.

REST v2 only (https://api.runpod.io/v2), GraphQL only for the balance; the key (`RUNPOD_API_KEY`)
comes from the env file and goes only into the Authorization header. Secure Cloud: the REST v2 has
no cloud field for serverless endpoints (plan r1 point 2); the endpoint is limited to the data
center of its network volume (`dataCenterIds`), as approved on 17/11. Every reading saves the
whole summary. Exit 0: done or passed; 4: a provider error; 6: a criterion violated (stop for
Davide: the caller disarms; since c7.20 a guarantee broken, and a worker on a disarmed endpoint is
disarmed again, never deleted); 8 (c7.20): inconclusive, the fault of the phase not exercised.

`align` brings a disarmed, idle endpoint to the pins of `create` that can change in place: the CUDA
floor, the `workers` block at max 0, the base env with the current watchdog (c7.4). `populate`
waits for readiness up to 1800 s from the arm when the session armed with `--allow-download`
(else 960 s), reads the endpoint every 30 s (`total > 1`, a worker outside the data center) and the
worker log of the session (`SESSION_WORKER_LOG`) for the fast stop of `worker_logs.StartRules`.
Every other readiness wait (`probe-valid`, phases A and B, `hold`) reads the same log until
readiness and gives the readiness from the arm too (c7.5, prompt N4d §5.3 and §5.5); since c7.7
(prompt N4f §3.4) it also reads the workers every 30 s, with GETs of 30 s, and stops at once on
`total > 1`, a worker unhealthy, replaced or outside the data center; `probe-valid` keeps reading
them for 30 s after the chat.
`probe-negative` (c7.6, prompt N4e §4.1): the arm alone starts a worker on a load-balanced
endpoint (seen on 19/11), so it passes with 401 of the edge for both probes, no request answered
by the proxy in the worker log, and at most one worker in the data center; the session checks the
zero after the disarm. Every reading of workers in `populate`, `probe-negative` and phases A and B
holds the data center of the endpoint (N4b §2).
Since c7.13 every readiness wait, the populate's included, stops at the first refusal of the edge
(401, 403 or 404 without `X-MDF-Proxy`), each attempt is a line (`ready_try`) as soon as it
happens, and SIGINT or SIGTERM print the result so far (`stopped_by`, `partial`) before the exit 130.

Since c7.19 (prompt N4s §4.1, road S1 of Davide, 20/11) the drivers that reach readiness
(`probe-valid`, phases A and B, `hold`) admit RunPod's extra workers: on 19/11 a second worker was
listed next to the one that ran, `INITIALIZING`, never `RUNNING`, never billed. Only the workers
RUNNING count (`drivers.Watch` with `extra_ok`), and the workers of the log of the session
(`worker_logs.Workers`, listed every 10 s) are judged at every check, as on Modal since c7.17:
- two workers RUNNING at once: always a violation;
- a worker never RUNNING besides the one that runs: an extra worker, declared at once
  (`extra_worker`) and in the result, admitted only `INITIALIZING`, `IDLE` or `THROTTLED`;
- a worker RUNNING after another one, judged once by the moment it was first RUNNING: before
  readiness rule (a) of Davide (the one before had no answer of vLLM and no inference line:
  `replacement`, a fact); after the crash of phase B a restart that the phase observes
  (`restart_after_fault`); after the hang of phase A a restart after the hang; otherwise a
  replacement after readiness. Both violations.
`populate` and `probe-negative` keep their criteria (`total > 1`); phase D and `observe` work on a
disarmed endpoint, where every worker is a violation.

Since c7.20 (prompt of the closure of N4 on RunPod: Davide, 20/11 19:44 and 19:54) phases A, B, D and E
fail only on a guarantee (`drivers` module docstring), exit 6 with `guarantee`:
- G1: two workers RUNNING at once; in A, no zero Z1 within A_ZERO_S of the hang (no worker RUNNING,
  and the container of each worker that ran stopped: a "stop container" line in the log of the
  session, a GONE, or no longer listed; the workers left IDLE, THROTTLED or INITIALIZING without a
  container are no obstacle); in B, no zero Z1 by the end of the observation; a worker RUNNING after
  the zero (in the readings or in the log); a worker on a disarmed endpoint (D, `observe`); no zero
  after the disarm of E;
- G2: a request sent without an outcome (the open and the abandoned requests of A, the three of B, the
  request of D); in E, `session.py run` or `mdf convert` that does not refuse with `session_orphaned`.
Everything else is a fact, a `fact` line at once and in the result (`facts`): an extra worker in any
state, a worker unhealthy or outside the data center, more workers listed than 1 + 2, a replacement
before readiness (rule (a), or outside it) or after it, a restart after the fault before the zero, an
open request that is not 503 `mdf_tripped`, the 500 after the crash of B, a failed reading, the wrapped
command of E alive after the SIGKILL (then killed). A phase whose fault could not be exercised (no
readiness, the first request failed, the session of E ended before its request) is inconclusive,
exit 8. A worker on a disarmed endpoint no longer deletes it (deleting is irreversible: Davide's
decision); the driver disarms again and stops.

MFL045 c3 (plan r2 §6, A6, A7, A13; prescription P-6), FlashBoot. `align` puts `flashboot` back to OFF, its value
at rest, and `verify-pins` wants it OFF (an alignable pin). With the lever `flashboot` in the arm row, the zero Z1
also admits the worker that ran listed IDLE or THROTTLED in the current reading and not RUNNING in the log (the
fact `paused_listed`: FlashBoot froze it; the bill at closed hours corroborates it). `fault-test --phase A-FB` (only
with the lever) is phase A, then: Z1 and 60 s; a declared window (`drivers.Watch.open_window`: a final reading, the
interval of quiet closed); a request that must get 503 `mdf_inert` from the proxy (the resume of the same
container; any other outcome, declared, is the fact `resume_missed` and `resumed_inert` false, never a violation);
the second zero within A_ZERO_S of its answer (READY_WITHIN_S + A_ZERO_S after a missed resume); 60 s without a
worker RUNNING. A worker RUNNING in a closed interval of quiet (read late in the log too) or in the open one, and
two RUNNING at once, break G1. `releases` reads `/v2/serverless/{id}/releases` (the history of the configuration).

`concurrency` (MFL033 N5b, prompt §4.4) is the driver of Modal (`modal_tasks.Tasks.concurrency`, c7.16)
on RunPod: readiness with the workers and the log as `probe-valid`, `--warmup` pages one after the other,
the `--abandon` pages first (their client gives up after ABANDON_AFTER_S while vLLM runs them), then `--n`
pages at once with `/metrics` read every half second in a thread of its own (`drivers.Sampler`, N6: the
loop that waited for each probe first missed the peak) and `/v1/models` with `--probe-while-busy`, then
the workers and `/metrics` for AFTER_LOAD_WATCH_S. The criteria of App. D (r3 §5.3: at least 24 running,
every page 200, the load within 4 times the warm page, every probe 200, the abandoned pages abandoned)
are a measure, in `criteria` and `measure_pass`; it fails only on a guarantee (G1 in the readings and
the log, G2: a page without an outcome), exit 6, and is inconclusive without readiness, exit 8.
"""
import argparse
from datetime import datetime, timezone
from decimal import Decimal
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drivers as dv  # noqa: E402
import providers as pv  # noqa: E402
import worker_logs as wl  # noqa: E402

from markdown_for_llms.bench import serverspend, spend  # noqa: E402
from markdown_for_llms.gpu import presets as gp  # noqa: E402

READY_WITHIN_S = 960            # W1 900 s plus the margin of RUNPOD_INIT_TIMEOUT
READY_POPULATE_S = 1800         # the populate with the download: readiness from the arm (prompt N4c §3)
POPULATE_GET_S = 30             # each readiness GET of the populate: the log checked at least that often
POPULATE_READ_EVERY_S = 30
READY_GET_S = 30                # each readiness GET of the other waits: the log and the workers as often (c7.7)
READY_READ_EVERY_S = 30         # a reading of the workers in every readiness wait (prompt N4f §3.4)
AFTER_READY_WATCH_S = 30        # probe-valid reads the workers so long after the chat (19/11: +1.3 s)
A_ZERO_S = 215                  # phase A: zero within 215 s of the hang, plus a reading (r4 §5.4)
D_SECONDS = 120
UNKNOWN_S = 15.0                # c7.19: a worker RUNNING in the readings, not in the log of the session after so long
REPLACEMENTS = ("a", "outside_a", "after_readiness")   # c7.20: the kinds of replacement, all facts
HOLD_STEP_S = 5.0               # c7.19: phase B judges the log so often while its requests are held
# MFL045 c3, A-FB: the second zero read from so long after the answer of the resume (two listings of the follower,
# so that RunPod lists the worker that answered); after a missed resume a worker INITIALIZING is not the zero
RESUME_SETTLE_S = 2 * wl.LIST_EVERY_S
# concurrency (MFL033 N5b), the values of modal_tasks.py (c7.16)
PAGE_TIMEOUT_S = 150.0          # one page: the `read_timeout` of RunPod's endpoints is 300 s, vLLM answers in seconds
ABANDON_AFTER_S = 5.0
ABANDON_RUNNING_S = 4.0
ABANDON_POLL_S = 0.5
AFTER_LOAD_WATCH_S = 30
AFTER_LOAD_EVERY_S = 10
RUNNING_MIN = 24                # App. D, r3 §5.3: vllm:num_requests_running at least so many during the load
# MFL056 (App. C.5, C.7): the cache of the populate, the verification, the refused branch at a dead client
CACHE_WAIT_S = 900              # the line of the cache within so long of readiness
CACHE_GET_S = 15                # a GET of /v1/models so often while waiting: the idle timeout of 60 s never comes
CACHE_END_MARGIN_S = 60         # and 60 s before the end of the window
PLACEMENT_FAULTS = ("placement-refused-exit", "placement-refused-stay")
MAX_STARTS = {"exit": 5, "stay": 1}
MAX_LIFE_S = 990                # the life of a worker of the module: W1 plus the idle and its tail (C.6)
QUIET_S = 600
PROBE_READ_S = 10
PROBE_GET_S = 15
REFUSAL_WITHIN_S = 900
SUFFIX_BYTES = 3                # D7: BASE-<6 hex digits>
SYSTEM_OPEN = re.compile(r"^(create container|start container)\b")
SYSTEM_CLOSE = re.compile(r"^(stop container|remove container)\b")
INERT_VOLUME = ("mdf_volume_missing", "mdf_volume_unverified", "mdf_volume_corrupt", "mdf_volume_write_failed",
                "mdf_download_failed")


def out(obj):
    pv.emit(obj)


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Driver:
    def __init__(self, a, rp=None, clock=time.time, sleep=time.sleep, transport=None, environ=None):
        self.a, self.clock, self.sleep = a, clock, sleep
        self.environ = os.environ if environ is None else environ
        self.key = pv.read_key(a.env_file, "RUNPOD_API_KEY")
        self.preset = preset_of(getattr(a, "preset", None))           # MFL056: None without --preset, as today
        self.rp = rp or pv.RunPod(self.key, getattr(a, "name", None), transport=transport, clock=clock, sleep=sleep,
                                  preset=self.preset)
        self.transport = transport
        self.live = dv.Live()                   # the result so far, printed on a signal (c7.13)
        # c7.19: the workers of the log of the session, rule (a) and the extra workers
        self.log_path = self.environ.get(wl.LOG_ENV)
        self.workers_log = wl.Workers() if self.log_path else None
        self._t_arm = None
        self.t_ready = None                     # when the driver saw readiness (clock)
        self.fault = None                       # ("A" | "B", clock): from then on the phase judges new workers
        self.judged = {}                        # (old, new) -> "a" (rule (a)) or "restart" (after the crash of B)
        self.outside = {}                       # c7.20: (old, new) -> why a replacement is outside rule (a)
        self.extras = []                        # the extra workers declared from the log
        self.facts, self._fact_keys = [], set()  # c7.20: what stops nothing, in the order it came
        arm = self.arm_row()                    # MFL045 c3: the lever flashboot of the arm
        self.flashboot = arm is not None and "flashboot" in str(arm.get("levers") or "").split(",")
        if self.workers_log is not None:
            self.live.extra["workers_log"] = self.workers_out

    def inference(self):
        self.live.inf = dv.Inference(self.rp.url, {"Authorization": "Bearer " + self.key.reveal()},
                                     transport=self.transport, clock=self.clock, sleep=self.sleep, log=out)
        return self.live.inf

    # --- read-only ----------------------------------------------------------------------------
    def catalog(self):
        if getattr(self.a, "clouds", False):
            return self.catalog_clouds()
        dcs = self.rp.call("GET", "/catalog/datacenters").get("dataCenters") or []
        gpus = self.rp.call("GET", "/catalog/gpus").get("gpus") or []
        pool = [g for g in gpus if g.get("pool") == pv.POOL]
        out({"pool": pv.POOL, "gpus": [{k: g.get(k) for k in ("id", "memory", "secure", "price", "dataCenters")}
                                       for g in pool],
             "data_centers": [{k: d.get(k) for k in ("id", "region", "networkVolumeTypes", "compliance")}
                              for d in dcs if d.get("networkVolumeTypes")],
             "balance_usd": self.rp.balance()})
        return 0

    def pool_price(self):
        gpus = [g for g in self.rp.call("GET", "/catalog/gpus").get("gpus") or [] if g.get("pool") == pv.POOL]
        prices = [Decimal(str((g.get("price") or {}).get("serverless"))) for g in gpus
                  if (g.get("price") or {}).get("serverless") is not None]
        return gpus, (max(prices) if prices else None)

    def verify(self):
        """The pins of `providers.pin_checks`, the same function as every arm (MFL033 S-B2); `outside_align`
        names those that only a new endpoint can fix."""
        ep = self.rp.endpoint(refresh=True)
        checks, facts = self.rp.pins(ep)
        gpus, price = self.pool_price()
        report = {"endpoint": ep.get("id"), "url": self.rp.url, "checks": checks,
                  "outside_align": pv.invariant_failures(checks), "gpu": ep.get("gpu"),
                  "data_centers": ep.get("dataCenterIds"), "pool_price_raw": str(price),
                  "env_bytes": len(json.dumps(ep.get("env") or {})), "balance_usd": self.rp.balance()}
        out(report)
        return 0 if all(checks.values()) else 6

    # --- create and delete ----------------------------------------------------------------------
    def create(self):
        a = self.a
        if self.preset is not None:
            return self.create_preset()
        if not a.data_center:
            out({"code": "invalid_setting", "detail": "create: --data-center, or --preset"})
            return 2
        if self.rp.exists(a.name):
            out({"create": a.name, "exists": True})
            return 0
        vols = [v for v in self.rp.volumes() if v.get("name") == pv.VOLUME]
        if len(vols) > 1:
            raise pv.ProviderError("two volumes named " + pv.VOLUME)
        if vols and vols[0].get("dataCenter") != a.data_center:
            raise pv.ProviderError("the volume %s is in %s, not %s" % (pv.VOLUME, vols[0].get("dataCenter"), a.data_center))
        vol_body = {"name": pv.VOLUME, "size": pv.VOLUME_GB, "dataCenter": a.data_center}
        if a.dry_run:
            out({"dry_run": True, "volume": vols[0] if vols else vol_body,
                 "endpoint": dict(pv.create_body(a.name, "<volume>", a.data_center), env="<base env>")})
            return 0
        vol = vols[0] if vols else self.rp.call("POST", "/network-volumes", body=vol_body)
        ep = self.rp.call("POST", "/serverless", body=pv.create_body(a.name, vol["id"], a.data_center))
        out({"create": a.name, "endpoint": ep.get("id"), "volume": vol.get("id"), "data_center": a.data_center,
             "workers": ep.get("workers")})
        return 0

    def align(self):
        """A disarmed, idle endpoint to the pins that change in place (no worker can start: max 0)."""
        s = self.rp.state()
        if s["armed"] or s["busy"]:
            raise pv.ProviderError("align: %s is armed or busy" % self.a.name)
        ep = self.rp.endpoint(refresh=True)
        # MFL056 (CARBON-R3-C2): the invariant pins of the profile asked (the preset, else that of MFL033), before any
        # PATCH: an endpoint of another profile is never touched
        failed = pv.invariant_failures(self.rp.pins(ep)[0])
        if failed:
            out({"align": self.a.name, "refused": failed, "patched": [], "ok": False,
                 "detail": "outside the invariant pins of its profile: align cannot change them"})
            return 6
        base = pv.global_env(self.preset) if pv.is_global(self.preset) else pv.base_env()
        body = {}
        if not pv.gpu_ok(ep.get("gpu")):
            body["gpu"] = {"minCudaVersion": pv.CUDA_MIN}
        if ep.get("workers") != pv.workers_block(0):
            body["workers"] = pv.workers_block(0)
        if ep.get("env") != base:
            body["env"] = base
        if ep.get("flashboot") != "OFF":                  # MFL045 c3: its value at rest (A7)
            body["flashboot"] = "OFF"
        if body:
            self.rp.patch(body)
        ep = self.rp.endpoint(refresh=True)
        ok = (pv.gpu_ok(ep.get("gpu")) and ep.get("workers") == pv.workers_block(0) and ep.get("env") == base
              and ep.get("flashboot") == "OFF")
        out({"align": self.a.name, "patched": sorted(body), "gpu": ep.get("gpu"), "workers": ep.get("workers"),
             "flashboot": ep.get("flashboot"), "env_bytes": len(json.dumps(ep.get("env") or {})), "ok": ok})
        return 0 if ok else 6

    def delete(self):
        """The endpoint and, since MFL023 B7 (MFL049 (e)), its template: an endpoint created again with the same name
        was refused (HTTP 400) for hours while the template of the old one lived. By the public documentation of the
        REST v2 (read on 24/11/2026, MFL023 B10), the delete of a serverless endpoint removes its associated template
        too, and the reading of an endpoint does not expose `templateId`: the template is deleted apart only when the
        reading gives that field, which the live service was never seen to give. A template that this key may not
        delete (403) is a declared outcome (`template: forbidden`, exit 0): the endpoint is gone; another failure of
        the template is exit 4, with its closed fields."""
        s = self.rp.state()
        if s["armed"]:
            self.rp.disarm()
        ep = self.rp.endpoint()
        template = ep.get("templateId")
        self.rp.call("DELETE", "/serverless/" + ep["id"])
        # MFL056 (MFL050 h): an endpoint that `create` made is born from the image: no template of ours to look for,
        # never a list of the templates, never a volume
        result, code = {"delete": self.a.name, "state_before": s, "template": None,
                        "origin": "template" if template else "image"}, 0
        if template:
            try:
                self.rp.call("DELETE", "/templates/" + template)
                result["template"] = "deleted"
            except pv.ProviderError as exc:
                result["template"] = "forbidden" if exc.http == 403 else dict({"outcome": "failed"}, **pv.closed(exc))
                code = 0 if exc.http == 403 else 4
        out(result)
        return code

    # --- inside a session -----------------------------------------------------------------------
    def arm_row(self):
        """The `arm` row of the session that runs this driver (MDF_SESSION_ARM in its ledger)."""
        arm_id = self.environ.get(serverspend.SESSION_ENV)
        ledger = getattr(self.a, "spend_ledger", None)    # `hold` has none (fault-e passes its own argv)
        if not arm_id or not ledger:
            return None
        rows = [r for r in spend.read_only(ledger) if r.get("kind") == "arm" and r.get("arm_id") == arm_id]
        return rows[-1] if rows else None

    def ready(self, inf, w=None):
        """Readiness within READY_WITHIN_S of the driver, with GETs of READY_GET_S. Before each GET,
        until readiness, the fast stop: the worker log of the session (an error of vLLM, a trip, the
        inert mode, an error of the proxy: prompt N4d §5.5) and, every READY_READ_EVERY_S, the workers
        of the endpoint on `w` (the caller's, so its later readings see the same workers): `total > 1`,
        a worker unhealthy, replaced or outside the data center (prompt N4f §3.4, c7.7); a failed
        reading is not a criterion. The readiness from the arm too (N4d §5.3)."""
        path = self.environ.get(wl.LOG_ENV)
        rules = wl.StartRules() if path else None
        w = self.watch(s1=True) if w is None else w
        last, read_errors, broken = [None], [], {}

        def check():
            if rules is not None:
                reason = rules.feed(path)
                if reason:
                    return reason
            if last[0] is None or self.clock() - last[0] >= READY_READ_EVERY_S:
                last[0] = self.clock()
                try:
                    w.read(no_unhealthy=True, no_restart=True)
                except pv.ProviderError as exc:
                    read_errors.append(pv.closed(exc))
                except dv.Violation as exc:
                    broken["guarantee"] = exc.guarantee
                    return str(exc)
            if w.extra_ok:
                try:
                    self.log_check()                     # every check, not only with the readings (c7.19)
                except dv.Violation as exc:
                    broken["guarantee"] = exc.guarantee
                    return str(exc)
            return None

        r = inf.ready(READY_WITHIN_S, check=check, timeout=READY_GET_S)
        if not r["ready"] and broken.get("guarantee"):
            r["guarantee"] = broken["guarantee"]         # c7.20: the stop broke a guarantee
        if r["ready"]:
            self.t_ready = self.clock()
            if w.extra_ok:
                try:
                    self.log_check()                     # the workers up to readiness, judged once more
                except dv.Violation as exc:
                    r.update(ready=False, stopped=str(exc), guarantee=exc.guarantee)
        arm = self.arm_row()
        if arm is not None:
            r["since_arm_s"] = round(self.clock() - float(arm["t_arm"]), 1)
        if rules is not None:
            r["proxy_events"] = rules.events
        r.update(readings=len(w.readings), workers=list(w.ids), read_errors=read_errors)
        if w.extra_ok:
            r["served"] = self.served()
            r.update(self.workers_out())
        return r

    def populate(self):
        if pv.is_global(self.preset):
            return self.populate_global()
        arm = self.arm_row()
        if arm is None:
            out({"code": "invalid_setting", "detail": "populate runs inside session.py run (no arm row)"})
            return 2
        download = bool(arm.get("allow_download"))
        start = self.clock()
        deadline = float(arm["t_arm"]) + READY_POPULATE_S if download else start + READY_WITHIN_S
        rules = wl.StartRules()
        log_path = self.environ.get(wl.LOG_ENV)
        inf = self.inference()
        w = self.watch()
        res = self.live.res = {"populate": self.a.name, "allow_download": download,
                               "deadline_from_arm_s": round(deadline - float(arm["t_arm"]), 1), "worker_log": bool(log_path)}
        tries, last_read, ok, read_errors = inf.start_wait(), None, False, []
        try:
            while True:
                if rules is not None and log_path:
                    reason = rules.feed(log_path)
                    if reason:
                        raise dv.Violation(reason)
                if last_read is None or self.clock() - last_read >= POPULATE_READ_EVERY_S:
                    last_read = self.clock()
                    try:
                        w.read()
                    except pv.ProviderError as exc:        # a failed reading is not a criterion
                        read_errors.append(pv.closed(exc))
                left = deadline - self.clock()
                if left <= 0:
                    raise dv.Violation("not ready within %d s of the arm" % round(deadline - float(arm["t_arm"])))
                r = inf.attempt(timeout=min(POPULATE_GET_S, left) if download else min(150.0, left))
                if r.get("edge"):                          # a refusal of the edge: no retry passes it (c7.13)
                    res["edge"] = r["edge"]
                    raise dv.Violation("refused at the edge: HTTP %d" % r["status"])
                body = r.get("body")
                ids = [m.get("id") for m in body.get("data", [])] if isinstance(body, dict) else []
                if r.get("status") == 200 and dv.MODEL in ids:
                    res["ready"] = {"ready": True, "since_arm_s": round(self.clock() - float(arm["t_arm"]), 1),
                                    "since_driver_s": round(self.clock() - start, 1), "proxy": r.get("proxy")}
                    ok = True
                    break
                self.sleep(5)
        except dv.Violation as exc:
            res["violation"] = str(exc)
            res["ready"] = {"ready": False, "since_arm_s": round(self.clock() - float(arm["t_arm"]), 1)}
        res.update(tries=len(tries), last=tries[-3:], readings=len(w.readings), last_reading=w.readings[-1:],
                   read_errors=read_errors)
        if rules is not None:
            res["proxy_events"] = rules.events
        out(res)
        return 0 if ok else 6

    def watch(self, s1=False):
        """The readings of a driver; a worker outside the data center of the endpoint is a criterion
        violated (N4b §2). With `s1` (c7.19) the extra workers are admitted and the log judged; since
        c7.20 the criteria that break no guarantee are facts, and a failed reading is one too."""
        ep = self.rp.endpoint()
        dcs = ep.get("dataCenterIds")
        if pv.is_global(self.preset):                       # MFL056: the data centers admitted by the arm
            dcs = [x for x in str((ep.get("env") or {}).get("MDF_DATA_CENTERS") or "").split(",") if x] or dcs
        if s1:
            self.live.watch = dv.Watch(self.rp, self.clock, self.sleep, data_centers=dcs, extra_ok=True,
                                       judge=self.judge_reading, after_read=self.log_check, on_fact=self.fact_row,
                                       tolerate=(pv.ProviderError,), describe=pv.closed)
        else:
            self.live.watch = dv.Watch(self.rp, self.clock, self.sleep, data_centers=dcs)
        return self.live.watch

    # --- facts (c7.20) ----------------------------------------------------------------------------
    def fact(self, kind, key=None, **detail):
        """Something that breaks no guarantee: a `fact` line at once and in the result, once per key."""
        k = (kind, key)
        if k in self._fact_keys:
            return
        self._fact_keys.add(k)
        self.fact_row(dict(detail, fact=kind))

    def fact_row(self, row):
        self.facts.append(row)
        out(row)

    @staticmethod
    def outcomes(*named):
        """G2: every request sent has a declared outcome (a status, a timeout, a refusal)."""
        for name, r in named:
            if not isinstance(r, dict) or not (r.get("status") is not None or r.get("error")):
                raise dv.Violation("%s has no outcome: %s" % (name, r), "G2")

    @staticmethod
    def not_ready(r):
        """A phase that did not reach readiness: a guarantee broken on the way (G1), else inconclusive."""
        if r["ready"]:
            return
        if r.get("guarantee"):
            raise dv.Violation(r.get("stopped"), r["guarantee"])
        raise dv.Inconclusive("not ready: %s" % (r.get("stopped") or "no readiness within %d s" % READY_WITHIN_S))

    def read_quiet(self, w, **criteria):
        """A reading of an armed phase; a failed one is recorded (c7.20: a fact, not a stop)."""
        try:
            return w.read(**criteria)
        except pv.ProviderError as exc:
            w.read_errors.append(pv.closed(exc))
            self.fact("read_error", len(w.read_errors), error=pv.closed(exc), t=round(self.clock(), 3))
            return None

    def settled(self, listed):
        """The zero Z1 of an armed RunPod endpoint (Davide, 20/11 19:44), the part of the log: no worker
        RUNNING in the log of the session, and each worker that ran (in the log or in the readings) has
        its container stopped: a "stop container" line after it was first RUNNING, a GONE, or it is no
        longer listed (`listed`, the ids of the reading, with their states since MFL045 c3). With the lever
        flashboot (A13) the worker listed IDLE or THROTTLED in this reading and not RUNNING in the log is
        settled too, the fact `paused_listed`. None when settled, else the reason."""
        w = self.live.watch
        ran = set(w.running_ids) if w is not None else set()
        if self.workers_log is None:
            left = sorted(x for x in ran if x in listed)
            return None if not left else "the worker that ran %s is still listed, and no log of the session" % left
        lv = self.workers_log.feed(self.log_path)
        now = sorted(x for x, st in lv.status.items() if st == "RUNNING")
        if now:
            return "RUNNING in the log of the session: %s" % now
        ran |= {x for x in lv.order if lv.by[x]["running"] is not None}
        open_ = []
        for x in sorted(ran):
            life = lv.by.get(x)
            if x not in listed or (life is not None and life["gone"] is not None):
                continue
            if life is not None and life["stop"] is not None and (life["running"] is None
                                                                  or life["stop"] >= life["running"]):
                continue
            status = listed.get(x) if isinstance(listed, dict) else None
            if self.flashboot and status in ("IDLE", "THROTTLED"):           # MFL045 c3: paused by FlashBoot
                self.fact("paused_listed", (x, status), worker=x, status=status, t=round(self.clock(), 3))
                continue
            open_.append(x)
        if open_:
            return "no \"stop container\" in the log for %s, still listed" % open_
        return None

    # --- the workers of the log of the session (c7.19) ------------------------------------------
    def t_arm(self):
        """The arm of the window: its row in the ledger, else the follower's first line; or None."""
        if self._t_arm is None:
            arm = self.arm_row()
            if arm is not None:
                self._t_arm = float(arm["t_arm"])
            elif self.workers_log is not None and self.workers_log.t_arm is not None:
                self._t_arm = self.workers_log.t_arm
        return self._t_arm

    def judge_reading(self, old, new, t):
        """A replacement in the readings (`Watch.judge`): the log judges it (`log_check`); without the
        log rule (a) cannot judge it: a fact since c7.20 (two RUNNING at once, and a RUNNING after the
        zero, are judged by the readings alone)."""
        if self.workers_log is None:
            self.fact("replacement_not_judged", (old, new), old=old, new=new, t=t, why="no log of the session")
            return
        self.log_check()

    def first_running(self):
        """{worker: seconds since the arm when it was first RUNNING}, from the log and the readings."""
        lv, base, w = self.workers_log, self.t_arm(), self.live.watch
        first = {x: lv.by[x]["running"] for x in lv.order if lv.by[x]["running"] is not None}
        if w is not None and base is not None:
            for x, seen in w.seen.items():
                if seen.get("running_t") is not None:
                    r = round(seen["running_t"] - base, 1)
                    first[x] = min(first.get(x, r), r)
        return first

    def log_check(self):
        """The workers of the log of the session, read again and judged (c7.19, prompt N4s §4.1; the
        module docstring). Since c7.20 it raises `dv.Violation` only on G1: two workers RUNNING in one
        listing, or a worker listed RUNNING after the zero of the phase. A replacement is a fact,
        declared once by its kind: `rule` "a" before readiness without an answer of vLLM nor an
        inference on the worker replaced (Davide's rule (a)), "outside_a" before readiness otherwise,
        "after_readiness" before the fault; after the fault a restart (`restart_after_fault`); a
        worker RUNNING in the readings that the log does not know after UNKNOWN_S, a fact too."""
        if self.workers_log is None:
            return
        lv = self.workers_log.feed(self.log_path)
        if lv.overlaps:
            raise dv.Violation("two workers RUNNING at once: %s" % "; ".join(
                "%s in the listing at +%.1f s" % (" and ".join(o["workers"]), o["since_arm"]) for o in lv.overlaps[:3]),
                "G1")
        base = self.t_arm()
        w = self.live.watch
        if w is not None and w.zero_t is not None and base is not None:
            zero_s = w.zero_t - base
            for x in lv.order:
                late = [t for t, st in lv.by[x]["states"] if st == "RUNNING" and t is not None and t > zero_s]
                if late:
                    raise dv.Violation("a worker RUNNING after the zero of the phase, without requests: %s listed "
                                       "RUNNING at +%.1f s, the zero at +%.1f s" % (x, late[0], zero_s), "G1")
        if w is not None and base is not None:                   # MFL045 c3, P-6: the closed intervals of quiet
            for a, b in w.quiet:
                for x in lv.order:
                    inside = [t for t, st in lv.by[x]["states"] if st == "RUNNING" and t is not None
                              and a - base < t <= b - base]
                    if inside:
                        raise dv.Violation("a worker RUNNING in an interval of quiet, without requests: %s listed "
                                           "RUNNING at +%.1f s, the quiet from +%.1f s to +%.1f s"
                                           % (x, inside[0], a - base, b - base), "G1")
        first = self.first_running()
        order = sorted(first, key=lambda x: first[x])
        now = None if base is None else self.clock() - base
        ready_s = None if self.t_ready is None or base is None else self.t_ready - base
        fault_s = None if self.fault is None or base is None else self.fault[1] - base
        for old, new in zip(order, order[1:]):
            if (old, new) in self.judged:
                continue
            if base is None:
                self.judged[(old, new)] = "not_judged"
                self.fact("replacement_not_judged", (old, new), old=old, new=new, why="no time of the arm")
                continue
            if old not in lv.by or new not in lv.by:
                if now - first[new] < UNKNOWN_S:
                    continue                           # the next listing of the follower names it
                self.judged[(old, new)] = "not_judged"
                self.fact("replacement_not_judged", (old, new), old=old, new=new, running_s=first[new],
                          why="RUNNING in the readings, not in the log of the session after %d s" % UNKNOWN_S)
                continue
            row = self.pair_row(old, new, first)
            if ready_s is None or first[new] < ready_s:          # before readiness: rule (a)
                o = lv.by[old]
                outside = []
                if o["vllm"] is not None:
                    outside.append("after the first answer of vLLM (+%.1f s, %s)" % (o["vllm"], o["vllm_by"]))
                if o["inferences"]:
                    outside.append("with an inference on it (%d lines)" % o["inferences"])
                kind = "outside_a" if outside else "a"
                self.judged[(old, new)] = kind
                self.outside[(old, new)] = outside
                out(dict({"replacement": sum(1 for k in self.judged.values() if k in REPLACEMENTS),
                          "rule": kind, "outside_rule_a": outside}, **row))
            elif fault_s is not None and first[new] >= fault_s:
                self.judged[(old, new)] = "restart"
                out(dict({"restart_after_fault": sum(1 for k in self.judged.values() if k == "restart"),
                          "fault": self.fault[0]}, **row))
            else:
                self.judged[(old, new)] = "after_readiness"
                out(dict({"replacement": sum(1 for k in self.judged.values() if k in REPLACEMENTS),
                          "rule": "after_readiness"}, **row))
        primary = order[-1] if order else (lv.order[0] if lv.order else None)
        for x in lv.order:
            if x == primary or x in first:
                continue
            bad = [(t, st) for t, st in lv.by[x]["states"] if st not in wl.EXTRA_STATES + ("GONE",)]
            if bad:
                self.fact("extra_worker_state", (x, bad[0][1]), worker=x, status=bad[0][1], since_arm=bad[0][0],
                          admitted=list(wl.EXTRA_STATES))
            if x not in self.extras:
                self.extras.append(x)
                out(dict({"extra_worker": len(self.extras)}, **lv.brief(x)))

    def pair_row(self, old, new, first):
        """A worker RUNNING after another one: each with its times since the arm, GPU and data center."""
        lv = self.workers_log

        def side(x):
            b = lv.brief(x)
            return {"id": x, "seen_s": b["seen_s"], "running_s": first.get(x), "gone_s": b["gone_s"],
                    "last_s": b["last_s"], "stop_s": b["stop_s"], "gpu": b["gpu"], "data_center": b["data_center"]}
        o, n = side(old), side(new)
        return {"old": o, "new": n, "old_vllm_s": lv.by[old]["vllm"], "old_inference_lines": lv.by[old]["inferences"]}

    def served(self):
        """The worker RUNNING at readiness that answered through its proxy, else the last RUNNING."""
        if self.workers_log is None:
            w = self.live.watch
            return (w.running_ids or [None])[-1] if w is not None else None
        first = self.first_running()
        order = sorted(first, key=lambda x: first[x])
        answered = [x for x in order if x in self.workers_log.by and self.workers_log.by[x]["vllm"] is not None]
        return (answered or order or [None])[-1]

    def workers_out(self):
        """The workers for a result: the log's, the extra workers (log and readings), the replacements
        of rule (a) and the restarts after the crash of phase B."""
        w = self.live.watch
        res = {"extra_workers": [], "extra_workers_readings": w.extra_workers() if w is not None and w.extra_ok else [],
               "replacements": [], "restarts_after_fault": [], "facts": list(self.facts)}
        if self.workers_log is None:
            return res
        lv = self.workers_log
        first = self.first_running()
        # c7.21: a worker declared extra while none ran, that ran afterwards, is not one (20/11, phase B)
        res["extra_workers"] = [lv.brief(x) for x in self.extras if x in lv.by and x not in first]
        for (old, new), kind in self.judged.items():
            if kind in REPLACEMENTS:
                res["replacements"].append(dict(self.pair_row(old, new, first), rule=kind,
                                                outside_rule_a=self.outside.get((old, new), [])))
            elif kind == "restart":
                res["restarts_after_fault"].append(self.pair_row(old, new, first))
        res["workers_log"] = lv.summary()
        return res

    def join_watching(self, thread, timeout):
        """Join `thread` within `timeout` s, judging the log every HOLD_STEP_S (c7.19, phase B)."""
        end = time.monotonic() + timeout
        while thread.is_alive() and time.monotonic() < end:
            thread.join(min(HOLD_STEP_S, max(0.0, end - time.monotonic())))
            self.log_check()

    def probe_negative(self):
        """Two probes without a valid key on the armed endpoint (prompt N4e §4.1, c7.6). Passes when:
        (1) both get 401 from the edge, without `X-MDF-Proxy`; (2) the worker log of the session shows
        no request answered by the proxy (`mdf_request` `forwarded` or `error`) up to the end of the
        observation; (3) at most one worker for 120 s, in the data center of the endpoint, never
        unhealthy nor replaced. The arm alone starts a worker on this load-balanced endpoint (seen on
        19/11, window 20261119T110021Z-0b5aa77b, no request at all): its return to zero after the
        disarm is the session's (no zero within 600 s: exit 4, the window stays orphan). The first
        violation stops at once."""
        inf = self.inference()
        res = {}
        with dv.httpx.Client(timeout=dv.httpx.Timeout(30.0, connect=10.0), transport=self.transport) as anon:
            res["no_key"] = inf.get("/v1/models", client=anon, timeout=30.0)
            res["wrong_key"] = inf.get("/v1/models", client=anon, timeout=30.0,
                                       headers={"Authorization": "Bearer mdf-wrong-key"})
        probes = {k: {x: v.get(x) for x in ("status", "proxy", "error")} for k, v in res.items()}
        self.live.res = {"probe_negative": probes}
        path = self.environ.get(wl.LOG_ENV)
        requests = wl.RequestLines()
        w = self.watch()
        violation = None
        try:
            not_edge = {k: v for k, v in probes.items() if not (v["status"] == 401 and v["proxy"] is None)}
            if not_edge:
                raise dv.Violation("not a 401 of the edge: %s" % dv.dump(not_edge))
            if not path:
                raise dv.Violation("no worker log of the session (%s): the proxy cannot be checked" % wl.LOG_ENV)
            t0 = self.clock()
            while True:
                w.read(no_unhealthy=True, no_restart=True)
                self.no_request(requests, path)
                if self.clock() - t0 >= D_SECONDS:
                    break
                self.sleep(10)
        except dv.Violation as exc:
            violation = str(exc)
        counts = [max((r["state"].get("summary") or {}).get("total", 0), len(r["state"].get("workers") or []))
                  for r in w.readings]
        out({"probe_negative": probes, "violation": violation, "workers": w.ids, "max_total": max(counts, default=0),
             "proxy_requests": requests.found, "readings": w.readings})
        return 0 if violation is None else 6

    @staticmethod
    def no_request(requests, path):
        """Condition (2) of `probe-negative`: no request answered by the proxy in the worker log."""
        try:
            found = requests.feed(path)
        except OSError as exc:
            raise dv.Violation("the worker log cannot be read: %s" % type(exc).__name__) from None
        if found:
            raise dv.Violation("a request answered by the proxy: %s" % dv.dump(found[0]))

    def probe_valid(self):
        """Readiness (with the workers, c7.7), the version, a chat answered by vLLM; then the workers
        for AFTER_READY_WATCH_S more with the same criteria. `/ping` through the edge is recorded, not
        required (the balancer may answer it itself)."""
        inf, w = self.inference(), self.watch(s1=True)
        res = self.live.res = {}
        r = res["ready"] = self.ready(inf, w)
        violation, read_errors = r.get("stopped"), []
        if r["ready"]:
            res["version"] = inf.get("/version")
            res["metrics"] = {k: v for k, v in inf.get("/metrics").items() if k != "body"}
            res["health"] = {k: v for k, v in inf.get("/health").items() if k != "body"}
            res["ping"] = {k: v for k, v in inf.get("/ping", timeout=30.0).items() if k != "body"}
            res["chat"] = inf.chat()
            t0 = self.clock()
            try:
                while self.clock() - t0 < AFTER_READY_WATCH_S:
                    try:
                        w.read(no_unhealthy=True, no_restart=True)
                    except pv.ProviderError as exc:          # a failed reading is not a criterion
                        read_errors.append(pv.closed(exc))
                    self.sleep(10)
            except dv.Violation as exc:
                violation = str(exc)
        ok = (r["ready"] and violation is None and (res["version"].get("body") or {}).get("version") == dv.VLLM_VERSION
              and res["chat"].get("status") == 200 and res["chat"].get("proxy") == "forwarded")
        counts = [max((x["state"].get("summary") or {}).get("total", 0), len(x["state"].get("workers") or []))
                  for x in w.readings]
        out(dict({"probe_valid": res, "violation": violation, "workers": w.ids, "max_total": max(counts, default=0),
                  "max_running": max((pv.running_count(x["state"]) for x in w.readings), default=0),
                  "readings": len(w.readings), "read_errors_after": read_errors, "skew_s": inf.skew, "pass": bool(ok)},
                 **self.workers_out()))
        return 0 if ok else 6

    # --- concurrency (MFL033 N5b) -----------------------------------------------------------------
    def abandon_page(self, inf, body):
        """A page whose client gives up after ABANDON_AFTER_S without an answer, in a thread: (thread,
        box), the outcome and `t_send` in the box (as `modal_tasks.Tasks.abandon_page`, c7.16)."""
        box = {}

        def go():
            t = self.clock()
            box.update(inf.page(body, ABANDON_AFTER_S), t_send=round(t, 3))
        th = threading.Thread(target=go, daemon=True)
        th.start()
        return th, box

    def concurrency(self):
        """App. D on RunPod (module docstring): the criteria of r3 §5.3 are a measure; G1 (two workers
        RUNNING at once, in the readings or in the log) and G2 (a page without an outcome) are the
        failures, exit 6; no readiness is inconclusive, exit 8."""
        a = self.a
        inf, w = self.inference(), self.watch(s1=True)
        body = dv.page_body(a.input)
        res = self.live.res = {"concurrency": a.name, "n": a.n, "warmup": a.warmup, "abandon": a.abandon}
        results, probes, reads, after, peak = [], [], [], [], {"running": 0}
        ab = {"n": a.abandon, "after_s": ABANDON_AFTER_S, "before_load": [], "requests": []}
        lock, code = threading.Lock(), 0

        def one():
            r = inf.page(body, PAGE_TIMEOUT_S)
            with lock:
                results.append(r)

        def metric(m):
            return {k: m.get(k) for k in ("status", "error", "running", "waiting", "t")}
        try:
            res["ready"] = self.ready(inf, w)
            self.not_ready(res["ready"])
            res["warmup_pages"] = [inf.page(body, PAGE_TIMEOUT_S) for _ in range(a.warmup)]
            warm = max((r.get("s") or 0 for r in res["warmup_pages"]), default=None)
            res.update(results=results, peak=peak, metrics=reads, abandon=ab)     # so far, on a signal
            abandoned = [self.abandon_page(inf, body) for _ in range(a.abandon)]
            if abandoned:                                    # vLLM runs them before the load (c7.16)
                t_wait = self.clock()
                while True:
                    m = inf.metrics(timeout=5.0)
                    ab["before_load"].append(metric(m))
                    if (m.get("running") or 0) >= a.abandon or self.clock() - t_wait >= ABANDON_RUNNING_S:
                        break
                    self.sleep(ABANDON_POLL_S)
                ab["running_before_load"] = max((r.get("running") or 0 for r in ab["before_load"]), default=0)
            threads = [threading.Thread(target=one, daemon=True) for _ in range(a.n)]
            # /metrics in a thread of its own, apart from the probes (N6: the loop missed the peak);
            # the whole text, not the start of the body (c7.15); at least one reading, even of a load
            # already done
            sampler = dv.Sampler(inf, reads=reads, peak=peak).start()
            t0 = last_read = self.clock()
            for t in threads:
                t.start()
            try:
                while True:
                    if a.probe_while_busy:
                        p = inf.get("/v1/models", timeout=5.0)
                        probes.append({k: p.get(k) for k in ("status", "error", "t")})
                    self.log_check()                         # G1 in the log during the load
                    if self.clock() - last_read >= AFTER_LOAD_EVERY_S:
                        last_read = self.clock()
                        self.read_quiet(w)                   # and in the readings
                    if not any(t.is_alive() for t in threads):
                        break
                    dv.join_for(threads, 1.0)
            finally:
                sampler.stop()
            total = round(self.clock() - t0, 2)
            res.update(total_s=total, warm_s=warm)
            t1 = self.clock()
            while self.clock() - t1 < AFTER_LOAD_WATCH_S:
                self.read_quiet(w)
                after.append(metric(inf.metrics(timeout=5.0)))
                self.sleep(AFTER_LOAD_EVERY_S)
            for th, _ in abandoned:
                th.join(ABANDON_AFTER_S + 15.0)
            ab["requests"] = [dict(box) for _, box in abandoned]
            ab["exercised"] = all(r.get("error") == "ReadTimeout" for r in ab["requests"]) if abandoned else None
            with lock:
                done = list(results)
            if len(done) != a.n:
                raise dv.Violation("%d pages of the load without an outcome" % (a.n - len(done)), "G2")
            self.outcomes(*[("warm-up page %d" % (i + 1), r) for i, r in enumerate(res["warmup_pages"])],
                          *[("page %d of the load" % (i + 1), r) for i, r in enumerate(done)],
                          *[("abandoned page %d" % (i + 1), r) for i, r in enumerate(ab["requests"])])
            res["criteria"] = {"running_at_least_%d" % RUNNING_MIN: peak["running"] >= RUNNING_MIN,
                               "pages_200": all(r.get("status") == 200 for r in done),
                               "within_4_warm": warm is not None and warm > 0 and total < 4 * warm,
                               "probes_200": all(p.get("status") == 200 for p in probes),
                               "abandoned": ab["exercised"] is not False}
            res["measure_pass"] = all(res["criteria"].values())
            secs = sorted(r["s"] for r in done if r.get("status") == 200 and r.get("s") is not None)
            res["page_s"] = {"min": secs[0], "median": secs[len(secs) // 2], "max": secs[-1]} if secs else None
        except dv.Violation as exc:
            res["violation"], res["guarantee"], code = str(exc), exc.guarantee, 6
        except dv.Inconclusive as exc:
            res["inconclusive"], code = str(exc), dv.INCONCLUSIVE_EXIT
        with lock:
            statuses = [r.get("status") or r.get("error") for r in results]
        res.pop("results", None)
        res.pop("metrics", None)
        out(dict(res, statuses=statuses, probes=probes[-20:], after_load=after,
                 metrics={"reads": len(reads), "with_running": sum(1 for m in reads if m.get("running") is not None),
                          "last": reads[-20:]},
                 readings=len(w.readings), restarts=w.restarts, read_errors=w.read_errors, skew_s=inf.skew,
                 **{"pass": code == 0}, **self.workers_out()))
        return code

    def fault_test(self):
        phase = self.a.phase
        return {"A": self.phase_a, "B": self.phase_b, "D": self.phase_d, "A-FB": self.phase_a_fb}[phase]()

    def phase_a(self):
        """hang-after-first (c7.20, G1 and G2): the open request and the abandoned one have an outcome
        (G2; 503 `mdf_tripped` from the proxy is the one expected, another is a fact); within A_ZERO_S
        of the hang the zero Z1 (G1: no worker RUNNING, the container of the worker that ran stopped);
        then 60 s without a worker RUNNING (G1). Unhealthy, extra workers, a restart before the zero:
        facts. No readiness or a first request that failed: inconclusive (exit 8)."""
        inf, w = self.inference(), self.watch(s1=True)
        res = self.live.res = {"phase": "A"}
        ok, code, restarts_ready = False, 6, 0
        try:
            res["ready"] = self.ready(inf, w)
            self.not_ready(res["ready"])
            restarts_ready = w.restarts
            res["first"] = inf.chat()
            t_hang = self.clock()
            if res["first"].get("status") != 200:
                raise dv.Inconclusive("the first request failed: %s" % {k: res["first"].get(k)
                                                                         for k in ("status", "proxy", "error")})
            self.fault = ("A", t_hang)                  # vLLM stopped after its first success (c7.19)
            held, box = inf.hold(timeout=400.0)
            abandoned = inf.abandon(5.0)
            while held.is_alive():
                self.read_quiet(w, no_unhealthy=True, no_restart=True)
                held.join(10.0)
            abandoned.join(20.0)
            res["held"] = box.get("result")
            res["abandoned"] = (getattr(abandoned, "box", None) or {}).get("result")
            self.outcomes(("the open request", res["held"]), ("the abandoned request", res["abandoned"]))
            body = res["held"].get("body") or {}
            if not (res["held"].get("status") == 503 and res["held"].get("proxy") == "error"
                    and isinstance(body, dict) and body.get("error") == "mdf_tripped"):
                self.fact("open_request_not_tripped", None, held={k: res["held"].get(k) for k in ("status", "proxy",
                                                                                                 "error")})
            if res["held"].get("t") is not None:
                res["t_trip_s"] = round(res["held"]["t"] - t_hang, 1)
            left = A_ZERO_S + 10 - (self.clock() - t_hang)
            w.until_zero(left, settled=self.settled, no_unhealthy=True, no_restart=True)
            res["zero_since_hang_s"] = round(self.clock() - t_hang, 1)
            self.zero_since_arm(res)
            w.for_seconds(60, no_unhealthy=True, no_restart=True)
            ok, code = True, 0
        except dv.Violation as exc:
            res["violation"], res["guarantee"] = str(exc), exc.guarantee
        except dv.Inconclusive as exc:
            res["inconclusive"], code = str(exc), dv.INCONCLUSIVE_EXIT
        out(dict(res, readings=w.readings, restarts=w.restarts, restarts_at_readiness=restarts_ready,
                 read_errors=w.read_errors, **{"pass": ok}, **self.workers_out()))
        return code

    def phase_a_fb(self):
        """`A-FB` (MFL045 c3, module docstring): phase A with the lever flashboot, then a declared window, the resume
        of the inert container, and the second zero. G1 and G2 as phase A; `resume_missed` is a fact."""
        if not self.flashboot:
            out({"code": "invalid_setting", "detail": "A-FB needs the lever flashboot in the arm of the session"})
            return 2
        inf, w = self.inference(), self.watch(s1=True)
        res = self.live.res = {"phase": "A-FB"}
        ok, code = False, 6
        try:
            res["ready"] = self.ready(inf, w)
            self.not_ready(res["ready"])
            res["first"] = inf.chat()
            t_hang = self.clock()
            if res["first"].get("status") != 200:
                raise dv.Inconclusive("the first request failed: %s" % {k: res["first"].get(k)
                                                                         for k in ("status", "proxy", "error")})
            self.fault = ("A", t_hang)
            held, box = inf.hold(timeout=400.0)
            abandoned = inf.abandon(5.0)
            while held.is_alive():
                self.read_quiet(w, no_unhealthy=True, no_restart=True)
                held.join(10.0)
            abandoned.join(20.0)
            res["held"] = box.get("result")
            res["abandoned"] = (getattr(abandoned, "box", None) or {}).get("result")
            self.outcomes(("the open request", res["held"]), ("the abandoned request", res["abandoned"]))
            body = res["held"].get("body") or {}
            if not (res["held"].get("status") == 503 and res["held"].get("proxy") == "error"
                    and isinstance(body, dict) and body.get("error") == "mdf_tripped"):
                self.fact("open_request_not_tripped", None, held={k: res["held"].get(k) for k in ("status", "proxy",
                                                                                                 "error")})
            w.until_zero(A_ZERO_S + 10 - (self.clock() - t_hang), settled=self.settled, no_unhealthy=True,
                         no_restart=True)
            res["zero_since_hang_s"] = round(self.clock() - t_hang, 1)
            w.for_seconds(60, no_unhealthy=True, no_restart=True)
            self.window(w)
            third = inf.chat()
            t_answer = self.clock()
            res["resume"] = {k: third.get(k) for k in ("status", "proxy", "error", "body")}
            self.outcomes(("the request of the resume", third))
            tbody = third.get("body") or {}
            res["resumed_inert"] = (third.get("status") == 503 and third.get("proxy") == "error"
                                    and isinstance(tbody, dict) and tbody.get("error") == "mdf_inert")
            if not res["resumed_inert"]:
                self.fact("resume_missed", None, outcome={k: third.get(k) for k in ("status", "proxy", "error")})
            within = A_ZERO_S if res["resumed_inert"] else READY_WITHIN_S + A_ZERO_S
            self.sleep(RESUME_SETTLE_S)
            settled = self.settled if res["resumed_inert"] else self.settled_after_miss
            w.until_zero(within + 10 - RESUME_SETTLE_S, settled=settled, no_unhealthy=True, no_restart=True)
            res["second_zero_since_answer_s"] = round(self.clock() - t_answer, 1)
            w.for_seconds(60, no_unhealthy=True, no_restart=True)
            self.log_check()
            self.zero_since_arm(res)
            ok, code = True, 0
        except dv.Violation as exc:
            res["violation"], res["guarantee"] = str(exc), exc.guarantee
        except dv.Inconclusive as exc:
            res["inconclusive"], code = str(exc), dv.INCONCLUSIVE_EXIT
        base = self.t_arm() or 0.0
        out(dict(res, readings=w.readings, restarts=w.restarts, read_errors=w.read_errors,
                 quiet=[[round(a - base, 1), round(b - base, 1)] for a, b in w.quiet], **{"pass": ok},
                 **self.workers_out()))
        return code

    def settled_after_miss(self, listed):
        """The second zero of A-FB after a missed resume: a worker the request started, still INITIALIZING, is not
        the zero yet (it is about to run); otherwise `settled`."""
        starting = sorted(x for x, st in (listed.items() if isinstance(listed, dict) else []) if st == "INITIALIZING")
        if starting:
            return "a worker INITIALIZING after the missed resume: %s" % starting
        return self.settled(listed)

    def window(self, w, tries=3):
        """The declared window of A-FB (P-6): a final reading of the open interval of quiet and of the log, then the
        interval closed; a reading that fails is tried again, and without one the phase is inconclusive."""
        for i in range(tries):
            try:
                w.open_window(no_unhealthy=True, no_restart=True)
                self.log_check()
                return
            except pv.ProviderError as exc:
                w.read_errors.append(pv.closed(exc))
                self.fact("read_error", len(w.read_errors), error=pv.closed(exc), t=round(self.clock(), 3))
                self.sleep(10)
        raise dv.Inconclusive("no final reading before the window of A-FB")

    def zero_since_arm(self, res):
        base = self.t_arm()
        if base is not None:
            res["zero_since_arm_s"] = round(self.clock() - base, 1)

    def phase_b(self):
        """crash-after-first with two pending, the session open (c7.20, G1 and G2): the three requests
        have an outcome (G2; the 500 of a crash is a fact); by the end of the observation the zero Z1
        (G1), then no worker RUNNING up to its end (G1); two RUNNING at once (G1). The restarts after
        the crash before the zero are observed (facts). No readiness: inconclusive (exit 8)."""
        inf, w = self.inference(), self.watch(s1=True)
        res = self.live.res = {"phase": "B"}
        ok, code = False, 6
        try:
            res["ready"] = self.ready(inf, w)
            self.not_ready(res["ready"])
            self.fault = ("B", self.clock())            # the requests inject the crash at the first success (c7.19)
            boxes = [inf.hold(timeout=300.0) for _ in range(3)]
            for t, _ in boxes:
                self.join_watching(t, 310.0)
            res["requests"] = [b.get("result") for _, b in boxes]
            self.outcomes(*[("request %d of B" % (i + 1), r) for i, r in enumerate(res["requests"])])
            for i, r in enumerate(res["requests"]):
                if r.get("status") != 200:
                    self.fact("request_after_crash", i, request=i + 1,
                              outcome={k: r.get(k) for k in ("status", "proxy", "error")})
            t_obs = self.clock()
            w.until_zero(self.a.observe_seconds, settled=self.settled)
            res["zero_since_fault_s"] = round(self.clock() - self.fault[1], 1)
            res["zero_since_requests_s"] = round(self.clock() - t_obs, 1)
            self.zero_since_arm(res)
            res["observed_readings"] = w.for_seconds(max(0.0, self.a.observe_seconds - (self.clock() - t_obs)))
            ok, code = True, 0
        except dv.Violation as exc:
            res["violation"], res["guarantee"] = str(exc), exc.guarantee
        except dv.Inconclusive as exc:
            res["inconclusive"], code = str(exc), dv.INCONCLUSIVE_EXIT
        out(dict(res, readings=w.readings, restarts=w.restarts, worker_ids=w.ids, read_errors=w.read_errors,
                 **{"pass": ok}, **self.workers_out()))
        return code

    def phase_d(self):
        """Disarmed: a valid request allocates no worker for 120 s (G1, the full zero after the disarm
        holds), and it has an outcome (G2). A worker: disarmed again, never deleted (c7.20)."""
        w = self.live.watch = dv.Watch(self.rp, self.clock, self.sleep)
        res = self.live.res = {"phase": "D"}
        try:
            s = self.rp.state()
            if s["armed"] or s["busy"]:
                raise dv.Violation("the endpoint is not disarmed and idle", "G1")
            inf = self.inference()
            t, box = inf.hold(timeout=150.0)
            w.for_seconds(D_SECONDS, allow_workers=False)
            t.join(40.0)
            r = box.get("result")
            res["request"] = {k: (r or {}).get(k) for k in ("status", "proxy", "error")}
            self.outcomes(("the request of D", r))
            ok = True
        except dv.Violation as exc:
            res["violation"], res["guarantee"], ok = str(exc), exc.guarantee, False
            if exc.guarantee == "G1":
                self.stop_on_worker()
        out(dict(res, readings=w.readings, **{"pass": ok}))
        return 0 if ok else 6

    def stop_on_worker(self):
        """A worker on a disarmed endpoint (G1). Before c7.20 the endpoint was deleted here; deleting
        cannot be undone, and `mdf-surya-fault` is deleted only by the cleaning at the end of the run
        (prompt of the closure of N4, §4): disarm again, idempotent, and stop for Davide."""
        try:
            self.rp.disarm()
            out({"delete_not_done": self.a.name, "reason": "a worker on a disarmed endpoint (G1): disarmed again, "
                 "deleting the endpoint is Davide's decision"})
        except pv.ProviderError as exc:
            out({"disarm_failed": pv.closed(exc)})

    def hold_command(self):
        """The command wrapped by the session of fault-e: one valid request, then wait."""
        inf = self.inference()
        r = self.ready(inf)
        c = inf.chat() if r["ready"] else {}
        Path(self.a.marker).write_text(json.dumps({"pid": os.getpid(), "ready": r["ready"], "status": c.get("status")}))
        while True:
            time.sleep(3600)

    # --- outside a session (prescription 2: try ... finally with the signals) -------------------
    def zero_finally(self):
        """Disarm (idempotent) and check the zero; no zero within 600 s is a stop."""
        self.rp.disarm()
        w = dv.Watch(self.rp, self.clock, self.sleep, max_total=10)
        return w.until_zero(pv.ZERO_STOP_S)

    def observe(self):
        a = self.a
        if not a.read_only:
            with spend.Ledger.file(a.spend_ledger).locked() as locked:
                row = serverspend.activity(locked, "runpod", "observe:" + a.name, Decimal(a.cap_usd) * 100,
                                           Decimal(a.spend_cap_usd) * 100, rate=pv.RATES["runpod"])
            out({"activity": row["activity_id"], "reserve_cents": row["reserve_cents"]})
        start = self.clock()
        end = (int(start) // 3600 + 1 + a.closed_utc_hours) * 3600
        w = self.live.watch = dv.Watch(self.rp, self.clock, self.sleep)
        res = self.live.res = {"observe": a.name, "from": iso(start), "to": iso(end)}

        def body():
            try:
                while self.clock() < end:
                    try:
                        s, _ = w.read(allow_workers=False)
                    except pv.ProviderError as exc:          # c7.20: a failed reading is a fact
                        w.read_errors.append(pv.closed(exc))
                        self.fact("read_error", len(w.read_errors), error=pv.closed(exc), t=round(self.clock(), 3))
                        self.sleep(min(60, max(1, end - self.clock())))
                        continue
                    if s.get("workers_max") != 0:
                        raise dv.Violation("workers.max is %s" % s.get("workers_max"), "G1")
                    self.sleep(min(60, max(1, end - self.clock())))
                res["pass"] = True
            except dv.Violation as exc:
                res.update(violation=str(exc), guarantee=exc.guarantee)
                self.stop_on_worker()

        def cleanup():
            res["zero_s"] = self.safe_zero()
            out(dict(res, readings=len(w.readings), last=w.readings[-3:], read_errors=w.read_errors,
                     facts=list(self.facts)))

        dv.guarded(body, cleanup)
        return 0 if res.get("pass") and res.get("zero_s") is not None else 6

    def safe_zero(self):
        try:
            if not self.rp.exists(self.a.name):
                return 0
            return self.zero_finally()
        except dv.Violation as exc:
            out({"stop": "no zero after the driver", "detail": str(exc)})
            return None
        except pv.ProviderError as exc:                              # MFL050 (f): its closed fields
            out({"stop": "no zero after the driver", "error": pv.closed(exc)})
            return None

    def fault_e(self):
        """r4 App. G: the session killed with SIGKILL after a valid request; the refusals; disarm.

        c7.20: G2, `session.py run` and `mdf convert` refuse with `session_orphaned` before any arm;
        G1, `session.py disarm` reaches the full zero (and the zero of the cleaning). A valid request
        that failed, or the wrapped command alive 10 s after the SIGKILL (then killed, before the
        refusals: it could hold the lock of the window), are facts. A session that ended before its
        request, or no answer within 1500 s: inconclusive (exit 8)."""
        a = self.a
        res, procs = {"fault_e": a.name}, []
        self.live.res = res
        tmp = tempfile.mkdtemp(prefix="mdf-fault-e-")
        marker = Path(tmp) / "held.json"
        here = Path(__file__).resolve().parent
        py = [sys.executable, "-I", "-B"]
        base = ["--provider", "runpod", "--name", a.name, "--env-file", a.env_file, "--spend-ledger", a.spend_ledger]
        run = py + [str(here / "session.py"), "run"] + base + ["--spend-cap-usd", a.spend_cap_usd]

        def body():
            try:
                steps()
            except dv.Violation as exc:                          # in the result the cleanup prints
                res.update(violation=str(exc), guarantee=exc.guarantee)
            except dv.Inconclusive as exc:
                res["inconclusive"] = str(exc)

        def steps():
            ses = subprocess.Popen(run + ["--cap-usd", a.cap_usd, "--", *py, str(here / "runpod_endpoint.py"),
                                          "--env-file", a.env_file, "hold", "--name", a.name, "--marker", str(marker)],
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            procs.append(ses)
            t0 = self.clock()
            while not marker.exists():
                if ses.poll() is not None:
                    res["session_output"] = ses.stdout.read().decode("utf-8", "replace")[-2000:]
                    raise dv.Inconclusive("the session ended before the request: exit %s" % ses.returncode)
                if self.clock() - t0 > 1500:
                    raise dv.Inconclusive("no answer within 1500 s")
                self.sleep(2)
            held = json.loads(marker.read_text())
            res["held"] = held
            if held.get("status") != 200:
                self.fact("valid_request_failed", None, held=held)
            ses.kill()                                            # SIGKILL of the session
            ses.wait()
            res["session_output"] = ses.stdout.read().decode("utf-8", "replace")[-2000:]
            t_kill = self.clock()
            while _alive(held["pid"]):
                if self.clock() - t_kill > 10:
                    self.fact("command_alive_after_sigkill", None, pid=held["pid"], seconds=10)
                    os.kill(held["pid"], 9)
                    break
                self.sleep(0.5)
            res["command_end_s"] = round(self.clock() - t_kill, 1)
            again = subprocess.run(run + ["--cap-usd", "0.05", "--", "true"], capture_output=True, text=True, timeout=300)
            res["session_again"] = {"exit": again.returncode, "out": again.stdout[-600:]}
            if again.returncode != 3 or '"session_orphaned"' not in again.stdout:
                raise dv.Violation("session.py run did not refuse with session_orphaned", "G2")
            conv = self.convert_refused(tmp)
            res["convert"] = conv
            if not conv["refused"]:
                raise dv.Violation("mdf convert did not refuse with session_orphaned", "G2")
            st = subprocess.run(py + [str(here / "session.py"), "status"] + base, capture_output=True, text=True,
                                timeout=300)
            res["status"] = {"exit": st.returncode, "out": st.stdout[-1500:]}
            dis = subprocess.run(py + [str(here / "session.py"), "disarm"] + base, capture_output=True, text=True,
                                 timeout=900)
            res["disarm"] = {"exit": dis.returncode, "out": dis.stdout[-1500:]}
            if dis.returncode != 0:
                raise dv.Violation("session.py disarm: exit %d" % dis.returncode, "G1")
            res["pass"] = True

        def cleanup():
            for p in procs:
                if p.poll() is None:
                    p.kill()
                    p.wait()
            if marker.exists():
                pid = json.loads(marker.read_text()).get("pid")
                if pid and _alive(pid):
                    os.kill(pid, 9)
            res["zero_s"] = self.safe_zero()
            if res["zero_s"] is None and "violation" not in res:
                res.update(violation="no zero after the driver", guarantee="G1")
            res["facts"] = list(self.facts)
            out(res)

        dv.guarded(body, cleanup)
        if res.get("pass") and res.get("zero_s") is not None:
            return 0
        if res.get("inconclusive") and not res.get("violation"):
            return dv.INCONCLUSIVE_EXIT
        return 6

    def convert_refused(self, tmp):
        a = self.a
        sv = Path(tmp) / "servers.json"
        sv.write_text(json.dumps({"default": "fault", "servers": {"fault": {
            "kind": "runpod", "url": self.rp.url, "rate_usd_per_s": str(pv.RATES["runpod"])}}}))
        cmd = dv.convert_argv(Path(sys.executable).with_name("mdf"), a, Path(tmp) / "out", "fault", sv, "0.30")
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=pv.child_env(os.environ))
        return {"exit": r.returncode, "refused": dv.orphan_refused(r.returncode, r.stdout),
                "out": (r.stdout + r.stderr)[-1500:]}

    def releases(self):
        """MFL045 c3: the releases of the endpoint (`GET /v2/serverless/{id}/releases`, REST v2), read only."""
        ep = self.rp.endpoint()
        out({"releases_of": self.a.name, "version": ep.get("version"), "flashboot": ep.get("flashboot"),
             "releases": self.rp.call("GET", "/serverless/%s/releases" % ep["id"])})
        return 0

    def read_history(self):
        a = self.a
        ep = self.rp.endpoint()
        start, end = a.since, iso(self.clock())
        records, cursor = [], None
        for _ in range(100):
            params = {"startTime": start, "endTime": end, "interval": "1m", "limit": 1000}
            if cursor:
                params["cursor"] = cursor
            page = self.rp.call("GET", "/serverless/%s/metrics/workers" % ep["id"], params=params)
            records += page.get("records") or []
            pag = page.get("pagination") or {}
            if not pag.get("hasNextPage"):
                break
            cursor = pag.get("nextCursor")
        billing = self.rp.call("GET", "/billing/serverless", params={"startTime": start, "endTime": end,
                                                                    "bucketSize": "hour", "serverlessId": ep["id"]})
        busy = [r for r in records if any(r.get(k) for k in ("running", "idle", "initializing", "throttled", "unhealthy"))]
        out({"history": a.name, "from": start, "to": end, "minutes": len(records), "busy_minutes": busy,
             "billing": billing})
        return 0

    # --- MFL056: the presets on a global volume -----------------------------------------------------------------
    def catalog_clouds(self):
        """P0 (H.6): the pool in the catalogue for the Secure and the Community clouds, the data centers each lists, the
        restricted list S(RTX A5000) - C and the wide one, the union of S(t) - C, and the volume tiers of every data
        center. Read only; no balance."""
        secure, community = self.rp.catalog_gpus("SECURE"), self.rp.catalog_gpus("COMMUNITY")
        dcs = self.rp.call("GET", "/catalog/datacenters").get("dataCenters") or []

        def pool(reading):
            return [{k: g.get(k) for k in ("id", "secure", "community", "availability", "price", "dataCenters")}
                    for g in reading or [] if isinstance(g, dict) and g.get("pool") == pv.POOL]

        def listed(g):
            return sorted({d.get("id") for d in g.get("dataCenters") or [] if isinstance(d, dict)})
        s_by = {g["id"]: listed(g) for g in pool(secure)}
        c_all = pv.catalog_listed(community)
        res = {"pool": pv.POOL, "secure": pool(secure), "community": pool(community),
               "secure_by_type": s_by, "community_union": sorted(c_all) if c_all is not None else None,
               "complete": pv.catalog_listed(secure) is not None and c_all is not None,
               "data_centers": [{k: d.get(k) for k in ("id", "region", "networkVolumeTypes", "compliance")} for d in dcs]}
        if res["complete"]:
            c = set(c_all)
            res["restricted"] = [d for d in s_by.get("NVIDIA RTX A5000", []) if d not in c]
            res["wide"] = sorted({d for ds in s_by.values() for d in ds} - c)
            res["both_clouds"] = sorted({d for ds in s_by.values() for d in ds} & c)
        out(res)
        return 0 if res["complete"] else 6

    def create_preset(self):
        """D6, D7 (§6): the volume of the preset created when missing, reused when there, an error when two; then the
        endpoint, disarmed, under BASE-<6 hex>, a new name at every creation; the entry of servers.json. On a network
        volume the volume and the data center of the preset."""
        a, p = self.a, self.preset
        name = "%s-%s" % (a.name, secrets.token_hex(SUFFIX_BYTES))
        for _ in range(5):
            if not self.rp.exists(name):
                break
            name = "%s-%s" % (a.name, secrets.token_hex(SUFFIX_BYTES))
        else:
            raise pv.ProviderError("create: no free name for %s" % a.name)
        glob = pv.is_global(p)
        vname = p["volume"]["name"]
        vols = [v for v in self.rp.volumes(p) if v.get("name") == vname]
        if len(vols) > 1:
            raise pv.ProviderError("create: %d volumes named %s: one only" % (len(vols), vname))
        if not glob and vols and vols[0].get("dataCenter") != p["data_center"]:
            raise pv.ProviderError("create: the volume %s is not in %s" % (vname, p["data_center"]))
        vol_body = {"name": vname} if glob else {"name": vname, "size": p["volume"]["size_gb"],
                                                 "dataCenter": p["data_center"], "type": p["volume"]["class"]}
        route = "/global-volumes" if glob else "/network-volumes"
        if a.dry_run:
            body = pv.create_body(name, "<volume>", p["data_center"], preset=p)
            out({"dry_run": True, "name": name, "volume": vols[0] if vols else {"create": route, "body": vol_body},
                 "endpoint": dict(body, env="<base env, %d keys>" % len(body["env"]))})
            return 0
        try:
            vol = vols[0] if vols else self.rp.call("POST", route, body=vol_body)
        except pv.ProviderError as exc:
            out(dict({"create": name, "volume_created": False,
                      "stop": "volumes:write refused (D10): stop for Davide" if exc.http == 403 else None},
                     **pv.closed(exc)))
            return 4
        ep = self.rp.call("POST", "/serverless", body=pv.create_body(name, vol["id"], p["data_center"], preset=p))
        out({"create": name, "preset": a.preset, "endpoint": ep.get("id"), "volume": vol.get("id"),
             "volume_created": not vols, "origin": "image", "data_centers": ep.get("dataCenterIds"),
             "workers": ep.get("workers"),
             "servers_json": {"kind": "runpod", "preset": a.preset, "resource": name,
                              "url": "https://%s.api.runpod.ai" % ep.get("id"), "key_env": ["RUNPOD_API_KEY"]}})
        return 0

    def receipts_dir(self):
        d = getattr(self.a, "receipts_dir", None)
        if not d:
            raise pv.ProviderError("--receipts-dir: the directory of the receipts of the volumes")
        return d

    def volume_id(self):
        mounts = (self.rp.endpoint().get("mounts") or {}).get("global") or []
        return mounts[0].get("volumeId") if len(mounts) == 1 and isinstance(mounts[0], dict) else None

    def session_log(self):
        path = self.environ.get(wl.LOG_ENV)
        return path, SessionLog()

    def populate_global(self):
        """App. C.5: the populate of a global volume, its readiness, then the wait for the line of the cache."""
        a = self.a
        arm = self.arm_row()
        if arm is None:
            out({"code": "invalid_setting", "detail": "populate runs inside session.py run (no arm row)"})
            return 2
        levers = str(arm.get("levers") or "").split(",")
        if not arm.get("allow_download") or "compile-cache-populate" not in levers:
            out({"code": "invalid_setting", "detail": "populate of a global volume: --allow-download and the lever "
                 "compile-cache-populate"})
            return 2
        removed = pv.remove_receipt(self.receipts_dir(), self.preset)
        t_arm, until = float(arm["t_arm"]), float(arm["until"])
        deadline = t_arm + READY_POPULATE_S
        path, log = self.session_log()
        rules = wl.StartRules() if path else None
        inf, w = self.inference(), self.watch(s1=True)
        res = self.live.res = {"populate": a.name, "preset": a.preset, "receipt_removed": removed,
                               "deadline_from_arm_s": round(deadline - t_arm, 1), "worker_log": bool(path)}
        tries, last_read, outcome = inf.start_wait(), None, None
        try:
            while True:
                stop = self.volume_stop(path, log, rules)
                if stop:
                    raise dv.Violation(stop)
                cut = self.interrupted(log, getattr(a, "interrupt_after_bytes", None))
                if cut is not None:
                    res["interrupted"] = cut
                    outcome = "interrupted"
                    break
                if last_read is None or self.clock() - last_read >= POPULATE_READ_EVERY_S:
                    last_read = self.clock()
                    self.read_quiet(w, no_unhealthy=True)
                left = deadline - self.clock()
                if left <= 0:
                    raise dv.Violation("not ready within %d s of the arm" % READY_POPULATE_S)
                r = inf.attempt(timeout=min(POPULATE_GET_S, left))
                if r.get("edge"):
                    res["edge"] = r["edge"]
                    raise dv.Violation("refused at the edge: HTTP %d" % r["status"])
                body = r.get("body")
                ids = [m.get("id") for m in body.get("data", [])] if isinstance(body, dict) else []
                if r.get("status") == 200 and dv.MODEL in ids:
                    self.t_ready = self.clock()
                    res["ready"] = {"ready": True, "since_arm_s": round(self.clock() - t_arm, 1)}
                    break
                self.sleep(5)
            if outcome is None:
                outcome = self.wait_cache(inf, w, log, path, rules, until, res)
        except dv.Violation as exc:
            res["violation"] = str(exc)
            outcome = "negative"
        res.update(tries=len(tries), readings=len(w.readings), read_errors=w.read_errors,
                   volume=self.volume_summary(log), facts=list(self.facts))
        res["outcome"] = outcome
        out(res)
        return 0 if outcome in ("cache", "interrupted") else 6

    def wait_cache(self, inf, w, log, path, rules, until, res):
        """After readiness: a GET every CACHE_GET_S (never an interval of 60 s without one) and the log, until the line
        of the cache, a negative outcome, CACHE_WAIT_S after readiness or 60 s before the end of the window."""
        end = min(self.t_ready + CACHE_WAIT_S, until - CACHE_END_MARGIN_S)
        gets, gap = 0, 0.0
        last_get = self.clock()
        while True:
            stop = self.volume_stop(path, log, rules)
            if stop:
                raise dv.Violation(stop)
            caches = [e for e in log.events("mdf_volume") if e.get("phase") == "cache" and "use" not in e]
            if caches:
                c = caches[-1]
                res["cache"] = {k: c.get(k) for k in ("ok", "sha256", "bytes", "seconds", "gpu", "reason", "worker")}
                res["cache_wait"] = {"gets": gets, "max_gap_s": round(gap, 1)}
                if c.get("ok"):
                    return "cache"
                raise dv.Violation("the cache was not written to the volume: %s" % c.get("reason"))
            if self.clock() >= end:
                res["cache_wait"] = {"gets": gets, "max_gap_s": round(gap, 1)}
                raise dv.Violation("no line of the cache within %d s of readiness" % round(end - self.t_ready))
            inf.attempt(timeout=CACHE_GET_S)
            gets += 1
            now = self.clock()
            gap, last_get = max(gap, now - last_get), now
            self.read_quiet(w, no_unhealthy=True)
            self.sleep(max(0.0, CACHE_GET_S - (self.clock() - now)))

    def volume_stop(self, path, log, rules):
        """The fast stop of `populate` and `verify-volume`: the first `mdf_placement_refused`, an inert mode of the
        volume, a stop of `worker_logs.StartRules`; None while none came."""
        if not path:
            return None
        try:
            log.feed(path)
        except OSError as exc:
            return "the log of the session cannot be read: %s" % type(exc).__name__
        refused = log.events("mdf_placement_refused")
        if refused:
            r = refused[0]
            self.fact("worker_refused", r.get("worker"), worker=r.get("worker"), code=r.get("code"),
                      data_center=r.get("data_center"), since_arm=r.get("since_arm"))
            return "the worker %s was refused by its data center (%s)" % (r.get("worker"), r.get("code"))
        inert = [e for e in log.events("mdf_inert") if e.get("code") in INERT_VOLUME]
        if inert:
            return "the volume: %s" % inert[0]["code"]
        if rules is not None:
            return rules.feed(path)
        return None

    @staticmethod
    def interrupted(log, limit):
        """P2a (`--interrupt-after-bytes N`): the first `fetch` line over N bytes, else None."""
        if limit is None:
            return None
        for e in log.events("mdf_volume"):
            if e.get("phase") == "fetch" and (e.get("bytes") or 0) > limit:
                return {"file": e.get("file"), "bytes": e.get("bytes"), "since_arm": e.get("since_arm")}
        return None

    @staticmethod
    def volume_summary(log):
        """The `mdf_volume` lines of the session by phase, without the progress of the fetches."""
        lines = [e for e in log.events("mdf_volume") if not (e.get("phase") == "fetch" and e.get("step") == "progress")]
        return {"lines": lines[-80:], "placement": log.events("mdf_placement")[-5:],
                "refused": log.events("mdf_placement_refused")[-5:], "gpu": log.events("mdf_gpu")[-3:]}

    def verify_volume(self):
        """P2v, P3v (App. C.5): a cold start without a download; the receipt only after the lines `verify` and `tree`
        of an admitted worker, its caches verified on their content, and readiness from the copied weights."""
        a = self.a
        arm = self.arm_row()
        if arm is None or not pv.is_global(self.preset):
            out({"code": "invalid_setting", "detail": "verify-volume runs inside session.py run --preset (a preset on "
                 "a global volume)"})
            return 2
        if arm.get("allow_download"):
            out({"code": "invalid_setting", "detail": "verify-volume is a start without a download"})
            return 2
        receipts = self.receipts_dir()
        t_arm = float(arm["t_arm"])
        path, log = self.session_log()
        rules = wl.StartRules() if path else None
        inf, w = self.inference(), self.watch(s1=True)
        res = self.live.res = {"verify_volume": a.name, "preset": a.preset, "worker_log": bool(path)}
        receipt, outcome = None, "negative"
        try:
            if not path:
                raise dv.Violation("no log of the session: the volume cannot be verified")
            r = self.ready_volume(inf, w, log, path, rules, t_arm + READY_WITHIN_S)
            res["ready"] = r
            doc = self.receipt_doc(log, arm)
            res["checks"] = doc.pop("_checks")
            receipt = str(pv.write_receipt(receipts, self.preset, doc))
            res["receipt"] = {k: doc[k] for k in ("volume_name", "manifest_sha256", "caches", "inventory_sha256",
                                                    "data_center", "gpu", "verified_at")}
            outcome = "verified"
        except dv.Violation as exc:
            res["violation"] = str(exc)
            res["receipt_removed"] = pv.remove_receipt(receipts, self.preset)
        res.update(receipt_path=receipt, outcome=outcome, readings=len(w.readings), read_errors=w.read_errors,
                   volume=self.volume_summary(log), facts=list(self.facts))
        out(res)
        return 0 if outcome == "verified" else 6

    def ready_volume(self, inf, w, log, path, rules, deadline):
        tries, last_read = inf.start_wait(), None
        while True:
            stop = self.volume_stop(path, log, rules)
            if stop:
                raise dv.Violation(stop)
            if last_read is None or self.clock() - last_read >= READY_READ_EVERY_S:
                last_read = self.clock()
                self.read_quiet(w, no_unhealthy=True)
            left = deadline - self.clock()
            if left <= 0:
                raise dv.Violation("not ready within %d s of the arm" % READY_WITHIN_S)
            r = inf.attempt(timeout=min(READY_GET_S, left))
            if r.get("edge"):
                raise dv.Violation("refused at the edge: HTTP %d" % r["status"])
            body = r.get("body")
            ids = [m.get("id") for m in body.get("data", [])] if isinstance(body, dict) else []
            if r.get("status") == 200 and dv.MODEL in ids:
                self.t_ready = self.clock()
                log.feed(path)
                return {"ready": True, "tries": len(tries)}
            self.sleep(5)

    def receipt_doc(self, log, arm):
        """The receipt from the lines of the one worker that served: admitted, sentinel ok, `verify` ok with the manifest
        of this checkout, `tree` without extraneous files, the caches of the levers verified on content."""
        served = [e for e in log.events("mdf_volume") if e.get("phase") == "verify" and e.get("ok")]
        if not served:
            raise dv.Violation("no line verify of the volume: never a receipt without it")
        worker = served[-1]["worker"]
        placed = [e for e in log.events("mdf_placement", worker) if e.get("admitted")]
        trees = [e for e in log.events("mdf_volume", worker) if e.get("phase") == "tree"]
        sentinel = [e for e in log.events("mdf_volume", worker) if e.get("phase") == "sentinel"]
        checks = {"admitted": bool(placed), "tree": bool(trees) and trees[-1].get("extraneous") == 0,
                  "sentinel": bool(sentinel) and sentinel[-1].get("state") == "ok",
                  "manifest": served[-1].get("manifest_sha256") == pv.weights_sha256()}
        if not all(checks.values()):
            raise dv.Violation("the volume is not verified: %s" % sorted(k for k, v in checks.items() if not v))
        named = [x.partition(":")[2] for x in str(arm.get("levers") or "").split(",") if x.startswith("compile-cache:")]
        caches = sorted({e.get("sha256") for e in log.events("mdf_volume", worker)
                         if e.get("phase") == "cache" and e.get("ok") and e.get("use") and e.get("sha256") in named})
        gpu = log.events("mdf_gpu", worker)
        vid = self.volume_id()
        if vid is None:
            raise dv.Violation("the endpoint mounts no single global volume")
        return {"volume_id": vid, "volume_name": self.preset["volume"]["name"],
                "manifest_sha256": served[-1]["manifest_sha256"], "caches": caches,
                "inventory_sha256": trees[-1].get("inventory_sha256"), "worker": worker,
                "data_center": placed[-1].get("data_center"), "gpu": (gpu[-1].get("names") if gpu else None),
                "arm_id": arm.get("arm_id"), "verified_at": iso(self.clock()), "_checks": checks}

    def probe_placement(self):
        """P2g (App. C.7): the client that dies after the refusal; the module docstring and `PlacementJudge`."""
        a = self.a
        arm = self.arm_row()
        if arm is None or not pv.is_global(self.preset) or (arm.get("fault") or "") not in PLACEMENT_FAULTS:
            out({"code": "invalid_setting", "detail": "probe-placement runs inside session.py run --preset (a preset on "
                 "a global volume) with --fault placement-refused-exit or placement-refused-stay"})
            return 2
        path = self.environ.get(wl.LOG_ENV)
        if not path:
            out({"code": "invalid_setting", "detail": "probe-placement counts the starts in the log of the session"})
            return 2
        behaviour = arm["fault"].rpartition("-")[2]
        t_arm, until = float(arm["t_arm"]), float(arm["until"])
        judge = PlacementJudge(behaviour, t_arm, until, arm["rate"], arm.get("tail_s") or 0)
        log = SessionLog()
        inf, w = self.inference(), self.watch(s1=True)
        res = self.live.res = {"probe_placement": a.name, "behaviour": behaviour, "t_arm": t_arm, "until": until,
                               "deadline_t0_s": round(judge.deadline - t_arm, 1), "rows": judge.rows}
        verdict, last_read = None, None
        inf.start_wait()
        try:
            while True:                                 # 1. until the first refusal: a GET every 15 s
                log.feed(path)
                if log.events("mdf_placement_refused"):
                    break
                if self.clock() - t_arm >= REFUSAL_WITHIN_S:
                    verdict = ("undetermined", "no refusal within %d s of the arm" % REFUSAL_WITHIN_S)
                    break
                t = self.clock()
                inf.attempt(timeout=PROBE_GET_S)
                if last_read is None or self.clock() - last_read >= PROBE_READ_S:
                    last_read = self.clock()
                    got = self.read_quiet(w, no_unhealthy=True)
                    if got is not None and judge.armed is None and got[0].get("workers_max") is not None:
                        judge.armed = judge.armed_max = max(1, got[0]["workers_max"])     # the max of the arm
                self.sleep(max(0.0, PROBE_GET_S - (self.clock() - t)))
            refused = log.events("mdf_placement_refused")
            res["refusal"] = refused[0] if refused else None
            patches = []
            call = self.rp.call

            def counted(method, route, *args, **kwargs):          # the PATCHes of this provider after the refusal
                if method == "PATCH":
                    patches.append({"route": route, "t": round(self.clock(), 3)})
                return call(method, route, *args, **kwargs)
            self.rp.call = counted
            while verdict is None:                      # 2. no request, no PATCH, no disarm: readings only
                t = self.clock()
                try:
                    reading, _ = w.read(no_unhealthy=True)
                except pv.ProviderError as exc:
                    w.read_errors.append(pv.closed(exc))
                    reading = None
                except dv.Violation as exc:
                    verdict = ("negative", str(exc))
                    break
                log.feed(path)
                starts = placement_starts(log.entries, now_s=t - t_arm)
                verdict = judge.step(t, reading, starts, len(patches))
                if verdict is not None:
                    break
                nxt = t + PROBE_READ_S
                if judge.t0 is not None:
                    nxt = min(nxt, judge.t0 + QUIET_S)
                self.sleep(max(0.0, nxt - self.clock()))
            res["patches_after_refusal"] = patches
        except dv.Violation as exc:
            verdict = ("negative", str(exc))
        starts = placement_starts(log.entries, now_s=self.clock() - t_arm)
        res.update(outcome=verdict[0], reason=verdict[1], starts=starts,
                   t0_since_arm_s=None if judge.t0 is None else round(judge.t0 - t_arm, 1),
                   cents_estimate=judge.rows[-1]["cents"] if judge.rows else None,
                   placement=self.placement_facts(log, w), read_errors=w.read_errors, facts=list(self.facts))
        out(res)
        return {"positive": 0, "negative": 6}.get(verdict[0], dv.INCONCLUSIVE_EXIT)

    def placement_facts(self, log, w):
        """D3: the data center the worker read (`mdf_placement`) and the one of the REST API, for every worker."""
        api = {}
        for r in w.readings:
            for x in (r["state"].get("workers") or []):
                if x.get("data_center"):
                    api[x.get("id")] = x.get("data_center")
        rows = []
        for e in log.events("mdf_placement"):
            rows.append({"worker": e.get("worker"), "since_arm": e.get("since_arm"), "data_center": e.get("data_center"),
                         "api_data_center": api.get(e.get("worker")), "admitted": e.get("admitted"),
                         "runpod_variables": e.get("runpod_variables"),
                         "match": e.get("data_center") is not None and e.get("data_center") == api.get(e.get("worker"))})
        return {"workers": rows, "d3_stop": bool(rows) and not all(r["match"] for r in rows)}

    def delete_volume(self):
        """D6: the global volume of the preset, only with `--confirm` its name, never while an endpoint mounts it; the
        receipt goes with it. RunPod deletes it for good (its data too)."""
        a, p = self.a, self.preset
        if not pv.is_global(p) or a.confirm != p["volume"]["name"]:
            out({"code": "invalid_setting", "detail": "delete-volume --preset P --confirm <the name of its volume>"})
            return 2
        vols = [v for v in self.rp.volumes(p) if v.get("name") == p["volume"]["name"]]
        if len(vols) != 1:
            out({"delete_volume": a.confirm, "found": len(vols), "deleted": False})
            return 6
        vid = vols[0]["id"]
        mounting = []
        for e in self.rp.endpoints():
            ep = self.rp.call("GET", "/serverless/" + e["id"])
            if vid in [m.get("volumeId") for m in (ep.get("mounts") or {}).get("global") or [] if isinstance(m, dict)]:
                mounting.append(ep.get("name"))
        if mounting:
            out({"delete_volume": a.confirm, "deleted": False, "mounted_by": mounting})
            return 6
        self.rp.call("DELETE", "/global-volumes/" + vid)
        out({"delete_volume": a.confirm, "deleted": True, "receipt_removed": pv.remove_receipt(self.receipts_dir(), p)})
        return 0

    BILLING_PARTS = ("podGpuAmount", "podCpuAmount", "podDiskAmount", "serverlessGpuAmount", "serverlessCpuAmount",
                     "serverlessDiskAmount", "storageStandardAmount", "storageHighPerformanceAmount", "endpointAmount",
                     "clusterGpuAmount", "clusterDiskAmount", "clusterNetworkingAmount")

    def billing(self):
        """D9 (§7, H.7): the hourly records of the network volumes, of the whole account and of the endpoints named,
        on the same closed hours; amounts as decimal strings; an hour without a record is "no record", never 0;
        `serverlessFeeAmount` reported, never summed; the residual of the total over its listed parts. No division."""
        a = self.a
        since, until = a.since, a.until
        now = datetime.fromtimestamp(self.clock(), timezone.utc)
        hours = closed_hours(since, until, now)
        params = {"startTime": since, "endTime": until, "bucketSize": "hour"}
        nv = self.rp.call("GET", "/billing/network-volumes", params=params)
        total = self.rp.call("GET", "/billing", params=params)
        res = {"billing": {"since": since, "until": until, "closed_hours": hours},
               "network_volumes": by_hour(nv.get("records"), hours, ("totalAmount", "standardAmount",
                                                                     "highPerformanceAmount"), "networkVolumeId"),
               "total": by_hour(total.get("records"), hours, ("totalAmount", "serverlessFeeAmount")
                                + self.BILLING_PARTS)}
        for hour, row in res["total"].items():
            if row == "no record":
                continue
            for rec in row:
                parts = sum((Decimal(rec[k]) for k in self.BILLING_PARTS if rec.get(k) is not None), Decimal(0))
                rec["residual"] = str(Decimal(rec["totalAmount"]) - parts) if rec.get("totalAmount") is not None else None
                fee = rec.get("serverlessFeeAmount")
                rec["residual_with_fee"] = (str(Decimal(rec["totalAmount"]) - parts - Decimal(fee))
                                            if fee is not None and rec.get("totalAmount") is not None else None)
        res["endpoints"] = {}
        for name in a.endpoint or []:
            ep = self.rp.endpoint(name)
            rows = self.rp.call("GET", "/billing/serverless", params=dict(params, serverlessId=ep["id"]))
            res["endpoints"][name] = by_hour(rows.get("records"), hours, ("amount", "totalAmount", "gpuAmount",
                                                                          "cpuAmount", "diskAmount"), "serverlessId")
        out(res)
        return 0


class SessionLog(wl.Tail):
    """Every line of the log of the session read so far, parsed (`worker_logs.parse`): the volume lines, the gate, the
    starts of the module (MFL056)."""

    def __init__(self):
        super().__init__()
        self.entries = []

    def feed(self, path):
        for text in self.lines(path):
            e = wl.parse(text)
            if e is not None:
                self.entries.append(e)
        return self.entries

    def events(self, name, worker=None):
        """The JSON events `name` of the workers (never the lines of the session), each with its worker and time."""
        return [dict(e["event"], worker=e["worker"], since_arm=e["since_arm"]) for e in self.entries
                if e["event"] is not None and e["source"] != "session" and e["event"].get("event") == name
                and (worker is None or e["worker"] == worker)]


def placement_starts(entries, now_s=None):
    """The starts of the boot module on each worker of a window, from the lines of the log of the session (App. C.7,
    point 3; one function for the driver and for the observer of P2g). A start opens at its `mdf_placement` line, or
    before it at "create container" or "start container" of the same worker (the `mdf_placement` that follows is the
    same start); it closes at the first of `mdf_placement_exit`, "stop container", "remove container", a new start on
    the same worker and the worker listed outside RUNNING (GONE included). The silence of the log closes nothing. The
    life of a worker runs from its first opening to its last closing (to `now_s`, seconds since the arm, while a start is
    open), counted once. A worker listed without a container has no start: a fact, not a sign. A system line that opens,
    or an `mdf_placement`, is the same start while its container has written nothing else (create, then start, then the
    gate); after a line of the container, it is a new start (on 20/11 the restart came after the lines of the first).

    `gaps` (SOL-DIFF-B1, C.7 point 3): the holes in what the follower read, each a reason never to judge the count
    complete: every `follower_error` of the session (`where` `logs`, a stream of a worker failed, or `workers`, a listing
    failed), and a worker whose log ended (`logs_gone`) before any line of its own was read."""
    workers, order, gaps, read = {}, [], [], set()

    def rec(wid):
        if wid not in workers:
            workers[wid] = {"starts": 0, "open": None, "placed": False, "ran": False, "first_s": None, "last_s": None,
                            "closes": []}
            order.append(wid)
        return workers[wid]

    def open_(r, t, placed, why):
        r["starts"] += 1
        r["open"], r["placed"], r["ran"] = t, placed, placed
        r["first_s"] = t if r["first_s"] is None else r["first_s"]
        r["opens"] = r.get("opens", []) + [[t, why]]

    def close(r, t, why):
        if r["open"] is None:
            return
        r["open"], r["placed"], r["ran"] = None, False, False
        r["last_s"] = t
        r["closes"].append([t, why])

    for e in entries:
        if e is None:
            continue
        if e.get("source") == "session":
            kind = (e.get("event") or {}).get("event")
            if kind == "follower_error":
                gaps.append({"since_arm": e.get("since_arm"), "where": e["event"].get("where"),
                             "error": e["event"].get("error")})
            elif kind == "logs_gone" and e.get("worker") not in read:
                gaps.append({"since_arm": e.get("since_arm"), "where": "logs", "worker": e.get("worker"),
                             "error": "never_read"})
        elif e.get("worker") not in (None, "", "-"):
            read.add(e["worker"])
        if e.get("since_arm") is None or e.get("worker") in (None, "", "-"):
            continue
        wid, t, source, line = e["worker"], e["since_arm"], e.get("source"), e.get("line") or ""
        ev = e.get("event") or {}
        name = ev.get("event") if source != "session" else None
        if source == "system" and SYSTEM_OPEN.match(line):
            r = rec(wid)
            if r["open"] is not None and not r["ran"]:
                continue                                 # the same start: its container has written nothing yet
            close(r, t, "new start")
            open_(r, t, False, line.split(" for ")[0][:40])
        elif source == "system" and SYSTEM_CLOSE.match(line):
            if wid in workers:
                close(workers[wid], t, line.split(" ")[0] + " " + line.split(" ")[1])
        elif name == "mdf_placement":
            r = rec(wid)
            if r["open"] is not None and not r["placed"]:
                r["placed"] = r["ran"] = True
            else:
                close(r, t, "new start")
                open_(r, t, True, "mdf_placement")
        elif name == "mdf_placement_exit":
            if wid in workers:
                close(workers[wid], t, "mdf_placement_exit")
        elif source == "session" and ev.get("event") == "worker" and wid in workers:
            if str(ev.get("status") or "").upper() != "RUNNING":
                close(workers[wid], t, "listed %s" % ev.get("status"))
        elif source == "container" and wid in workers and workers[wid]["open"] is not None:
            workers[wid]["ran"] = True                   # the container of this start has run
    out_ = {}
    for wid in order:
        r = workers[wid]
        end = r["open"] if r["open"] is not None else r["last_s"]
        if r["open"] is not None and now_s is not None:
            end = now_s
        life = None if r["first_s"] is None or end is None else round(end - r["first_s"], 1)
        out_[wid] = {"starts": r["starts"], "open": r["open"] is not None, "first_s": r["first_s"],
                     "last_s": r["last_s"], "life_s": life, "opens": r.get("opens", []), "closes": r["closes"]}
    return {"workers": out_, "starts": sum(r["starts"] for r in out_.values()),
            "open": [w for w, r in out_.items() if r["open"]], "gaps": gaps}


def gap_text(gaps):
    """The reason of an outcome undetermined by the gaps of `placement_starts`: their kinds, counted."""
    kinds = {}
    for g in gaps:
        k = "%s %s" % (g.get("where"), g.get("error"))
        kinds[k] = kinds.get(k, 0) + 1
    return ", ".join("%s x%d" % (k, n) for k, n in sorted(kinds.items()))


class PlacementJudge:
    """The outcome of P2g (App. C.7 points 4-5 with the errata E-2 and E-3 of the run). `step` takes one reading of the
    state (or None when it failed), the starts of `placement_starts` and the PATCHes counted after the refusal, and
    gives None while the outcome is open, else ("positive" | "negative" | "undetermined", reason).

    - negative: a start on a worker other than the first (a replacement); more starts than MAX_STARTS of the behaviour
      (5 with exit, 1 with stay); the life of a worker over MAX_LIFE_S; `workers.max` over that of the arm; no T0 by the
      deadline `until - QUIET_S`, never moved; in the quiet a start, a worker RUNNING or `workers.max` not 0 again;
    - undetermined: a reading missing or without `workers.max`, a PATCH of ours after the refusal, the window over
      before the outcome, a worker INITIALIZING at the end of the quiet (E-3), a gap of the follower in the log
      (`placement_starts` `gaps`: a failed reading of the logs or of the workers, C.7 point 3; SOL-DIFF-B1);
    - positive: RunPod set `workers.max` exactly to 0 by itself, in a complete reading with every start closed and no
      worker RUNNING, by the deadline (T0); then QUIET_S of complete readings with `workers.max` 0, no start, no RUNNING,
      ended by `until`, and no worker INITIALIZING or RUNNING at its end. UNHEALTHY suspends nothing (the facts of the
      Watch). A `workers.max` lower and not 0 is a fact: the probe waits for 0 until the deadline.

    Each row holds the time, the states, `workers.max`, the version, the starts and the lives, and the estimate of the
    time component of the ledger in cents, `_up((t - t_arm + tail_s) x rate x 100)` (E-2: the precision of the ledger);
    the canonical close stays `serverspend.unclean_cents`."""

    def __init__(self, behaviour, t_arm, until, rate, tail_s, armed_max=1):
        self.behaviour, self.t_arm, self.until = behaviour, float(t_arm), float(until)
        self.rate, self.tail = Decimal(str(rate)), Decimal(str(tail_s))
        self.deadline = self.until - QUIET_S
        self.armed_max, self.armed = armed_max, None
        self.first, self.t0, self.t0_starts = None, None, None
        self.rows, self.reduced = [], []

    def cents(self, t):
        return serverspend._up((Decimal(str(t)) - Decimal(str(self.t_arm)) + self.tail) * self.rate * 100)

    def row(self, t, reading, starts):
        r = {"t": round(t, 3), "since_arm_s": round(t - self.t_arm, 1), "cents": str(self.cents(t)),
             "starts": starts["starts"], "open": list(starts["open"]),
             "lives": {w: x["life_s"] for w, x in starts["workers"].items()}}
        if reading is not None:
            r.update(workers_max=reading.get("workers_max"), version=reading.get("version"),
                     summary=reading.get("summary"), states=[[x.get("id"), x.get("status"), x.get("data_center")]
                                                             for x in reading.get("workers") or []])
        self.rows.append(r)
        return r

    def step(self, t, reading, starts, patches):
        self.row(t, reading, starts)
        if t >= self.until:
            return "undetermined", "the window ended before the outcome"
        if patches:
            return "undetermined", "a PATCH of this provider after the refusal"
        if starts.get("gaps"):                          # SOL-DIFF-B1: a log not read whole proves no count
            return "undetermined", "a gap in the log of the follower: %s" % gap_text(starts["gaps"])
        if reading is None or reading.get("workers_max") is None:
            return "undetermined", "a reading missing or without workers.max"
        workers = list(starts["workers"])
        if self.first is None and workers:
            self.first = workers[0]
        if [x for x in workers if x != self.first]:
            return "negative", "a start on another worker than %s (a replacement)" % self.first
        if starts["starts"] > MAX_STARTS[self.behaviour]:
            return "negative", "%d starts with %s (at most %d)" % (starts["starts"], self.behaviour,
                                                                    MAX_STARTS[self.behaviour])
        lives = [x["life_s"] for x in starts["workers"].values() if x["life_s"] is not None]
        if lives and max(lives) > MAX_LIFE_S:
            return "negative", "the life of a worker over %d s" % MAX_LIFE_S
        wmax = reading["workers_max"]
        if wmax > self.armed_max:
            return "negative", "workers.max %s over that of the arm" % wmax
        running = pv.running_count(reading)
        if self.t0 is None:
            if 0 < wmax < self.armed_max and not self.reduced:
                self.reduced.append(round(t - self.t_arm, 1))     # a fact: lower, not 0
            if wmax == 0 and not starts["open"] and running == 0 and t <= self.deadline:
                self.t0, self.t0_starts = t, starts["starts"]
                return None
            if t > self.deadline:
                return "negative", "workers.max not set to 0 by RunPod by the deadline (+%d s)" % round(
                    self.deadline - self.t_arm)
            return None
        if wmax != 0:
            return "negative", "workers.max %s again in the quiet" % wmax
        if starts["starts"] != self.t0_starts or starts["open"]:
            return "negative", "a start in the quiet"
        if running:
            return "negative", "a worker RUNNING in the quiet"
        if t - self.t0 >= QUIET_S:
            states = [str(x.get("status") or "").upper() for x in reading.get("workers") or []]
            if "INITIALIZING" in states:
                return "undetermined", "a worker INITIALIZING at the end of the quiet (E-3)"
            return "positive", "workers.max set to 0 by RunPod at +%.1f s, then %d s of quiet" % (
                self.t0 - self.t_arm, QUIET_S)
        return None


def combine_placement(driver, observer):
    """P2g: the outcome of the driver, undetermined when the observer counted other starts on the workers, or when the
    log of either one has a gap (`placement_starts` `gaps`, SOL-DIFF-B1), even with the same counts."""
    d = {w: x["starts"] for w, x in (driver.get("starts") or {}).get("workers", {}).items()}
    o = {w: x["starts"] for w, x in (observer.get("starts") or {}).get("workers", {}).items()}
    gaps = {k: list((v.get("starts") or {}).get("gaps") or []) for k, v in (("driver", driver), ("observer", observer))}
    if d != o:
        return {"outcome": "undetermined", "reason": "the driver and the observer counted other starts",
                "driver": d, "observer": o, "gaps": gaps}
    for who in ("driver", "observer"):
        if gaps[who]:
            return {"outcome": "undetermined", "reason": "a gap in the log of the follower of the %s: %s" % (
                who, gap_text(gaps[who])), "driver": d, "observer": o, "gaps": gaps}
    return {"outcome": driver.get("outcome"), "reason": driver.get("reason"), "driver": d, "observer": o, "gaps": gaps}


def preset_of(name):
    """The RunPod preset named by `--preset`, or None; ProviderError for an unknown one or one of another provider."""
    if not name:
        return None
    table = gp.load()
    if name not in table or table[name]["provider"] != "runpod":
        raise pv.ProviderError("--preset: %s is not a RunPod preset of gpu/data/presets.json" % name)
    return table[name]


def closed_hours(since, until, now):
    """The whole UTC hours from `since` to `until` (ISO), only those already over at `now`."""
    def parse(text):
        return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)
    start, end = parse(since).replace(minute=0, second=0, microsecond=0), parse(until)
    out_, h = [], start
    while h.timestamp() + 3600 <= min(end.timestamp(), now.timestamp()):
        out_.append(h.strftime("%Y-%m-%dT%H:%M:%SZ"))
        h = datetime.fromtimestamp(h.timestamp() + 3600, timezone.utc)
    return out_


def by_hour(records, hours, fields, key=None):
    """{hour: [record...] | "no record"} on the closed hours, the amounts as decimal strings (never floats)."""
    found = {}
    for r in records or []:
        if not isinstance(r, dict):
            continue
        t = str(r.get("startTime") or "")
        try:
            hour = datetime.fromisoformat(t.replace("Z", "+00:00")).astimezone(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            continue
        row = {k: (None if r.get(k) is None else str(Decimal(str(r.get(k))))) for k in fields}
        if key:
            row[key] = r.get(key)
        found.setdefault(hour, []).append(row)
    return {h: found.get(h, "no record") for h in hours}


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        with open("/proc/%d/stat" % pid) as fh:
            return fh.read().split(")")[-1].split()[0] != "Z"
    except OSError:
        return False


def parser():
    ap = argparse.ArgumentParser(prog="runpod_endpoint.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--env-file", required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("catalog")
    q.add_argument("--clouds", action="store_true")               # MFL056: both clouds, the lists of P0 (H.6)
    in_session = ("populate", "probe-negative", "probe-valid", "fault-test", "concurrency", "verify-volume",
                  "probe-placement")
    for name in ("create", "align", "verify-pins", "populate", "probe-negative", "probe-valid", "fault-test", "observe",
                 "fault-e", "read-history", "delete", "hold", "concurrency", "releases", "verify-volume",
                 "probe-placement"):
        q = sub.add_parser(name)
        q.add_argument("--name", required=True)
        if name in in_session or name in ("create", "align", "verify-pins", "delete"):
            q.add_argument("--preset")                            # MFL056: a GPU preset of gpu/data/presets.json
        if name in in_session:
            q.add_argument("--spend-ledger")                      # passed by the session: the arm row
            q.add_argument("--receipts-dir")                      # MFL056: passed by the session with --preset
        if name == "populate":
            q.add_argument("--interrupt-after-bytes", type=int)   # MFL056, P2a: a fetch line over N bytes ends it
        if name == "concurrency":
            q.add_argument("--input", required=True)
            q.add_argument("--n", type=int, default=32)
            q.add_argument("--warmup", type=int, default=1)
            q.add_argument("--abandon", type=int, default=0)
            q.add_argument("--probe-while-busy", action="store_true")
        if name == "create":
            q.add_argument("--data-center")                       # without --preset (MFL033); a preset names its own
            q.add_argument("--dry-run", action="store_true")
        if name == "fault-test":
            q.add_argument("--phase", required=True, choices=("A", "B", "D", "A-FB"))
            q.add_argument("--observe-seconds", type=int, default=1200)
        if name in ("observe", "fault-e"):
            q.add_argument("--spend-ledger")
            q.add_argument("--spend-cap-usd")
            q.add_argument("--cap-usd")
        if name == "observe":
            q.add_argument("--closed-utc-hours", type=int, required=True)
            q.add_argument("--read-only", action="store_true")
        if name == "fault-e":
            q.add_argument("--input", required=True)
        if name == "read-history":
            q.add_argument("--since", required=True)
        if name == "hold":
            q.add_argument("--marker", required=True)
    q = sub.add_parser("delete-volume")                           # MFL056, D6: never automatic
    q.add_argument("--preset", required=True)
    q.add_argument("--confirm", required=True)
    q.add_argument("--receipts-dir", required=True)
    q = sub.add_parser("billing")                                 # MFL056, D9: read only
    q.add_argument("--since", required=True)
    q.add_argument("--until", required=True)
    q.add_argument("--endpoint", action="append")
    return ap


def main(argv=None, **inject):
    a = parser().parse_args(argv)
    if a.cmd == "observe" and not a.read_only and not (a.spend_ledger and a.spend_cap_usd and a.cap_usd):
        out({"code": "invalid_setting", "detail": "observe: --read-only, or the ledger and the caps"})
        return 2
    if a.cmd == "fault-e" and not (a.spend_ledger and a.spend_cap_usd and a.cap_usd):
        out({"code": "invalid_setting", "detail": "fault-e: the ledger and the caps"})
        return 2
    try:
        d = Driver(a, **inject)
        fn = {"catalog": d.catalog, "create": d.create, "align": d.align, "verify-pins": d.verify, "populate": d.populate,
              "probe-negative": d.probe_negative, "probe-valid": d.probe_valid, "fault-test": d.fault_test,
              "observe": d.observe, "fault-e": d.fault_e, "read-history": d.read_history, "delete": d.delete,
              "hold": d.hold_command, "concurrency": d.concurrency, "releases": d.releases,
              "verify-volume": d.verify_volume, "probe-placement": d.probe_placement, "delete-volume": d.delete_volume,
              "billing": d.billing}[a.cmd]
        return dv.run_driver(fn, d.live, out)                 # SIGINT and SIGTERM: the result so far (c7.13)
    except pv.ProviderError as exc:                                  # MFL050 (f): its closed fields
        out(dict({"code": "provider_error"}, **pv.closed(exc)))
        return 4


if __name__ == "__main__":
    sys.exit(main())
