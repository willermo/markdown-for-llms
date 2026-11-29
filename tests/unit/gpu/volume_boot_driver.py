#!/usr/bin/env python3
"""The change of worker between readiness and the request (MFL056, SOL-R1, D.1 of the plan): two real processes of
`gpu/volume_boot.py` with the real watchdog, A admitted and B outside the data centers admitted, and a fake load
balancer that applies the contract of the health check of RunPod (`runpod.interfaces.0007` of the GPU corpus: 200 is
healthy, anything else or no answer is not). Runs outside the pytest process (whose guard refuses `connect`) and
prints one JSON object: for each variant the bytes of the body that reached A and B and the outcome of the request.

    python -I -B volume_boot_driver.py            the scenarios
    python -I -B volume_boot_driver.py worker     one worker (its environment from the parent)
"""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
BODY = b'{"model": "datalab-to/surya-ocr-2.5", "messages": [{"role": "user", "content": "' + b"x" * 4000 + b'"}]}'


def worker():
    sys.path.insert(0, str(ROOT))
    from markdown_for_llms.gpu import volume_boot as vb
    wdm = vb.load_watchdog(ROOT / "markdown_for_llms" / "gpu" / "watchdog.py")
    vb.start(os.environ, wdm=wdm, volume_kw={"mount": "/nonexistent-mdf-volume", "root": "/nonexistent-mdf-volume/v1"})
    while True:
        time.sleep(3600)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def spawn(port, dc, log):
    env = {"PATH": os.environ.get("PATH", "/usr/bin"), "PORT": str(port), "MDF_PROVIDER": "runpod",
           "HF_HOME": "/tmp/mdf-vb-driver-hf-%d" % port, "MDF_DATA_CENTERS": "CA-MTL-1,EU-SE-1",
           "MDF_REFUSED_WORKER": "stay", "MDF_VOLUME": "/nonexistent-mdf-volume/v1",
           "MDF_WEIGHTS": json.dumps({"schema": 1, "model": "m", "revision": "r", "files": []}), "RUNPOD_DC_ID": dc}
    return subprocess.Popen([sys.executable, "-I", "-B", __file__, "worker"], env=env, stdout=subprocess.DEVNULL,
                            stderr=log, start_new_session=True)


def health(port):
    """The status of `GET /health`, or None when nothing answers (no process listening)."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2) as s:
            s.sendall(b"GET /health HTTP/1.1\r\nHost: w\r\nConnection: close\r\n\r\n")
            data = s.recv(64)
        return int(data.split(b" ")[1])
    except (OSError, ValueError, IndexError):
        return None


def post(port):
    """A request with BODY to `port`: (bytes of the body sent to that process, outcome)."""
    try:
        s = socket.create_connection(("127.0.0.1", port), timeout=5)
    except OSError as exc:
        return 0, "refused: %s" % type(exc).__name__
    with s:
        head = ("POST /v1/chat/completions HTTP/1.1\r\nHost: w\r\nContent-Type: application/json\r\n"
                "Content-Length: %d\r\nConnection: close\r\n\r\n" % len(BODY)).encode()
        s.sendall(head)
        try:
            s.sendall(BODY)
            sent = len(BODY)
        except OSError:
            sent = 0
        try:
            status = int(s.recv(64).split(b" ")[1])
        except (OSError, ValueError, IndexError):
            status = None
    return sent, "status %s" % status


def balancer(workers, respect=True):
    """The target of a request: a worker whose health is 200 (the contract), or with `respect` False the last worker
    whatever its health (a balancer that ignores the contract)."""
    if not respect:
        return workers[-1]
    healthy = [w for w in workers if health(w) == 200]
    return healthy[0] if healthy else None


def scenarios():
    out = {"variants": {}}
    log = open(os.devnull, "wb")
    for variant in ("joins", "replaces", "ignores_contract"):
        pa, pb = free_port(), free_port()
        a = spawn(pa, "CA-MTL-1", log)
        procs = [a]
        try:
            deadline = time.monotonic() + 60
            while health(pa) != 200 and time.monotonic() < deadline:
                time.sleep(0.2)
            ready = health(pa) == 200
            # readiness seen on A; B arrives between the probe of readiness and the request
            b = spawn(pb, "US-TX-3", log)
            procs.append(b)
            time.sleep(3)
            if variant == "replaces":
                os.killpg(a.pid, 9)
                a.wait()
            target = balancer([pa, pb], respect=variant != "ignores_contract")
            if target is None:
                sent = {pa: 0, pb: 0}
                outcome = "no worker available"
            else:
                n, outcome = post(target)
                sent = {pa: 0, pb: 0}
                sent[target] = n
            out["variants"][variant] = {"ready_a": ready, "to_a": sent[pa], "to_b": sent[pb], "outcome": outcome,
                                        "b_health": health(pb), "b_alive": b.poll() is None,
                                        "b_listening": health(pb) is not None}
        finally:
            for p in procs:
                try:
                    os.killpg(p.pid, 9)
                except OSError:
                    pass
                p.wait()
    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    if sys.argv[1:] == ["worker"]:
        worker()
    else:
        scenarios()
