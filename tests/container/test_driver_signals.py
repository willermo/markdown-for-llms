"""The signals of the daemon reach a session of the drivers (MFL056, D.1 of the plan, row «Contenitori»; §10, H.8 (j)):
a `session.py run` on a fake provider, in a container of the image of the application, receives SIGINT and SIGTERM
from the daemon (through `/run/docker.sock`, `launcher.Docker`, as the other tests of this folder: the container
`suite` has no `docker` binary) and closes with the disarm and the zero before it leaves. The container carries the
label `mdf.project` and is removed in `finally`. The client of `docker compose run` on the host is proven apart (M3).
"""
import json
import secrets
import time
import unittest

import container_support as support

# The session in the container: a fake RunPod (state, arm, disarm, zero) and a command that waits; the report of the
# window is the last line of stdout.
SCRIPT = r'''
import json, sys, tempfile
from pathlib import Path
from markdown_for_llms.gpu import session
tmp = Path(tempfile.mkdtemp(prefix="mdf-sig-"))
env = tmp / "keys.env"
env.write_text("RUNPOD_API_KEY=synthetic-key-0000\n")
env.chmod(0o600)
class Prov:
    provider = "runpod"
    url = "https://ep1.api.runpod.ai"
    def state(self):
        return {"armed": False, "busy": False, "workers": []}
    def pin_refusal(self):
        return []
    def arm(self, fault="", allow_download=False, deadline=None, levers="", preset=None):
        print(json.dumps({"armed": True}), flush=True)
        return {}
    def disarm(self):
        print(json.dumps({"disarmed": True}), flush=True)
    def zero(self):
        return True, {"armed": False, "busy": False, "workers": []}
    def balance(self):
        return None
code = session.main(["run", "--provider", "runpod", "--name", "mdf-surya", "--env-file", str(env), "--spend-ledger",
                     str(tmp / "spend.jsonl"), "--spend-cap-usd", "2", "--cap-usd", "0.20", "--levers", "none", "--",
                     "sleep", "600"], factory=Prov)
print(json.dumps({"exit": code}), flush=True)
'''


class DriverSignalTests(support.ComponentCase):
    def setUp(self):
        if not support.available():
            self.skipTest(support.REASON)
        super().setUp()

    def run_signal(self, signal_name):
        name = "mdf-drvsig-" + secrets.token_hex(4)
        image = self.hello["images"]["app"]["id"]
        body = {"Image": image, "Cmd": ["python", "-I", "-B", "-c", SCRIPT], "User": "1000:1000",
                "Labels": {"mdf.project": self.project, "mdf.test": "driver-signals"},
                "HostConfig": {"NetworkMode": "none", "ReadonlyRootfs": True, "Tmpfs": {"/tmp": "rw,size=16m"},
                               "Memory": 256 << 20, "MemorySwap": 256 << 20, "PidsLimit": 64, "CapDrop": ["ALL"],
                               "SecurityOpt": ["no-new-privileges"]}}
        status, made = self.raw("POST", "/containers/create", query={"name": name}, body=body)
        self.assertEqual(status, 201, made)
        cid = made["Id"]
        try:
            status, _ = self.raw("POST", "/containers/%s/start" % cid)
            self.assertIn(status, (204, 304))
            deadline = time.monotonic() + 60
            while b'"armed": true' not in self.logs(cid) and time.monotonic() < deadline:
                time.sleep(0.2)
            self.assertIn(b'"armed": true', self.logs(cid))
            time.sleep(1)                                              # the command runs
            status, _ = self.raw("POST", "/containers/%s/kill" % cid, query={"signal": signal_name})
            self.assertEqual(status, 204)
            status, waited = self.raw("POST", "/containers/%s/wait" % cid, timeout=120)
            self.assertEqual(status, 200)
            lines = [json.loads(x) for x in self.logs(cid).decode("utf-8", "replace").splitlines()
                     if x.startswith("{")]
            return lines, waited
        finally:
            self.raw("DELETE", "/containers/%s" % cid, query={"force": "1"})
            self.assertIsNone(self.raw_inspect(name))

    def logs(self, cid):
        status, data = self.docker.call("GET", "/containers/%s/logs" % cid, query={"stdout": "1", "stderr": "0"})
        if status != 200:
            return b""
        out, i = b"", 0
        while i + 8 <= len(data):                                     # the multiplexed stream of a container without a tty
            size = int.from_bytes(data[i + 4:i + 8], "big")
            out += data[i + 8:i + 8 + size]
            i += 8 + size
        return out

    def test_sigterm_and_sigint_close_the_session_with_the_disarm_and_the_zero(self):
        for signal_name in ("SIGTERM", "SIGINT"):
            with self.subTest(signal=signal_name):
                lines, waited = self.run_signal(signal_name)
                self.assertIn({"disarmed": True}, lines)
                window = [x for x in lines if x.get("session") == "window"]
                self.assertEqual(len(window), 1, lines)
                self.assertIsNotNone(window[0]["zero_latency_s"])          # the zero read before the end
                self.assertEqual(lines[-1], {"exit": 130})
                self.assertEqual(waited.get("StatusCode"), 0)


if __name__ == "__main__":
    unittest.main()
