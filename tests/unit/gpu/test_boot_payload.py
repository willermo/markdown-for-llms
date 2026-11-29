"""The payload of the two modules of a worker on a global volume (MFL056, D.1 of the plan, row «Carico dei due moduli»;
App. C.1): the entrypoint writes the two files and checks their SHA-256; an altered payload does not start; an input
over the limit of the decompression is refused; the compression is deterministic; `watchdog.py` keeps the SHA-256 of
21f7bf1. The entrypoint runs in a real `/bin/sh`, with its paths moved into a temporary directory."""
import base64
import gzip
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from markdown_for_llms.gpu import presets
from markdown_for_llms.gpu import providers as pv

WATCHDOG_SHA256_21F7BF1 = "867868352db6596623b080faa66bad3b4972bf71e2e3681891c97bab7951104a"


class PayloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="mdf-payload-", dir=os.environ.get("TMPDIR"))
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)
        self.env = pv.global_env(presets.load()["runpod-serverless-global"])

    def decode(self, env):
        """The decoding part of the entrypoint (without the `exec` of the module), its paths moved under tmp."""
        script = pv.GLOBAL_ENTRYPOINT[2]
        self.assertTrue(script.endswith(" && exec python3 /tmp/mdf-boot.py"))
        script = script[:-len(" && exec python3 /tmp/mdf-boot.py")].replace("/tmp/mdf-", self.tmp + "/mdf-")
        script = script.replace("python3 -c", '"$PY" -c', 1)
        return subprocess.run(["/bin/sh", "-c", script], env=dict(env, PATH=os.environ.get("PATH", "/usr/bin"),
                                                                    PY=sys.executable),
                              capture_output=True, timeout=60).returncode

    def test_the_entrypoint_writes_both_files_with_their_sha256(self):
        self.assertEqual(self.decode(self.env), 0)
        wd = (Path(self.tmp) / "mdf-watchdog.py").read_bytes()
        boot = (Path(self.tmp) / "mdf-boot.py").read_bytes()
        self.assertEqual(wd, pv.watchdog_bytes())
        self.assertEqual(boot, pv.boot_bytes())
        self.assertEqual(hashlib.sha256(boot).hexdigest(), self.env["MDF_BOOT_SHA256"])
        self.assertEqual(pv.GLOBAL_ENTRYPOINT[:2], ["/bin/sh", "-c"])

    def test_an_altered_payload_does_not_start(self):
        for key, value in (("MDF_BOOT_SHA256", "0" * 64), ("MDF_WATCHDOG_SHA256", "0" * 64),
                           ("MDF_BOOT_Z", base64.b64encode(gzip.compress(b"print('other')\n", 9, mtime=0)).decode()),
                           ("MDF_WATCHDOG_Z", self.env["MDF_WATCHDOG_Z"][:-12]), ("MDF_BOOT_Z", "!!not base64!!")):
            with self.subTest(key=key):
                self.assertNotEqual(self.decode(dict(self.env, **{key: value})), 0)

    def test_an_input_over_the_limit_of_the_decompression_is_refused(self):
        big = b"#" * (pv.ZLIB_LIMIT + 10)
        env = dict(self.env, MDF_BOOT_Z=pv.gzip_b64(big), MDF_BOOT_SHA256=hashlib.sha256(big).hexdigest())
        self.assertNotEqual(self.decode(env), 0)
        self.assertFalse((Path(self.tmp) / "mdf-boot.py").exists())
        trailing = base64.b64encode(gzip.compress(pv.boot_bytes(), 9, mtime=0) + b"junk").decode()
        self.assertNotEqual(self.decode(dict(self.env, MDF_BOOT_Z=trailing)), 0)

    def test_the_compression_is_deterministic(self):
        data = pv.boot_bytes()
        self.assertEqual(pv.gzip_b64(data), pv.gzip_b64(data))
        self.assertEqual(base64.b64decode(pv.gzip_b64(data)), gzip.compress(data, 9, mtime=0))
        self.assertEqual(pv.global_env(presets.load()["runpod-serverless-global"]), self.env)

    def test_the_watchdog_keeps_the_sha256_of_21f7bf1(self):
        """The SHA-256 of `watchdog.py` is a pin of every endpoint: the run does not change the file (§13)."""
        self.assertEqual(hashlib.sha256(pv.watchdog_bytes()).hexdigest(), WATCHDOG_SHA256_21F7BF1)
        self.assertEqual(self.env["MDF_WATCHDOG_SHA256"], WATCHDOG_SHA256_21F7BF1)
        self.assertEqual(pv.base_env()["MDF_WATCHDOG_SHA256"], WATCHDOG_SHA256_21F7BF1)


if __name__ == "__main__":
    unittest.main()
