"""The entry of the targets `make runpod` and `make runpod-session` (MFL056, D.1 of the plan, row «Ingresso dei
bersagli»; App. E.2): the table of the translation line by line; an option of the target in ARGS refused; a cap of 0
or absent refused with the name of the setting; the data of the image other than those of the checkout refused before
any call. The driver is never started: a fake `execv` records its argv."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

try:                                    # MFL056: a module of the run; on its base the tests fail, never the collection
    from markdown_for_llms.gpu import driver_entry as de
except ImportError:
    de = None


class EntryTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(de, "gpu/driver_entry.py does not exist")
        self.tmp = Path(tempfile.mkdtemp(prefix="mdf-entry-"))
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)
        self.ledger = self.tmp / "gpu-ledger"
        self.data = de.data_id()

    def run_entry(self, kind, args, cap="2.00", data=None):
        execs = []
        argv = [kind, "--keys-file", "/run/mdf/env", "--ledger-dir", str(self.ledger), "--expect-data",
                data or self.data]
        if kind == "session":
            argv += ["--spend-cap-usd", cap]
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = de.main(argv + ["--"] + list(args), execv=lambda path, cmd: execs.append(cmd))
        lines = [json.loads(x) for x in buf.getvalue().splitlines() if x.startswith("{")]
        return code, lines, execs[0] if execs else None

    def test_runpod(self):
        code, _, cmd = self.run_entry("runpod", ["verify-pins", "--name", "mdf-surya-global-0a1b2c", "--preset", "P"])
        self.assertEqual(code, 0)
        self.assertEqual(cmd[:3], [sys.executable, "-I", "-B"])
        self.assertEqual(Path(cmd[3]).name, "runpod_endpoint.py")
        self.assertEqual(cmd[4:], ["--env-file", "/run/mdf/env", "verify-pins", "--name", "mdf-surya-global-0a1b2c",
                                   "--preset", "P"])
        code, _, cmd = self.run_entry("runpod", ["delete-volume", "--preset", "P", "--confirm", "V"])
        self.assertEqual(cmd[-2:], ["--receipts-dir", str(self.ledger / "volumes")])
        self.assertEqual(oct(self.ledger.stat().st_mode & 0o777), "0o700")

    def test_session(self):
        code, _, cmd = self.run_entry("session", ["run", "--preset", "P", "--name", "N", "--cap-usd", "0.55", "--fault",
                                                  "placement-refused-exit", "--", "probe-placement"])
        self.assertEqual(code, 0)
        self.assertEqual(Path(cmd[3]).name, "session.py")
        self.assertEqual(cmd[4:], ["run", "--provider", "runpod", "--env-file", "/run/mdf/env", "--spend-ledger",
                                   str(self.ledger / "spend.jsonl"), "--recovery-form", "make", "--spend-cap-usd",
                                   "2.00", "--preset", "P", "--name", "N", "--cap-usd", "0.55", "--fault",
                                   "placement-refused-exit", "--", "probe-placement"])
        for sub in ("status", "disarm"):
            code, _, cmd = self.run_entry("session", [sub, "--name", "N"], cap="")
            self.assertEqual((code, cmd[4], cmd[-2:]), (0, sub, ["--name", "N"]))
            self.assertNotIn("--spend-cap-usd", cmd)

    def test_the_refusals_before_any_call(self):
        for kind, args, cap, data, text in (
                ("runpod", [], "2", None, "ARGS is empty"),
                ("runpod", ["--env-file", "x", "catalog"], "2", None, "--env-file"),
                ("runpod", ["delete-volume", "--receipts-dir", "/tmp"], "2", None, "--receipts-dir"),
                ("session", ["run", "--spend-ledger", "x"], "2", None, "--spend-ledger"),
                ("session", ["run", "--provider=modal"], "2", None, "--provider"),
                ("session", ["fault-e"], "2", None, "run, status or disarm"),
                ("session", ["run", "--name", "N"], "0", None, "MDF_GPU_CAP_USD_RUNPOD is 0 or not set"),
                ("session", ["run", "--name", "N"], "", None, "MDF_GPU_CAP_USD_RUNPOD is 0 or not set"),
                ("runpod", ["catalog"], "2", "0" * 40 + "," + "0" * 40, "not built from this checkout")):
            with self.subTest(args=args, cap=cap):
                code, lines, cmd = self.run_entry(kind, args, cap=cap, data=data)
                self.assertEqual((code, lines[-1]["code"], cmd), (2, "invalid_setting", None))
                self.assertIn(text, lines[-1]["detail"])

    def test_the_data_id_is_that_of_git(self):
        """`git hash-object` of the two files of the package, what `make` computes on the checkout: the id git gives
        to "hello\\n" is a known value."""
        self.assertEqual(de.git_blob(b"hello\n"), "ce013625030ba8dba906f756967f9e9ca394464a")
        root = Path(de.__file__).parent
        self.assertEqual(de.data_id(), ",".join(de.git_blob((root / rel).read_bytes()) for rel in de.DATA))
        self.assertEqual(de.DATA, ("data/presets.json", "data/surya-weights.json"))

if __name__ == "__main__":
    unittest.main()
