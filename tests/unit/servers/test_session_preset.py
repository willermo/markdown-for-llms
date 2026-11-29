"""`session.py --preset` (MFL056, D.1 of the plan, row «Sessione»; App. C.5): the preset reaches the provider and the arm;
the wrapped driver gets `--preset` and `--receipts-dir`; the levers of the preset; `--allow-download` on a global volume
without the lever of the populate refused; the faults of the boot module only with a preset on a global volume; a
command of the engine without a receipt refused (`gpu_volume_unverified`); the commands of the recovery in the two
forms; `--keys-file` among the options of `mdf` (CNB-5); without `--preset` the outputs of today."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2].parent
sys.path.insert(0, str(ROOT / "tests" / "unit" / "gpu"))
import runpod_global_fake as rf  # noqa: E402

from markdown_for_llms.gpu import providers as pv  # noqa: E402
from markdown_for_llms.gpu import session  # noqa: E402

PRESET = "runpod-serverless-global"


class Prov:
    provider = "runpod"
    url = "https://ep1.api.runpod.ai"

    def __init__(self):
        self.arms, self.disarms = [], 0

    def state(self):
        return {"armed": False, "busy": False, "workers": []}

    def pin_refusal(self):
        return []

    def arm(self, fault="", allow_download=False, deadline=None, levers="", preset=None):
        self.arms.append({"fault": fault, "allow_download": allow_download, "levers": levers, "preset": preset})
        return {"env_changed": True}

    def disarm(self):
        self.disarms += 1

    def zero(self):
        return True, {"armed": False, "busy": False, "workers": []}

    def balance(self):
        return None


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="mdf-sesp-"))
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)
        self.env = self.tmp / "keys.env"
        self.env.write_text("RUNPOD_API_KEY=%s\n" % rf.KEY)
        os.chmod(self.env, 0o600)
        self.ledger = self.tmp / "spend.jsonl"

    def main(self, *argv, prov=None):
        prov = prov or Prov()
        buf = io.StringIO()
        code = session.main(list(argv), factory=lambda: prov, out=buf)
        return code, [json.loads(x) for x in buf.getvalue().splitlines() if x.startswith("{")], prov

    def run_args(self, *extra, command=("--", "true")):
        return ["run", "--provider", "runpod", "--name", "mdf-surya-global-0a1b2c", "--env-file", str(self.env),
                "--spend-ledger", str(self.ledger), "--spend-cap-usd", "2", "--cap-usd", "0.05"] + list(extra) + \
            list(command)


class PresetTests(Base):
    def test_the_preset_reaches_the_arm_with_its_levers(self):
        code, lines, prov = self.main(*self.run_args("--preset", PRESET))
        self.assertEqual(code, 0, lines)
        self.assertEqual(prov.arms[0]["preset"]["volume"]["type"], "global")
        self.assertEqual(prov.arms[0]["levers"],                           # the cache of P2b, verified by P2v
                         "compile-cache:4a4e4b489b7c16c148646da1c80506c926b17326723def433a050bcbbafa8911")
        arm = [json.loads(x) for x in self.ledger.read_text().splitlines()][0]
        self.assertEqual(arm["preset"], PRESET)
        code, lines, prov = self.main(*self.run_args("--preset", "runpod-serverless-volume-dc"))
        self.assertEqual(prov.arms[0]["levers"], "compile-cache:" + "6222ea36b0e660ccbd89b25386a30aab3dbaec14231bd36e7aae4f3b9751e7f4")

    def test_the_wrapped_driver_gets_the_preset_and_the_receipts(self):
        a = session.parser().parse_args(self.run_args("--preset", PRESET, command=("--", "verify-volume")))
        a.command = a.command[1:]
        cmd = session.Session(a, Prov()).command()
        i = cmd.index("verify-volume")
        self.assertEqual(cmd[i:i + 9], ["verify-volume", "--name", "mdf-surya-global-0a1b2c", "--spend-ledger",
                                        str(self.ledger), "--preset", PRESET, "--receipts-dir",
                                        str(self.tmp / "volumes")])
        a = session.parser().parse_args(self.run_args(command=("--", "probe-placement")))
        a.command = a.command[1:]
        self.assertNotIn("--preset", session.Session(a, Prov()).command())
        self.assertLessEqual({"verify-volume", "probe-placement"}, set(session.DRIVERS))

    def test_the_rules_of_a_global_preset(self):
        for extra, code_name in ((("--allow-download",), "invalid_setting"),
                                 (("--fault", "slow-download", "--preset", "runpod-serverless-volume-dc"),
                                  "invalid_setting"), (("--fault", "placement-refused-exit"), "invalid_setting")):
            with self.subTest(extra=extra):
                args = self.run_args(*(("--preset", PRESET) + extra if "--preset" not in extra else extra))
                if extra == ("--fault", "placement-refused-exit"):
                    args = self.run_args(*extra)                          # no preset at all
                code, lines, prov = self.main(*args)
                self.assertEqual((code, lines[-1]["code"]), (3, code_name))
                self.assertEqual(prov.arms, [])
        code, lines, prov = self.main(*self.run_args("--preset", PRESET, "--allow-download", "--levers",
                                                     "compile-cache-populate"))
        self.assertEqual((code, prov.arms[0]["allow_download"]), (0, True))
        code, lines, prov = self.main(*self.run_args("--preset", PRESET, "--fault", "placement-refused-stay"))
        self.assertEqual((code, prov.arms[0]["fault"]), (0, "placement-refused-stay"))

    def test_a_command_of_the_engine_needs_the_receipt(self):
        mdf = ("--", "mdf", "--keys-file", str(self.env), "convert", "x.pdf")
        code, lines, prov = self.main(*self.run_args("--preset", PRESET, command=mdf))
        self.assertEqual((code, lines[-1]["code"]), (3, "gpu_volume_unverified"))
        self.assertIn("verify-volume", lines[-1]["detail"])
        self.assertEqual(prov.arms, [])
        self.assertTrue(session.Session.engine_command(session.Session.__new__(session.Session),
                                                       ["mdf", "--keys-file", "F", "convert", "x"]))
        self.assertIn("--keys-file", session.Session.MDF_OPTIONS)

    def test_an_unknown_preset_or_one_of_modal(self):
        for name in ("nope", "modal-base"):
            code, lines, prov = self.main(*self.run_args("--preset", name))
            self.assertEqual((code, lines[-1]["code"]), (2, "invalid_setting"))


class RecoveryTests(Base):
    def test_the_commands_in_the_form_of_make_and_today_byte_for_byte(self):
        today = session.commands("runpod", "mdf-surya", "/x/spend.jsonl")
        self.assertEqual(today, [
            "python -I -B scripts/servers/session.py disarm --provider runpod --name mdf-surya --env-file .env "
            "--spend-ledger /x/spend.jsonl",
            "mdf bench spend reconcile --runs-dir /x --provider runpod --orphan --manual-cents N"])
        made = session.commands("runpod", "mdf-surya", "/state/gpu-ledger/spend.jsonl", "make")
        self.assertEqual(made, ['make runpod-session ARGS="disarm --name mdf-surya"',
                                'make bench BENCH="spend reconcile --runs-dir /state/gpu-ledger --provider runpod '
                                '--orphan --manual-cents N"'])
        code, lines, _ = self.main("status", "--provider", "runpod", "--name", "mdf-surya", "--env-file",
                                   str(self.env), "--spend-ledger", str(self.ledger), "--recovery-form", "make")
        self.assertEqual(lines[-1]["commands"][0], 'make runpod-session ARGS="disarm --name mdf-surya"')
        code, lines, _ = self.main("status", "--provider", "runpod", "--name", "mdf-surya", "--env-file",
                                   str(self.env), "--spend-ledger", str(self.ledger))
        self.assertTrue(lines[-1]["commands"][0].startswith("python -I -B scripts/servers/session.py disarm"))

    def test_without_the_preset_the_arm_is_that_of_today(self):
        code, lines, prov = self.main(*self.run_args())
        self.assertEqual(code, 0)
        self.assertIsNone(prov.arms[0]["preset"])
        self.assertEqual(prov.arms[0]["levers"], pv.levers_text(pv.DEFAULT_LEVERS, "runpod"))
        self.assertNotIn("preset", json.loads(self.ledger.read_text().splitlines()[0]))


if __name__ == "__main__":
    unittest.main()
