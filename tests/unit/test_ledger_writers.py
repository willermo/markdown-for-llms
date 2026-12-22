"""What the writers of the product leave in a ledger folder, under umask 022 (MFL067 B, E1).

The rules of `ledger_tree_check` (scripts/env-preflight.sh) are proven against the real writers, not against a tree
made by hand: a bench run that succeeds and one that fails (`bench/run.py`, `engine/core.py`, `engine/contract.py`,
`bench/cache.py`, `bench/spend.py`) and a first GPU session on a `gpu-ledger/` without `worker-logs/` (the four writers
that E1 made private: `Session.save_diary`, `Session.keep_log`, `Manager.recover_log` of gpu/lifecycle.py and
`Session._keep_log` of gpu/session.py, with `start_follower`, `take_lock` and `providers.write_receipt`). After each
step the folder is valid for the next `make up`; then a backup of the folder (`mdf backup --ledger`) lists the same
files, and the fingerprint of its SHA256SUMS, by the formula of C.3 with the tools of the host, is the one
`ledger_fingerprint` gives of the folder. A few statements that are not functions of their own (the folders of a run
and of an attempt) are taken from the source, verbatim, and run as they are.

The other creators under the two trees (Q4), all compatible with the rules and unchanged: under bench/runs,
bench/report.py:449-452 (results.json of an attempt) and :683-686 (report.json, report.md), engine/native.py:228-229
(lo-media.json in the work folder) and :402, engine/text.py:86, engine/pages.py:153-157 (the scratch folder and the
request of Marker), :197-198 (the folder of ddjvu) and :473-482 (diagnostics, assets/ and document.md of the stage),
and engine/containers.py:380-418, the collection of the outputs of a child (its volume is not the destination, which
the caller collects into the stage); under gpu-ledger, bench/spend.py:216-233 (spend.jsonl 0600), gpu/session.py:217-225
(the locks 0600), gpu/providers.py:555-569 (the receipts of the volumes), gpu/worker_logs.py:162 (the file of the
follower 0600). Datalab in the product has a cap per conversion and no cumulative ledger (engine/datalab.py:190-222).

Outputs whose path is given on the command line, so under the two trees only when the user names a path there, with
modes the rules admit too under umask 022: bench/run.py:1498 (the folder of a report made elsewhere), bench/cli.py:256-257
and :334-335 (--json), bench/crosscheck.py:82 and :100 (the pages of the suspects).

Synthetic data only; no network, no key: the scan of the keys is replaced (it decides whether a log is kept, not where
or how it is written).
"""
import hashlib
import inspect
import os
from pathlib import Path
import subprocess
import tempfile
import textwrap
import types

from markdown_for_llms import archive_backup
from markdown_for_llms.bench import cache, run, spend
from markdown_for_llms.engine import contract, core
from markdown_for_llms.engine.codes import Code, EngineError
from markdown_for_llms.gpu import lifecycle, providers, session, worker_logs

from test_env_preflight import HostTestCase


def statements(module, first, count, scope, skip=()):
    """The `count` lines of `module` from the one that is `first` (stripped), run in `scope` as they are."""
    lines = inspect.getsource(module).splitlines()
    at = [i for i, line in enumerate(lines) if line.strip() == first]
    assert len(at) == 1, (module.__name__, first, at)
    chosen = [line.strip() for n, line in enumerate(lines[at[0]:at[0] + count]) if n not in skip]
    exec(compile("\n".join(chosen), module.__file__, "exec"), dict(vars(module)), scope)


class FakeScan:
    @staticmethod
    def keys_bytes(_env):
        return [b"synthetic-key-never-in-the-log"]

    @staticmethod
    def scan_all(paths, _keys):
        return len(paths), [], []


class Fake:
    def __init__(self, **kw):
        self.__dict__.update(kw)
        self.notes = []

    def note(self, event, **fields):
        self.notes.append((event, fields))


class QuietFollower(worker_logs.Follower):
    """The real Follower (its file created 0600 by gpu/worker_logs.py), without the threads that read a provider."""
    def start(self):
        pass


class WritersTests(HostTestCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(os.umask, os.umask(0o022))
        for module in (lifecycle, session):
            self.addCleanup(setattr, module, "secretscan", module.secretscan)
            module.secretscan = FakeScan

    def new_folder(self, name):
        root = self.ledger(self.base / name)
        self.assert_valid(root, "a new folder")
        return root

    def assert_valid(self, root, step):
        status, out, err = self.sh('set +e; ledger_tree_check "%s"; echo "rc=$?"' % root)
        self.assertEqual(out, "rc=0", "%s: %s" % (step, err))

    def modes(self, top):
        return {str(p.relative_to(top)): "%o" % (p.lstat().st_mode & 0o777) for p in Path(top).rglob("*")}

    def backup_agrees(self, root):
        """The backup of the folder (the real `backup` with `ledger=`): the same files, its F by the formula of C.3 on
        SHA256SUMS (grep, sort -k2, sha256sum) equal to `ledger_fingerprint` of the folder."""
        from markdown_for_llms.settings import Settings
        from markdown_for_llms.storage import Storage
        data, state, to = self.base / "data", self.base / "state", self.base / "backups"
        for top in (data, state / "gpu-ledger", state / "bench" / "runs", to):
            top.mkdir(parents=True, exist_ok=True)
        Storage(Settings(data_root=str(data), max_pages=40)).close()
        old = os.umask(0o077)
        try:
            name = archive_backup.backup(str(data), str(state), str(to),
                                         {"daemon": "unknown", "context": "unknown", "project": "unknown"},
                                         ledger=str(root))
        finally:
            os.umask(old)
        sums = to / name / "SHA256SUMS"
        listed = sorted(line.split("  ", 1)[1][len("state/"):] for line in sums.read_text().splitlines()
                        if line.split("  ", 1)[1].startswith(("state/gpu-ledger/", "state/bench/runs/")))
        held = sorted(str(p.relative_to(root)) for tree in ("gpu-ledger", "bench/runs")
                      for p in (root / tree).rglob("*") if p.is_file())
        self.assertEqual(listed, held)
        self.assertFalse([line for line in sums.read_text().splitlines()
                          if line.endswith(("  state/receipt", "  state/moved-from-volume.sha256"))])
        b0 = subprocess.run(["sh", "-c", "grep -E '  state/(gpu-ledger|bench/runs)/' \"$1\" | LC_ALL=C sort -k2 | "
                             "sha256sum | cut -d' ' -f1", "sh", str(sums)], capture_output=True, text=True,
                            check=True).stdout.strip()
        status, out, err = self.sh('ledger_fingerprint "%s"' % root)
        self.assertEqual(out, "%d %s" % (len(held), b0), err)
        self.assert_valid(root, "after the backup")
        return len(held)

    def test_a_bench_run_that_succeeds_and_one_that_fails(self):
        root = self.new_folder("ledger-bench")
        runs_dir = root / "bench" / "runs"
        run_dir = runs_dir / "r-synthetic"
        # bench/run.py, `run`: the folders of the runs and of this run (the `try:` line left out)
        statements(run, "runs_dir.mkdir(parents=True, exist_ok=True, mode=0o700)", 4,
                   {"runs_dir": runs_dir, "run_dir": run_dir}, skip=(2,))
        lock = run.lock_new(run_dir)
        self.addCleanup(os.close, lock)
        src = self.base / "input.pdf"
        src.write_bytes(b"%PDF-1.4 synthetic\n")
        run.copy_input(run_dir, str(src), "input.pdf", hashlib.sha256(src.read_bytes()).hexdigest())
        cache.write_atomic(run_dir / run.STATE, b"{}\n")
        with spend.Ledger(runs_dir).locked() as ledger:
            ledger.append({"kind": "synthetic", "run": "r-synthetic"})
        self.assert_valid(root, "the run, its lock, input, state and spend")
        for aid, ok in (("a1", True), ("a2", False)):
            scope = {"self": types.SimpleNamespace(dir=run_dir), "aid": aid}
            # bench/run.py, an attempt: its output folder
            statements(run, 'out = self.dir / "attempts" / aid / "out"', 2, scope)
            out = contract.prepare_out(scope["out"])
            attempt = aid + "x"
            work = {"root": run_dir / "work", "attempt": attempt}
            # engine/core.py: the folders of the attempt and of its stage
            statements(core, 'attempt_dir = root / f"attempt-{attempt}"', 4, work)
            stage = work["stage"]
            (stage / "assets").mkdir()                          # what the children leave in the stage, umask 022
            (stage / "document.md").write_text("# Synthetic\n\nText.\n")
            (stage / "assets" / "asset-0001.png").write_bytes(b"\x89PNG\r\n\x1a\nsynthetic")
            if ok:
                contract.publish(stage, out, {"attempt": attempt}, 64)
            else:
                contract.publish_failure(out, {"attempt": attempt}, EngineError(Code.OUTPUT_EMPTY, "synthetic"),
                                         {"error.txt": b"output_empty: synthetic\n"})
            self.assert_valid(root, "attempt %s" % aid)
        modes = self.modes(runs_dir)
        self.assertEqual(modes["spend.jsonl"], "600")
        self.assertIn("755", modes.values())                    # a folder 0755 under bench/runs is allowed
        self.assertGreater(self.backup_agrees(root), 5)

    def gpu_session(self, root):
        ledger_dir = root / "gpu-ledger"
        env = self.base / "synthetic.env"
        env.write_text("RUNPOD_API_KEY=synthetic-key-never-in-the-log\n")
        env.chmod(0o600)
        manager = Fake(ledger_dir=str(ledger_dir), env_file=str(env), clocks=types.SimpleNamespace(wall=lambda: 1.0),
                       follower=lambda s, path: QuietFollower(None, path, 0))
        state = types.SimpleNamespace(snapshot=lambda: ("closed", "synthetic"))

        def gpu(arm_id):
            return Fake(m=manager, arm_id=arm_id, name="preset-synthetic", provider="modal", preset={}, diary=[],
                        state=state, follower=None)
        with spend.Ledger.file(ledger_dir / spend.LEDGER).locked() as ledger:
            ledger.append({"kind": "synthetic", "arm": "arm-1"})
        fd, _ = session.take_lock(str(ledger_dir / spend.LEDGER), "arm-1")
        os.close(fd)
        s = gpu("arm-1")
        lifecycle.Session.start_follower(s)
        self.assertIsNotNone(s.follower, s.notes)
        s.follower.fh.write("synthetic line\n")
        s.follower.fh.flush()
        s.follower.fh.close()
        s.follower = types.SimpleNamespace(path=s.follower.path, stop=lambda: {"lines": 1})
        info = lifecycle.Session.keep_log(s)
        self.assertTrue(info.get("saved"), (info, s.notes))
        lifecycle.Session.save_diary(s)
        providers.write_receipt(ledger_dir / providers.RECEIPTS, {"volume": {"name": "volume-synthetic"}},
                                {k: "synthetic" for k in providers.RECEIPT_FIELDS})
        self.assert_valid(root, "a session closed in order")
        # the session CLI (`make runpod-session`): its own copy of the log, from a temporary folder
        cli = Fake(a=types.SimpleNamespace(provider="modal", env_file=str(env), worker_log_dir=None),
                   ledger=types.SimpleNamespace(path=ledger_dir / spend.LEDGER))
        cli.log_dir = types.MethodType(session.Session.log_dir, cli)
        log = Path(tempfile.mkdtemp(prefix="mdf-wlog-", dir=self.base)) / "worker-log.txt"
        log.write_text("synthetic line\n")
        info = session.Session._keep_log(cli, types.SimpleNamespace(path=str(log), stop=lambda: {"lines": 1}),
                                         {"arm_id": "arm-2"})
        self.assertTrue(info.get("saved"), (info, cli.notes))
        self.assert_valid(root, "the log of the session CLI")
        # a worker died during arm-3: its partial folder, then the recovery
        s3 = gpu("arm-3")
        lifecycle.Session.start_follower(s3)
        s3.follower.fh.close()
        lifecycle.Manager.recover_log(manager, {"ledger_path": str(ledger_dir / spend.LEDGER), "arm_id": "arm-3",
                                                "gpu_preset": "preset-synthetic", "provider": "modal"})
        self.assert_valid(root, "the recovery of a dead session")
        # a session without a follower: its diary first, on a folder without worker-logs/
        bare = self.new_folder("ledger-gpu-bare")
        s4 = Fake(m=Fake(ledger_dir=str(bare / "gpu-ledger"), follower=None), arm_id="arm-1",
                  name="preset-synthetic", provider="modal", preset={}, diary=[], state=state, follower=None)
        lifecycle.Session.start_follower(s4)
        lifecycle.Session.save_diary(s4)
        self.assertTrue((bare / "gpu-ledger" / "worker-logs" / "arm-1" / "session.json").is_file())
        self.assert_valid(bare, "the diary of a session without follower")

    def test_a_first_gpu_session_on_a_ledger_without_worker_logs(self):
        root = self.new_folder("ledger-gpu")
        self.gpu_session(root)
        modes = self.modes(root / "gpu-ledger")
        self.assertEqual({m for rel, m in modes.items() if (root / "gpu-ledger" / rel).is_dir()}, {"700"})
        self.assertEqual({m for rel, m in modes.items() if (root / "gpu-ledger" / rel).is_file()}, {"600"})
        for rel in ("worker-logs/arm-1/worker-log.txt", "worker-logs/arm-1/session.json",
                    "worker-logs/arm-2/worker-log.txt", "worker-logs/arm-3/session.json",
                    "volumes/volume-synthetic.json", "spend.jsonl.arm-arm-1.lock"):
            self.assertIn(rel, modes)
        self.assertNotIn("worker-logs/arm-3/partial", modes)
        self.assertEqual(self.backup_agrees(root), 7)

    def test_a_link_in_place_of_worker_logs_is_refused(self):
        root = self.new_folder("ledger-gpu-link")
        elsewhere = self.base / "elsewhere"
        elsewhere.mkdir()
        (root / "gpu-ledger" / "worker-logs").symlink_to(elsewhere)
        with self.assertRaises(OSError):
            providers.private_levels(root / "gpu-ledger", "worker-logs", "arm-9")
        s = Fake(m=Fake(ledger_dir=str(root / "gpu-ledger"), follower=None), arm_id="arm-9", name="p",
                 provider="modal", preset={}, diary=[],
                 state=types.SimpleNamespace(snapshot=lambda: ("closed", "synthetic")), follower=None)
        lifecycle.Session.save_diary(s)                          # never raises; writes nothing through the link
        self.assertEqual(list(elsewhere.iterdir()), [])

    def test_the_four_writers_use_the_private_helpers(self):
        """E1: no `parents=True`, no `write_text` or `copyfile` left in the four writers of the ledger."""
        for function in (lifecycle.Session.save_diary, lifecycle.Session.keep_log, lifecycle.Manager.recover_log,
                         session.Session._keep_log):
            text = textwrap.dedent(inspect.getsource(function))
            with self.subTest(function=function.__qualname__):
                for old in ("parents=True", ".write_text(", "shutil.copyfile("):
                    self.assertNotIn(old, text)
