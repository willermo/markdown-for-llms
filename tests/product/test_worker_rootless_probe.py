"""The probe of the worker and the daemon in use (MFL060, plan r2 §4.1, App. I.2).

`selfprobe.verdict` judges the user of a child: the user of the caller, and never UID 0 on a normal daemon, where UID 0
of a container is the root of the host. On a rootless daemon UID 0 of a container is the user of the host, so there
UID 0 passes, and only when it is the UID of the caller. The worker says which daemon it is from what its launcher
said of the daemon (`hello`: `docker.rootless`, from the exact element `name=rootless` of `/info`), never from its
environment; without it the daemon is a normal one.

The worker is the real one; the launcher is the scripted one of the tests, and the child of the probe is not run.
"""
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from markdown_for_llms.engine.selfprobe import verdict
from markdown_for_llms.settings import Settings
from markdown_for_llms import worker as worker_module
from markdown_for_llms.worker import Worker

from engine_fake import launcher_fake

# a report of a child isolated as the launcher builds it
REPORT = {"loopback_refused": True, "dns_failed": True, "root_read_only": True, "docker_socket_absent": True,
          "scratch_writable": True, "uid": 1000, "cap_eff": "0000000000000000", "no_new_privs": "1", "seccomp": "2",
          "interfaces": ["lo"], "outside": "refused", "tty": False, "writes": {"/in": "refused", "/usr": "refused"},
          "identity": {"payload_sha256": "p" * 64}}


class VerdictTests(unittest.TestCase):
    def test_the_report_of_reference_passes(self):
        self.assertEqual(verdict(REPORT, uid=1000, payload_sha256="p" * 64), [])

    def test_on_a_normal_daemon_the_user_of_the_caller_and_never_0(self):
        self.assertEqual(verdict(dict(REPORT, uid=1001), uid=1000), ["uid"])
        for kw in ({}, {"rootless": False}, {"rootless": "yes"}, {"rootless": 1}):
            with self.subTest(kw=kw):
                self.assertEqual(verdict(dict(REPORT, uid=0), uid=0, **kw), ["uid"])

    def test_on_a_rootless_daemon_0_when_it_is_the_caller(self):
        self.assertEqual(verdict(dict(REPORT, uid=0), uid=0, rootless=True), [])
        self.assertEqual(verdict(dict(REPORT, uid=0), uid=1000, rootless=True), ["uid"])
        self.assertEqual(verdict(dict(REPORT, uid=1000), uid=0, rootless=True), ["uid"])
        self.assertEqual(verdict(dict(REPORT, uid="0"), uid=0, rootless=True), ["uid"])
        self.assertEqual(verdict(dict(REPORT, uid=1000), uid=1000, rootless=True), [])


class WorkerProbeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.settings = Settings(data_root=self.tmp.name + "/data", model_root=self.tmp.name + "/models")
        self.launcher = launcher_fake.patched(self, Path(self.tmp.name) / "volume")
        self.worker = Worker(self.settings)
        self.addCleanup(self.worker.storage.close)

    def judged(self, code):
        """The arguments the worker gives to the verdict, with a launcher whose `hello` adds `code`."""
        self.launcher.code = code
        seen = []

        def execute(settings, scratch, module, **kw):
            work = Path(scratch) / "probe"
            work.mkdir()
            (work / "probe.json").write_text("{}")
            return {"exit": 0, "reason": None, "asked": False, "elapsed_seconds": 0.0, "dir": work}
        with mock.patch.object(worker_module, "execute", execute), \
                mock.patch.object(worker_module.selfprobe, "verdict", lambda report, **kw: seen.append(kw) or []):
            self.assertEqual(self.worker.probe(), [])
        (kw,) = seen
        self.assertEqual(kw["uid"], os.getuid())                         # the user of the worker itself
        return kw

    def test_the_daemon_the_launcher_said_reaches_the_verdict(self):
        self.assertIs(self.judged({"docker": {"version": "29.10.0", "rootless": True}})["rootless"], True)
        for code in ({"docker": {"version": "29.10.0", "rootless": False}}, {}, {"docker": {"rootless": "yes"}},
                     {"docker": None}, {"docker": {}}):
            with self.subTest(code=code):
                self.assertIs(self.judged(code)["rootless"], False)


if __name__ == "__main__":
    unittest.main()
