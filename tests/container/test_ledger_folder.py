"""K1 (MFL067 B, §6, §11, E11): a ledger folder of the host, bound into a container as the services bind it.

What a service writes in the folder of the host belongs to the user of the host, on either daemon: the container runs
as the pair of the services (the user of the suite: `docker_identity`, `0:0` of the user namespace on a rootless
daemon), and the owner is read on the host side through `/proc/self/uid_map` of the suite. Another user (65534:65534,
never the owner on either daemon) gets EACCES on the folder 0700. A bind whose source is not there is refused at the
creation and nothing is made (compose binds the folder with `create_host_path: false`, the `Mounts` of the API).

The folder is under `/out` of the suite; its path on the host is read from the `inspect` of the suite container. The
suite container is the one whose ID starts with the hostname of this process, as the launcher finds itself
(`launcher.find_self`): `make test-components` also has a `suite` created by `compose up --no-start`, never started.
The two containers of the test are made by the driver through the Docker socket (not by the launcher: they are not
children of the engine), with the image of the suite, no network, a read-only root, no capability, a memory cap
without swap, and the label `mdf.project=<project>-k1`, which the cleanup of `make test-components` removes.
"""
import json
import os
from pathlib import Path
import secrets
import socket
import sys
import unittest

import container_support as support

WRITE = r'''
import os, sys
try:
    fd = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
except PermissionError:
    sys.exit(13)
except OSError:
    sys.exit(14)
os.write(fd, b"synthetic\n")
os.close(fd)
'''


def host_id(map_path, inside):
    """The ID on the host of `inside`, by the map of the user namespace of this process."""
    for line in Path(map_path).read_text().splitlines():
        first, outside, count = (int(x) for x in line.split())
        if first <= inside < first + count:
            return outside + inside - first
    raise AssertionError("%d is not mapped in %s" % (inside, map_path))


@unittest.skipUnless(support.available(), support.REASON)
class TestLedgerFolder(support.ComponentCase):
    def setUp(self):
        super().setUp()
        hostname = socket.gethostname()
        suite = self.raw_inspect(hostname)
        self.assertIsNotNone(suite, "no container %s" % hostname)
        self.assertTrue(suite["Id"].startswith(hostname))
        labels = suite["Config"]["Labels"]
        self.assertEqual((labels.get("com.docker.compose.project"), labels.get("com.docker.compose.service")),
                         (self.project, "suite"))
        self.image = suite["Image"]
        out, = [m["Source"] for m in suite["Mounts"] if m["Destination"] == "/out"]
        name = "ledger-k1-" + secrets.token_hex(4)
        self.inside = support.OUT / name
        self.host = Path(out) / name
        for folder in (self.inside, self.inside / "gpu-ledger", self.inside / "bench", self.inside / "bench" / "runs"):
            folder.mkdir(mode=0o700)
            folder.chmod(0o700)

    def run_writer(self, user, source, target, path):
        """A container as `user` with the one bind source -> target, which creates `path`: its exit code, or the
        status of the refused creation."""
        body = {"Image": self.image, "User": user, "Cmd": [sys.executable, "-I", "-B", "-c", WRITE, path],
                "Env": ["LC_ALL=C.UTF-8", "HOME=/tmp"], "Labels": {"mdf.project": self.project + "-k1"},
                "NetworkDisabled": True,
                "HostConfig": {"NetworkMode": "none", "ReadonlyRootfs": True, "CapDrop": ["ALL"],
                               "SecurityOpt": ["no-new-privileges"], "Memory": 64 << 20, "MemorySwap": 64 << 20,
                               "PidsLimit": 32, "AutoRemove": False,
                               "Mounts": [{"Type": "bind", "Source": str(source), "Target": target,
                                           "BindOptions": {"CreateMountpoint": False}}]}}
        name = "%s-k1-%s" % (self.project, secrets.token_hex(4))
        status, made = self.raw("POST", "/containers/create", query={"name": name}, body=body)
        if status != 201:
            return ("refused", status, made)
        self.addCleanup(self.raw, "DELETE", "/containers/%s" % made["Id"], query={"force": "1"})
        status, _ = self.raw("POST", "/containers/%s/start" % made["Id"])
        self.assertEqual(status, 204)
        status, waited = self.raw("POST", "/containers/%s/wait" % made["Id"])
        self.assertEqual(status, 200)
        return ("exited", waited["StatusCode"], None)

    def test_a_file_of_the_service_is_of_the_user_of_the_host(self):
        pair = "%d:%d" % (os.getuid(), os.getgid())                      # the user of the services
        outcome = self.run_writer(pair, self.host / "gpu-ledger", "/state/gpu-ledger", "/state/gpu-ledger/spend.jsonl")
        self.assertEqual(outcome, ("exited", 0, None))
        written = (self.inside / "gpu-ledger" / "spend.jsonl").stat()
        self.assertEqual(written.st_mode & 0o777, 0o600)
        owner = host_id("/proc/self/uid_map", written.st_uid)
        folder_owner = host_id("/proc/self/uid_map", support.OUT.stat().st_uid)   # /out: made by make, on the host
        self.assertEqual(owner, folder_owner)
        self.assertNotEqual(owner, 0, "a file of the ledger folder owned by the root of the host")
        self.assertEqual(host_id("/proc/self/gid_map", written.st_gid), host_id("/proc/self/gid_map",
                                                                                 support.OUT.stat().st_gid))

    def test_another_user_gets_eacces(self):
        for tree, target in (("gpu-ledger", "/state/gpu-ledger"), ("bench/runs", "/state/bench/runs")):
            with self.subTest(tree=tree):
                outcome = self.run_writer("65534:65534", self.host / tree, target, target + "/spend.jsonl")
                self.assertEqual(outcome, ("exited", 13, None))
                self.assertFalse((self.inside / tree / "spend.jsonl").exists())

    def test_a_source_that_is_not_there_is_never_made(self):
        absent = self.host / "absent" / "gpu-ledger"
        kind, status, answer = self.run_writer("%d:%d" % (os.getuid(), os.getgid()), absent, "/state/gpu-ledger",
                                               "/state/gpu-ledger/x")
        self.assertEqual((kind, status), ("refused", 400), answer)
        self.assertIn("does not exist", json.dumps(answer))
        self.assertFalse((self.inside / "absent").exists())
