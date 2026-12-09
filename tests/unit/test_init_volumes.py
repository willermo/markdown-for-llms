"""`docker/app/init-volumes.sh`, the `init` service of compose (MFL051, plan r2.1 J.3.3; SOL-R2-N1, CAR2-N1).

A named volume is born of root. The service gives the root of each volume to the user, mode 0700, as UID 0 with
the capability CHOWN alone. Without CAP_FOWNER, UID 0 cannot `chmod` a directory that is no longer its own: so a
root that is already right is not touched at all (every start after the first), and one that is not is taken
first (`chown 0:0`), given its mode by its owner, and handed over. Never below the root, never through a link.

An ordinary user cannot run the three commands: recorders stand for them (`CHOWN`, `CHMOD`), and `STAT` for the
state the service reads. The real run, as UID 0 with CHOWN alone, is `make up` twice in a row.

MFL060 (plan r2 §4.2): the volumes go to UID 0 only on a rootless daemon, where UID 0 of the container is the user of
the host. The script reads its own `uid_map` (`MDF_TEST_UID_MAP` names another file, for the tests alone): one line
for 0, mapped on a user of the host that is not 0, every line three numbers with a range that is not empty. Any
other map, or none, is refused, without a fallback. The map files of the tests are those of the review
(scratch-review-plan-r2-sol/*.map of the run), written here.
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "docker" / "app" / "init-volumes.sh"
RECORDER = '#!/bin/sh\nprintf \'%s %s\\n\' "$(basename "$0")" "$*" >> "$CALLS"\n'
# the maps of /proc/self/uid_map: the rootless daemon of the host (plan r2 App. B, leading spaces as the kernel writes
# them) and the initial user namespace of a normal daemon
ROOTLESS_MAP = "         0       1000          1\n         1     100000      65536\n"
IDENTITY_MAP = "         0          0 4294967295\n"
STAT = '#!/bin/sh\n# stat -c FORMAT DIR: the state the test gives, per directory\ncat "$3/.state"\n'


class InitVolumesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        bin_dir = self.base / "bin"
        bin_dir.mkdir()
        for name, text in (("chown", RECORDER), ("chmod", RECORDER), ("stat", STAT)):
            (bin_dir / name).write_text(text)
            (bin_dir / name).chmod(0o755)
        self.calls = self.base / "calls"
        # a normal daemon unless a test says otherwise, wherever the suite runs (MFL060)
        self.env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "CALLS": str(self.calls),
                    "CHOWN": str(bin_dir / "chown"), "CHMOD": str(bin_dir / "chmod"), "STAT": str(bin_dir / "stat"),
                    "MDF_TEST_UID_MAP": str(self.map("identity", IDENTITY_MAP))}

    def map(self, name, text):
        path = self.base / ("%s.map" % name)
        path.write_text(text)
        return path

    def volume(self, name, state):
        path = self.base / name
        path.mkdir()
        (path / ".state").write_text(state + "\n")
        return path

    def run_init(self, *args, env=None):
        proc = subprocess.run(["/bin/sh", str(SCRIPT), *map(str, args)], capture_output=True, text=True,
                              env=self.env if env is None else env, timeout=60)
        calls = self.calls.read_text().splitlines() if self.calls.exists() else []
        return proc.returncode, proc.stdout, proc.stderr, calls

    def test_a_root_that_is_already_right_is_not_touched(self):
        work, run = self.volume("work", "1000 1000 700"), self.volume("run", "1000 1000 700")
        status, out, err, calls = self.run_init(1000, 1000, work, run)
        self.assertEqual((status, calls, err), (0, [], ""))
        self.assertEqual(out.splitlines(), ["init: %s ok" % work, "init: %s ok" % run])

    def test_a_root_of_root_is_taken_given_its_mode_and_handed_over_in_this_order(self):
        fresh = self.volume("fresh", "0 0 755")
        status, out, _, calls = self.run_init(1000, 1001, fresh)
        self.assertEqual(status, 0)
        self.assertEqual(calls, ["chown 0:0 %s" % fresh, "chmod 0700 %s" % fresh, "chown 1000:1001 %s" % fresh])
        self.assertIn("prepared (was 0 0 755)", out)
        self.assertFalse(any("-R" in call for call in calls))                    # never below the root

    def test_a_root_of_the_user_with_another_mode_goes_the_same_way(self):
        """The order matters here: `chmod` first would be refused, without CAP_FOWNER, on a directory of the user."""
        loose = self.volume("loose", "1000 1000 755")
        other = self.volume("other", "1000 2000 700")
        right = self.volume("right", "1000 1000 700")
        status, _, _, calls = self.run_init(1000, 1000, loose, right, other)
        self.assertEqual(status, 0)
        self.assertEqual(calls, ["chown 0:0 %s" % loose, "chmod 0700 %s" % loose, "chown 1000:1000 %s" % loose,
                                 "chown 0:0 %s" % other, "chmod 0700 %s" % other, "chown 1000:1000 %s" % other])

    def test_a_link_or_a_file_in_place_of_a_root_is_refused_before_any_command(self):
        target = self.volume("target", "0 0 755")
        link = self.base / "link"
        link.symlink_to(target)
        plain = self.base / "plain"
        plain.write_text("x")
        for bad in (link, plain, self.base / "absent"):
            with self.subTest(bad=bad.name):
                status, _, err, calls = self.run_init(1000, 1000, bad)
                self.assertEqual((status, calls), (1, []))
                self.assertIn("not a directory", err)

    def test_the_first_root_that_is_wrong_stops_the_rest(self):
        link = self.base / "link"
        link.symlink_to(self.volume("target", "0 0 755"))
        after = self.volume("after", "0 0 755")
        status, _, _, calls = self.run_init(1000, 1000, link, after)
        self.assertEqual((status, calls), (1, []))

    def test_the_identity_is_two_numbers_and_never_root(self):
        """On a normal daemon (the identity map): never UID 0 nor GID 0; never a number with a leading 0."""
        work = self.volume("work", "0 0 755")
        for uid, gid in (("0", "0"), ("user", "1000"), ("1000", ""), ("1000", "10x"), ("1000", "0"), ("0", "1000"),
                         ("00", "00"), ("01000", "1000")):
            with self.subTest(uid=uid, gid=gid):
                self.calls.unlink(missing_ok=True)
                status, _, _, calls = self.run_init(uid, gid, work)
                self.assertEqual((status, calls), (2, []))
        self.assertEqual(self.run_init()[0], 2)

    def test_uid_0_only_in_the_user_namespace_of_a_rootless_daemon(self):
        """Plan r2 §4.2: a map that is not certain is refused, and 0:0 only together."""
        work = self.volume("work", "0 0 755")
        refused = {"identity": IDENTITY_MAP, "empty": "", "malformed": "0 1000\n",
                   "letters": "a b c\n", "four fields": "0 1000 1 1\n", "negative": "0 -1 1\n",
                   "two lines for 0": "0 1000 1\n0 100000 1\n", "zero-length range": "0 1000 0\n1 100000 65536\n",
                   "one bad line": ROOTLESS_MAP + "x\n", "no line for 0": "1 100000 65536\n"}
        cases = [(name, str(self.map(name.replace(" ", "-"), text))) for name, text in refused.items()]
        cases.append(("absent", str(self.base / "absent.map")))
        for name, path in cases:
            with self.subTest(map=name):
                self.calls.unlink(missing_ok=True)
                status, _, err, calls = self.run_init(0, 0, work, env=dict(self.env, MDF_TEST_UID_MAP=path))
                self.assertEqual((status, calls), (2, []))
                self.assertIn("rootless", err)
        rootless = dict(self.env, MDF_TEST_UID_MAP=str(self.map("rootless", ROOTLESS_MAP)))
        for uid, gid in (("0", "1000"), ("1000", "0")):                 # 0 only together
            with self.subTest(uid=uid, gid=gid):
                self.calls.unlink(missing_ok=True)
                self.assertEqual(self.run_init(uid, gid, work, env=rootless)[::3], (2, []))
        self.calls.unlink(missing_ok=True)
        status, out, err, calls = self.run_init(0, 0, work, env=rootless)
        self.assertEqual((status, err), (0, ""))
        self.assertEqual(calls, ["chown 0:0 %s" % work, "chmod 0700 %s" % work, "chown 0:0 %s" % work])
        right = self.volume("right", "0 0 700")
        self.calls.unlink(missing_ok=True)
        self.assertEqual(self.run_init(0, 0, right, env=rootless)[::3], (0, []))
        # the user of the host is given as before, whatever the map (a normal daemon, or none readable)
        for path in (rootless["MDF_TEST_UID_MAP"], self.env["MDF_TEST_UID_MAP"], str(self.base / "absent.map")):
            with self.subTest(uid=1000, map=path):
                self.calls.unlink(missing_ok=True)
                status, _, _, calls = self.run_init(1000, 1000, work, env=dict(self.env, MDF_TEST_UID_MAP=path))
                self.assertEqual((status, calls[-1]), (0, "chown 1000:1000 %s" % work))

    def test_the_real_commands_on_a_root_that_is_right_run_without_any_privilege(self):
        """With the real `stat`, on a directory of this user with mode 0700: nothing to do, so nothing can fail."""
        real = self.base / "real"
        real.mkdir(mode=0o700)
        status, out, err, _ = self.run_init(os.getuid(), os.getgid(), real,
                                            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")})
        self.assertEqual((status, err, out.strip()), (0, "", "init: %s ok" % real))


if __name__ == "__main__":
    unittest.main()
