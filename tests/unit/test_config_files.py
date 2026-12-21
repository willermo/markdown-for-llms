"""`mdf config put|get` (MFL053, D1, E14): the files of config/ in the state volume, behind `make config-put` and
`make config-get`. A regular file read without following a link, a private key refused before anything is written,
servers.json validated by the reader of the worker as a container reads it, an atomic write 0600, `get` into a new
file only; no content is ever printed."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import unittest

from markdown_for_llms import config_files

SERVERS = {"default": "rp", "servers": {"rp": {"kind": "runpod", "url": "https://x.api.runpod.ai",
                                               "rate_usd_per_s": "0.0002"}}}
CERT = "-----BEGIN CERTIFICATE-----\nc3ludGhldGlj\n-----END CERTIFICATE-----\n"
SECRET = "c3ludGhldGljLXByaXZhdGUta2V5"


class ConfigFilesTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(tempfile.mkdtemp(prefix="mdf-config-"))
        self.addCleanup(shutil.rmtree, self.base, True)
        self.state = self.base / "state"
        self.state.mkdir(mode=0o700)
        self.inputs = self.base / "in put"
        self.inputs.mkdir(mode=0o700)

    def file(self, name, text, mode=0o644):
        path = self.inputs / name
        path.write_text(text)
        path.chmod(mode)
        return path

    def config(self):
        folder = self.state / "config"
        return sorted(os.listdir(folder)) if folder.exists() else []

    def mdf(self, *argv):
        from markdown_for_llms.cli import main
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(["config", *argv, "--state", str(self.state)])
        return code, out.getvalue(), err.getvalue()

    def test_put_writes_atomically_0600_and_get_copies_into_a_new_file(self):
        source = self.file("servers.json", json.dumps(SERVERS))
        line = config_files.put(source, self.state)
        self.assertEqual(line, "config: servers.json written (%d B): make restart applies it" % source.stat().st_size)
        self.assertEqual(self.config(), ["servers.json"])                    # no temporary name left
        written = self.state / "config" / "servers.json"
        self.assertEqual(stat.S_IMODE(written.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE((self.state / "config").stat().st_mode) & 0o077, 0)
        self.assertEqual(json.loads(written.read_text()), SERVERS)
        # a second put replaces it
        changed = dict(SERVERS, servers={"rp": dict(SERVERS["servers"]["rp"], url="https://y.api.runpod.ai")})
        config_files.put(self.file("servers.json", json.dumps(changed)), self.state)
        self.assertEqual(json.loads(written.read_text()), changed)
        self.assertEqual(self.config(), ["servers.json"])
        out = self.base / "copy.json"
        self.assertEqual(config_files.get("servers.json", out, self.state), written.stat().st_size)
        self.assertEqual((out.read_bytes(), stat.S_IMODE(out.stat().st_mode)), (written.read_bytes(), 0o600))
        with self.assertRaises(config_files.ConfigError) as raised:
            config_files.get("servers.json", out, self.state)                  # never overwritten
        self.assertIn("never overwritten", str(raised.exception))
        config_files.put(self.file("ca.pem", CERT), self.state)
        self.assertEqual(self.config(), ["ca.pem", "servers.json"])

    def test_what_put_refuses_writes_nothing_and_shows_no_content(self):
        cases = [("servers.json", "{not json", "refused by the reader of the worker"),
                 ("servers.json", json.dumps({"default": "l", "servers": {"l": {"kind": "local",
                                                                              "url": "http://127.0.0.1:23463"}}}),
                  "refused by the reader of the worker"),
                 ("ca.pem", "not a certificate %s" % SECRET, "holds no certificate"),
                 ("ca.pem", CERT + "-----BEGIN PRIVATE KEY-----\n%s\n-----END PRIVATE KEY-----\n" % SECRET,
                  "holds a private key"),
                 ("servers.json", '{"key": "-----BEGIN RSA PRIVATE KEY----- %s"}' % SECRET, "holds a private key"),
                 ("notes.txt", "x", "servers.json or <name>.pem"),
                 (".hidden.pem", CERT, "servers.json or <name>.pem")]
        for name, text, part in cases:
            with self.subTest(name=name, part=part):
                with self.assertRaises(config_files.ConfigError) as raised:
                    config_files.put(self.file(name, text), self.state)
                self.assertIn(part, str(raised.exception))
                self.assertNotIn(SECRET, str(raised.exception))
                self.assertEqual([n for n in self.config() if n != "servers.json"], [])
                self.assertFalse((self.state / "config" / "servers.json").exists())
        # the command line: exit 1, the reason on stderr, never the content
        code, out, err = self.mdf("put", str(self.file("ca.pem", CERT + "PRIVATE KEY " + SECRET)))
        self.assertEqual((code, out), (1, ""))
        self.assertIn("holds a private key", err)
        self.assertNotIn(SECRET, err)

    def test_an_empty_table_passes_and_the_shape_is_always_the_one_of_the_reader(self):
        """A table `servers` without entries is accepted, but the document always has the shape the reader of the
        worker reads (`engine.servers.shape`); a refused file leaves the one of before byte for byte."""
        target = self.state / "config" / "servers.json"
        config_files.put(self.file("servers.json", json.dumps(SERVERS)), self.state)
        before = target.read_bytes()
        for doc in ({"servers": {}, "x": 1}, {"servers": {}, "default": "rp"}, {"servers": {}, "default": None},
                    {"servers": []}, {"default": "rp"}, []):
            with self.subTest(doc=doc):
                with self.assertRaises(config_files.ConfigError) as raised:
                    config_files.put(self.file("servers.json", json.dumps(doc)), self.state)
                self.assertIn("refused by the reader of the worker", str(raised.exception))
                self.assertEqual(target.read_bytes(), before)
                self.assertEqual(self.config(), ["servers.json"])            # no temporary name left
        config_files.put(self.file("servers.json", json.dumps({"servers": {}})), self.state)
        self.assertEqual(json.loads(target.read_text()), {"servers": {}})

    def test_a_link_a_folder_or_a_large_file_is_not_read(self):
        target = self.file("real.json", json.dumps(SERVERS))
        link = self.inputs / "servers.json"
        link.symlink_to(target)
        with self.assertRaises(config_files.ConfigError) as raised:
            config_files.put(link, self.state)
        self.assertIn("cannot be opened", str(raised.exception))
        link.unlink()
        link.mkdir()
        with self.assertRaises(config_files.ConfigError):
            config_files.put(link, self.state)
        link.rmdir()
        self.file("servers.json", " " * (config_files.MAX_BYTES + 1))
        with self.assertRaises(config_files.ConfigError) as raised:
            config_files.put(self.inputs / "servers.json", self.state)
        self.assertIn("larger than 1 MiB", str(raised.exception))
        self.assertEqual(self.config(), [])
        # get: a link in config/ is not followed
        (self.state / "config").mkdir(mode=0o700, exist_ok=True)
        (self.state / "config" / "servers.json").symlink_to(target)
        with self.assertRaises(config_files.ConfigError):
            config_files.get("servers.json", self.base / "out.json", self.state)
        self.assertFalse((self.base / "out.json").exists())
        for name in ("../x.pem", "a/b.pem", "servers.json.before-x"):
            with self.subTest(name=name), self.assertRaises(config_files.ConfigError):
                config_files.get(name, self.base / "out.json", self.state)

    def test_the_command_line_prints_no_content(self):
        code, out, err = self.mdf("put", str(self.file("servers.json", json.dumps(SERVERS))))
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out, "config: servers.json written (%d B): make restart applies it\n"
                         % len(json.dumps(SERVERS)))
        self.assertNotIn("runpod.ai", out)
        code, out, err = self.mdf("get", "servers.json", "--out", str(self.base / "got.json"))
        self.assertEqual((code, out, err), (0, "", ""))
        self.assertEqual(json.loads((self.base / "got.json").read_text()), SERVERS)
        code, out, err = self.mdf("get", "absent.pem", "--out", str(self.base / "absent.pem"))
        self.assertEqual((code, out), (1, ""))
        self.assertTrue(err.startswith("config: "), err)


if __name__ == "__main__":
    unittest.main()
