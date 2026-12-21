"""The check of the project installed in the images `engine` and `api` (MFL053, docker/app/Dockerfile).

The images install the project with `uv sync --locked --no-editable`; the same RUN then runs
/opt/mdf/check-install.py, written in the Dockerfile by `COPY <<'CHECK'`. This test takes that very text from the
Dockerfile and runs it, in a separate interpreter, on synthetic installations: one equal to its wheel passes,
and a different content, a missing file, an extra file, a RECORD that does not match, an editable or foreign
origin, a second distribution and an entry point that runs something else are refused.
"""
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[2]
DIST = "markdown_for_llms-1.0.0.dist-info"
WHEEL_MEMBERS = {
    "markdown_for_llms/__init__.py": b'__version__ = "1.0.0"\n',
    "markdown_for_llms/cli.py": b"def main():\n    return 0\n",
    "markdown_for_llms/web/index.html": b"<p>Inert reader</p>\n",
    "markdown_for_llms/engine/data/toolchain.json": b"{}\n",
    DIST + "/METADATA": b"Metadata-Version: 2.4\nName: markdown-for-llms\nVersion: 1.0.0\n",
    DIST + "/WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    DIST + "/entry_points.txt": b"[console_scripts]\nmdf = markdown_for_llms.cli:main\n",
    DIST + "/top_level.txt": b"markdown_for_llms\n",
    DIST + "/licenses/LICENSE": b"MIT\n",
}
SCRIPT_BODY = ("# -*- coding: utf-8 -*-\nimport sys\nfrom markdown_for_llms.cli import main\nif __name__ == \"__main__\":\n"
               "    if sys.argv[0].endswith(\"-script.pyw\"):\n        sys.argv[0] = sys.argv[0][:-11]\n"
               "    elif sys.argv[0].endswith(\".exe\"):\n        sys.argv[0] = sys.argv[0][:-4]\n    sys.exit(main())\n")


def check_source():
    text = (ROOT / "docker" / "app" / "Dockerfile").read_text(encoding="utf-8")
    found = re.findall(r"^COPY <<'CHECK' /opt/mdf/check-install\.py\n(.*?)^CHECK$", text, re.M | re.S)
    if len(found) != 1:
        raise AssertionError("the Dockerfile writes check-install.py once, in a heredoc `CHECK`")
    return found[0]


def digest(data):
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def record(files, script):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    for name, data in sorted(files.items()):
        writer.writerow([name, digest(data), len(data)])
    writer.writerow(["../../../bin/mdf", digest(script), len(script)])
    writer.writerow([DIST + "/RECORD", "", ""])
    return out.getvalue().encode()


class InstallCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = check_source()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        (self.tmp / "check-install.py").write_text(self.source, encoding="utf-8")
        self.wheel = self.tmp / "markdown_for_llms-1.0.0-py3-none-any.whl"
        members = dict(WHEEL_MEMBERS)
        members[DIST + "/RECORD"] = b"".join(
            ("%s,%s,%d\n" % (n, digest(d), len(d))).encode() for n, d in sorted(members.items())) + \
            (DIST + "/RECORD,,\n").encode()
        with zipfile.ZipFile(self.wheel, "w") as archive:
            for name, data in members.items():
                archive.writestr(name, data)
        self.source_dir = self.tmp / "src"
        self.source_dir.mkdir()
        self.prefix = self.tmp / "venv"
        self.site = self.prefix / "lib" / "python3.12" / "site-packages"

    def install(self, change=None, keep_record=None):
        """A synthetic installation of the wheel as `uv sync --no-editable` leaves it; `change` edits the files
        (name -> bytes, or None to remove) before RECORD is written, `keep_record` edits RECORD after."""
        files = dict(WHEEL_MEMBERS)
        files[DIST + "/INSTALLER"] = b"uv\n"
        files[DIST + "/direct_url.json"] = json.dumps({"url": self.source_dir.as_uri(), "dir_info": {}}).encode()
        files[DIST + "/uv_cache.json"] = b'{"timestamp":{"secs_since_epoch":1,"nanos":0}}'
        files[DIST + "/uv_build.json"] = b'{}'
        for name, data in (change or {}).items():
            if data is None:
                files.pop(name)
            else:
                files[name] = data
        script = ("#!%s\n" % (self.prefix / "bin" / "python3")).encode() + files.pop("<script>", SCRIPT_BODY.encode())
        for name, data in files.items():
            path = self.site / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        # bytecode compiled by the installer: not in the wheel, not in RECORD
        (self.site / "markdown_for_llms" / "__pycache__").mkdir(exist_ok=True)
        (self.site / "markdown_for_llms" / "__pycache__" / "cli.cpython-312.pyc").write_bytes(b"\x00bytecode")
        data = record(files, script)
        if keep_record:
            data = keep_record(data)
        (self.site / DIST / "RECORD").write_bytes(data)
        (self.prefix / "bin").mkdir(parents=True, exist_ok=True)
        (self.prefix / "bin" / "mdf").write_bytes(script)

    def run_check(self):
        return subprocess.run([sys.executable, "-I", "-B", str(self.tmp / "check-install.py"), str(self.wheel),
                               str(self.site), str(self.prefix), str(self.source_dir)],
                              capture_output=True, text=True, timeout=60)

    def assertRefused(self, why):
        proc = self.run_check()
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("install check: ", proc.stderr)
        self.assertIn(why, proc.stderr)

    def test_an_installation_equal_to_the_wheel_passes(self):
        self.install()
        proc = self.run_check()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("install check: 9 files equal to the wheel, 4 extras of the installer", proc.stdout)

    def test_a_different_content_is_refused(self):
        self.install({"markdown_for_llms/cli.py": b"def main():\n    return 1\n"})
        self.assertRefused("different ['markdown_for_llms/cli.py']")

    def test_a_different_metadata_is_refused(self):
        self.install({DIST + "/METADATA": WHEEL_MEMBERS[DIST + "/METADATA"] + b"Requires-Dist: requests\n"})
        self.assertRefused("different ['%s/METADATA']" % DIST)

    def test_a_missing_file_is_refused(self):
        self.install({"markdown_for_llms/web/index.html": None})
        self.assertRefused("missing ['markdown_for_llms/web/index.html']")

    def test_an_extra_file_is_refused(self):
        for name in ("markdown_for_llms/stale.py", "markdown_for_llms/stale.pyc", DIST + "/extra.txt",
                     "markdown_for_llms/__pycache__/notes.txt"):
            with self.subTest(name=name):
                self.setUp()
                self.install({name: b"left over\n"})
                self.assertRefused("extra ['%s']" % name)

    def test_an_extra_file_outside_record_is_refused(self):
        self.install()
        (self.site / "markdown_for_llms" / "unlisted.py").write_bytes(b"x = 1\n")
        self.assertRefused("extra ['markdown_for_llms/unlisted.py']")

    def test_a_record_that_does_not_match_is_refused(self):
        cases = {
            "a wrong digest": (lambda r: r.replace(digest(WHEEL_MEMBERS["markdown_for_llms/cli.py"]).encode(),
                                                   digest(b"other").encode()), "RECORD digest or size differs"),
            "a row missing": (lambda r: b"".join(l for l in r.splitlines(True) if not l.startswith(b"markdown_for_llms/web/")),
                              "RECORD does not list exactly the installed files"),
            "a digest for RECORD itself": (lambda r: r.replace(b"/RECORD,,", b"/RECORD,sha256=x,1"), "RECORD has a digest"),
            "a row repeated": (lambda r: r + r.splitlines(True)[0], "RECORD row malformed or repeated"),
            "a file outside the comparison": (lambda r: r + b"../../../bin/other,sha256=x,1\n",
                                              "RECORD lists a file outside the comparison"),
        }
        for name, (edit, why) in cases.items():
            with self.subTest(case=name):
                self.setUp()
                self.install(keep_record=edit)
                self.assertRefused(why)

    def test_an_editable_or_foreign_origin_is_refused(self):
        for name, direct in (("editable", {"url": self.source_dir.as_uri(), "dir_info": {"editable": True}}),
                             ("another directory", {"url": "file:///elsewhere", "dir_info": {}}),
                             ("a wheel", {"url": self.wheel.as_uri(), "archive_info": {}})):
            with self.subTest(case=name):
                self.setUp()
                self.install({DIST + "/direct_url.json": json.dumps(direct).encode()})
                self.assertRefused("not editable")

    def test_a_second_distribution_is_refused(self):
        self.install()
        (self.site / "markdown_for_llms-0.9.0.dist-info").mkdir()
        self.assertRefused("not one package and one dist-info")

    def test_an_entry_point_that_runs_something_else_is_refused(self):
        self.install({"<script>": SCRIPT_BODY.replace("markdown_for_llms.cli", "other").encode()})
        self.assertRefused("bin/mdf does not run markdown_for_llms.cli:main")
        self.setUp()
        self.install({DIST + "/entry_points.txt": b"[console_scripts]\nmdf = other:main\n"})
        self.assertRefused("different")


if __name__ == "__main__":
    unittest.main()
