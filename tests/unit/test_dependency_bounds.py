"""Every requirement of `pyproject.toml` is pinned or has a range that never crosses a major version (MFL053).

The rule of the project ("Dependencies and versions" in AGENTS.md): an exact version (`==`), or exactly a lower
bound `>=L` and an upper bound `<U` where U is the next major version after L. For the 0.x series the major
version is the first component other than zero (`>=0.28.1,<0.29`, `>=0.0.32,<0.0.33`), as the caret of npm and
Cargo reads it: a choice of this project, stricter than the text of the rule, which does not define the major
version of a 0.x series. Any other operator, an open range or a range across two majors fails. The requirements
read are those of `[project]`, of its extras, of `[dependency-groups]`, of `[build-system]` and the build
constraints of uv; the lock is not read here (its versions stay those of uv.lock, tests/unit/test_lock_platforms.py).
The parser is the standard library alone: no dependency is added to write it.
"""
from pathlib import Path
import re
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[2]
REQUIREMENT = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]*)(\[[A-Za-z0-9._,-]+\])?((?:[<>=!~]=?[A-Za-z0-9.*+-]+,?)*)")
VERSION = re.compile(r"[0-9]+(?:\.[0-9]+)*")


def release(text):
    if not VERSION.fullmatch(text):
        raise ValueError("not a plain release: " + text)
    parts = [int(p) for p in text.split(".")]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def next_major(lower):
    """The first version of the next major: the first component other than zero, plus one."""
    parts = list(release(lower))
    at = next((i for i, p in enumerate(parts) if p), len(parts) - 1)
    return tuple(parts[:at]) + (parts[at] + 1,)


def violation(requirement):
    """None when the requirement keeps the rule, otherwise why it does not."""
    match = REQUIREMENT.fullmatch(requirement.replace(" ", ""))
    if not match:
        return "not a requirement this guard reads (a marker, a URL?)"
    specifiers = [s for s in match[3].split(",") if s]
    if len(specifiers) == 1 and specifiers[0].startswith("==") and "*" not in specifiers[0]:
        release(specifiers[0][2:])
        return None
    lower = [s[2:] for s in specifiers if s.startswith(">=")]
    upper = [s[1:] for s in specifiers if s.startswith("<") and not s.startswith("<=")]
    if len(specifiers) != 2 or len(lower) != 1 or len(upper) != 1:
        return "neither `==` nor exactly `>=L,<U`: " + (match[3] or "no bound")
    if release(upper[0]) != next_major(lower[0]):
        return "the upper bound is not the next major after %s: %s" % (lower[0], upper[0])
    return None


def requirements():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    found = [("project", r) for r in project["project"]["dependencies"]]
    for extra, items in project["project"]["optional-dependencies"].items():
        found += [("extra " + extra, r) for r in items]
    for group, items in project["dependency-groups"].items():
        found += [("group " + group, r) for r in items]
    found += [("build-system", r) for r in project["build-system"]["requires"]]
    found += [("build constraint", r) for r in project["tool"]["uv"]["build-constraint-dependencies"]]
    return found


class TestDependencyBounds(unittest.TestCase):
    def test_every_requirement_is_pinned_or_bounded_below_the_next_major(self):
        found = requirements()
        self.assertGreater(len(found), 30)
        for where, requirement in found:
            with self.subTest(where=where, requirement=requirement):
                self.assertIsInstance(requirement, str)               # an include-group table is not read here
                self.assertIsNone(violation(requirement))

    def test_the_rule_itself(self):
        kept = ("pytest>=9.1.1,<10", "requests<3,>=2.31.0", "httpx>=0.28.1,<0.29", "black>=26.10.0,<27.0",
                "python-multipart==0.0.32", "marker-pdf[full]==2.2.0", "x>=0.0.32,<0.0.33")
        broken = ("pytest>=7.4.0,<10", "pytest>=7.4.0", "httpx", "httpx>=0.28.1,<1", "requests~=2.31",
                  "requests>=2.31,<=3", "requests>2.31,<3", "requests>=2.31,<3,!=2.32", "requests==2.*",
                  "requests>=2.31.0,<2.40", "x>=0.0.32,<0.1", "requests; python_version < '3.13'")
        for requirement in kept:
            with self.subTest(kept=requirement):
                self.assertIsNone(violation(requirement))
        for requirement in broken:
            with self.subTest(broken=requirement):
                try:
                    self.assertIsNotNone(violation(requirement))
                except ValueError:
                    pass                                              # not a plain release: refused as well


if __name__ == "__main__":
    unittest.main()
