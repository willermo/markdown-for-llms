#!/usr/bin/env python3
"""A fake curl for the tests of `gpu/volume_boot.py` (MFL056): no network. The file of a URL is the file of the same
name in FAKE_CURL_SRC; `-o PATH` writes it there (truncating, as curl does), `-C -` resumes from the size of PATH
(appending the rest, as curl with a server that honours `Range`). Every invocation is a JSON line in FAKE_CURL_LOG.
FAKE_CURL_MODE, a comma list of NAME=ACTION for the file NAME (or `*`):

    fail             exit 22 without writing
    fail-resume      exit 33 on a resume, writing nothing (a server without Range)
    wrong-resume     a resume appends bytes that are not those of the file
    cut=N            write at most N bytes of the file in total, then exit 18 (a partial transfer)
    slow=S           sleep S seconds before writing (a test kills it meanwhile)
    garbage          write the right size of other bytes, exit 0

Standard library only.
"""
import json
import os
from pathlib import Path
import sys
import time


def main(argv):
    out, resume, url, rate, i = None, False, None, None, 0
    while i < len(argv):
        a = argv[i]
        if a == "-o":
            out, i = argv[i + 1], i + 2
        elif a == "-C":
            resume, i = argv[i + 1] == "-", i + 2
        elif a == "--limit-rate":
            rate, i = argv[i + 1], i + 2
        elif a in ("--retry", "--connect-timeout", "--speed-limit", "--speed-time"):
            i += 2
        elif a.startswith("-"):
            i += 1
        else:
            url, i = a, i + 1
    name = url.rsplit("/", 1)[1]
    modes = {}
    for item in filter(None, os.environ.get("FAKE_CURL_MODE", "").split(",")):
        key, _, action = item.partition("=")
        modes.setdefault(key, []).append(action)
    actions = modes.get(name, []) + modes.get("*", [])
    with open(os.environ["FAKE_CURL_LOG"], "a") as fh:
        fh.write(json.dumps({"file": name, "resume": resume, "rate": rate, "url": url, "out": out}) + "\n")
    src = (Path(os.environ["FAKE_CURL_SRC"]) / name).read_bytes()
    for action in actions:
        if action.startswith("slow="):
            time.sleep(float(action[5:]))
    if "fail" in actions:
        return 22
    path = Path(out)
    have = path.stat().st_size if (resume and path.exists()) else 0
    if resume and "fail-resume" in actions:
        return 33
    data = src[have:] if resume else src
    if resume and "wrong-resume" in actions:
        data = b"\xff" * len(data)
    if "garbage" in actions:
        data = b"\x00" * len(src)
        have = 0
    code = 0
    for action in actions:
        if action.startswith("cut="):
            limit = int(action[4:])
            if have + len(data) > limit:
                data, code = data[:max(0, limit - have)], 18
    with open(path, "ab" if resume else "wb") as fh:
        fh.write(data)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
