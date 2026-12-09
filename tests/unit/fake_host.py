"""A user of the host for the tests of the scripts of the host (MFL060, plan r2 §9; E-7).

The scripts of the host (`scripts/env-preflight.sh`, `scripts/check.sh`, `bin/mdf`, the recipes of the Makefile) ask
who the user is with `id -u` and `id -g`, and who owns a file with `ls -ln`. The suite runs as the user of the host
on a host (1000) and as UID 0 in a container of a rootless daemon: the same answers in both, and a refusal of the
root of the host that can be proven in both, need a user of the host that is not the one of the process. `install`
writes two small programs in a folder of the PATH of the script under test:

- `id`: `-u` and `-g` answer `FAKE_HOST_UID` and `FAKE_HOST_GID` (by default 1000 and 1000); any other form is the
  real `id`;
- `ls`: the real `ls`, by its absolute path, with ONLY the third and fourth fields of a long line rewritten, the
  numeric owner and group: those of the process become those of the fake user; the group of a path that ends in
  `.sock` becomes `FAKE_SOCKET_GID` (by default 126, the group `docker` of a normal daemon); a path that contains
  `FAKE_FOREIGN` belongs to 4242:4242, another user. Nothing else of the line is touched (a `0` is also in a size or
  a time), and the exit status is the one of the real `ls`.

The checks that the shell makes itself (`[ -O FILE ]`) and `st_uid` in Python stay relative to the process, as in the
scripts: they agree with the files the test makes in both places.
"""
import os
from pathlib import Path
import shutil

FAKE_UID, FAKE_GID, SOCKET_GID, FOREIGN = 1000, 1000, 126, 4242

ID = r'''#!/bin/sh
case "$*" in
  -u) echo "${FAKE_HOST_UID:-%(uid)d}" ;;
  -g) echo "${FAKE_HOST_GID:-%(gid)d}" ;;
  *) exec '%(real)s' "$@" ;;
esac
'''

LS = r'''#!/bin/sh
foreign=; socket=
for argument; do
  case "$argument" in *FAKE_FOREIGN*) foreign=1 ;; esac
  case "$argument" in *.sock) socket=1 ;; esac
done
out=$('%(real)s' "$@"); code=$?
[ -z "$out" ] || printf '%%s\n' "$out" | awk -v ru=%(real_uid)d -v rg=%(real_gid)d -v fu="${FAKE_HOST_UID:-%(uid)d}" \
  -v fg="${FAKE_HOST_GID:-%(gid)d}" -v sg="${FAKE_SOCKET_GID:-%(socket_gid)d}" -v foreign="$foreign" -v socket="$socket" '
  NF >= 4 && $1 ~ /^[-bcdlps][-r][-w]/ {
    if (foreign) { $3 = %(foreign)d; $4 = %(foreign)d }
    else {
      if ($3 == ru) $3 = fu
      if (socket) $4 = sg; else if ($4 == rg) $4 = fg
    }
  }
  { print }'
exit "$code"
'''


def install(bin_dir, uid=FAKE_UID, gid=FAKE_GID, socket_gid=SOCKET_GID):
    """Write `id` and `ls` in `bin_dir`; returns the variables that name the fake user (for the environment)."""
    bin_dir = Path(bin_dir)
    values = {"uid": uid, "gid": gid, "socket_gid": socket_gid, "foreign": FOREIGN,
              "real_uid": os.getuid(), "real_gid": os.getgid()}
    for name, text in (("id", ID), ("ls", LS)):
        real = shutil.which(name, path="/usr/bin:/bin")
        if real is None:
            raise RuntimeError("no %s in /usr/bin or /bin" % name)
        (bin_dir / name).write_text(text % dict(values, real=real))
        (bin_dir / name).chmod(0o755)
    return {"FAKE_HOST_UID": str(uid), "FAKE_HOST_GID": str(gid), "FAKE_SOCKET_GID": str(socket_gid)}
