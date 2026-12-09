#!/bin/sh
# The `init` service of compose (MFL051): init-volumes.sh UID GID DIR...
#
# A named volume is born of root. For the root of each volume, never below it: when it is already of the user
# with mode 0700, nothing is done (every `make up` after the first, every `make restart`); otherwise the root
# alone is taken (`chown 0:0`, which CAP_CHOWN allows), given its mode by its owner (so no CAP_FOWNER is needed)
# and handed to the user. Two runs in a row leave the same state. A path that is not a real directory is refused.
#
# It runs as UID 0 with the capability CHOWN alone, without network and with a read-only root: the only container
# of the product with a capability. CHOWN, CHMOD and STAT name the commands (the tests replace them).
#
# UID 0 (MFL060, plan r2 §4.2): on a normal daemon UID 0 of a container is the root of the host, and the volumes are
# never given to it, nor to GID 0. On a rootless daemon UID 0 of a container is the user of the host, and the
# services run as 0:0: the volumes go to 0:0 only when the user namespace of this container is the one of a rootless
# daemon, read from its own map (one line for 0, mapped on a user of the host that is not 0; every line three
# numbers with a length that is not 0). Any other map, or none, is refused, without a fallback. MDF_TEST_UID_MAP
# names another map for the tests alone: compose gives `init` no environment.
set -eu
[ "$#" -ge 2 ] || { echo "usage: init-volumes.sh UID GID DIR..." >&2; exit 2; }
uid=$1 gid=$2
shift 2
: "${CHOWN:=chown}" "${CHMOD:=chmod}" "${STAT:=stat}" "${MDF_TEST_UID_MAP:=/proc/self/uid_map}"
for number in "$uid" "$gid"; do
  # decimal, without a leading 0: one spelling for each identity
  case "$number" in ""|*[!0-9]*|0?*) echo "init: UID and GID are numbers, without a leading 0" >&2; exit 2 ;; esac
done
if [ "$uid" = 0 ] || [ "$gid" = 0 ]; then
  [ "$uid:$gid" = 0:0 ] || { echo "init: UID 0 and GID 0 only together, as the user of a rootless daemon (given $uid:$gid)" >&2; exit 2; }
  awk 'NF != 3 || $1 !~ /^[0-9]+$/ || $2 !~ /^[0-9]+$/ || $3 !~ /^[0-9]+$/ || $3 == 0 { bad = 1 }
       $1 == 0 { zero++; host = $2 }
       END { exit !(NR > 0 && !bad && zero == 1 && host > 0) }' "$MDF_TEST_UID_MAP" 2> /dev/null \
    || { echo "init: the volumes go to UID 0 only in the user namespace of a rootless daemon, and $MDF_TEST_UID_MAP is not its map" >&2; exit 2; }
fi
for dir in "$@"; do
  if [ -L "$dir" ] || [ ! -d "$dir" ]; then echo "init: not a directory: $dir" >&2; exit 1; fi
  state=$($STAT -c '%u %g %a' "$dir")
  if [ "$state" = "$uid $gid 700" ]; then echo "init: $dir ok"; continue; fi
  $CHOWN 0:0 "$dir"
  $CHMOD 0700 "$dir"
  $CHOWN "$uid:$gid" "$dir"
  echo "init: $dir prepared (was $state)"
done
