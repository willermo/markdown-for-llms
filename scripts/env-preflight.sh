# POSIX sh, sourced by the recipes of the Makefile and by bin/mdf (MFL051): what has to be known on the host
# before a container of the product is started. Nothing here reads a key: of the env file only the lines that
# set one of the names asked for are looked at, and the names asked for are settings of `make` and compose.
#
#   env_state FILE          the state of an env file on its ORIGINAL path, before any chmod or mount; one word:
#                           ok | missing | link | type | owner | mode
#   env_value FILE NAME     the value FILE gives NAME (the last line that sets it), without quotes; empty when unset.
#                           A comment is one only outside quotes: after a value between quotes, or after a space in
#                           a value without them. The value is text: nothing of it is ever run, and the function
#                           writes it only to its caller
#   docker_endpoint         sets mdf_socket and mdf_socket_gid from the endpoint of the Docker context in use;
#                           fails with the reason when it is not a local socket
#   docker_host_check       the requirements of the host: an ordinary user, Docker Engine 26 or newer (API 1.45),
#                           cgroup v2; fails with the reason. A normal daemon and a rootless one both pass (MFL060)
#   docker_identity         MFL060: who the containers of the product are on the daemon in use, exported as
#                           MDF_COMPOSE_UID, _GID, _DOCKER_SOCKET, _DOCKER_GID and _FAULT_USER (the user of the
#                           service `no-group` of the tests). A normal daemon: the user of the host and the group of
#                           the socket. A rootless one (the exact element "name=rootless" of its security options):
#                           0:0, UID 0 of its user namespace, which is the user of the host, on a socket of that
#                           user. The root of the host is refused before any call; a reading that is not certain
#                           stops, with the reason, without a fallback
#   docker_builder [GIVEN]  MFL060: prints the name of the capped builder of the Docker context in use, after creating
#                           it or checking it: GIVEN (the BUILDER of `make` or of the scripts), else
#                           mdf-bench-toolchain on the context `default`, else mdf-bench-toolchain-<context>. A builder
#                           that builds on another daemon, or without the caps of toolchain.json, is refused with the
#                           command that removes it; nothing is removed here
#   compose_environment FILE [warn|server]   exports what compose.yaml interpolates: the name of the project (from
#                           the directory), the identity of docker_identity, the port, the folder of the backups
#                           (MDF_COMPOSE_BACKUP_DIR, ./backups, absolute), the folder of the spend ledgers
#                           (MDF_COMPOSE_LEDGER_DIR, MFL067 B: mandatory, without a default, its string checked here;
#                           `warn` and `server` mount none and export a path that is never there) and the settings of
#                           `make` and compose that FILE gives (MDF_COMPOSE_*). MFL053: the archive and the state are the named volumes
#                           <project>_mdf-data and <project>_mdf-state, and a line of FILE that sets MDF_COMPOSE_DATA
#                           or MDF_COMPOSE_STATE, in every form env_value reads (env_sets), or either name in the
#                           environment, stops with the way out (the move of the guide); with `warn` (`make down`,
#                           `make clean`) it is said and the command goes on. Fails with the reason: status 1 when the
#                           Docker daemon in use cannot be used (docker_identity), 2 when the checkout is not valid,
#                           its directory or a setting (bin/mdf answers `invalid_setting`)
#   daemon_receipt MODE [ARG]   MFL053, after compose_environment: the receipt of the checkout (.docker-daemon, in its
#                           root, ignored by git) names the Docker daemon its two volumes are on. MODE `check`: the
#                           daemon in use is that one and the two volumes are there, or it stops; `up`: the same, and
#                           the volumes missing are made by `init` (mdf_new_volumes, line 1a of volumes_made); `bind`
#                           (`make bind-daemon`, ARG the CONFIRM): `new` for the first start, the ID of the receipt to
#                           move it, with the product stopped; `restore`, `restore-begin`, `restore-end` (ARG the
#                           identifier of a restore) and `clean`, for restore_run and clean_archive_run. A receipt that
#                           is absent while the two volumes are there is written again (said on stderr); one that is not
#                           valid is never written again. Every reading that is not certain stops, with the reason and
#                           the way out. The table of the decisions is App. C.2 of the plan of MFL053 (tranche B)
#   archive_volumes         the two volumes of the checkout on the daemon in use, by their labels of compose:
#                           mdf_volumes `both`, `none` or `partial`, mdf_present and mdf_absent
#   backup_run [BUILDER]    `make backup`, `bin/mdf backup`: the product stopped, a backup into MDF_COMPOSE_BACKUP_DIR,
#                           the spend ledgers from the ledger folder (from the state volume when it is not there yet);
#                           the last line is `backup: <its folder>`
#   backup_folders_run STATE [BUILDER]   `make backup-folders`: a backup of a state folder of before (only to move)
#   restore_run BACKUP [BUILDER] [LEDGER]   `make restore`, `bin/mdf restore`: a backup into the two volumes, absent or
#                           empty, or the resume of the same restore; it writes the receipt for the daemon in use. The
#                           spend ledgers: a ledger folder that is there must hold those of the backup (the same, or
#                           a spend.jsonl* longer); without one, LEDGER=new makes it from the backup (MFL067 B)
#   clean_archive_run CONFIRM [BUILDER]   `make clean-archive`: the archive volume, by the identifier of its archive;
#                           after a restore not finished, only the volumes that restore found empty
#   config_put FILE [BUILDER], config_get NAME OUT [BUILDER]   `make config-put`, `make config-get`: servers.json or
#                           a <name>.pem in config/ of the state volume, and back into a new file
#
#   ledger_check [MODE]     MFL067 B, after compose_environment: the folder of the spend ledgers with a cap
#                           (MDF_COMPOSE_LEDGER_DIR), only readings: its path (no link, no git work tree, folders above
#                           of root or of the user and not writable by others, apart from the folder of the backups)
#                           and the folder (a sibling of an operation interrupted, modes, entries, its receipt). MODE
#                           `mount` (the default) wants it there; `backup`, `move`, `new` and `restore` admit it absent
#   ledger_wall full|frequent [nomounts]   after ledger_check and the receipt: the state volume holds no spend ledger
#                           the folder does not account for (the copy of a move, said); `frequent` trusts a worker
#                           that runs with the two binds of the folder
#   ledger_new_run, ledger_move_run [BUILDER], ledger_clean_volume_run CONFIRM [BUILDER]   `make up LEDGER=new`,
#                           `make ledger-move`, `make ledger-clean-volume`: the folder made aside and published by one
#                           rename, and the copy left in the volume after a move emptied
#
#   gpu_host_check          the GPUs of the user (MFL051 B): an amd64 daemon with the runtime of the NVIDIA
#                           Container Toolkit; fails with the reason
#   server_environment FILE  the remote GPU server (compose.server.yaml): exports its address (never the loopback
#                           nor every address, in IPv4 or in IPv6: server_address_local),
#                           its port (23467) and the paths of its two private files, the TLS folder and the bearer
#                           key, each checked as a private regular file of the user; fails with the reason
#
#   install_cli CHECKOUT DIR   writes DIR/mdf: `#!/bin/sh`, a check that bin/mdf of CHECKOUT is still there (else
#                           "checkout not found: run make install-cli again", exit 127) and the `exec` of it
#   restart_report          one line for each service of the compose project that Docker started again by itself
#                           (`RestartCount` of `docker inspect`, or the state `restarting`): the service, the
#                           count and the last error line of its log. Returns 1 when there is one. The restart
#                           policy of the services stays as it is: a service that leaves with an error is started
#                           again, and this is how `make up` and `make status` say so.
#
#   gpu_env_ready FILE      MFL056, the targets of the rented GPUs (`make runpod`, `make runpod-session`,
#                           `make run-tool`): FILE checked on its current path before `compose_environment` reads it
#                           and before each `compose run` mounts it (`env_state`): ok and mode pass, without a chmod (a
#                           file not private is refused by the reader in the container, with its closed code); missing,
#                           link, type and owner stop with the reason
#   gpu_drivers_ready       the launcher of the product is running (`make up` first, as for `make bench`); fails with
#                           "run make up"
#   gpu_data_id             the git ids (`git hash-object`) of the presets and of the manifest of the weights of this
#                           checkout, joined by a comma: the image checks them against its own (`gpu/driver_entry.py`)
#   run_tool_dirs DIR TOOL  a tool of a run: DIR a directory under temp/ of this checkout, not a link, of the user;
#                           TOOL a file of DIR/tools (or `tests`, the folder of their tests); sets mdf_tool_dir (DIR/tools)
#                           and mdf_tool_out (DIR/live, made 0700) as absolute paths; fails with the reason
#
# The link is checked here, on the host: inside a container the mounted file is already resolved, and the reader
# of the keys (`engine/envfile.py`, O_NOFOLLOW) could not see it. Limit: between this check and the mount a
# process of the same user can replace the file; it is the trust in the processes of the same user the product
# already has.

env_state() {
  if [ -L "$1" ]; then echo link; return; fi
  if [ ! -e "$1" ]; then echo missing; return; fi
  if [ ! -f "$1" ]; then echo type; return; fi
  # POSIX `ls -n`: mode, links, numeric owner. The name is not parsed.
  mdf_ls=$(LC_ALL=C ls -lnd -- "$1") || { echo type; return; }
  # shellcheck disable=SC2086
  set -- $mdf_ls
  if [ "$3" != "$(id -u)" ]; then echo owner; return; fi
  case $1 in -rw-------*) echo ok ;; *) echo mode ;; esac
}

env_value() {
  [ -f "$1" ] || return 0
  # In order (SOL-A2-N1): a value between single quotes, then one between double quotes, each up to its closing
  # quote and with nothing after it but a comment: what is between the quotes is the value, a ` #` in it included
  # (`t` ends there). Then a value without quotes: a comment starts at a `#` after a space. The last two lines
  # are for a value that opens a quote and holds that quote again: its outer quotes go, as before. A comment is
  # recognized only outside the quotes, and escape sequences are not handled: a backslash, and a quote after it,
  # stay as they are.
  sed -n "s/^[[:space:]]*\(export[[:space:]][[:space:]]*\)\{0,1\}$2[[:space:]]*=[[:space:]]*//p" "$1" | tail -n 1 \
    | sed -e "s/^'\([^']*\)'[[:space:]]*\(#.*\)\{0,1\}\$/\1/" -e t \
          -e 's/^"\([^"]*\)"[[:space:]]*\(#.*\)\{0,1\}$/\1/' -e t \
          -e 's/[[:space:]][[:space:]]*#.*$//' -e 's/[[:space:]]*$//' -e "s/^'\(.*\)'\$/\1/" -e 's/^"\(.*\)"$/\1/'
}

docker_endpoint() {
  mdf_endpoint=$(docker context inspect --format '{{.Endpoints.docker.Host}}') \
    || { echo "Docker does not answer: is it installed, and is the daemon running?" >&2; return 1; }
  case "$mdf_endpoint" in
    unix://*) mdf_socket=${mdf_endpoint#unix://} ;;
    *) echo "the Docker endpoint of the context in use is not a local socket: $mdf_endpoint" >&2; return 1 ;;
  esac
  [ -S "$mdf_socket" ] || { echo "the Docker socket of the context in use does not exist: $mdf_socket" >&2; return 1; }
  # the group of the socket itself (`-L`: Docker Desktop gives a link), numeric
  mdf_socket_gid=$(LC_ALL=C ls -lnL -- "$mdf_socket" | awk '{ print $4 }')
  case "$mdf_socket_gid" in ""|*[!0-9]*) echo "the group of the Docker socket cannot be read: $mdf_socket" >&2; return 1 ;; esac
}

docker_host_check() {
  [ "$(id -u)" != 0 ] || { echo "run as an ordinary user, not as root" >&2; return 1; }
  mdf_api=$(docker version --format '{{.Server.APIVersion}}') \
    || { echo "the Docker daemon does not answer to your user (docker version)" >&2; return 1; }
  mdf_major=${mdf_api%%.*}; mdf_minor=${mdf_api#*.}
  case "$mdf_major$mdf_minor" in ""|*[!0-9]*) echo "the version of the Docker API cannot be read: $mdf_api" >&2; return 1 ;; esac
  if [ "$mdf_major" -lt 1 ] || { [ "$mdf_major" -eq 1 ] && [ "$mdf_minor" -lt 45 ]; }; then
    echo "Docker Engine 26 or newer is needed (API 1.45): this daemon has API $mdf_api" >&2; return 1
  fi
  mdf_info=$(docker info --format '{{.CgroupVersion}} {{.SecurityOptions}}')
  case "$mdf_info" in "2 "*) ;; *) echo "cgroup v2 is needed: this daemon reports cgroup ${mdf_info%% *}" >&2; return 1 ;; esac
}

docker_identity() {
  # the root of the host, before any call: on a normal daemon it would give the containers the root of the host
  [ "$(id -u)" != 0 ] || { echo "run as an ordinary user, not as root" >&2; return 1; }
  docker_endpoint || return 1
  mdf_options=$(docker info --format '{{json .SecurityOptions}}') \
    || { echo "the security options of the Docker daemon cannot be read (docker info): stopped, without a fallback" >&2; return 1; }
  # Refused here: no output, `null`, `<no value>`, an output that is not between the brackets of a list. The syntax
  # of the JSON is not parsed: what is read below rests on the compact JSON the formatter of Docker writes
  case "$mdf_options" in
    \[*\]) ;;
    *) echo "the security options of the Docker daemon are not a list: '$mdf_options'; stopped, without a fallback" >&2; return 1 ;;
  esac
  # rootless only with the exact element "name=rootless" (a JSON list: a quote inside an element is escaped, so an
  # element starts after `[` or `,` and ends before `,` or `]`)
  case "$mdf_options" in
    *'["name=rootless"]'*|*'["name=rootless",'*|*',"name=rootless"]'*|*',"name=rootless",'*)
      mdf_socket_uid=$(LC_ALL=C ls -lnL -- "$mdf_socket" | awk '{ print $3 }')
      [ "$mdf_socket_uid" = "$(id -u)" ] || {
        echo "the rootless Docker socket $mdf_socket belongs to another user (UID ${mdf_socket_uid:-unknown}), not to you" >&2
        return 1; }
      # UID 0 of the user namespace of the daemon is the user of the host; group 0 is its primary group
      MDF_COMPOSE_UID=0; MDF_COMPOSE_GID=0; MDF_COMPOSE_DOCKER_GID=0; MDF_COMPOSE_FAULT_USER=65534:65534 ;;
    *)
      MDF_COMPOSE_UID=$(id -u); MDF_COMPOSE_GID=$(id -g); MDF_COMPOSE_DOCKER_GID=$mdf_socket_gid
      MDF_COMPOSE_FAULT_USER=$MDF_COMPOSE_UID:$MDF_COMPOSE_GID ;;
  esac
  MDF_COMPOSE_DOCKER_SOCKET=$mdf_socket
  export MDF_COMPOSE_UID MDF_COMPOSE_GID MDF_COMPOSE_DOCKER_SOCKET MDF_COMPOSE_DOCKER_GID MDF_COMPOSE_FAULT_USER
}

docker_builder() {
  mdf_builder=${1:-}
  if [ -n "$mdf_builder" ]; then
    # a name of buildx, and never an option: checked before any call
    mdf_clean=$(printf '%s' "$mdf_builder" | LC_ALL=C tr -cd 'A-Za-z0-9_.-')
    case "$mdf_builder" in -*) mdf_clean= ;; esac
    [ "$mdf_clean" = "$mdf_builder" ] || { echo "BUILDER: '$mdf_builder' is not a name of a builder ([A-Za-z0-9_.-], not starting with -)" >&2; return 1; }
  fi
  mdf_context=$(docker context show) || { echo "the Docker context in use cannot be read (docker context show)" >&2; return 1; }
  docker_endpoint || return 1
  if [ -z "$mdf_builder" ]; then
    if [ "$mdf_context" = default ]; then
      mdf_builder=mdf-bench-toolchain
    else
      mdf_builder=$(printf '%s' "$mdf_context" | LC_ALL=C tr -cd 'A-Za-z0-9_-')
      [ -n "$mdf_builder" ] || { echo "the name of the Docker context '$mdf_context' gives no name of a builder: give one with BUILDER=" >&2; return 1; }
      mdf_builder=mdf-bench-toolchain-$mdf_builder
    fi
  fi
  # the caps recorded in toolchain.json (`builder`), from the checkout the command runs in
  mdf_record=markdown_for_llms/engine/data/toolchain.json
  mdf_buildkit=$(sed -n '/^ "builder": {$/,/^ }/ s/^  "image": "\(moby\/buildkit@sha256:[0-9a-f]\{64\}\)",\{0,1\}$/\1/p' \
    "$mdf_record" 2> /dev/null)
  mdf_memory=$(sed -n '/^ "builder": {$/,/^ }/ s/^  "memory": "\([0-9][0-9]*[kmg]\)",\{0,1\}$/\1/p' "$mdf_record" 2> /dev/null)
  case "$mdf_buildkit$mdf_memory" in *"
"*) mdf_buildkit= ;; esac
  [ -n "$mdf_buildkit" ] && [ -n "$mdf_memory" ] \
    || { echo "the builder of $mdf_record (image and memory) cannot be read here" >&2; return 1; }
  if ! mdf_inspect=$(docker buildx inspect "$mdf_builder" 2> /dev/null); then
    docker buildx create --name "$mdf_builder" --driver docker-container --driver-opt "image=$mdf_buildkit" \
      --driver-opt "memory=$mdf_memory" --driver-opt "memory-swap=$mdf_memory" "$mdf_context" > /dev/null \
      || { echo "the builder $mdf_builder cannot be created on the context $mdf_context" >&2; return 1; }
    mdf_inspect=$(docker buildx inspect "$mdf_builder") \
      || { echo "the builder $mdf_builder cannot be read after its creation" >&2; return 1; }
  fi
  # the driver, every node on the daemon in use (the name of the context or its socket) and on every node the caps
  printf '%s\n' "$mdf_inspect" | awk -v ctx="$mdf_context" -v sock="unix://$mdf_socket" \
      -v image="image=\"$mdf_buildkit\"" -v memory="memory=\"$mdf_memory\"" -v swap="memory-swap=\"$mdf_memory\"" '
    function rest(line) { sub(/^[^:]*:[ \t]*/, "", line); sub(/[ \t]+$/, "", line); return line }
    /^Driver:/ { driver = rest($0) }
    /^Endpoint:/ { nodes++; if (rest($0) != ctx && rest($0) != sock) bad = 1 }
    /^Driver Options:/ {
      options++; found = 0
      n = split(rest($0), field, /[ \t]+/)
      for (i = 1; i <= n; i++) if (field[i] == image) found += 1; else if (field[i] == memory) found += 2; else if (field[i] == swap) found += 4
      if (found != 7) bad = 1
    }
    END { exit !(driver == "docker-container" && nodes > 0 && options == nodes && !bad) }' || {
    echo "the builder $mdf_builder builds on another daemon, or without its caps (driver docker-container, every node on the context $mdf_context or unix://$mdf_socket, image=$mdf_buildkit memory=$mdf_memory memory-swap=$mdf_memory):" >&2
    echo "  remove it with \`docker buildx rm $mdf_builder\` (it is never removed here), or give another one with BUILDER=" >&2
    return 1; }
  printf '%s\n' "$mdf_builder"
}

ledger_string_check() {   # PATH: MDF_COMPOSE_LEDGER_DIR as a string (MFL067 B): absolute, without ':' or a line
  # break (it is mounted), canonical (no //, /./, /../ or / at the end) and not / itself
  case "$1" in
    /*) ;;
    *) echo "MDF_COMPOSE_LEDGER_DIR is not an absolute path (.env does not expand ~): $1" >&2; return 1 ;;
  esac
  case "$1" in
    *:*|*"
"*) echo "MDF_COMPOSE_LEDGER_DIR has ':' or a line break: it cannot be mounted" >&2; return 1 ;;
  esac
  case "$1" in
    /|*/|*//*|*/./*|*/.|*/../*|*/..)
      echo "MDF_COMPOSE_LEDGER_DIR is not a canonical path (no //, /./ or /../, no / at the end, not /): $1" >&2; return 1 ;;
  esac
}

compose_environment() {
  docker_identity || return 1
  mdf_top=$(pwd -P)
  # the name compose derives from the directory, said here so that `make` names the same project and volumes
  COMPOSE_PROJECT_NAME=$(basename "$mdf_top" | tr '[:upper:]' '[:lower:]' | tr -cd 'a-z0-9_-' | sed 's/^[_-]*//')
  [ -n "$COMPOSE_PROJECT_NAME" ] || { echo "the name of this directory gives no name of a compose project" >&2; return 2; }
  MDF_COMPOSE_ENV_FILE=$1
  case "$MDF_COMPOSE_ENV_FILE" in /*) ;; *) MDF_COMPOSE_ENV_FILE=$mdf_top/${MDF_COMPOSE_ENV_FILE#./} ;; esac
  # MFL053: the folders of the archive and of the state are gone; a checkout that still names them has not moved yet
  for mdf_name in MDF_COMPOSE_DATA MDF_COMPOSE_STATE; do
    eval "mdf_given=\${$mdf_name:-}"
    if [ -n "$mdf_given" ] || env_sets "$1" "$mdf_name"; then
      if [ "${2:-}" = warn ]; then
        echo "warning: $mdf_name (in $1 or in the environment) is not read any more: the archive and the state are" \
          "the named volumes ${COMPOSE_PROJECT_NAME}_mdf-data and ${COMPOSE_PROJECT_NAME}_mdf-state (MFL053)" >&2
      else
        echo "$mdf_name is set (in $1 or in the environment), and it is not read any more: the archive and the state are" \
          "the named volumes ${COMPOSE_PROJECT_NAME}_mdf-data and ${COMPOSE_PROJECT_NAME}_mdf-state (MFL053). Move the" \
          "folders of before once (docs/how-to/run-in-containers.md, \"Move from the folders data and state\"), then" \
          "comment the line out" >&2
        return 2
      fi
    fi
  done
  for mdf_name in MDF_COMPOSE_BACKUP_DIR MDF_COMPOSE_MAX_CHILDREN MDF_COMPOSE_API_MEMORY \
      MDF_COMPOSE_WORKER_MEMORY MDF_COMPOSE_CLI_MEMORY MDF_COMPOSE_GPU_MEMORY MDF_PORT MDF_UPLOAD_MIB; do
    # the environment of `make` wins over the file, as for every variable of make
    eval "mdf_given=\${$mdf_name:-}"
    [ -n "$mdf_given" ] || mdf_given=$(env_value "$1" "$mdf_name")
    eval "$mdf_name=\$mdf_given"
  done
  # MFL067 B: the folder of the spend ledgers with a cap, mandatory and without a default (a wrong default would be an
  # empty ledger, and the caps would start again from zero); here its string, the folder itself in ledger_check. `warn`
  # (`make down`, `make clean`) and `server` (`make server-*`, on the machine of the GPU) mount no ledger: a path that
  # is never there, so that compose interpolates and any mount of it fails closed
  case "${2:-}" in
    warn|server) MDF_COMPOSE_LEDGER_DIR=/nonexistent/mdf-ledger-unset ;;
    *)
      mdf_given=${MDF_COMPOSE_LEDGER_DIR:-}
      [ -n "$mdf_given" ] || mdf_given=$(env_value "$1" MDF_COMPOSE_LEDGER_DIR)
      if [ -z "$mdf_given" ]; then
        echo "MDF_COMPOSE_LEDGER_DIR is not set (in $1 or in the environment): the folder of the spend ledgers with a cap," \
          "an absolute path outside every git work tree (.env.example; docs/how-to/run-in-containers.md, \"The spend" \
          "ledgers on the host\"). A checkout of before: set it, then make ledger-move; a new machine: make up LEDGER=new" >&2
        return 2
      fi
      ledger_string_check "$mdf_given" || return 2
      MDF_COMPOSE_LEDGER_DIR=$mdf_given ;;
  esac
  : "${MDF_COMPOSE_BACKUP_DIR:=./backups}" "${MDF_PORT:=23465}" "${MDF_UPLOAD_MIB:=50}"
  case "$MDF_COMPOSE_BACKUP_DIR" in /*) ;; *) MDF_COMPOSE_BACKUP_DIR=$mdf_top/${MDF_COMPOSE_BACKUP_DIR#./} ;; esac
  for mdf_name in MDF_PORT MDF_UPLOAD_MIB; do
    eval "mdf_given=\$$mdf_name"
    case "$mdf_given" in ""|*[!0-9]*) echo "$mdf_name in the env file is not a number" >&2; return 2 ;; esac
  done
  # a multipart upload is larger than its file: the API applies the limit of the file, nginx a little more
  MDF_COMPOSE_BODY_MIB=$((MDF_UPLOAD_MIB + 8))
  # the identity and the socket are exported by docker_identity
  export MDF_COMPOSE_ENV_FILE MDF_COMPOSE_BACKUP_DIR MDF_COMPOSE_MAX_CHILDREN MDF_COMPOSE_API_MEMORY \
    MDF_COMPOSE_WORKER_MEMORY MDF_COMPOSE_CLI_MEMORY MDF_COMPOSE_GPU_MEMORY MDF_PORT MDF_COMPOSE_BODY_MIB COMPOSE_PROJECT_NAME \
    MDF_COMPOSE_LEDGER_DIR
}

env_sets() {   # FILE NAME: whether a line of FILE sets NAME, in every form env_value reads (MFL053, F4)
  [ -f "$1" ] || return 1
  grep -q "^[[:space:]]*\(export[[:space:]][[:space:]]*\)\{0,1\}$2[[:space:]]*=" "$1"
}

daemon_id_valid() {   # ID: the ID Docker gives a daemon (`docker info`), one line of at most 128 characters
  case "$1" in ""|[!A-Za-z0-9]*|*[!A-Za-z0-9:-]*) return 1 ;; esac
  [ "${#1}" -le 128 ]
}

restore_id_valid() {   # ID: the identifier of a restore (F1), one grammar for the two kinds of backup
  case "$1" in *"
"*) return 1 ;; esac
  printf '%s\n' "$1" | grep -Eqx '[0-9]{8}T[0-9]{6}Z-([0-9a-f]{32}|state-[0-9a-f]{8}):[0-9a-f]{64}'
}

restore_confirm() {   # ID: the CONFIRM of `make clean-archive` for the restore ID: the identifier of the archive of its
  # backup, or the 8 hex digits of a backup of the state alone
  mdf_rc=${1%%:*}; mdf_rc=${mdf_rc#*-}
  printf '%s\n' "${mdf_rc#state-}"
}

daemon_in_use() {   # mdf_id and mdf_context: the Docker daemon in use; a reading that is not certain stops
  mdf_id=$(docker info --format '{{.ID}}') \
    || { echo "the ID of the Docker daemon in use cannot be read (docker info): stopped" >&2; return 1; }
  daemon_id_valid "$mdf_id" \
    || { echo "the ID of the Docker daemon in use is not an ID: '$mdf_id'; stopped" >&2; return 1; }
  mdf_context=$(docker context show 2> /dev/null | LC_ALL=C tr -cd 'A-Za-z0-9_.:/@+-') || mdf_context=
  : "${mdf_context:=unknown}"
}

receipt_read() {
  # the receipt of the checkout (.docker-daemon): mdf_receipt `absent` or `valid`, with mdf_bound (its ID),
  # mdf_restoring (a restore not finished, or empty) and what it says of its daemon, made harmless; only the ID is
  # ever compared. A link, a file that is not regular, of another user or that cannot be read, and a file without
  # exactly one valid line id= or with a line restoring= that is not an identifier of a restore, stop: such a file
  # is never written again by make ("look at it")
  mdf_file=$mdf_top/.docker-daemon
  mdf_receipt=absent; mdf_bound=; mdf_restoring=; mdf_bound_context=; mdf_bound_endpoint=
  if [ -L "$mdf_file" ]; then
    echo "$mdf_file is a link: the receipt of the Docker daemon is a regular file; stopped (look at it)" >&2; return 1
  fi
  [ -e "$mdf_file" ] || return 0
  [ -f "$mdf_file" ] || { echo "$mdf_file is not a regular file: stopped (look at it)" >&2; return 1; }
  # POSIX `ls -n`: mode, links, numeric owner. The name is not parsed.
  mdf_owner=$(LC_ALL=C ls -lnd -- "$mdf_file" | awk '{ print $3 }')
  [ "$mdf_owner" = "$(id -u)" ] || { echo "$mdf_file belongs to another user (UID ${mdf_owner:-unknown}): stopped" >&2; return 1; }
  [ -r "$mdf_file" ] || { echo "$mdf_file cannot be read: stopped" >&2; return 1; }
  mdf_bound=$(awk '/^id=/ { n++; v = substr($0, 4) } END { if (n != 1) exit 1; print v }' "$mdf_file") || mdf_bound=
  daemon_id_valid "$mdf_bound" || {
    echo "$mdf_file has not one valid line id=<the ID of a Docker daemon>: it was not written by make; stopped" >&2
    echo "  (look at it: make never writes it again while it is not valid)" >&2; return 1; }
  mdf_restoring=$(awk '/^restoring=/ { n++; v = substr($0, 11) } END { if (n > 1 || (n == 1 && v == "")) exit 1; print v }' \
    "$mdf_file") || mdf_restoring=-
  if [ -n "$mdf_restoring" ] && ! restore_id_valid "$mdf_restoring"; then
    echo "$mdf_file has a line restoring= that is not the identifier of a restore, or more than one: it was not written by make; stopped (look at it)" >&2
    mdf_restoring=; return 1
  fi
  mdf_bound_context=$(sed -n 's/^context=//p' "$mdf_file" | head -n 1 | LC_ALL=C tr -cd 'A-Za-z0-9_.:/@+-')
  mdf_bound_endpoint=$(sed -n 's/^endpoint=//p' "$mdf_file" | head -n 1 | LC_ALL=C tr -cd 'A-Za-z0-9_.:/@+-')
  mdf_receipt=valid
}

receipt_write() {   # [RESTORING]: the receipt for the daemon in use, whole or not at all; with a line restoring= during a restore
  mdf_tmp=$(umask 077; mktemp "$mdf_top/.docker-daemon.XXXXXX") \
    || { echo "the receipt of the Docker daemon cannot be written in $mdf_top" >&2; return 1; }
  if { printf '%s\n' '# The Docker daemon of the archive and the state of this checkout (its named volumes): `make bind-daemon` changes it.'
       printf 'id=%s\ncontext=%s\nendpoint=unix://%s\nbound=%s\n' "$mdf_id" "$mdf_context" \
         "$(printf '%s' "$mdf_socket" | LC_ALL=C tr -d '\000-\037')" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
       if [ -n "${1:-}" ]; then printf 'restoring=%s\n' "$1"; fi; } > "$mdf_tmp" \
      && chmod 600 "$mdf_tmp" && mv -f "$mdf_tmp" "$mdf_top/.docker-daemon"; then
    return 0
  fi
  rm -f "$mdf_tmp"; echo "the receipt of the Docker daemon cannot be written in $mdf_top" >&2; return 1
}

archive_volumes() {
  # the two volumes of this checkout on the daemon in use: mdf_volumes `both`, `none` or `partial`, mdf_present and
  # mdf_absent (`data`, `state`). A volume with the name and without the labels compose gives it for this project
  # stops: it was not made by compose for this checkout. A reading that is not certain stops
  mdf_present=; mdf_absent=
  for mdf_which in data state; do
    mdf_volume=${COMPOSE_PROJECT_NAME}_mdf-$mdf_which
    if mdf_seen=$(docker volume inspect --format \
        '{{index .Labels "com.docker.compose.project"}} {{index .Labels "com.docker.compose.volume"}}' "$mdf_volume" 2>&1); then
      if [ "$mdf_seen" != "$COMPOSE_PROJECT_NAME mdf-$mdf_which" ]; then
        echo "the volume $mdf_volume is on the Docker daemon in use, but it was not made by compose for this checkout (labels:" \
          "$(printf '%s' "$mdf_seen" | tr '\n' ' ' | LC_ALL=C tr -cd 'A-Za-z0-9_.:/@+ <>-' | cut -c1-200)): stopped, look at it" \
          "(docker volume inspect $mdf_volume)" >&2
        return 1
      fi
      mdf_present="$mdf_present $mdf_which"
    else
      case "$(printf '%s' "$mdf_seen" | tr '[:upper:]' '[:lower:]')" in
        *"no such volume"*) mdf_absent="$mdf_absent $mdf_which" ;;
        *) echo "the volume $mdf_volume cannot be read on the Docker daemon in use" \
             "($(printf '%s\n' "$mdf_seen" | grep -v '^[[:space:]]*$' | tail -n 1 | cut -c1-200)): stopped" >&2; return 1 ;;
      esac
    fi
  done
  mdf_present=${mdf_present# }; mdf_absent=${mdf_absent# }
  case "$mdf_present" in "data state") mdf_volumes=both ;; "") mdf_volumes=none ;; *) mdf_volumes=partial ;; esac
}

product_stopped() {   # WHAT: no container of the project running, restarting or paused on the daemon in use: those of
  # compose (every profile) and the children of the engine (`mdf.project`)
  for mdf_label in com.docker.compose.project mdf.project; do
    mdf_up=$(docker ps -a -q --filter "label=$mdf_label=$COMPOSE_PROJECT_NAME" --filter status=running \
        --filter status=restarting --filter status=paused) \
      || { echo "$1: the containers of $COMPOSE_PROJECT_NAME on the Docker daemon in use cannot be listed: stopped (\`make down\` first, then again)" >&2; return 1; }
    [ -z "$mdf_up" ] \
      || { echo "$1: the product $COMPOSE_PROJECT_NAME is running on the Docker daemon in use: \`make down\` first" >&2; return 1; }
  done
}

receipt_other() {   # C.3: the archive is on another daemon, and the three ways out
  : "${mdf_bound_context:=<the context of that daemon>}"
  echo "the archive and the state of this checkout are on the Docker daemon $mdf_bound (context $mdf_bound_context," \
    "${mdf_bound_endpoint:-endpoint not recorded}), not on the one in use, $mdf_id (context $mdf_context). Either:" >&2
  echo "  run the command there (DOCKER_CONTEXT=$mdf_bound_context make ...);" >&2
  echo "  or move them: make backup there, then make restore BACKUP=<folder> here (docs/how-to/run-in-containers.md," \
    "\"Change of Docker daemon\");" >&2
  echo "  or use this daemon from now on, without the data of the other: make bind-daemon CONFIRM=$mdf_bound." >&2
}

receipt_first_start() {   # WHO: C.3, no archive and no receipt on the daemon in use
  echo "$1: no archive and no receipt of this checkout on the Docker daemon $mdf_id (context $mdf_context)." \
    "If this is the first start on this machine: make bind-daemon CONFIRM=new, then make up (LEDGER=new only where there" \
    "is no spend ledger yet). If the archive is on another daemon: DOCKER_CONTEXT=<its context> make up." \
    "To bring a backup here: make restore BACKUP=<folder>." >&2
}

receipt_partial() {   # WHO: no receipt, and one volume of the two on the daemon in use
  echo "$1: the volume ${COMPOSE_PROJECT_NAME}_mdf-$mdf_present is on the Docker daemon $mdf_id (context $mdf_context)," \
    "${COMPOSE_PROJECT_NAME}_mdf-$mdf_absent is not, and this checkout has no receipt (.docker-daemon): stopped, look at" \
    "them first (docker volume ls). If the archive is on another daemon: DOCKER_CONTEXT=<its context> make up." \
    "To restore a backup here: make restore BACKUP=<folder>. To use this daemon as it is: make bind-daemon CONFIRM=new." >&2
}

receipt_elsewhere() {   # a restore not finished on another daemon: it is resumed or undone there alone
  : "${mdf_bound_context:=<the context of that daemon>}"
  echo "a restore of ${mdf_restoring%%:*} is not finished on the Docker daemon $mdf_bound (context $mdf_bound_context)," \
    "not on the one in use, $mdf_id (context $mdf_context): resume it there (DOCKER_CONTEXT=$mdf_bound_context make restore" \
    "BACKUP=<that folder>), or undo it there (DOCKER_CONTEXT=$mdf_bound_context make clean-archive" \
    "CONFIRM=$(restore_confirm "$mdf_restoring"))." >&2
}

receipt_unfinished() {   # C.3: a restore not finished (E9)
  echo "a restore of ${mdf_restoring%%:*} is not finished: make restore BACKUP=<that folder> resumes it; without it," \
    "make clean-archive CONFIRM=$(restore_confirm "$mdf_restoring") removes only the volumes it found empty." >&2
}

daemon_receipt() {
  # MODE [ARG] (MFL053, D4, App. C.2 of the plan): the receipt of the Docker daemon of the archive and of the state,
  # with the volumes on the daemon in use. `up`, `check`, `bind` (ARG: the CONFIRM of `make bind-daemon`), `restore`
  # (ARG: the identifier of the restore; sets mdf_resume), `restore-begin` and `restore-end` (ARG: the same), `clean`.
  # Sets mdf_new_volumes (`up`: the volumes `init` will make) and leaves the readings of daemon_in_use, receipt_read
  # and archive_volumes. Every reading that is not certain stops, with the reason and the way out
  mdf_mode=$1; mdf_arg=${2:-}
  case "$mdf_mode" in
    up|check|bind|restore|restore-begin|restore-end|clean) ;;
    *) echo "daemon_receipt: the mode is up, check, bind, restore, restore-begin, restore-end or clean" >&2; return 1 ;;
  esac
  mdf_new_volumes=; mdf_resume=0
  daemon_in_use || return 1
  receipt_read || return 1
  archive_volumes || return 1
  if [ -n "$mdf_restoring" ]; then
    case "$mdf_mode" in up|check|bind) receipt_unfinished; return 1 ;; esac
  fi
  case "$mdf_mode" in
    up|check)
      if [ "$mdf_receipt" = valid ]; then
        [ "$mdf_bound" = "$mdf_id" ] || { receipt_other; return 1; }
        [ "$mdf_volumes" != both ] || return 0
        if [ "$mdf_mode" = up ]; then mdf_new_volumes=$mdf_absent; return 0; fi
        echo "no archive on this daemon (no volume ${COMPOSE_PROJECT_NAME}_mdf-${mdf_absent%% *} on the Docker daemon $mdf_id):" \
          "\`make up\` makes a new one, \`make restore BACKUP=<folder>\` brings one back" >&2
        return 1
      fi
      case "$mdf_volumes" in
        both) receipt_write || return 1
          echo "receipt: written again for the Docker daemon $mdf_id (context $mdf_context): the volumes of this checkout are there." >&2 ;;
        none) receipt_first_start "$mdf_mode"; return 1 ;;
        *) receipt_partial "$mdf_mode"; return 1 ;;
      esac ;;
    bind)
      if [ "$mdf_receipt" = valid ]; then
        if [ "$mdf_bound" = "$mdf_id" ]; then
          echo "bind-daemon: the archive and the state of this checkout are already on this Docker daemon ($mdf_id)"
          return 0
        fi
        if [ "$mdf_arg" = new ]; then
          echo "bind-daemon: the receipt names the daemon $mdf_bound: CONFIRM=$mdf_bound moves it" >&2; return 1
        fi
        [ "$mdf_arg" = "$mdf_bound" ] || { receipt_other; return 1; }
      elif [ "$mdf_volumes" != both ] && [ "$mdf_arg" != new ]; then
        if [ "$mdf_volumes" = none ]; then receipt_first_start bind-daemon; else receipt_partial bind-daemon; fi
        return 1
      fi
      product_stopped bind-daemon || return 1
      receipt_write || return 1
      echo "bind-daemon: the archive and the state of this checkout are on the Docker daemon $mdf_id (context $mdf_context) from now on" ;;
    restore)
      if [ -n "$mdf_restoring" ]; then
        [ "$mdf_bound" = "$mdf_id" ] || { receipt_elsewhere; return 1; }
        [ "$mdf_restoring" = "$mdf_arg" ] || { receipt_unfinished; return 1; }
        mdf_resume=1
      fi ;;
    restore-begin)
      restore_id_valid "$mdf_arg" || { echo "daemon_receipt: '$mdf_arg' is not the identifier of a restore" >&2; return 1; }
      receipt_write "$mdf_arg" || return 1 ;;
    restore-end)
      [ "$mdf_restoring" = "$mdf_arg" ] \
        || { echo "the receipt does not name the restore ${mdf_arg%%:*}: stopped, look at it ($mdf_file)" >&2; return 1; }
      receipt_write || return 1 ;;
    clean)
      if [ -n "$mdf_restoring" ] && [ "$mdf_bound" != "$mdf_id" ]; then receipt_elsewhere; return 1; fi
      if [ "$mdf_receipt" = absent ] && [ "$mdf_volumes" = both ]; then
        receipt_write || return 1
        echo "receipt: written again for the Docker daemon $mdf_id (context $mdf_context): the volumes of this checkout are there." >&2
      fi ;;
  esac
}

volumes_made() {   # after `init`: the two volumes are there, and the line 1a of each one it made (mdf_new_volumes)
  mdf_made=$mdf_new_volumes
  archive_volumes || return 1
  [ "$mdf_volumes" = both ] || { echo "the volumes of this checkout are not there after init: stopped" >&2; return 1; }
  for mdf_which in $mdf_made; do
    case "$mdf_which" in data) mdf_what=archive ;; *) mdf_what=state ;; esac
    echo "$mdf_what: volume ${COMPOSE_PROJECT_NAME}_mdf-$mdf_which, new (context $mdf_context, daemon $mdf_id)"
  done
}

engine_image() {   # [BUILDER]: the image mdf-app:engine from this checkout, with the capped builder of the Docker
  # context in use (layers from the cache): the containers of the profile `admin` run the code of this checkout
  mdf_builder=$(docker_builder "${1:-}") || return 1
  docker buildx build --builder "$mdf_builder" --load --provenance=false --sbom=false -f docker/app/Dockerfile \
      --target engine -t "${MDF_COMPOSE_ENGINE_IMAGE:-mdf-app:engine}" . >&2 \
    || { echo "the image ${MDF_COMPOSE_ENGINE_IMAGE:-mdf-app:engine} cannot be built (above)" >&2; return 1; }
}

admin_run() {   # SERVICE ARGS...: a one-off container of the profile `admin` (no network, no key, no socket)
  docker compose --progress quiet --env-file /dev/null --profile admin run --rm --no-deps -T "$@"
}

mountable() {   # WHAT PATH: an absolute path that `docker run -v` can take whole
  case "$2" in
    *:*|*"
"*) echo "$1: a path with ':' or a line break cannot be mounted: move it ($2)" >&2; return 1 ;;
  esac
}

folder_of_user() {   # WHAT PATH: a folder of the user, not a link
  if [ -L "$2" ] || [ ! -d "$2" ] || [ ! -O "$2" ]; then
    echo "$1: $2 is not a folder of yours (a link, a file, or of another user, or not there)" >&2; return 1
  fi
}

absolute() {   # PATH: made absolute from the checkout
  case "$1" in /*) printf '%s\n' "$1" ;; *) printf '%s\n' "$mdf_top/${1#./}" ;; esac
}

kv() {   # NAME: the value of the last line NAME=... of mdf_out
  printf '%s\n' "$mdf_out" | sed -n "s/^$1=//p" | tail -n 1
}

admin_inspect() {
  # data|state: what the volume holds (`mdf restore --inspect` in `admin-data` or `admin-state`, which mount that
  # volume alone, read-only: a service mounts a named volume only when it names it, MFL053 P5 step 1b): mdf_data_entries
  # or mdf_state_entries; for data also mdf_pending (a restore not finished, or `none`), mdf_pending_confirm,
  # mdf_pending_found and mdf_archive (the identifier of its archive, `none` or `unreadable`)
  mdf_out=$(admin_run "admin-$1" mdf restore --inspect "$1") \
    || { echo "what the volume ${COMPOSE_PROJECT_NAME}_mdf-$1 holds cannot be read (above): stopped" >&2; return 1; }
  mdf_entries=$(kv entries)
  case "$mdf_entries" in ""|*[!0-9]*) echo "the volume ${COMPOSE_PROJECT_NAME}_mdf-$1: no count of its entries: stopped" >&2; return 1 ;; esac
  if [ "$1" = state ]; then mdf_state_entries=$mdf_entries; return 0; fi
  mdf_data_entries=$mdf_entries
  mdf_pending=$(kv pending); mdf_pending_confirm=$(kv confirm); mdf_pending_found=$(kv found_empty); mdf_archive=$(kv archive)
  if [ "$mdf_pending" != none ]; then
    restore_id_valid "$mdf_pending" && [ "$mdf_pending_confirm" = "$(restore_confirm "$mdf_pending")" ] \
      || { echo "the marker of a restore in ${COMPOSE_PROJECT_NAME}_mdf-data cannot be read: stopped, look at it" >&2; return 1; }
    case "$mdf_pending_found" in data|state|data,state|state,data) ;;
      *) echo "the marker of a restore in ${COMPOSE_PROJECT_NAME}_mdf-data names no volume: stopped, look at it" >&2; return 1 ;;
    esac
  fi
  case "$mdf_archive" in none|unreadable) ;; *)
    printf '%s\n' "$mdf_archive" | grep -Eqx '[0-9a-f]{32}' || mdf_archive=unreadable ;;
  esac
}

backup_dir_ready() {
  # the folder of the backups (MDF_COMPOSE_BACKUP_DIR, ./backups): made 0700 when missing; a link, a file, a folder of
  # another user or one writable by group or others is refused. It is mounted whole, quoted (a space is fine)
  mdf_dir=$MDF_COMPOSE_BACKUP_DIR
  mountable "the folder of the backups (MDF_COMPOSE_BACKUP_DIR)" "$mdf_dir" || return 1
  [ -e "$mdf_dir" ] || [ -L "$mdf_dir" ] || (umask 077; mkdir -p -- "$mdf_dir") \
    || { echo "the folder of the backups $mdf_dir cannot be made" >&2; return 1; }
  folder_of_user "the folder of the backups (MDF_COMPOSE_BACKUP_DIR)" "$mdf_dir" || return 1
  case "$(LC_ALL=C ls -lnd -- "$mdf_dir" | awk '{ print $1 }')" in
    d????[!w]??[!w]*) ;;
    *) echo "the folder of the backups $mdf_dir is writable by group or others: chmod go-w it first" >&2; return 1 ;;
  esac
}

backup_name() {   # the name the container gave (name=...) as the path of the host, the last line: `backup: <folder>`
  mdf_name=$(kv name)
  printf '%s\n' "$mdf_name" | grep -Eqx '[0-9]{8}T[0-9]{6}Z-([0-9a-f]{32}|state-[0-9a-f]{8})' \
    || { echo "backup: the container gave no name of a backup" >&2; return 1; }
  echo "backup: $MDF_COMPOSE_BACKUP_DIR/$mdf_name"
}

backup_run() {
  # [BUILDER] (MFL053, App. E.3): `make backup` and `bin/mdf backup`. The receipt and the two volumes on the daemon in
  # use, the product stopped, the ledger folder (MFL067 B), the folder of the backups; then `mdf backup` in
  # `admin-archive` with that folder mounted, and the ledger folder read-only after the second wall. Without the ledger
  # folder (a checkout of before `make ledger-move`) the spend ledgers are taken from the state volume, as before, and
  # it is said. The last line is the folder of the backup on the host
  daemon_receipt check || return 1
  product_stopped backup || return 1
  ledger_check backup || return 1
  backup_dir_ready || return 1
  engine_image "${1:-}" || return 1
  if [ "$mdf_ledger_state" = present ]; then
    ledger_wall full nomounts || return 1
    mdf_out=$(admin_run -v "$MDF_COMPOSE_BACKUP_DIR:/backups" -v "$mdf_ledger:/ledger:ro" admin-archive mdf backup \
        --to /backups --origin-daemon "$mdf_id" --origin-context "$mdf_context" --origin-project "$COMPOSE_PROJECT_NAME" \
        --ledger /ledger) \
      || { echo "backup: stopped (above); a folder <name>.partial, if one is left, is not a backup" >&2; return 1; }
  else
    echo "backup: the ledger folder $mdf_ledger is not there: the spend ledgers are taken from the state volume" \
      "${COMPOSE_PROJECT_NAME}_mdf-state, as before make ledger-move"
    mdf_out=$(admin_run -v "$MDF_COMPOSE_BACKUP_DIR:/backups" admin-archive mdf backup --to /backups \
        --origin-daemon "$mdf_id" --origin-context "$mdf_context" --origin-project "$COMPOSE_PROJECT_NAME") \
      || { echo "backup: stopped (above); a folder <name>.partial, if one is left, is not a backup" >&2; return 1; }
  fi
  backup_name
}

backup_folders_run() {
  # STATE [BUILDER] (MFL053, App. E.5; only to move from the folders of before): a backup of the state folder STATE
  # alone, in `admin`, which mounts no volume of the product: STATE read-only, the folder of the backups
  [ -n "${1:-}" ] || { echo "backup-folders: STATE=<the state folder of before> (./state)" >&2; return 1; }
  mdf_from=$(absolute "$1")
  mountable backup-folders "$mdf_from" || return 1
  folder_of_user backup-folders "$mdf_from" || return 1
  backup_dir_ready || return 1
  daemon_in_use || return 1
  engine_image "${2:-}" || return 1
  mdf_out=$(admin_run -v "$mdf_from:/from-state:ro" -v "$MDF_COMPOSE_BACKUP_DIR:/backups" admin mdf backup-folders \
      --from-state /from-state --to /backups --origin-daemon "$mdf_id" --origin-context "$mdf_context" \
      --origin-project "$COMPOSE_PROJECT_NAME") \
    || { echo "backup-folders: stopped (above); a folder <name>.partial, if one is left, is not a backup" >&2; return 1; }
  backup_name
}

restore_run() {
  # BACKUP [BUILDER] [LEDGER] (MFL053, App. E.4 with F1 and F2; MFL067 B, C.5): `make restore` and `bin/mdf restore`.
  # In order: the folder; the receipt and the product stopped; the ledger folder, absent only with LEDGER=new; the
  # backup verified in `admin`, which mounts no volume (nothing is written and no volume is made when it is refused),
  # and the ledger folder that is there compared with it, read-only: one that does not hold the spend ledgers of the
  # backup (ledger=differs) stops here, before any volume is looked at; the receipt says whether a restore of this
  # backup is not finished (a resume), before the volumes are looked at; a first restore wants the two volumes absent
  # or empty, looked at by `admin-data` and `admin-state`; the origin of the backup (never a stop); `init` makes the
  # missing volumes (line 1a); the receipt with `restoring=`; `mdf restore` in `admin-archive` (restore.pending, the
  # state without the spend ledgers, the archive, its database, its identity, verified); the mount points of the
  # ledger folder (`admin-mounts`); with LEDGER=new and no folder, the spend ledgers of the backup into its sibling,
  # published by one rename; the receipt without `restoring=`
  [ -n "${1:-}" ] || { echo "restore: BACKUP=<the folder of a backup> (the folder \`make backup\` printed)" >&2; return 1; }
  case "${3:-}" in
    ""|new) ;;
    *) echo "restore: LEDGER= is new (the ledger folder made from the backup) or not given" >&2; return 1 ;;
  esac
  mdf_backup=$(absolute "$1")
  mountable restore "$mdf_backup" || return 1
  folder_of_user restore "$mdf_backup" || return 1
  daemon_in_use || return 1
  receipt_read || return 1
  product_stopped restore || return 1
  if [ "${3:-}" = new ]; then ledger_check restore || return 1; else ledger_check || return 1; fi
  if [ "${3:-}" = new ] && [ "$mdf_ledger_state" = present ]; then
    echo "restore: LEDGER=new, and the ledger folder $mdf_ledger is there: it is never written over; it is compared" \
      "with the backup"
  fi
  engine_image "${2:-}" || return 1
  if [ "$mdf_ledger_state" = present ]; then
    mdf_out=$(admin_run -v "$mdf_backup:/backup:ro" -v "$mdf_ledger:/ledger:ro" admin mdf restore --from /backup --check \
        --ledger /ledger) \
      || { echo "restore: the backup is refused (above): nothing was written, no volume was made" >&2; return 1; }
  else
    mdf_out=$(admin_run -v "$mdf_backup:/backup:ro" admin mdf restore --from /backup --check) \
      || { echo "restore: the backup is refused (above): nothing was written, no volume was made" >&2; return 1; }
  fi
  mdf_rid=$(kv restore); mdf_rconfirm=$(kv confirm); mdf_rarchive=$(kv archive); mdf_rdaemon=$(kv origin_daemon)
  mdf_rcontext=$(kv origin_context | LC_ALL=C tr -cd 'A-Za-z0-9_.:/@+-'); mdf_rcreated=$(kv created)
  restore_id_valid "$mdf_rid" && [ "$mdf_rconfirm" = "$(restore_confirm "$mdf_rid")" ] \
    || { echo "restore: the check of the backup gave no identifier of a restore: stopped" >&2; return 1; }
  mdf_rlfiles=$(kv ledger_files); mdf_rlfp=$(kv ledger_fingerprint)
  case "$mdf_rlfiles" in ""|*[!0-9]*) echo "restore: the check of the backup gave no count of its spend ledgers: stopped" >&2; return 1 ;; esac
  printf '%s\n' "$mdf_rlfp" | grep -Eqx '[0-9a-f]{64}' \
    || { echo "restore: the check of the backup gave no fingerprint of its spend ledgers: stopped" >&2; return 1; }
  if [ "$mdf_ledger_state" = present ]; then
    case "$(kv ledger)" in
      same|extends)
        echo "restore: the ledger folder $mdf_ledger holds the $mdf_rlfiles spend-ledger files of the backup ($(kv ledger)):" \
          "it stays as it is" ;;
      differs)
        echo "restore: the ledger folder $mdf_ledger does not hold the spend ledgers of the backup: stopped, nothing was" \
          "written, no volume was looked at. The paths that differ:" >&2
        printf '%s\n' "$mdf_out" | sed -n 's/^ledger_differs=/  state\//p' >&2
        echo "  A folder that belongs to another archive: name in .env the folder of this one; the folder of this archive" \
          "that went back in time (a receipt of a volume newer than the backup): look at it before you restore" >&2
        return 1 ;;
      *) echo "restore: the check of the backup gave no comparison with the ledger folder: stopped" >&2; return 1 ;;
    esac
  else
    ledger_staging_own restore "$mdf_rid" || return 1
  fi
  daemon_id_valid "$mdf_rdaemon" || mdf_rdaemon=unknown
  printf '%s\n' "$mdf_rcreated" | grep -Eqx '[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z' || mdf_rcreated=unknown
  daemon_receipt restore "$mdf_rid" || return 1
  mdf_data_entries=0; mdf_state_entries=0; mdf_pending=none; mdf_pending_confirm=none
  case " $mdf_present " in *" data "*) admin_inspect data || return 1 ;; esac
  case " $mdf_present " in *" state "*) admin_inspect state || return 1 ;; esac
  if [ "$mdf_resume" = 1 ]; then
    [ "$mdf_pending" = none ] || [ "$mdf_pending" = "$mdf_rid" ] \
      || { echo "restore: the receipt names the restore of ${mdf_rid%%:*} and the archive volume that of ${mdf_pending%%:*}: stopped, look at them" >&2; return 1; }
    echo "restore: the restore of ${mdf_rid%%:*} is not finished: it is resumed, every file written again from the backup and verified"
  else
    [ "$mdf_pending" = none ] || {
      echo "restore: the archive volume holds the marker of a restore of ${mdf_pending%%:*} that the receipt does not name" \
        "(was .docker-daemon removed?): stopped. make clean-archive CONFIRM=$mdf_pending_confirm removes only the volumes" \
        "that restore found empty" >&2; return 1; }
    for mdf_which in data state; do
      eval "mdf_n=\$mdf_${mdf_which}_entries"
      [ "$mdf_n" -eq 0 ] || {
        echo "restore: the volume ${COMPOSE_PROJECT_NAME}_mdf-$mdf_which is not empty: a restore writes only into empty" \
          "volumes. To replace what is there: make backup first, then make clean-archive CONFIRM=<id of the archive>" \
          "and docker volume rm ${COMPOSE_PROJECT_NAME}_mdf-state" >&2; return 1; }
    done
  fi
  if [ "$mdf_rarchive" = none ]; then mdf_what="of the state alone ${mdf_rid%%:*}"; else mdf_what="of the archive $mdf_rarchive"; fi
  mdf_moves=; [ "$mdf_rdaemon" = "$mdf_id" ] || mdf_moves="; it moves here, to the Docker daemon $mdf_id (context $mdf_context)"
  echo "restore: the backup $mdf_what from the Docker daemon $mdf_rdaemon (context ${mdf_rcontext:-unknown}), made $mdf_rcreated$mdf_moves"
  mdf_new_volumes=$mdf_absent
  docker compose --progress quiet --env-file /dev/null run --rm --no-deps -T init > /dev/null \
    || { echo "restore: init did not make the volumes (above): nothing was written" >&2; return 1; }
  volumes_made || return 1
  daemon_receipt restore-begin "$mdf_rid" || return 1
  mdf_out=$(admin_run -v "$mdf_backup:/backup:ro" admin-archive mdf restore --from /backup --restore-id "$mdf_rid" \
      --found-empty data,state) || { echo "restore: stopped (above)." >&2; mdf_restoring=$mdf_rid; receipt_unfinished; return 1; }
  printf '%s\n' "$mdf_out"
  admin_run admin-mounts \
    || { echo "restore: the mount points of the ledger folder cannot be made in the state volume (above)" >&2; mdf_restoring=$mdf_rid; receipt_unfinished; return 1; }
  if [ "$mdf_ledger_state" = absent ]; then
    ledger_begin restore "$mdf_rid" || { mdf_restoring=$mdf_rid; receipt_unfinished; return 1; }
    mdf_out=$(admin_run -v "$mdf_backup:/backup:ro" -v "$mdf_staging:/ledger" admin mdf restore --from /backup \
        --ledger-into /ledger --restore-id "$mdf_rid") \
      || { echo "restore: the spend ledgers of the backup were not written (above): nothing was published" >&2; mdf_restoring=$mdf_rid; receipt_unfinished; return 1; }
    if [ "$(kv files)" != "$mdf_rlfiles" ] || [ "$(kv fingerprint)" != "$mdf_rlfp" ]; then
      echo "restore: the spend ledgers written aside ($(kv files) files, fingerprint $(kv fingerprint)) are not those of" \
        "the backup ($mdf_rlfiles files, $mdf_rlfp): stopped, nothing was published" >&2
      mdf_restoring=$mdf_rid; receipt_unfinished; return 1
    fi
    ledger_publish "$mdf_rlfp" || { mdf_restoring=$mdf_rid; receipt_unfinished; return 1; }
    echo "ledger: $mdf_ledger, made from the backup (made=restored, $mdf_rlfiles files, fingerprint $mdf_rlfp)"
  fi
  daemon_receipt restore-end "$mdf_rid" || return 1
  echo "restore: done; the receipt names the Docker daemon $mdf_id (context $mdf_context): make up starts the product"
}

clean_archive_run() {
  # CONFIRM [BUILDER] (MFL053): `make clean-archive`. The archive volume goes only by the identifier of its archive,
  # read from the volume, with the product stopped; the state never (by hand, after a backup). After a restore that is
  # not finished (E9), CONFIRM is the one the restore names, and only the volumes it found empty go: those of its
  # marker, or without a marker (a crash before it) those empty now; then the line restoring= of the receipt
  mdf_confirm=${1:-}
  daemon_receipt clean || return 1
  product_stopped clean-archive || return 1
  mdf_data_entries=0; mdf_state_entries=0; mdf_pending=none; mdf_pending_found=none; mdf_archive=none
  [ "$mdf_volumes" = none ] || engine_image "${2:-}" || return 1
  case " $mdf_present " in *" data "*) admin_inspect data || return 1 ;; esac
  case " $mdf_present " in *" state "*) admin_inspect state || return 1 ;; esac
  if [ -n "$mdf_restoring" ] || [ "$mdf_pending" != none ]; then
    if [ -n "$mdf_restoring" ] && [ "$mdf_pending" != none ] && [ "$mdf_pending" != "$mdf_restoring" ]; then
      echo "clean-archive: the receipt names the restore of ${mdf_restoring%%:*} and the archive volume that of ${mdf_pending%%:*}: stopped, look at them" >&2
      return 1
    fi
    if [ "$mdf_pending" != none ]; then
      mdf_rid=$mdf_pending; mdf_remove=$(printf '%s' "$mdf_pending_found" | tr ',' ' ')
    else
      mdf_rid=$mdf_restoring; mdf_remove=
      for mdf_which in $mdf_present; do
        eval "mdf_n=\$mdf_${mdf_which}_entries"
        [ "$mdf_n" -ne 0 ] || mdf_remove="$mdf_remove $mdf_which"
      done
    fi
    mdf_expected=$(restore_confirm "$mdf_rid")
    if [ "$mdf_confirm" != "$mdf_expected" ]; then
      echo "clean-archive: this undoes the restore of ${mdf_rid%%:*}, which is not finished: it removes only the volumes" \
        "that restore found empty (${mdf_remove# }), never one that held data before it." >&2
      echo "               To confirm: make clean-archive CONFIRM=$mdf_expected" >&2; return 1
    fi
    for mdf_which in $mdf_remove; do
      case " $mdf_present " in *" $mdf_which "*) ;; *) continue ;; esac
      docker volume rm "${COMPOSE_PROJECT_NAME}_mdf-$mdf_which" > /dev/null \
        || { echo "clean-archive: the volume ${COMPOSE_PROJECT_NAME}_mdf-$mdf_which cannot be removed (above)" >&2; return 1; }
      echo "clean-archive: removed the volume ${COMPOSE_PROJECT_NAME}_mdf-$mdf_which"
    done
    if [ -n "$mdf_restoring" ]; then receipt_write || return 1; fi
    if [ -z "$(printf '%s' "$mdf_remove" | tr -d ' ')" ]; then
      echo "clean-archive: no volume of the restore of ${mdf_rid%%:*} was empty: they stay as the restore wrote and verified them"
    else
      echo "clean-archive: the restore of ${mdf_rid%%:*} is undone"
    fi
    return 0
  fi
  case " $mdf_present " in *" data "*) ;; *)
    echo "clean-archive: there is no archive volume ${COMPOSE_PROJECT_NAME}_mdf-data on the Docker daemon in use: nothing" \
      "to remove (the state goes only by hand, after a backup)" >&2; return 1 ;;
  esac
  case "$mdf_archive" in
    none)
      if [ "$mdf_data_entries" -eq 0 ]; then
        echo "clean-archive: the archive volume ${COMPOSE_PROJECT_NAME}_mdf-data is empty: there is no archive to remove"
        return 0
      fi
      echo "clean-archive: the archive volume ${COMPOSE_PROJECT_NAME}_mdf-data holds files but no identity.json: stopped, look at it" >&2
      return 1 ;;
    unreadable)
      echo "clean-archive: the identity of the archive in ${COMPOSE_PROJECT_NAME}_mdf-data cannot be read: stopped, look at it" >&2
      return 1 ;;
  esac
  if [ "$mdf_confirm" != "$mdf_archive" ]; then
    echo "clean-archive: this deletes the archive volume ${COMPOSE_PROJECT_NAME}_mdf-data with every document in it;" \
      "the state and the weights stay." >&2
    echo "               To confirm: make clean-archive CONFIRM=$mdf_archive" >&2; return 1
  fi
  docker volume rm "${COMPOSE_PROJECT_NAME}_mdf-data" > /dev/null \
    || { echo "clean-archive: the volume ${COMPOSE_PROJECT_NAME}_mdf-data cannot be removed (above)" >&2; return 1; }
  echo "clean-archive: removed the volume ${COMPOSE_PROJECT_NAME}_mdf-data"
}

# --- the spend ledgers with a cap, in a folder of the host (MFL067 B, INF176) --------------------------------------
# The folder MDF_COMPOSE_LEDGER_DIR (R) holds gpu-ledger/ and bench/runs/, bind-mounted on /state/gpu-ledger and
# /state/bench/runs of `worker` and `cli` (compose.yaml, create_host_path: false): the backup of the home takes them
# while the product runs. Three commands make it, each aside in a sibling .<name>.<kind>-partial of R published by
# one rename, its receipt written last: `make up LEDGER=new` (new), `make ledger-move` (move: from the state volume of
# before) and `make restore BACKUP=... LEDGER=new` (restore). Nothing here corrects a folder: every check stops on the
# first wrong path and says how to set it right. The table of the commands is App. A of the plan of MFL067 B.

ledger_staging() {   # ROOT KIND: the sibling of an operation of KIND (move, restore, new) on ROOT
  printf '%s/.%s.%s-partial\n' "$(dirname -- "$1")" "$(basename -- "$1")" "$2"
}

ledger_command() {   # KIND: the command that completes an operation of KIND
  case "$1" in
    move) echo "make ledger-move" ;;
    restore) echo "make restore BACKUP=<the same backup> LEDGER=new" ;;
    *) echo "make up LEDGER=new" ;;
  esac
}

ledger_field() {   # FILE NAME: the value of the one line NAME=... of FILE; empty when there is not exactly one
  awk -v k="$2" 'index($0, k "=") == 1 { n++; v = substr($0, length(k) + 2) } END { if (n == 1) print v }' "$1" 2> /dev/null
}

ledger_first() {   # FIND-ARGUMENTS: mdf_lx, the first path `find` prints; true when there is one
  mdf_lx=$(find "$@" -print 2> /dev/null | head -n 1)
  [ -n "$mdf_lx" ]
}

ledger_path_check() {
  # PATH (E8, E10, Q7): only readings, also on a path that is not there. The string; the first ancestor that exists
  # is a folder reached without a link; no ancestor is in a git work tree; every ancestor is of root or of the user
  # and not writable by group or others, save a folder of root with the sticky bit (/tmp); the folder, and the
  # siblings of its operations, never inside the folder of the backups, nor that folder inside them
  mdf_lp=$1
  ledger_string_check "$mdf_lp" || return 1
  mdf_la=$(dirname -- "$mdf_lp")
  while [ ! -e "$mdf_la" ] && [ ! -L "$mdf_la" ]; do mdf_la=$(dirname -- "$mdf_la"); done
  if [ "$(cd -P -- "$mdf_la" 2> /dev/null && pwd -P)" != "$mdf_la" ]; then
    echo "the ledger folder $mdf_lp: $mdf_la is a link or not a folder; the path of the ledgers has no link in it" >&2
    return 1
  fi
  mdf_ld=$mdf_la
  while :; do
    if [ -e "$mdf_ld/.git" ] || [ -L "$mdf_ld/.git" ]; then
      echo "the ledger folder $mdf_lp is inside the git work tree $mdf_ld: put it outside every checkout (a git clean" \
        "or the removal of a worktree would take it)" >&2
      return 1
    fi
    [ "$mdf_ld" != / ] || break
    mdf_ld=$(dirname -- "$mdf_ld")
  done
  mdf_ld=$mdf_la
  while :; do
    # yours ([ -O ], of the process, as folder_of_user) or of root
    if [ ! -O "$mdf_ld" ] && [ -z "$(find "$mdf_ld" -prune -user 0 -print)" ]; then
      echo "the ledger folder $mdf_lp: $mdf_ld belongs to another user (the folders above the ledgers are of root or yours)" >&2
      return 1
    fi
    if [ -n "$(find "$mdf_ld" -prune \( -perm -020 -o -perm -002 \) -print)" ] \
        && [ -z "$(find "$mdf_ld" -prune -user 0 -perm -1000 -print)" ]; then
      echo "the ledger folder $mdf_lp: $mdf_ld is writable by group or others: chmod go-w '$mdf_ld' (a folder of root" \
        "with the sticky bit, as /tmp, is fine)" >&2
      return 1
    fi
    [ "$mdf_ld" != / ] || break
    mdf_ld=$(dirname -- "$mdf_ld")
  done
  mdf_lb=${MDF_COMPOSE_BACKUP_DIR:-}
  [ -n "$mdf_lb" ] || return 0
  # the folder of the backups resolved as far as it exists (make backup makes the rest): a link above it is followed
  mdf_lbr=$mdf_lb; mdf_lbt=
  while [ ! -d "$mdf_lbr" ] && [ "$mdf_lbr" != / ]; do
    mdf_lbt=/$(basename -- "$mdf_lbr")$mdf_lbt; mdf_lbr=$(dirname -- "$mdf_lbr")
  done
  mdf_lbr=$(cd -P -- "$mdf_lbr" 2> /dev/null && pwd -P) || mdf_lbr=$mdf_lb mdf_lbt=
  [ "$mdf_lbr" != / ] || mdf_lbr=
  mdf_lbr=$mdf_lbr$mdf_lbt
  for mdf_lx in "$mdf_lp" "$(ledger_staging "$mdf_lp" move)" "$(ledger_staging "$mdf_lp" restore)" \
      "$(ledger_staging "$mdf_lp" new)"; do
    for mdf_lby in "$mdf_lb" "$mdf_lbr"; do
      case "$mdf_lby/" in "$mdf_lx"/*)
        echo "the folder of the backups $mdf_lb is inside the ledger folder or a sibling of its operations ($mdf_lx):" \
          "keep them apart (MDF_COMPOSE_BACKUP_DIR, MDF_COMPOSE_LEDGER_DIR)" >&2; return 1 ;;
      esac
      case "$mdf_lx/" in "$mdf_lby"/*)
        echo "the ledger folder or a sibling of its operations ($mdf_lx) is inside the folder of the backups $mdf_lb:" \
          "keep them apart (MDF_COMPOSE_BACKUP_DIR, MDF_COMPOSE_LEDGER_DIR)" >&2; return 1 ;;
      esac
    done
  done
}

ledger_tree_check() {
  # ROOT [KIND] (E2, Q1): 0 a valid ledger folder, 3 absent, 1 stop with the reason. A sibling of an operation stops,
  # with the command that completes it, save the one of KIND, left to its command. In the folder: nothing but folders
  # and regular files of the user; at its root only gpu-ledger/, bench/, receipt, moved-from-volume.sha256 (a move)
  # and cleaning (a cleaning of the volume begun, Q1; cleaning.tmp before it); bench/ holds runs/ alone; the folder,
  # gpu-ledger, bench and bench/runs exactly 0700; in gpu-ledger folders 0700 and files 0600; under bench/runs nothing
  # writable by group or others and its spend.jsonl* 0600; the files of the root 0600; the receipt with made= and a
  # fingerprint= of 64 hex digits, and the manifest with made=moved
  mdf_lr=$1
  for mdf_lk in move restore new; do
    [ "$mdf_lk" != "${2:-}" ] || continue
    mdf_ls=$(ledger_staging "$mdf_lr" "$mdf_lk")
    if [ -e "$mdf_ls" ] || [ -L "$mdf_ls" ]; then
      echo "$mdf_ls: an operation on the ledger folder was interrupted; complete it with $(ledger_command "$mdf_lk")" \
        "(with the product stopped)" >&2
      return 1
    fi
  done
  if [ ! -e "$mdf_lr" ] && [ ! -L "$mdf_lr" ]; then return 3; fi
  if [ -L "$mdf_lr" ] || [ ! -d "$mdf_lr" ]; then echo "the ledger folder $mdf_lr is not a folder (a link or a file)" >&2; return 1; fi
  # every entry yours: [ -O ], of the process (as folder_of_user), on the names find gives as arguments
  mdf_lx=$(find "$mdf_lr" -exec sh -c 'for f in "$@"; do [ -O "$f" ] || { printf "%s\n" "$f"; exit 0; }; done' sh {} + 2> /dev/null \
    | head -n 1)
  if [ -n "$mdf_lx" ]; then echo "$mdf_lx belongs to another user: stopped, look at it" >&2; return 1; fi
  if ledger_first "$mdf_lr" ! -type d ! -type f; then
    echo "$mdf_lx is a link or a special file: a ledger folder holds folders and files alone; stopped, look at it" >&2; return 1
  fi
  if ledger_first "$mdf_lr" -mindepth 1 -maxdepth 1 ! -name gpu-ledger ! -name bench ! -name receipt \
      ! -name moved-from-volume.sha256 ! -name cleaning ! -name cleaning.tmp; then
    echo "$mdf_lx is not an entry of a ledger folder (gpu-ledger, bench, receipt): stopped, look at it" >&2; return 1
  fi
  for mdf_ld in "$mdf_lr" "$mdf_lr/gpu-ledger" "$mdf_lr/bench" "$mdf_lr/bench/runs"; do
    [ -d "$mdf_ld" ] || { echo "$mdf_ld is missing: a ledger folder is made only by make (ledger-move, up LEDGER=new, restore LEDGER=new)" >&2; return 1; }
    [ -n "$(find "$mdf_ld" -prune -perm 700 -print)" ] || { echo "$mdf_ld: its mode is not 0700 (chmod 700 '$mdf_ld')" >&2; return 1; }
  done
  if ledger_first "$mdf_lr/bench" -mindepth 1 -maxdepth 1 ! -name runs; then
    echo "$mdf_lx: bench/ of the ledger folder holds runs/ alone; stopped, look at it" >&2; return 1
  fi
  if ledger_first "$mdf_lr" -mindepth 1 -maxdepth 1 ! -name gpu-ledger ! -name bench ! -type f; then
    echo "$mdf_lx is not a regular file: stopped, look at it" >&2; return 1
  fi
  if ledger_first "$mdf_lr/gpu-ledger" -type d ! -perm 700; then
    echo "$mdf_lx: a folder of the gpu-ledger not 0700 (chmod 700 '$mdf_lx')" >&2; return 1
  fi
  if ledger_first "$mdf_lr/gpu-ledger" -type f ! -perm 600; then
    echo "$mdf_lx: a file of the gpu-ledger not 0600 (chmod 600 '$mdf_lx')" >&2; return 1
  fi
  if ledger_first "$mdf_lr/bench/runs" -mindepth 1 \( -perm -020 -o -perm -002 \); then
    echo "$mdf_lx: writable by group or others under bench/runs (chmod go-w '$mdf_lx')" >&2; return 1
  fi
  if ledger_first "$mdf_lr/bench/runs" -type f -name 'spend.jsonl*' ! -perm 600; then
    echo "$mdf_lx: a spend file not 0600 (chmod 600 '$mdf_lx')" >&2; return 1
  fi
  if ledger_first "$mdf_lr" -maxdepth 1 -type f ! -perm 600; then
    echo "$mdf_lx: not 0600 (chmod 600 '$mdf_lx')" >&2; return 1
  fi
  if [ ! -f "$mdf_lr/receipt" ]; then
    echo "$mdf_lr/receipt is missing: a ledger folder is made only by make (ledger-move, up LEDGER=new, restore LEDGER=new)" >&2
    return 1
  fi
  mdf_lmade=$(ledger_field "$mdf_lr/receipt" made); mdf_lfp=$(ledger_field "$mdf_lr/receipt" fingerprint)
  case "$mdf_lmade" in
    moved|new|restored) ;;
    *) echo "$mdf_lr/receipt has no valid line made=: it was not written by make; stopped, look at it" >&2; return 1 ;;
  esac
  if ! printf '%s\n' "$mdf_lfp" | grep -Eqx '[0-9a-f]{64}'; then
    echo "$mdf_lr/receipt has no valid line fingerprint=: it was not written by make; stopped, look at it" >&2; return 1
  fi
  if [ "$mdf_lmade" = moved ] && [ ! -f "$mdf_lr/moved-from-volume.sha256" ]; then
    echo "$mdf_lr: the manifest of the move (moved-from-volume.sha256) is missing; stopped, look at it" >&2; return 1
  fi
  if [ -e "$mdf_lr/cleaning" ]; then
    if [ "$mdf_lmade" != moved ] || [ "$(ledger_field "$mdf_lr/cleaning" fingerprint)" != "$mdf_lfp" ] \
        || [ -z "$(ledger_field "$mdf_lr/cleaning" volume)" ]; then
      echo "$mdf_lr/cleaning is not the mark of a cleaning of the move of this folder: stopped, look at it" >&2; return 1
    fi
  fi
  return 0
}

ledger_absent() {   # the ledger folder is not there, and the four ways out
  echo "the ledger folder $mdf_ledger (MDF_COMPOSE_LEDGER_DIR) is not there: nothing was mounted. Either:" >&2
  echo "  the value in .env is wrong: correct it;" >&2
  echo "  the spend ledgers are still in the state volume (a checkout of before): make down, then make ledger-move;" >&2
  echo "  a new machine or a new checkout, with no ledger yet: make up LEDGER=new;" >&2
  echo "  or bring them from a backup: make restore BACKUP=<folder> LEDGER=new." >&2
}

ledger_check() {
  # [MODE] (MFL067 B, after compose_environment): the ledger folder before a command. `mount` (the default, every
  # command that mounts it): there and valid, no cleaning begun; `backup`: also absent (a checkout of before, whose
  # ledgers are in the state volume); `move`, `new`, `restore`: the commands that make it, also absent, their own
  # sibling left to them. Sets mdf_ledger (its path) and mdf_ledger_state (present or absent)
  mdf_lmode=${1:-mount}; mdf_ledger=$MDF_COMPOSE_LEDGER_DIR; mdf_ledger_state=; mdf_lkind=
  case "$mdf_lmode" in
    mount|backup) ;;
    move|new|restore) mdf_lkind=$mdf_lmode ;;
    *) echo "ledger_check: the mode is mount, backup, move, new or restore" >&2; return 1 ;;
  esac
  ledger_path_check "$mdf_ledger" || return 1
  mdf_lrc=0; ledger_tree_check "$mdf_ledger" "$mdf_lkind" || mdf_lrc=$?
  case "$mdf_lrc" in
    0) mdf_ledger_state=present ;;
    3) mdf_ledger_state=absent
       if [ "$mdf_lmode" = mount ]; then ledger_absent; return 1; fi
       return 0 ;;
    *) return 1 ;;
  esac
  if [ -n "$mdf_lkind" ]; then
    mdf_ls=$(ledger_staging "$mdf_ledger" "$mdf_lkind")
    if [ -e "$mdf_ls" ] || [ -L "$mdf_ls" ]; then
      echo "the ledger folder $mdf_ledger is there, and $mdf_ls of an operation beside it: stopped, look at them" >&2
      return 1
    fi
  fi
  if [ -e "$mdf_ledger/cleaning" ] && [ "$mdf_lmode" != move ]; then
    echo "the copy of the spend ledgers in the state volume was being emptied, and that stopped: complete it with" \
      "make ledger-clean-volume CONFIRM=$(ledger_field "$mdf_ledger/receipt" fingerprint) (with the product stopped)" >&2
    return 1
  fi
}

# What reads the two trees in the current folder, for `sh -c`, on the host (ledger_lines) and in the container of the
# second wall (mdf_ledger_scan): the lines of `sha256sum`, and exit 1 with the reason on stderr when a file or a folder
# cannot be read. A tree is not there only when the system says so. Its status is checked before any pipeline, which
# has the one of its last command alone: a ledger that cannot be read is never a ledger that is not there
mdf_ledger_read='for t in gpu-ledger bench/runs; do
  if [ -d "$t" ]; then find "$t" -type f -exec sha256sum -- {} + || exit 1
  elif ! e=$(LC_ALL=C find "$t" -prune 2>&1); then
    case "$e" in *"No such file or directory"|*"Not a directory") ;; *) printf "%s\n" "$e" >&2; exit 1 ;; esac
  fi
done'

ledger_lines() {   # DIR: the lines of the fingerprint of DIR/gpu-ledger and DIR/bench/runs (the one formula, E3)
  mdf_lraw=$(cd -- "$1" && sh -c "$mdf_ledger_read") || return 1
  [ -n "$mdf_lraw" ] || return 0
  printf '%s\n' "$mdf_lraw" | sed 's|  |  state/|' | LC_ALL=C sort -k2
}

ledger_fingerprint() {   # DIR: "<files> <fingerprint>" of the two trees of DIR; false when they cannot be read
  mdf_lt=$(ledger_lines "$1") || { echo "the spend ledgers in $1 cannot be read (above): stopped" >&2; return 1; }
  if [ -z "$mdf_lt" ]; then printf '0 %s\n' "$(printf '' | sha256sum | cut -d' ' -f1)"; return 0; fi
  printf '%s %s\n' "$(printf '%s\n' "$mdf_lt" | wc -l | tr -d ' ')" "$(printf '%s\n' "$mdf_lt" | sha256sum | cut -d' ' -f1)"
}

# The fixed script of the second wall (C.3): what the state volume holds of the two ledgers, read in `admin-state`
# (the state read-only, no network) with the tools of the image alone, never `mdf`: it runs on an image of before too
mdf_ledger_scan='set -eu
cd /state
m=ok
for t in gpu-ledger bench/runs; do if [ -L "$t" ] || [ ! -d "$t" ]; then m=missing; fi; done
(
'"$mdf_ledger_read"'
) > /tmp/ledger-lines.raw || exit 1
sed "s|  |  state/|" < /tmp/ledger-lines.raw \
  | LC_ALL=C sort -k2 > /tmp/ledger-lines
printf "files=%s\nfingerprint=%s\nmounts=%s\n" "$(wc -l < /tmp/ledger-lines | tr -d " ")" \
  "$(sha256sum < /tmp/ledger-lines | cut -d" " -f1)" "$m"'

ledger_scan() {
  # the spend-ledger files of the state volume, in a container that makes no volume (the caller saw it there) and
  # pulls no image: mdf_scan_files, mdf_scan_fp and mdf_scan_mounts (ok, or missing: a mount point is not there). A
  # file or a folder that cannot be read stops, as a container that does not run, with the last line of the error
  mdf_out=$(admin_run --pull never admin-state sh -c "$mdf_ledger_scan" 2>&1) || {
    echo "the spend ledgers of the state volume ${COMPOSE_PROJECT_NAME}_mdf-state cannot be read, with the image" \
      "${MDF_COMPOSE_ENGINE_IMAGE:-mdf-app:engine} of make up ($(printf '%s\n' "$mdf_out" | grep -v '^[[:space:]]*$' | tail -n 1 | cut -c1-200)):" \
      "stopped, nothing was mounted" >&2
    return 1; }
  mdf_scan_files=$(kv files); mdf_scan_fp=$(kv fingerprint); mdf_scan_mounts=$(kv mounts)
  case "$mdf_scan_files" in ""|*[!0-9]*) echo "the scan of the state volume gave no count of its ledger files: stopped" >&2; return 1 ;; esac
  printf '%s\n' "$mdf_scan_fp" | grep -Eqx '[0-9a-f]{64}' \
    || { echo "the scan of the state volume gave no fingerprint: stopped" >&2; return 1; }
  case "$mdf_scan_mounts" in ok|missing) ;; *) echo "the scan of the state volume gave no state of its mount points: stopped" >&2; return 1 ;; esac
}

ledger_worker_bound() {   # the worker of this project runs with the two binds of the ledger folder (Q2)
  mdf_lw=$(docker compose --env-file /dev/null ps --status running -q worker 2> /dev/null | head -n 1) || return 1
  [ -n "$mdf_lw" ] || return 1
  mdf_lm=$(docker inspect --format '{{range .Mounts}}{{.Destination}}={{.Source}}{{"\n"}}{{end}}' "$mdf_lw" 2> /dev/null) \
    || return 1
  printf '%s\n' "$mdf_lm" | grep -qxF "/state/gpu-ledger=$mdf_ledger/gpu-ledger" || return 1
  printf '%s\n' "$mdf_lm" | grep -qxF "/state/bench/runs=$mdf_ledger/bench/runs"
}

ledger_wall() {
  # MODE [nomounts] (E2, C.3, Q2; after ledger_check): the second wall. It stops when the state volume holds spend-
  # ledger files the folder does not account for: the one exception is the copy moved from that volume, with the
  # same fingerprint (said, with the command that empties it). No state volume: nothing to account for. MODE `full`
  # (`make up`, `make restart`, `make rebuild`, `make backup`, `make ledger-*`) always reads the volume; `frequent`
  # (`mdf ...`, `make bench`, the drivers, `make prepare`) trusts a worker that runs with the two binds of the folder.
  # Without `nomounts`, the two mount points must be in the volume (`make up` makes them)
  case "${1:-}" in full|frequent) ;; *) echo "ledger_wall: the mode is full or frequent" >&2; return 1 ;; esac
  mdf_ledger=$MDF_COMPOSE_LEDGER_DIR
  daemon_in_use || return 1
  archive_volumes || return 1
  case " $mdf_present " in *" state "*) ;; *) return 0 ;; esac
  if [ "$1" = frequent ] && ledger_worker_bound; then return 0; fi
  ledger_scan || return 1
  if [ "$mdf_scan_files" -gt 0 ]; then
    mdf_lmade=$(ledger_field "$mdf_ledger/receipt" made); mdf_lfrom=$(ledger_field "$mdf_ledger/receipt" from)
    mdf_lfp=$(ledger_field "$mdf_ledger/receipt" fingerprint)
    if [ "$mdf_lmade" = moved ] && [ "$mdf_lfrom" = "${COMPOSE_PROJECT_NAME}_mdf-state@$mdf_id" ] \
        && [ "$mdf_lfp" = "$mdf_scan_fp" ]; then
      echo "notice: the state volume ${COMPOSE_PROJECT_NAME}_mdf-state still holds the copy of the spend ledgers moved" \
        "to $mdf_ledger ($mdf_scan_files files). Empty it before the product is used again, once the folder is in a" \
        "backup of the home: make down, then make ledger-clean-volume CONFIRM=$mdf_scan_fp" >&2
    else
      echo "the state volume ${COMPOSE_PROJECT_NAME}_mdf-state holds $mdf_scan_files spend-ledger files (fingerprint" \
        "$mdf_scan_fp) that the ledger folder $mdf_ledger does not account for (made=${mdf_lmade:-none}," \
        "from=${mdf_lfrom:-none}): stopped, nothing was mounted. Move them into a folder with make ledger-move (make" \
        "down first), or name in .env the folder this checkout moved them to" >&2
      return 1
    fi
  fi
  if [ "${2:-}" != nomounts ] && [ "$mdf_scan_mounts" != ok ]; then
    echo "the state volume ${COMPOSE_PROJECT_NAME}_mdf-state has not the mount points of the ledger folder" \
      "(gpu-ledger/, bench/runs/): make up makes them; stopped, nothing was mounted" >&2
    return 1
  fi
}

ledger_sync() {   # PATH...: fsync of each file or folder (GNU sync); without it, the sync of everything
  sync -- "$@" 2> /dev/null || sync
}

ledger_provenance() {
  # KIND [BACKUP-ID] (Q7): the sibling mdf_staging is one of an operation of KIND (for a restore, of that backup):
  # its `operation`, or once that is gone its receipt; empty (or with operation.tmp alone) it is one too
  if [ -L "$mdf_staging" ] || [ ! -d "$mdf_staging" ] || [ ! -O "$mdf_staging" ]; then
    echo "$mdf_staging is not a folder of yours: stopped, look at it" >&2; return 1
  fi
  if [ -f "$mdf_staging/operation" ]; then
    mdf_lop=$(ledger_field "$mdf_staging/operation" kind); mdf_lob=$(ledger_field "$mdf_staging/operation" backup)
  elif [ -f "$mdf_staging/receipt" ]; then
    case "$(ledger_field "$mdf_staging/receipt" made)" in
      moved) mdf_lop=move ;; new) mdf_lop=new ;; restored) mdf_lop=restore ;; *) mdf_lop= ;;
    esac
    mdf_lob=$(ledger_field "$mdf_staging/receipt" from)
  elif ledger_first "$mdf_staging" -mindepth 1 -maxdepth 1 ! -name operation.tmp; then
    echo "$mdf_staging holds files that no operation of make wrote (no operation, no receipt): stopped, look at it;" \
      "make never empties it" >&2
    return 1
  else
    return 0
  fi
  if [ "$mdf_lop" != "$1" ] || { [ "$1" = restore ] && [ "$mdf_lob" != "$2" ]; }; then
    if [ "$1" = restore ] && [ "$mdf_lop" = restore ]; then
      echo "$mdf_staging is the restore of the backup ${mdf_lob%%:*}, not of this one: complete that one first" \
        "(make restore BACKUP=<that folder> LEDGER=new), or look at it" >&2
    else
      echo "$mdf_staging is not the folder of an operation $1 (it says ${mdf_lop:-nothing}): stopped, look at it" >&2
    fi
    return 1
  fi
}

ledger_staging_own() {
  # KIND [BACKUP-ID]: before an operation of KIND writes anything: no sibling of another operation, the folder not
  # there, and a sibling of KIND that is there one of this operation (Q7). Sets mdf_staging
  for mdf_lk in move restore new; do
    [ "$mdf_lk" != "$1" ] || continue
    mdf_ls=$(ledger_staging "$mdf_ledger" "$mdf_lk")
    if [ -e "$mdf_ls" ] || [ -L "$mdf_ls" ]; then
      echo "$mdf_ls: another operation on the ledger folder was interrupted; complete it with $(ledger_command "$mdf_lk")" >&2
      return 1
    fi
  done
  if [ -e "$mdf_ledger" ] || [ -L "$mdf_ledger" ]; then echo "the ledger folder $mdf_ledger is there already: stopped" >&2; return 1; fi
  mdf_staging=$(ledger_staging "$mdf_ledger" "$1")
  if [ -e "$mdf_staging" ] || [ -L "$mdf_staging" ]; then ledger_provenance "$1" "${2:-}" || return 1; fi
}

ledger_begin() {
  # KIND [BACKUP-ID] (C.4, steps 1-3): its sibling made (umask 077), or its own one kept for a resume (its container
  # empties it; for `new` the few entries it can hold go here); then `operation`, whose kind and backup a resume reads,
  # on the disk before anything is copied beside it
  ledger_staging_own "$1" "${2:-}" || return 1
  if [ -e "$mdf_staging" ]; then
    echo "ledger: $mdf_staging, of an operation interrupted, is emptied and made again"
    if [ "$1" = new ]; then
      rm -f -- "${mdf_staging:?}/receipt" "${mdf_staging:?}/receipt.tmp" "${mdf_staging:?}/operation.tmp" || return 1
      for mdf_ld in bench/runs bench gpu-ledger; do
        if [ -d "${mdf_staging:?}/$mdf_ld" ] && [ ! -L "${mdf_staging:?}/$mdf_ld" ]; then
          rmdir -- "${mdf_staging:?}/${mdf_ld:?}" 2> /dev/null \
            || { echo "$mdf_staging/$mdf_ld is not empty: stopped, look at it" >&2; return 1; }
        fi
      done
      if ledger_first "$mdf_staging" -mindepth 1 -maxdepth 1 ! -name operation; then
        echo "$mdf_lx: not an entry of a new ledger folder: stopped, look at it" >&2; return 1
      fi
    fi
  else
    (umask 077 && mkdir -- "$mdf_staging") || { echo "the folder $mdf_staging cannot be made: stopped" >&2; return 1; }
  fi
  if [ ! -f "$mdf_staging/operation" ]; then
    (umask 077 && { printf 'kind=%s\n' "$1"; if [ -n "${2:-}" ]; then printf 'backup=%s\n' "$2"; fi; } \
        > "$mdf_staging/operation.tmp") && ledger_sync "$mdf_staging/operation.tmp" \
      && mv -f -- "$mdf_staging/operation.tmp" "$mdf_staging/operation" && ledger_sync "$mdf_staging" \
      || { echo "$mdf_staging/operation cannot be written: stopped" >&2; return 1; }
  fi
}

ledger_receipt_write() {   # DIR MADE FROM: the receipt of DIR, written whole and synced, last
  mdf_lff=$(ledger_fingerprint "$1") || return 1
  set -- "$1" "$2" "$3" $mdf_lff
  (umask 077 && printf 'made=%s\nat=%s\nfrom=%s\nfiles=%s\nfingerprint=%s\n' "$2" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
      "$3" "$4" "$5" > "$1/receipt.tmp") && chmod 600 -- "$1/receipt.tmp" && ledger_sync "$1/receipt.tmp" \
    && mv -f -- "$1/receipt.tmp" "$1/receipt" && ledger_sync "$1" \
    || { echo "the receipt of $1 cannot be written: stopped" >&2; return 1; }
}

ledger_publish() {
  # FINGERPRINT (C.4, steps 5-8, Q6): the sibling checked as the folder it becomes and its fingerprint the one of the
  # operation, its files and folders synced; then one rename, the sync of the parent and the check of the folder
  rm -f -- "${mdf_staging:?}/operation" "${mdf_staging:?}/operation.tmp" || return 1
  ledger_tree_check "$mdf_staging" \
    || { echo "the ledger folder made aside ($mdf_staging) does not pass the checks (above): it stays there" >&2; return 1; }
  mdf_lff=$(ledger_fingerprint "$mdf_staging") \
    || { echo "the ledger folder made aside ($mdf_staging) is not published: it stays there" >&2; return 1; }
  set -- "$1" $mdf_lff
  if [ "$3" != "$1" ] || [ "$(ledger_field "$mdf_staging/receipt" fingerprint)" != "$1" ]; then
    echo "the ledger folder made aside ($mdf_staging) has the fingerprint $3, not $1: stopped, it stays there" >&2; return 1
  fi
  ledger_sync "$mdf_staging" "$mdf_staging/gpu-ledger" "$mdf_staging/bench" "$mdf_staging/bench/runs" \
    "$mdf_staging/receipt"
  if [ -e "$mdf_ledger" ] || [ -L "$mdf_ledger" ]; then
    echo "the ledger folder $mdf_ledger appeared meanwhile: stopped, look at it (the folder made aside stays in" \
      "$mdf_staging)" >&2
    return 1
  fi
  mv -- "$mdf_staging" "$mdf_ledger" || { echo "$mdf_staging cannot be renamed to $mdf_ledger: stopped" >&2; return 1; }
  ledger_sync "$(dirname -- "$mdf_ledger")"
  ledger_tree_check "$mdf_ledger"
}

ledger_new_run() {
  # `make up LEDGER=new`, the folder absent (after admin-mounts): a new empty ledger folder, only when the state
  # volume holds no spend ledger (otherwise the caps would start again from zero beside it)
  ledger_scan || return 1
  if [ "$mdf_scan_files" -gt 0 ]; then
    echo "up: LEDGER=new, and the state volume ${COMPOSE_PROJECT_NAME}_mdf-state holds $mdf_scan_files spend-ledger" \
      "files: a new folder would leave them behind, and the caps would start again from zero. Move them: make down," \
      "then make ledger-move" >&2
    return 1
  fi
  ledger_begin new || return 1
  (umask 077 && mkdir -p -- "$mdf_staging/gpu-ledger" "$mdf_staging/bench/runs") \
    || { echo "the trees of $mdf_staging cannot be made: stopped" >&2; return 1; }
  ledger_receipt_write "$mdf_staging" new none || return 1
  ledger_publish "$(printf '' | sha256sum | cut -d' ' -f1)" || return 1
  echo "ledger: $mdf_ledger, new and empty (made=new)"
}

ledger_move_run() {
  # [BUILDER] (`make ledger-move`, C.4, App. B): the spend ledgers of the state volume of before into the folder, with
  # the product stopped: the copy aside in `admin-state` (the state read-only), its fingerprint checked against the
  # volume before and after, then one rename. The volume keeps its copy until make ledger-clean-volume (decision 2c)
  daemon_receipt check || return 1
  product_stopped ledger-move || return 1
  ledger_check move || return 1
  mdf_llabel=${COMPOSE_PROJECT_NAME}_mdf-state@$mdf_id
  if [ "$mdf_ledger_state" = present ]; then
    mdf_lmade=$(ledger_field "$mdf_ledger/receipt" made); mdf_lfrom=$(ledger_field "$mdf_ledger/receipt" from)
    if [ "$mdf_lmade" = moved ] && [ "$mdf_lfrom" = "$mdf_llabel" ]; then
      echo "ledger-move: already moved from $mdf_llabel to $mdf_ledger: fingerprint $(ledger_field "$mdf_ledger/receipt" fingerprint)"
      return 0
    fi
    echo "ledger-move: the ledger folder $mdf_ledger is there already (made=$mdf_lmade, from=${mdf_lfrom:-none}): it is" \
      "never written over; stopped" >&2
    return 1
  fi
  engine_image "${1:-}" || return 1
  ledger_scan || return 1
  if [ "$mdf_scan_files" -eq 0 ]; then
    echo "ledger-move: the state volume ${COMPOSE_PROJECT_NAME}_mdf-state holds no spend ledger: there is nothing to" \
      "move; make up LEDGER=new makes an empty folder" >&2
    return 1
  fi
  mdf_lvol=$mdf_scan_fp
  ledger_begin move || return 1
  mdf_out=$(admin_run -v "$mdf_staging:/ledger" admin-state mdf ledger move --into /ledger --from "$mdf_llabel") \
    || { echo "ledger-move: stopped (above); nothing was published: make ledger-move again resumes it" >&2; return 1; }
  [ "$(kv fingerprint)" = "$mdf_lvol" ] \
    || { echo "ledger-move: the copy has the fingerprint $(kv fingerprint), the volume $mdf_lvol: stopped" >&2; return 1; }
  ledger_publish "$mdf_lvol" || return 1
  mdf_lff=$(ledger_fingerprint "$mdf_ledger") || {
    echo "ledger-move: the ledger folder $mdf_ledger was published and cannot be read again (above): look at its disk" \
      "before you use it; the state volume keeps its copy (fingerprint $mdf_lvol)" >&2; return 1; }
  set -- $mdf_lff
  echo "moved: volume $mdf_lvol folder $2 ($1 files, $mdf_ledger)"
  echo "ledger-move: the state volume keeps its copy. Before make up, once the folder is in a backup of the home: make ledger-clean-volume CONFIRM=$mdf_lvol"
}

ledger_clean_volume_run() {
  # CONFIRM [BUILDER] (`make ledger-clean-volume`, C.4, Q1): the copy left in the state volume by make ledger-move,
  # emptied, with the product stopped, only when CONFIRM is the fingerprint of the move, the volume still holds that
  # copy and the folder every file of it. Before the first removal the mark `cleaning` goes into the folder, synced;
  # with it every other command stops, and the same command resumes: what is left in the volume must be a part of the
  # manifest. The mark goes last
  mdf_lconfirm=${1:-}
  daemon_receipt check || return 1
  product_stopped ledger-clean-volume || return 1
  mdf_ledger=$MDF_COMPOSE_LEDGER_DIR
  ledger_path_check "$mdf_ledger" || return 1
  mdf_lrc=0; ledger_tree_check "$mdf_ledger" || mdf_lrc=$?
  case "$mdf_lrc" in
    0) ;;
    3) echo "ledger-clean-volume: the ledger folder $mdf_ledger is not there: the copy in the state volume is the only" \
         "one; stopped" >&2; return 1 ;;
    *) return 1 ;;
  esac
  mdf_llabel=${COMPOSE_PROJECT_NAME}_mdf-state@$mdf_id
  mdf_lmade=$(ledger_field "$mdf_ledger/receipt" made); mdf_lfrom=$(ledger_field "$mdf_ledger/receipt" from)
  mdf_lfp=$(ledger_field "$mdf_ledger/receipt" fingerprint)
  if [ "$mdf_lmade" != moved ] || [ "$mdf_lfrom" != "$mdf_llabel" ]; then
    echo "ledger-clean-volume: the ledger folder $mdf_ledger was not moved from the state volume of this checkout on" \
      "this daemon ($mdf_llabel; it says made=$mdf_lmade, from=${mdf_lfrom:-none}): nothing to empty" >&2
    return 1
  fi
  if [ "$mdf_lconfirm" != "$mdf_lfp" ]; then
    echo "ledger-clean-volume: this empties gpu-ledger/ and bench/runs/ of the state volume ${COMPOSE_PROJECT_NAME}_mdf-state," \
      "the copy make ledger-move left there; the folder $mdf_ledger keeps the ledgers. Do it once the folder is in a" \
      "backup of the home." >&2
    echo "                     To confirm: make ledger-clean-volume CONFIRM=$mdf_lfp" >&2
    return 1
  fi
  engine_image "${2:-}" || return 1
  if [ ! -e "$mdf_ledger/cleaning" ]; then
    mdf_out=$(admin_run -v "$mdf_ledger:/ledger:ro" admin-state mdf ledger clean --ledger /ledger --confirm "$mdf_lfp" \
        --from "$mdf_llabel" --check) \
      || { echo "ledger-clean-volume: stopped (above): nothing was removed" >&2; return 1; }
    rm -f -- "${mdf_ledger:?}/cleaning.tmp" || return 1
    (umask 077 && { printf 'fingerprint=%s\nvolume=%s\nat=%s\n' "$mdf_lfp" "$mdf_llabel" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
                    printf '%s\n' "$mdf_out" | grep -E '^spend=[0-9]+ state/' || :; } > "$mdf_ledger/cleaning.tmp") \
      && ledger_sync "$mdf_ledger/cleaning.tmp" && mv -f -- "$mdf_ledger/cleaning.tmp" "$mdf_ledger/cleaning" \
      && ledger_sync "$mdf_ledger" \
      || { echo "ledger-clean-volume: the mark of the cleaning cannot be written in $mdf_ledger: nothing was removed" >&2; return 1; }
  else
    echo "ledger-clean-volume: a cleaning of ${COMPOSE_PROJECT_NAME}_mdf-state was interrupted: it is resumed"
  fi
  mdf_out=$(admin_run -v "$mdf_ledger:/ledger:ro" admin-archive mdf ledger clean --ledger /ledger --confirm "$mdf_lfp" \
      --from "$mdf_llabel") \
    || { echo "ledger-clean-volume: stopped (above); make ledger-clean-volume CONFIRM=$mdf_lfp resumes it" >&2; return 1; }
  mdf_lemptied=$(kv emptied)
  ledger_scan || return 1
  if [ "$mdf_scan_files" -ne 0 ]; then
    echo "ledger-clean-volume: the state volume still holds $mdf_scan_files spend-ledger files: stopped, the mark stays" >&2
    return 1
  fi
  rm -f -- "${mdf_ledger:?}/cleaning" && ledger_sync "$mdf_ledger" \
    || { echo "ledger-clean-volume: the mark $mdf_ledger/cleaning cannot be removed: remove it by hand" >&2; return 1; }
  echo "volume emptied: gpu-ledger/ and bench/runs/ of ${COMPOSE_PROJECT_NAME}_mdf-state are empty mount points;" \
    "config/ and bench/cache stay (${mdf_lemptied:-0} files removed)"
}

config_put() {
  # FILE [BUILDER] (MFL053, D1, E14): servers.json or a CA file (<name>.pem) into config/ of the state volume. FILE, a
  # regular file of the user and not a link, of at most 1 MiB, is the one file mounted (read-only) in `admin-archive`,
  # where `mdf config put` validates and writes it; make restart applies it
  [ -n "${1:-}" ] || { echo "config-put: FILE=<servers.json or a <name>.pem>" >&2; return 1; }
  mdf_put=$(absolute "$1")
  mountable config-put "$mdf_put" || return 1
  mdf_leaf=$(basename -- "$mdf_put")
  printf '%s\n' "$mdf_leaf" | grep -Eqx 'servers\.json|[A-Za-z0-9][A-Za-z0-9._-]*\.pem' \
    || { echo "config-put: the file is servers.json or a <name>.pem ([A-Za-z0-9._-]): $mdf_leaf" >&2; return 1; }
  case "$(env_state "$mdf_put")" in
    ok|mode) ;;
    missing) echo "config-put: $mdf_put is not there" >&2; return 1 ;;
    link) echo "config-put: $mdf_put is a link: give the file itself" >&2; return 1 ;;
    type) echo "config-put: $mdf_put is not a regular file" >&2; return 1 ;;
    *) echo "config-put: $mdf_put belongs to another user" >&2; return 1 ;;
  esac
  [ "$(wc -c < "$mdf_put" | tr -d ' ')" -le 1048576 ] || { echo "config-put: $mdf_leaf is larger than 1 MiB" >&2; return 1; }
  daemon_receipt check || return 1
  engine_image "${2:-}" || return 1
  admin_run -v "$mdf_put:/in/$mdf_leaf:ro" admin-archive mdf config put "/in/$mdf_leaf"
}

config_get() {
  # NAME OUT [BUILDER]: config/NAME of the state volume into OUT, a new file 0600 in a folder of the user (the folder
  # alone mounted in `admin-archive`); no content on the terminal
  printf '%s\n' "${1:-}" | grep -Eqx 'servers\.json|[A-Za-z0-9][A-Za-z0-9._-]*\.pem' \
    || { echo "config-get: NAME=servers.json or NAME=<name>.pem" >&2; return 1; }
  [ -n "${2:-}" ] || { echo "config-get: OUT=<a new file>" >&2; return 1; }
  mdf_get=$(absolute "$2")
  mountable config-get "$mdf_get" || return 1
  if [ -e "$mdf_get" ] || [ -L "$mdf_get" ]; then echo "config-get: $mdf_get is already there: it is never overwritten" >&2; return 1; fi
  mdf_parent=$(dirname -- "$mdf_get"); mdf_leaf=$(basename -- "$mdf_get")
  case "$mdf_leaf" in .|..|"") echo "config-get: OUT names no file: $mdf_get" >&2; return 1 ;; esac
  folder_of_user config-get "$mdf_parent" || return 1
  daemon_receipt check || return 1
  engine_image "${3:-}" || return 1
  admin_run -v "$mdf_parent:/out" admin-archive mdf config get "$1" --out "/out/$mdf_leaf" || return 1
  echo "config-get: config/$1 of the state copied into $mdf_get"
}

gpu_host_check() {
  # the GPUs of the user (MFL051 B): an amd64 daemon whose runtimes include the one of the NVIDIA Container Toolkit
  mdf_arch=$(docker version --format '{{.Server.Arch}}') || { echo "the Docker daemon does not answer" >&2; return 1; }
  [ "$mdf_arch" = amd64 ] || { echo "the local GPU and the remote server run on amd64 only: this daemon is $mdf_arch" >&2; return 1; }
  case "$(docker info --format '{{json .Runtimes}}' 2> /dev/null)" in
    *'"nvidia"'*) ;;
    *) echo "the NVIDIA Container Toolkit is not configured for this daemon (no runtime nvidia in docker info):" \
            "install it and run \`sudo nvidia-ctk runtime configure --runtime=docker\`, then restart Docker" >&2; return 1 ;;
  esac
}

# an IPv6 address written out as its eight groups (the two last ones from an IPv4 tail), then compared: "local"
# for the unspecified address, the loopback, and the IPv4 loopback or unspecified address mapped (five groups 0,
# a group ffff, then the IPv4 address, dotted or in two hexadecimal groups);
# nothing for any other address or a text that is not one. The text is read on the input, never run
mdf_ipv6_local='
function hex(s,   i, n) {
  if (s !~ /^[0-9a-f]+$/ || length(s) > 4) return -1
  n = 0
  for (i = 1; i <= length(s); i++) n = n * 16 + index("0123456789abcdef", substr(s, i, 1)) - 1
  return n
}
NR == 1 {
  a = tolower($0)
  if (index(a, ".")) {
    t = a; sub(/.*:/, "", t)
    if (split(t, q, ".") != 4) exit
    for (i = 1; i <= 4; i++) if (q[i] !~ /^[0-9]+$/ || q[i] + 0 > 255) exit
    a = substr(a, 1, length(a) - length(t)) sprintf("%x:%x", q[1] * 256 + q[2], q[3] * 256 + q[4])
  }
  m = split(a, part, "::")
  if (m > 2) exit
  nl = (part[1] == "") ? 0 : split(part[1], l, ":")
  nr = 0
  if (m == 2) { if (part[2] != "") nr = split(part[2], r, ":"); if (nl + nr > 7) exit }
  else if (nl != 8) exit
  g = 0
  for (i = 1; i <= nl; i++) { v[++g] = hex(l[i]); if (v[g] < 0) exit }
  for (i = nl + nr; i < 8; i++) v[++g] = 0
  for (i = 1; i <= nr; i++) { v[++g] = hex(r[i]); if (v[g] < 0) exit }
  for (i = 1; i <= 5; i++) if (v[i] != 0) exit
  if (v[6] == 0 && v[7] == 0 && (v[8] == 0 || v[8] == 1)) print "local"
  if (v[6] == 65535 && ((v[7] >= 32512 && v[7] <= 32767) || (v[7] == 0 && v[8] == 0))) print "local"
}'

server_address_local() {   # ADDRESS: true when it is the loopback or every address, in IPv4 or in IPv6, in every
  # form compose takes: between brackets or not, groups with zeros or left out (::), an IPv4 tail, a zone (%...)
  mdf_address=$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')
  mdf_address=${mdf_address#\[}; mdf_address=${mdf_address%\]}; mdf_address=${mdf_address%%\%*}
  case "$mdf_address" in
    ""|localhost|127.*|0.0.0.0) return 0 ;;
    *:*) [ "$(printf '%s\n' "$mdf_address" | LC_ALL=C awk "$mdf_ipv6_local")" = local ] ;;
    *) return 1 ;;
  esac
}

server_environment() {
  # the remote server (compose.server.yaml, MFL051 B): its address, its port and its two private files
  for mdf_name in MDF_COMPOSE_SERVER_ADDRESS MDF_COMPOSE_SERVER_PORT MDF_COMPOSE_SERVER_TLS MDF_COMPOSE_SERVER_KEY; do
    eval "mdf_given=\${$mdf_name:-}"
    [ -n "$mdf_given" ] || mdf_given=$(env_value "$1" "$mdf_name")
    eval "$mdf_name=\$mdf_given"
  done
  : "${MDF_COMPOSE_SERVER_PORT:=23467}" "${MDF_COMPOSE_SERVER_TLS:=./state/server/tls}" \
    "${MDF_COMPOSE_SERVER_KEY:=./state/server/key}"
  case "$MDF_COMPOSE_SERVER_PORT" in ""|*[!0-9]*) echo "MDF_COMPOSE_SERVER_PORT is not a number" >&2; return 1 ;; esac
  [ -n "$MDF_COMPOSE_SERVER_ADDRESS" ] || { echo "MDF_COMPOSE_SERVER_ADDRESS: the address of this machine on the LAN" \
    "or the VPS, where the product reaches it" >&2; return 1; }
  if server_address_local "$MDF_COMPOSE_SERVER_ADDRESS"; then
    echo "MDF_COMPOSE_SERVER_ADDRESS is not the loopback nor every address: the product reaches the server from" \
         "another machine" >&2; return 1
  fi
  for mdf_name in MDF_COMPOSE_SERVER_TLS MDF_COMPOSE_SERVER_KEY; do
    eval "mdf_given=\$$mdf_name"
    case "$mdf_given" in /*) ;; *) mdf_given=$mdf_top/${mdf_given#./} ;; esac
    eval "$mdf_name=\$mdf_given"
  done
  [ "$(env_state "$MDF_COMPOSE_SERVER_KEY")" = ok ] || { echo "MDF_COMPOSE_SERVER_KEY ($MDF_COMPOSE_SERVER_KEY):" \
    "a regular file of yours, mode 0600, with the key (\`umask 077; openssl rand -hex 32 > FILE\`)" >&2; return 1; }
  [ -f "$MDF_COMPOSE_SERVER_TLS/server.crt" ] && [ "$(env_state "$MDF_COMPOSE_SERVER_TLS/server.key")" = ok ] \
    || { echo "MDF_COMPOSE_SERVER_TLS ($MDF_COMPOSE_SERVER_TLS): server.crt and server.key, the key a regular file" \
              "of yours with mode 0600" >&2; return 1; }
  export MDF_COMPOSE_SERVER_ADDRESS MDF_COMPOSE_SERVER_PORT MDF_COMPOSE_SERVER_TLS MDF_COMPOSE_SERVER_KEY
}

install_cli() {    # CHECKOUT DIR: write DIR/mdf, a small file that runs bin/mdf of CHECKOUT (`make install-cli`)
  case "$1" in
    /*) ;;
    *) echo "install-cli: the checkout is given by its absolute path" >&2; return 1 ;;
  esac
  # the path is written between single quotes in a shell file: one that holds a quote or a line break is refused
  case "$1" in *"'"*) echo "install-cli: the path of this checkout holds a quote: move the checkout" >&2; return 1 ;; esac
  if [ "$(printf '%s' "$1" | wc -l)" -ne 0 ]; then
    echo "install-cli: the path of this checkout holds a line break: move the checkout" >&2; return 1
  fi
  [ -x "$1/bin/mdf" ] || { echo "install-cli: no bin/mdf in $1" >&2; return 1; }
  mkdir -p "$2" || return 1
  # the second line is how the installed file finds out that the checkout was moved or removed
  {
    printf '%s\n' '#!/bin/sh'
    printf '%s\n' "[ -x '$1/bin/mdf' ] || { echo \"checkout not found: run make install-cli again\" >&2; exit 127; }"
    printf '%s\n' "exec '$1/bin/mdf' \"\$@\""
  } > "$2/mdf.new" || return 1
  chmod 755 "$2/mdf.new" && mv -f "$2/mdf.new" "$2/mdf" || return 1
  echo "install-cli: $2/mdf runs $1/bin/mdf"
  case ":$PATH:" in *":$2:"*) ;; *) echo "install-cli: $2 is not on your PATH" ;; esac
}

restart_report() {
  mdf_restarted=0
  for mdf_id in $(docker ps -a -q --filter "label=com.docker.compose.project=$COMPOSE_PROJECT_NAME"); do
    mdf_line=$(docker inspect --format \
      '{{index .Config.Labels "com.docker.compose.service"}} {{.RestartCount}} {{.State.Status}}' "$mdf_id" 2> /dev/null) \
      || continue                               # removed between the list and this question
    # shellcheck disable=SC2086
    set -- $mdf_line
    case "${2:-}" in ""|*[!0-9]*) continue ;; esac
    if [ "$2" -eq 0 ] && [ "${3:-}" != restarting ]; then continue; fi
    mdf_restarted=1
    # the last line that names an error; without one, the last line that is not empty. One line, bounded.
    mdf_log=$(docker logs --tail 200 "$mdf_id" 2>&1 | tr -d '\r' | grep -v '^[[:space:]]*$' || true)
    mdf_last=$(printf '%s\n' "$mdf_log" | grep -i 'error' | tail -n 1)
    [ -n "$mdf_last" ] || mdf_last=$(printf '%s\n' "$mdf_log" | tail -n 1)
    mdf_last=$(printf '%s' "$mdf_last" | sed 's/^[[:space:]]*//' | cut -c1-300)
    echo "$1: started again by Docker $2 times (now ${3:-unknown}); the last error line of its log: ${mdf_last:-(no log)}"
  done
  [ "$mdf_restarted" -eq 0 ]
}

gpu_env_ready() {
  case "$(env_state "$1")" in
    ok|mode) return 0 ;;
    missing) echo "no $1: cp .env.example .env, then make up" >&2 ;;
    link) echo "$1 is a link: the env file is a regular file (its keys are read where it is)" >&2 ;;
    type) echo "$1 is not a regular file" >&2 ;;
    owner) echo "$1 belongs to another user" >&2 ;;
  esac
  return 1
}

gpu_drivers_ready() {
  [ -n "$(docker compose --env-file /dev/null --profile tools ps --status running -q launcher 2> /dev/null)" ] \
    || { echo "the product is not running: run make up" >&2; return 1; }
}

drivers_state() {
  # One reading of the state of the container $1 into mdf_state: its `.State.Status`; `absent` only when the daemon
  # answers that no such container exists (Docker 29.10: exit 1 and «error: no such object: NAME» on stderr, the same
  # exit code as a failure, so the text decides; checks/inspect-absent-host.txt of MFL056); empty when the reading
  # failed (the daemon, its connection), with the last line of the failure in mdf_state_error.
  mdf_state_error=""
  if mdf_out=$(docker inspect --format '{{.State.Status}}' "$1" 2>&1); then
    mdf_state=$(printf '%s\n' "$mdf_out" | tail -n 1)
    return 0
  fi
  mdf_low=$(printf '%s' "$mdf_out" | tr '[:upper:]' '[:lower:]')
  mdf_lname=$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')
  case "$mdf_low" in
    *"no such object: $mdf_lname"*|*"no such container: $mdf_lname"*) mdf_state=absent ;;
    *) mdf_state=""
       mdf_state_error=$(printf '%s\n' "$mdf_out" | grep -v '^[[:space:]]*$' | tail -n 1 | cut -c1-300) ;;
  esac
}

drivers_state_read() {
  # The state of the container $1 (drivers_state), read again while the reading fails: at most 5 readings, 1 s apart.
  mdf_try=1
  drivers_state "$1"
  while [ -z "$mdf_state" ] && [ "$mdf_try" -lt 5 ]; do
    sleep 1; mdf_try=$((mdf_try + 1)); drivers_state "$1"
  done
}

drivers_run() {
  # MFL056 (H.8 (j), found false on 28/11 on Docker Engine 29 and compose 5.8): `docker compose run -T` does not forward
  # SIGINT or SIGTERM to its command: the client leaves with 130 and the container goes on. So the container gets a name
  # of its own; when this shell gets SIGINT or SIGTERM, or the client ends while the container still runs (a Ctrl+C
  # reaches the client too), the client is closed first, so that it creates and starts nothing more (CARBON CNB-1: a
  # signal while it still creates or starts the container); then the state of the container decides: `running`, the
  # signal (SIGTERM when none came here) goes to it with `docker kill --signal` and its output is followed to its end,
  # the `finally` of a session within its stop_grace_period, then its removal (`--rm`); `created` (never started, so
  # `--rm` never removes it), `exited` or `dead`, `docker rm -f`; no container, nothing. A reading of the state that
  # fails is not an absence (DELTA-N2, `drivers_state`): it is read again for a few seconds; a state still unknown
  # gets the signal, the wait for its end and `docker rm -f` all the same, and an end that cannot be attested is said
  # on stderr. The disarm stays with the session.
  mdf_run_name="${COMPOSE_PROJECT_NAME}-drivers-$(od -An -N6 -tx1 /dev/urandom | tr -d ' \n')"
  mdf_signal=""
  trap 'mdf_signal=TERM' TERM
  trap 'mdf_signal=INT' INT
  docker compose --env-file /dev/null --profile tools run --rm -T --no-deps --name "$mdf_run_name" "$@" &
  mdf_run_pid=$!
  mdf_run_code=0
  wait "$mdf_run_pid" || mdf_run_code=$?
  if [ -n "$mdf_signal" ] || [ "$(docker inspect --format '{{.State.Running}}' "$mdf_run_name" 2> /dev/null)" = true ]; then
    mdf_since=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    kill -s TERM "$mdf_run_pid" 2> /dev/null || true     # 1. the client: it creates and starts nothing more
    wait "$mdf_run_pid" 2> /dev/null || true
    drivers_state_read "$mdf_run_name"
    case "$mdf_state" in
      running)
        docker kill --signal "${mdf_signal:-TERM}" "$mdf_run_name" > /dev/null 2>&1 || true
        docker logs -f --since "$mdf_since" "$mdf_run_name" 2>&1 || true
        mdf_n=0                                  # the end of its process, then its removal by the daemon
        while [ -n "$(docker ps -a -q --filter "name=^${mdf_run_name}\$" 2> /dev/null)" ] && [ "$mdf_n" -lt 60 ]; do
          sleep 1; mdf_n=$((mdf_n + 1))
        done ;;
      created|exited|dead) docker rm -f "$mdf_run_name" > /dev/null 2>&1 || true ;;
      "")                                        # the reading failed: not an absence, so as for `running`
        echo "drivers: the state of $mdf_run_name cannot be read (${mdf_state_error:-no answer}): the signal and" \
          "its removal are tried all the same" >&2
        docker kill --signal "${mdf_signal:-TERM}" "$mdf_run_name" > /dev/null 2>&1 || true
        docker logs -f --since "$mdf_since" "$mdf_run_name" 2>&1 || true
        mdf_n=0
        drivers_state_read "$mdf_run_name"
        while [ "$mdf_state" = running ] && [ "$mdf_n" -lt 60 ]; do
          sleep 1; mdf_n=$((mdf_n + 1)); drivers_state_read "$mdf_run_name"
        done
        case "$mdf_state" in                     # never a forced removal of a session still in its `finally`
          created|exited|dead|"") docker rm -f "$mdf_run_name" > /dev/null 2>&1 || true
            drivers_state_read "$mdf_run_name" ;;
        esac
        [ "$mdf_state" = absent ] || echo "drivers: the end of $mdf_run_name is not attested (state:" \
          "${mdf_state:-unreadable}${mdf_state_error:+, $mdf_state_error}): check it with docker ps -a --filter" \
          "name=$mdf_run_name; the disarm stays with the session" >&2 ;;
    esac
    mdf_run_code=130
  fi
  trap - INT TERM
  return "$mdf_run_code"
}

gpu_data_id() {
  mdf_a=$(git hash-object markdown_for_llms/gpu/data/presets.json) || return 1
  mdf_b=$(git hash-object markdown_for_llms/gpu/data/surya-weights.json) || return 1
  printf '%s,%s\n' "$mdf_a" "$mdf_b"
}

run_tool_dirs() {
  case "$1" in
    temp/*) ;;
    *) echo "DIR is a directory under temp/ of this checkout (DIR=temp/<run>)" >&2; return 1 ;;
  esac
  case "$1" in *..*) echo "DIR has no .. in it" >&2; return 1 ;; esac
  if [ -L "$1" ] || [ ! -d "$1" ] || [ ! -O "$1" ]; then
    echo "$1 is not a directory of yours (or it is a link)" >&2; return 1
  fi
  if [ -L "$1/tools" ] || [ ! -d "$1/tools" ]; then echo "$1/tools is not a directory" >&2; return 1; fi
  case "$2" in
    tests) if [ -L "$1/tools/tests" ] || [ ! -d "$1/tools/tests" ]; then echo "$1/tools/tests is not a directory" >&2; return 1; fi ;;
    ""|*/*|.*) echo "TOOL is the name of a file of $1/tools" >&2; return 1 ;;
    *) if [ -L "$1/tools/$2" ] || [ ! -f "$1/tools/$2" ]; then echo "$1/tools/$2 is not a file" >&2; return 1; fi ;;
  esac
  [ -e "$1/live" ] || (umask 077; mkdir -p "$1/live")
  if [ -L "$1/live" ] || [ ! -d "$1/live" ] || [ ! -O "$1/live" ]; then echo "$1/live is not a directory of yours" >&2; return 1; fi
  mdf_tool_dir=$(cd "$1/tools" && pwd -P) || return 1
  mdf_tool_out=$(cd "$1/live" && pwd -P) || return 1
}
