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
#   compose_environment FILE [warn]   exports what compose.yaml interpolates: the name of the project (from the
#                           directory), the identity of docker_identity, the port, the folder of the backups
#                           (MDF_COMPOSE_BACKUP_DIR, ./backups, absolute) and the settings of `make` and compose that
#                           FILE gives (MDF_COMPOSE_*). MFL053: the archive and the state are the named volumes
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
#   backup_run [BUILDER]    `make backup`, `bin/mdf backup`: the product stopped, a backup into MDF_COMPOSE_BACKUP_DIR;
#                           the last line is `backup: <its folder>`
#   backup_folders_run STATE [BUILDER]   `make backup-folders`: a backup of a state folder of before (only to move)
#   restore_run BACKUP [BUILDER]   `make restore`, `bin/mdf restore`: a backup into the two volumes, absent or empty,
#                           or the resume of the same restore; it writes the receipt for the daemon in use
#   clean_archive_run CONFIRM [BUILDER]   `make clean-archive`: the archive volume, by the identifier of its archive;
#                           after a restore not finished, only the volumes that restore found empty
#   config_put FILE [BUILDER], config_get NAME OUT [BUILDER]   `make config-put`, `make config-get`: servers.json or
#                           a <name>.pem in config/ of the state volume, and back into a new file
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
    MDF_COMPOSE_WORKER_MEMORY MDF_COMPOSE_CLI_MEMORY MDF_COMPOSE_GPU_MEMORY MDF_PORT MDF_COMPOSE_BODY_MIB COMPOSE_PROJECT_NAME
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
    "If this is the first start on this machine: make bind-daemon CONFIRM=new, then make up." \
    "If the archive is on another daemon: DOCKER_CONTEXT=<its context> make up." \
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
  # use, the product stopped, the folder of the backups; then `mdf backup` in `admin-archive` with that folder alone
  # mounted. The last line is the folder of the backup on the host
  daemon_receipt check || return 1
  product_stopped backup || return 1
  backup_dir_ready || return 1
  engine_image "${1:-}" || return 1
  mdf_out=$(admin_run -v "$MDF_COMPOSE_BACKUP_DIR:/backups" admin-archive mdf backup --to /backups \
      --origin-daemon "$mdf_id" --origin-context "$mdf_context" --origin-project "$COMPOSE_PROJECT_NAME") \
    || { echo "backup: stopped (above); a folder <name>.partial, if one is left, is not a backup" >&2; return 1; }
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
  # BACKUP [BUILDER] (MFL053, App. E.4 with F1 and F2): `make restore` and `bin/mdf restore`. In order: the folder; the
  # receipt and the product stopped; the backup verified in `admin`, which mounts no volume (nothing is written and no
  # volume is made when it is refused); the receipt says whether a restore of this backup is not finished (a resume),
  # before the volumes are looked at; a first restore wants the two volumes absent or empty, looked at by
  # `admin-data` and `admin-state`; the origin of the backup (never a stop); `init` makes the missing volumes (line
  # 1a); the receipt with `restoring=`; `mdf restore` in `admin-archive` (restore.pending, the state, the archive,
  # its database, its identity, verified); the receipt without `restoring=`
  [ -n "${1:-}" ] || { echo "restore: BACKUP=<the folder of a backup> (the folder \`make backup\` printed)" >&2; return 1; }
  mdf_backup=$(absolute "$1")
  mountable restore "$mdf_backup" || return 1
  folder_of_user restore "$mdf_backup" || return 1
  daemon_in_use || return 1
  receipt_read || return 1
  product_stopped restore || return 1
  engine_image "${2:-}" || return 1
  mdf_out=$(admin_run -v "$mdf_backup:/backup:ro" admin mdf restore --from /backup --check) \
    || { echo "restore: the backup is refused (above): nothing was written, no volume was made" >&2; return 1; }
  mdf_rid=$(kv restore); mdf_rconfirm=$(kv confirm); mdf_rarchive=$(kv archive); mdf_rdaemon=$(kv origin_daemon)
  mdf_rcontext=$(kv origin_context | LC_ALL=C tr -cd 'A-Za-z0-9_.:/@+-'); mdf_rcreated=$(kv created)
  restore_id_valid "$mdf_rid" && [ "$mdf_rconfirm" = "$(restore_confirm "$mdf_rid")" ] \
    || { echo "restore: the check of the backup gave no identifier of a restore: stopped" >&2; return 1; }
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
