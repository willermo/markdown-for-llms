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
#   compose_environment FILE   exports what compose.yaml interpolates: the name of the project (from the directory),
#                           the identity of docker_identity, the folders of the archive and of the state, the port,
#                           and the settings of `make` and compose that FILE gives (MDF_COMPOSE_*). Fails with the
#                           reason: status 1 when the Docker daemon in use cannot be used (docker_identity), 2 when the
#                           checkout is not valid, its directory or a setting (bin/mdf answers `invalid_setting`)
#   archive_folders         MFL060, after compose_environment: makes the folders of the archive, of the state and of
#                           state/config (mode 0700) when missing, and refuses a link, another type or another owner
#   daemon_binding MODE [CONFIRM]   MFL060, after compose_environment: an archive and its state belong to one Docker
#                           daemon, the one named by state/docker-daemon (its ID). MODE `check`: the daemon in use is
#                           that one, or it stops; `up`: the same, and an archive not yet made (no identity.json) is
#                           bound to the daemon in use; `bind` (`make bind-daemon`): with no container of the
#                           project running, the binding is written, or moved from the daemon CONFIRM names. Every
#                           reading that is not certain stops, with the reason and the way out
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
  for mdf_name in MDF_COMPOSE_DATA MDF_COMPOSE_STATE MDF_COMPOSE_MAX_CHILDREN MDF_COMPOSE_API_MEMORY \
      MDF_COMPOSE_WORKER_MEMORY MDF_COMPOSE_CLI_MEMORY MDF_COMPOSE_GPU_MEMORY MDF_PORT MDF_UPLOAD_MIB; do
    # the environment of `make` wins over the file, as for every variable of make
    eval "mdf_given=\${$mdf_name:-}"
    [ -n "$mdf_given" ] || mdf_given=$(env_value "$1" "$mdf_name")
    eval "$mdf_name=\$mdf_given"
  done
  : "${MDF_COMPOSE_DATA:=./data}" "${MDF_COMPOSE_STATE:=./state}" "${MDF_PORT:=23465}" "${MDF_UPLOAD_MIB:=50}"
  case "$MDF_COMPOSE_DATA" in /*) ;; *) MDF_COMPOSE_DATA=$mdf_top/${MDF_COMPOSE_DATA#./} ;; esac
  case "$MDF_COMPOSE_STATE" in /*) ;; *) MDF_COMPOSE_STATE=$mdf_top/${MDF_COMPOSE_STATE#./} ;; esac
  for mdf_name in MDF_PORT MDF_UPLOAD_MIB; do
    eval "mdf_given=\$$mdf_name"
    case "$mdf_given" in ""|*[!0-9]*) echo "$mdf_name in the env file is not a number" >&2; return 2 ;; esac
  done
  # a multipart upload is larger than its file: the API applies the limit of the file, nginx a little more
  MDF_COMPOSE_BODY_MIB=$((MDF_UPLOAD_MIB + 8))
  # the identity and the socket are exported by docker_identity
  export MDF_COMPOSE_ENV_FILE \
    MDF_COMPOSE_DATA MDF_COMPOSE_STATE MDF_COMPOSE_MAX_CHILDREN MDF_COMPOSE_API_MEMORY MDF_COMPOSE_WORKER_MEMORY \
    MDF_COMPOSE_CLI_MEMORY MDF_COMPOSE_GPU_MEMORY MDF_PORT MDF_COMPOSE_BODY_MIB COMPOSE_PROJECT_NAME
}

archive_folders() {
  for mdf_dir in "$MDF_COMPOSE_DATA" "$MDF_COMPOSE_STATE" "$MDF_COMPOSE_STATE/config"; do
    [ -e "$mdf_dir" ] || [ -L "$mdf_dir" ] || (umask 077; mkdir -p "$mdf_dir") \
      || { echo "$mdf_dir cannot be made" >&2; return 1; }
    if [ -L "$mdf_dir" ] || [ ! -d "$mdf_dir" ] || [ ! -O "$mdf_dir" ]; then
      echo "$mdf_dir is not a directory of yours (a link, a file, or of another user)" >&2; return 1; fi
  done
}

daemon_id_valid() {   # ID: the ID Docker gives a daemon (`docker info`), one line of at most 128 characters
  case "$1" in ""|[!A-Za-z0-9]*|*[!A-Za-z0-9:-]*) return 1 ;; esac
  [ "${#1}" -le 128 ]
}

daemon_binding() {
  mdf_mode=$1; mdf_confirm=${2:-}
  case "$mdf_mode" in up|check|bind) ;; *) echo "daemon_binding: the mode is up, check or bind" >&2; return 1 ;; esac
  mdf_id=$(docker info --format '{{.ID}}') \
    || { echo "the ID of the Docker daemon in use cannot be read (docker info): stopped" >&2; return 1; }
  daemon_id_valid "$mdf_id" \
    || { echo "the ID of the Docker daemon in use is not an ID: '$mdf_id'; stopped" >&2; return 1; }
  mdf_state=$MDF_COMPOSE_STATE; mdf_file=$MDF_COMPOSE_STATE/docker-daemon
  if [ "$mdf_mode" = check ] && [ ! -e "$mdf_state" ] && [ ! -L "$mdf_state" ]; then
    echo "there is no state at $mdf_state: \`make up\` makes it and binds a new archive to the Docker daemon in use" >&2
    echo "  (an archive made before is bound, once, with \`make bind-daemon\` on its daemon)" >&2; return 1
  fi
  if [ -L "$mdf_state" ] || [ ! -d "$mdf_state" ] || [ ! -O "$mdf_state" ]; then
    echo "the state $mdf_state is not a folder of your user (a link, a file, or of another user): stopped" >&2; return 1
  fi
  # the binding: a regular file of the user, with exactly one valid line id=; nothing else is compared
  mdf_bound=
  if [ -L "$mdf_file" ]; then
    echo "$mdf_file is a link: the binding of the archive to its Docker daemon is a regular file; stopped" >&2; return 1
  elif [ -e "$mdf_file" ]; then
    [ -f "$mdf_file" ] || { echo "$mdf_file is not a regular file: stopped" >&2; return 1; }
    # POSIX `ls -n`: mode, links, numeric owner. The name is not parsed.
    mdf_owner=$(LC_ALL=C ls -lnd -- "$mdf_file" | awk '{ print $3 }')
    [ "$mdf_owner" = "$(id -u)" ] || { echo "$mdf_file belongs to another user (UID ${mdf_owner:-unknown}): stopped" >&2; return 1; }
    [ -r "$mdf_file" ] || { echo "$mdf_file cannot be read: stopped" >&2; return 1; }
    mdf_bound=$(awk '/^id=/ { n++; v = substr($0, 4) } END { if (n != 1) exit 1; print v }' "$mdf_file") || mdf_bound=
    daemon_id_valid "$mdf_bound" || {
      echo "$mdf_file has not one valid line id=<the ID of a Docker daemon>: it was not written by make; stopped" >&2
      echo "  (look at it: \`make bind-daemon\` writes it again only when it is valid, or when it is not there)" >&2; return 1; }
  fi
  if [ "$mdf_mode" = bind ]; then
    for mdf_label in com.docker.compose.project mdf.project; do
      mdf_up=$(docker ps -a -q --filter "label=$mdf_label=$COMPOSE_PROJECT_NAME" --filter status=running \
          --filter status=restarting --filter status=paused) \
        || { echo "bind-daemon: the containers of $COMPOSE_PROJECT_NAME on the Docker daemon in use cannot be listed: stopped (\`make down\` first, then again)" >&2; return 1; }
      [ -z "$mdf_up" ] \
        || { echo "bind-daemon: the product $COMPOSE_PROJECT_NAME is running on the Docker daemon in use: \`make down\` first" >&2; return 1; }
    done
  fi
  if [ -n "$mdf_bound" ] && [ "$mdf_bound" = "$mdf_id" ]; then
    [ "$mdf_mode" != bind ] || echo "bind-daemon: the archive and the state are already bound to this Docker daemon ($mdf_id)"
    return 0
  fi
  mdf_context=$(docker context show 2> /dev/null | LC_ALL=C tr -cd 'A-Za-z0-9_.:/@+-') || mdf_context=
  if [ -n "$mdf_bound" ] && { [ "$mdf_mode" != bind ] || [ "$mdf_confirm" != "$mdf_bound" ]; }; then
    # what the file says of the other daemon is shown, made harmless; only its ID was compared
    mdf_bound_context=$(sed -n 's/^context=//p' "$mdf_file" | head -n 1 | LC_ALL=C tr -cd 'A-Za-z0-9_.:/@+-')
    mdf_bound_endpoint=$(sed -n 's/^endpoint=//p' "$mdf_file" | head -n 1 | LC_ALL=C tr -cd 'A-Za-z0-9_.:/@+-')
    : "${mdf_bound_context:=<the context of that daemon>}"
    echo "the archive $MDF_COMPOSE_DATA and the state $mdf_state are bound to the Docker daemon $mdf_bound" >&2
    echo "  (context $mdf_bound_context, ${mdf_bound_endpoint:-endpoint not recorded}), not to the one in use, $mdf_id (context ${mdf_context:-unknown}, unix://$mdf_socket). Either:" >&2
    echo "  - run the command on that daemon: DOCKER_CONTEXT=$mdf_bound_context make ...;" >&2
    echo "  - or move them to the daemon in use, once: DOCKER_CONTEXT=$mdf_bound_context make down, then make bind-daemon CONFIRM=$mdf_bound" >&2
    return 1
  fi
  if [ -z "$mdf_bound" ]; then
    case "$mdf_mode" in
      check)
        echo "the archive $MDF_COMPOSE_DATA and the state $mdf_state are not bound to a Docker daemon (no $mdf_file):" >&2
        echo "  \`make up\` binds a new archive; one made before is bound, once, with \`make bind-daemon\` on its daemon" >&2
        return 1 ;;
      up)
        if [ -e "$MDF_COMPOSE_DATA/identity.json" ] || [ -L "$MDF_COMPOSE_DATA/identity.json" ]; then
          echo "the archive $MDF_COMPOSE_DATA was made before it was bound to a Docker daemon: it is never bound in silence." >&2
          echo "  On the daemon it belongs to (DOCKER_CONTEXT=<its context>), with the product stopped: make bind-daemon" >&2
          return 1
        fi ;;
    esac
  fi
  # written whole or not at all: a file of the user in state/, renamed over the binding
  mdf_tmp=$(umask 077; mktemp "$mdf_state/.docker-daemon.XXXXXX") \
    || { echo "the binding cannot be written in $mdf_state" >&2; return 1; }
  if { printf '%s\n' '# The Docker daemon of this archive and state: `make bind-daemon` moves them to another one.'
       printf 'id=%s\ncontext=%s\nendpoint=unix://%s\nbound=%s\n' "$mdf_id" "${mdf_context:-unknown}" \
         "$(printf '%s' "$mdf_socket" | LC_ALL=C tr -d '\000-\037')" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"; } > "$mdf_tmp" \
      && chmod 600 "$mdf_tmp" && mv -f "$mdf_tmp" "$mdf_file"; then
    case "$mdf_mode" in bind) mdf_said=bind-daemon ;; *) mdf_said=$mdf_mode ;; esac
    echo "$mdf_said: the archive and the state are bound to the Docker daemon $mdf_id (context ${mdf_context:-unknown})"
  else
    rm -f "$mdf_tmp"; echo "the binding cannot be written in $mdf_state" >&2; return 1
  fi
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
