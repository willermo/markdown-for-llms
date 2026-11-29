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
#                           cgroup v2, not rootless; fails with the reason
#   compose_environment FILE   exports what compose.yaml interpolates: the name of the project (from the directory),
#                           the identity of the user, the Docker socket and its group, the folders of the
#                           archive and of the state, the port, and the settings of `make` and compose that
#                           FILE gives (MDF_COMPOSE_*)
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
  case "$mdf_info" in *name=rootless*) echo "rootless Docker is not supported" >&2; return 1 ;; esac
}

compose_environment() {
  docker_endpoint || return 1
  mdf_top=$(pwd -P)
  # the name compose derives from the directory, said here so that `make` names the same project and volumes
  COMPOSE_PROJECT_NAME=$(basename "$mdf_top" | tr '[:upper:]' '[:lower:]' | tr -cd 'a-z0-9_-' | sed 's/^[_-]*//')
  [ -n "$COMPOSE_PROJECT_NAME" ] || { echo "the name of this directory gives no name of a compose project" >&2; return 1; }
  MDF_COMPOSE_UID=$(id -u); MDF_COMPOSE_GID=$(id -g)
  MDF_COMPOSE_DOCKER_SOCKET=$mdf_socket; MDF_COMPOSE_DOCKER_GID=$mdf_socket_gid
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
    case "$mdf_given" in ""|*[!0-9]*) echo "$mdf_name in the env file is not a number" >&2; return 1 ;; esac
  done
  # a multipart upload is larger than its file: the API applies the limit of the file, nginx a little more
  MDF_COMPOSE_BODY_MIB=$((MDF_UPLOAD_MIB + 8))
  export MDF_COMPOSE_UID MDF_COMPOSE_GID MDF_COMPOSE_DOCKER_SOCKET MDF_COMPOSE_DOCKER_GID MDF_COMPOSE_ENV_FILE \
    MDF_COMPOSE_DATA MDF_COMPOSE_STATE MDF_COMPOSE_MAX_CHILDREN MDF_COMPOSE_API_MEMORY MDF_COMPOSE_WORKER_MEMORY \
    MDF_COMPOSE_CLI_MEMORY MDF_COMPOSE_GPU_MEMORY MDF_PORT MDF_COMPOSE_BODY_MIB COMPOSE_PROJECT_NAME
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
