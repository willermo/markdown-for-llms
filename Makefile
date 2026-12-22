# markdown-for-llms in containers (MFL051): the product (`make up`), its images, the suite and the full check in
# containers, and the tests of the components against a real Docker daemon.
#
# Requirements: git, make and Docker Engine 26 or newer (cgroup v2), normal or rootless (MFL060), with the buildx and
# compose plugins, reachable by your user through a local socket. Nothing here needs a Python of the host.
#
# The product: `cp .env.example .env`, edit it, `make up`. The archive and the state are the named volumes
# <project>_mdf-data and <project>_mdf-state of the Docker daemon the receipt of this checkout names (.docker-daemon,
# MFL053); `make down` stops everything and keeps both, with the weights. `make backup` and `make restore` move them.
# The spend ledgers with a cap (gpu-ledger/, bench/runs/) are a folder of the host instead, MDF_COMPOSE_LEDGER_DIR
# (MFL067 B): `make up LEDGER=new` makes a new one, `make ledger-move` moves them from a state volume of before.
.DEFAULT_GOAL := help
SHELL := /bin/sh
# this Makefile, one argument even on a path with spaces (`make help`)
THIS_MAKEFILE := $(strip $(MAKEFILE_LIST))

# The images are built by the capped builder of the Docker context in use, with the options recorded in
# markdown_for_llms/engine/data/toolchain.json (`builder`; tests/unit/test_dockerignore.py keeps BUILDKIT and
# BUILDER_MEMORY equal to them): `docker_builder` of scripts/env-preflight.sh creates or checks it, named
# mdf-bench-toolchain on the context `default` and mdf-bench-toolchain-<context> on another (MFL060). A BUILDER given
# in the environment or on the command line wins, and is passed on to the scripts and to `make` again as it was given.
BUILDER_GIVEN := $(if $(filter command line environment,$(origin BUILDER)),$(BUILDER))
BUILDER := mdf-bench-toolchain
BUILDKIT := moby/buildkit@sha256:c5f8862f52499773af85bc07695b2379ef08e8002352b0df2c4864c91d78dabe
BUILDER_MEMORY := 6g
IMAGE := mdf-app
DOCKERFILE := docker/app/Dockerfile
# `mdf_builder` is set by the recipe, in an assignment of its own: `mdf_builder=$$(docker_builder "$(BUILDER_GIVEN)");`
BUILD := docker buildx build --builder "$$mdf_builder" --load --provenance=false --sbom=false -f $(DOCKERFILE)
# One memory cap for the container that runs the component tests (the children have the caps of their requests).
TEST_MEMORY ?= 4g
# `make test TESTS="..."` and `make test-components TESTS="..."`: a pytest selection in place of the default
TESTS ?=

# The env file of the user. Its keys are read only by the worker and the tools, in their containers; `make` and
# compose read from it the few names of scripts/env-preflight.sh, and compose never opens it (`--env-file /dev/null`).
ENV ?= .env
COMPOSE := docker compose --env-file /dev/null
TOOLS := $(COMPOSE) --profile tools
# every recipe of the product starts here: the functions of the preflight and what compose.yaml interpolates
PRODUCT = set -eu; . scripts/env-preflight.sh; compose_environment "$(ENV)"
# `make down` and `make clean` go on with the old lines MDF_COMPOSE_DATA and MDF_COMPOSE_STATE of the env file, and say
# so; every other recipe stops on them (MFL053, E4). They mount no ledger: MDF_COMPOSE_LEDGER_DIR is not asked for
STOPPING = set -eu; . scripts/env-preflight.sh; compose_environment "$(ENV)" warn
# `make server-*`, on the machine of the GPU: no archive, no state, no ledger (MFL067 B, E7)
SERVING = set -eu; . scripts/env-preflight.sh; compose_environment "$(ENV)" server
# every recipe that mounts the archive or the state: on the Docker daemon the receipt of the checkout names, with the
# two volumes there (MFL053)
BOUND = $(PRODUCT); daemon_receipt check
# every recipe that mounts the ledger folder (MFL067 B): the folder checked (ledger_check) and the second wall, the
# state volume without spend ledgers the folder does not account for (ledger_wall: `full` reads the volume, `frequent`
# trusts a worker running with the two binds of the folder, decision of 2026-12-21 (a))
MOUNTED = $(BOUND); ledger_check; ledger_wall full
MOUNTED_FREQUENT = $(BOUND); ledger_check; ledger_wall frequent
# The `config` step as a gate, before any service is started or created again: it validates the env file and
# compares its settings with the identity of the archive. A service refused by its archive would leave with 1 and
# compose would start it again for ever; here the command stops instead, with the reason and the way out. When it
# passes it says nothing: its answer (the names of the settings it wrote) is shown only with a refusal.
GATE = $(COMPOSE) run --rm -T config
# the volumes `make clean` removes: what the services rebuild by themselves. Never the weights, the archive or the state.
EPHEMERAL := mdf-work mdf-run mdf-launcher mdf-api mdf-settings
# `make prepare PREPARE=--no-cache` builds the toolchain image again; `CPU_SERVER=1` also prepares the local CPU server
PREPARE ?=
CPU_SERVER ?=
# `make logs SERVICE=worker FOLLOW=1`
SERVICE ?=
FOLLOW ?=
# the arguments of `mdf bench` for `make bench`
BENCH ?= run --level quick
# where `make install-cli` writes `mdf`
BIN ?= $(HOME)/.local/bin
# seconds `make up` waits for the first heartbeat of the worker
UP_WAIT ?= 180
# The arguments of `make restore BACKUP=`, `make backup-folders STATE=`, `make config-put FILE=` and `make config-get
# NAME= OUT=`: from the command line alone, never from a variable of the environment with the same name
GIVEN = $(if $(filter command line,$(origin $(1))),$($(1)))

.PHONY: help builder images test check test-components up down restart rebuild status logs prepare install-cli bench clean clean-archive \
	gpu-prepare gpu-up gpu-down server-prepare server-up server-down runpod runpod-session run-tool run-tool-tests bind-daemon \
	backup restore backup-folders config-put config-get ledger-move ledger-clean-volume

help: ## list the commands
	@awk -F':.*## ' '/^[a-z][a-z-]*:.*## / { printf "  make %-16s %s\n", $$1, $$2 }' "$(THIS_MAKEFILE)"

builder:
	@set -eu; . scripts/env-preflight.sh; mdf_builder=$$(docker_builder "$(BUILDER_GIVEN)"); echo "builder: $$mdf_builder"

images: builder ## build the images mdf-app:engine and mdf-app:dev from this working copy (the first build downloads 2-3 GB)
	@set -eu; . scripts/env-preflight.sh; \
	mdf_builder=$$(docker_builder "$(BUILDER_GIVEN)"); \
	$(BUILD) --target engine -t $(IMAGE):engine$(SUFFIX) .; \
	$(BUILD) --target dev -t $(IMAGE):dev$(SUFFIX) .

# --- the product ------------------------------------------------------------------------------------------
# `make up`, in order, each step skipping what is already done and verified:
#   1. preflight: the host (an ordinary user, Docker Engine 26+, cgroup v2, a local socket), the env file on its
#      original path (a link, another type or another owner stop here; another mode becomes 0600, and it is said),
#      the ledger folder (MDF_COMPOSE_LEDGER_DIR, MFL067 B: absent only with LEDGER=new on the command line) and the
#      receipt of the Docker daemon (.docker-daemon, MFL053): the archive and the state are on the daemon it
#      names, or the command stops with the ways out; the first start on a daemon is said once, with
#      `make bind-daemon CONFIRM=new`;
#   2. the images `engine` and `api`, built from this working copy with the capped builder of the Docker context in
#      use (layers from the cache);
#   3. the access to the Docker socket with the identity the launcher will have (`docker_identity`: the user and the
#      group of the socket, or 0:0 of a rootless daemon): refused here, with the reason, in place of a launcher that
#      restarts forever; then `init`, which makes the volumes missing (one line for each new one: its name, the context
#      and the daemon) and gives their roots to the user, and `admin-mounts`, the mount points of the ledger folder in
#      the state volume; then, with LEDGER=new and no folder, a new empty one (only when the state volume holds no
#      spend ledger), otherwise the second wall (ledger_wall full);
#   4. `init` and `config`: an env file the services or the archive would refuse stops here, with the reason,
#      before anything is started;
#   5. `make prepare`: the toolchain image and the weights of the Marker route;
#   6. the services; the first heartbeat of the worker is awaited through nginx, the only door, and the URL is
#      printed. A service that Docker had to start again in the meantime (it leaves with an error: the restart
#      policy starts it again for ever) is named, with the last error line of its log, also when the wait ends well.
up: ## start the product: preflight, images, toolchain and weights, then the services on 127.0.0.1 (LEDGER=new the first time; the first run downloads 2-3 GB)
	@set -eu; . scripts/env-preflight.sh; \
	docker_host_check || { echo "up: stopped at the preflight of the host" >&2; exit 1; }; \
	case "$$(env_state "$(ENV)")" in \
	  ok) ;; \
	  mode) chmod 600 "$(ENV)"; echo "up: $(ENV) was readable by others or had another mode: it is 0600 now" ;; \
	  missing) echo "up: no $(ENV): cp .env.example .env, then edit it" >&2; exit 1 ;; \
	  link) echo "up: $(ENV) is a link: the env file is a regular file (its keys are read where it is)" >&2; exit 1 ;; \
	  type) echo "up: $(ENV) is not a regular file" >&2; exit 1 ;; \
	  owner) echo "up: $(ENV) belongs to another user" >&2; exit 1 ;; \
	esac; \
	compose_environment "$(ENV)"; \
	case "$(call GIVEN,LEDGER)" in \
	  "") ledger_check || { echo "up: stopped at the ledger folder: nothing was started" >&2; exit 1; } ;; \
	  new) ledger_check new || { echo "up: stopped at the ledger folder: nothing was started" >&2; exit 1; }; \
	    [ "$$mdf_ledger_state" = absent ] \
	      || echo "up: LEDGER=new, and the ledger folder $$mdf_ledger is there: it is used as it is, nothing is made" ;; \
	  *) echo "up: LEDGER= is new (a new ledger folder) or not given" >&2; exit 1 ;; \
	esac; \
	daemon_receipt up || { echo "up: stopped at the receipt of the Docker daemon of the archive" >&2; exit 1; }; \
	echo "== images"; \
	mdf_builder=$$(docker_builder "$(BUILDER_GIVEN)"); \
	$(BUILD) --target engine -t $(IMAGE):engine .; \
	$(BUILD) --target api -t $(IMAGE):api .; \
	echo "== access to Docker as the launcher"; \
	$(COMPOSE) run --rm --no-deps -T launcher /opt/mdf/venv/bin/python -I -B -m markdown_for_llms.launcher check \
	  --docker=/run/docker.sock \
	  || { echo "up: the launcher would not reach the Docker socket $$MDF_COMPOSE_DOCKER_SOCKET (group $$MDF_COMPOSE_DOCKER_GID) as your user; nothing was started" >&2; exit 1; }; \
	echo "== volumes"; \
	$(COMPOSE) run --rm --no-deps -T init > /dev/null \
	  || { echo "up: init did not prepare the volumes (above): nothing was started" >&2; exit 1; }; \
	volumes_made || { echo "up: stopped at the volumes of the archive and of the state" >&2; exit 1; }; \
	admin_run admin-mounts \
	  || { echo "up: the mount points of the ledger folder cannot be made in the state volume (above): nothing was started" >&2; exit 1; }; \
	echo "== spend ledgers"; \
	if [ "$$mdf_ledger_state" = absent ]; then \
	  ledger_new_run || { echo "up: stopped at the ledger folder: nothing was started" >&2; exit 1; }; \
	else \
	  ledger_wall full || { echo "up: stopped at the ledger folder: nothing was started" >&2; exit 1; }; \
	  echo "ledger: $$mdf_ledger"; \
	fi; \
	echo "== settings"; \
	refused=$$($(GATE) 2> /dev/null) || { echo "$$refused" >&2; echo "up: the env file is refused (above): nothing was started" >&2; exit 1; }; \
	$(MAKE) --no-print-directory prepare ENV="$(ENV)" PREPARE="$(PREPARE)" CPU_SERVER="$(CPU_SERVER)" BUILDER="$(BUILDER_GIVEN)"; \
	echo "== services"; \
	$(COMPOSE) up -d --no-build --remove-orphans; \
	url="http://127.0.0.1:$$MDF_PORT"; waited=0; \
	until $(COMPOSE) exec -T nginx wget -q -O - --header "Host: 127.0.0.1:$$MDF_PORT" http://127.0.0.1:8080/api/v1/readiness 2> /dev/null \
	    | grep -q '"ready": *true'; do \
	  if [ "$$waited" -ge "$(UP_WAIT)" ]; then \
	    restart_report >&2 || true; \
	    echo "up: the worker is not ready after $(UP_WAIT) s: look at \`make status\` and \`make logs\`" >&2; exit 1; fi; \
	  sleep 2; waited=$$((waited + 2)); \
	done; \
	restart_report || echo "up: a service above left and Docker started it again (it does so for ever when the service leaves with an error): \`make logs SERVICE=...\`"; \
	echo "up: ready at $$url (archive: volume $${COMPOSE_PROJECT_NAME}_mdf-data, context $$mdf_context)"; \
	$(MAKE) --no-print-directory status ENV="$(ENV)"

# The checks of the receipt and of the ledger folder are those of scripts/prepare-toolchain.sh, at its start (one place)
prepare: ## the toolchain image and the weights of the Marker route (PREPARE=--no-cache builds again; CPU_SERVER=1 adds the local CPU server, 1.4 GB)
	@$(PRODUCT); \
	echo "== toolchain image"; \
	BUILDER="$(BUILDER_GIVEN)" scripts/prepare-toolchain.sh "$(ENV)" $(PREPARE); \
	echo "== weights of the Marker route"; \
	$(TOOLS) run --rm -T --no-deps cli mdf prepare --weights; \
	if [ -n "$(CPU_SERVER)" ]; then echo "== local CPU server"; $(TOOLS) run --rm -T --no-deps cli mdf prepare --cpu-server; fi

# `docker compose restart` would not read the env file again: the services are created again. Nothing is built
# and nothing is downloaded; the env file is looked at again, and one that is not safe stops only the routes
# with a key (the worker says which), not the start.
restart: ## create the services again (after a change of .env); no build, no download
	@$(MOUNTED); \
	case "$$(env_state "$(ENV)")" in \
	  ok) ;; \
	  mode) echo "restart: $(ENV) is not 0600: the routes with a key will not work (\`make up\` gives it its mode)" ;; \
	  missing) echo "restart: no $(ENV)" >&2; exit 1 ;; \
	  *) echo "restart: $(ENV) is a link, not a regular file, or of another user" >&2; exit 1 ;; \
	esac; \
	refused=$$($(GATE) 2> /dev/null) || { echo "$$refused" >&2; echo "restart: the env file is refused (above): the services were not touched" >&2; exit 1; }; \
	$(COMPOSE) up -d --force-recreate --no-build --remove-orphans

down: ## stop the product, the local GPU with it; the archive, the state and the weights stay
	@$(STOPPING); \
	$(TOOLS) --profile gpu down --remove-orphans; \
	docker ps -a -q --filter "label=mdf.project=$$COMPOSE_PROJECT_NAME" | while read -r child; do \
	  docker container rm -f "$$child" > /dev/null 2>&1 || true; done

rebuild: ## build the images again without the cache of the layers, then `make up`
	@$(BOUND); \
	mdf_builder=$$(docker_builder "$(BUILDER_GIVEN)"); \
	$(BUILD) --no-cache --target engine -t $(IMAGE):engine .; \
	$(BUILD) --target api -t $(IMAGE):api .; \
	$(MAKE) --no-print-directory up ENV="$(ENV)" BUILDER="$(BUILDER_GIVEN)"

status: ## the services, the state of every route (what is missing, and where to write it) and a service that keeps restarting
	@$(BOUND); \
	$(COMPOSE) ps --format 'table {{.Service}}\t{{.State}}\t{{.Status}}'; \
	if $(COMPOSE) exec -T nginx wget -q -O /dev/null --header "Host: 127.0.0.1:$$MDF_PORT" http://127.0.0.1:8080/health 2> /dev/null; then \
	  echo "http://127.0.0.1:$$MDF_PORT answers"; \
	else echo "status: the API does not answer through nginx (is the product up? \`make up\`)"; fi; \
	$(COMPOSE) exec -T worker mdf --env-file=/run/mdf/settings/settings.env routes 2> /dev/null \
	  || echo "status: the routes above are not fresh, or the worker is not running (\`make logs SERVICE=worker\`)"; \
	restart_report || echo "status: a service above left and Docker started it again (it does so for ever when the service leaves with an error): \`make logs SERVICE=...\`"; \
	if [ -f "$(ENV)" ] && ! refused=$$(MDF_COMPOSE_CONFIG_MODE=--check $(COMPOSE) run --rm -T --no-deps config 2> /dev/null); then \
	  echo "status: the env file as it is now is refused; the services keep the settings of their start:"; \
	  echo "$$refused"; fi

logs: ## the logs of the services (SERVICE=worker for one, FOLLOW=1 to follow)
	@$(PRODUCT); $(COMPOSE) logs --no-color --tail=200 $(if $(FOLLOW),-f) $(SERVICE)

# The bench in the `bench` container, through the launcher of the product (`make up` first): its cache and its
# runs are in the state folder, under bench/. Nothing is downloaded by `run`: the sources come from
# `make bench BENCH="fetch --level quick"`, once.
bench: ## run the bench of the local routes in a container (BENCH="..." gives other arguments to `mdf bench`)
	@$(MOUNTED_FREQUENT); \
	[ -n "$$($(TOOLS) ps --status running -q launcher 2> /dev/null)" ] \
	  || { echo "bench: the product is not running: run make up" >&2; exit 1; }; \
	$(TOOLS) run --rm -T --no-deps bench mdf bench $(BENCH)

# The drivers of the rented GPUs of RunPod in a container of the product (MFL056): `make up` first. Nothing is built
# here. The env file is checked on its current path before compose_environment reads it, as in `make up`, and before
# each `compose run` mounts it; the image must hold the data of this checkout (`gpu/driver_entry.py`).
ARGS ?=
DIR ?=
TOOL ?=
DRIVERS_READY = set -eu; . scripts/env-preflight.sh; gpu_env_ready "$(ENV)"; compose_environment "$(ENV)"; daemon_receipt check; ledger_check; ledger_wall frequent; gpu_drivers_ready
runpod: ## RunPod endpoints and volumes of the GPU presets, after make up (ARGS="create --preset NAME --name N --dry-run")
	@$(DRIVERS_READY); \
	drivers_run drivers python -I -B -m markdown_for_llms.gpu.driver_entry runpod \
	  --keys-file /run/mdf/env --ledger-dir /state/gpu-ledger --expect-data "$$(gpu_data_id)" -- $(ARGS)

runpod-session: ## a session around a paid command on RunPod, after make up (ARGS="run --preset NAME --name N --cap-usd 0.30 -- verify-volume")
	@$(DRIVERS_READY); \
	drivers_run drivers python -I -B -m markdown_for_llms.gpu.driver_entry session \
	  --keys-file /run/mdf/env --ledger-dir /state/gpu-ledger \
	  --spend-cap-usd "$$(env_value "$(ENV)" MDF_GPU_CAP_USD_RUNPOD)" --expect-data "$$(gpu_data_id)" -- $(ARGS)

run-tool: ## a tool of a run under temp/, in a container, after make up (DIR=temp/<run> TOOL=<a file of DIR/tools> ARGS="...")
	@$(DRIVERS_READY); run_tool_dirs "$(DIR)" "$(TOOL)"; \
	drivers_run -v "$$mdf_tool_dir:/run/mdf/tool:ro" -v "$$mdf_tool_out:/run/mdf/out" drivers \
	  python -I -B "/run/mdf/tool/$(TOOL)" --keys-file /run/mdf/env --out /run/mdf/out $(ARGS)

# The tests of the tools of a run: no env file, no compose, no network, no key; the image `engine` of `make up`.
run-tool-tests: ## the tests of the tools of a run under temp/, without network and keys (DIR=temp/<run>)
	@set -eu; . scripts/env-preflight.sh; run_tool_dirs "$(DIR)" tests; docker_identity; \
	docker image inspect $(IMAGE):engine > /dev/null 2>&1 || { echo "run-tool-tests: no image $(IMAGE):engine: run make up" >&2; exit 1; }; \
	mkdir -p "$(DIR)/checks"; out="$(DIR)/checks/run-tool-tests-$$(date -u +%Y%m%dT%H%M%SZ).txt"; code=0; \
	docker run --rm --network none --read-only --tmpfs /tmp --user "$$MDF_COMPOSE_UID:$$MDF_COMPOSE_GID" --memory 1g --memory-swap 1g \
	  --pids-limit 256 --cap-drop ALL --security-opt no-new-privileges --label mdf.project=markdown-for-llms \
	  -v "$$mdf_tool_dir:/run/mdf/tool:ro" $(IMAGE):engine python -I -B /run/mdf/tool/tests/run.py > "$$out" 2>&1 || code=$$?; \
	cat "$$out"; echo "run-tool-tests: $$out, exit $$code"; exit $$code

# `mdf` on the PATH: a three-line file that runs bin/mdf of THIS checkout by its absolute path. When the checkout
# is moved or removed the file says so (exit 127): run `make install-cli` again from the new place.
install-cli: ## put `mdf` on your PATH: a small file in BIN (default ~/.local/bin) that runs bin/mdf of this checkout
	@set -eu; . scripts/env-preflight.sh; install_cli "$(CURDIR)" "$(BIN)"

# What the services rebuild by themselves: the containers, the networks and the volumes of work. The archive,
# the state and the weights are never named here.
clean: ## remove the containers, the networks and the work volumes of the product; never the archive, the state or the weights
	@$(STOPPING); \
	$(TOOLS) --profile gpu down --remove-orphans; \
	docker ps -a -q --filter "label=mdf.project=$$COMPOSE_PROJECT_NAME" | while read -r child; do \
	  docker container rm -f "$$child" > /dev/null 2>&1 || true; done; \
	for volume in $(EPHEMERAL); do \
	  docker volume rm "$${COMPOSE_PROJECT_NAME}_$$volume" > /dev/null 2>&1 || true; done; \
	echo "clean: kept the archive, the state and the volumes of the weights"

# The archive is the documents of the user: its volume goes only by the identifier of its archive, read from the volume
# itself, and only with the product stopped; the state volume never (it is removed by hand, after a backup). After a
# restore that is not finished, CONFIRM is the one the restore names, and only the volumes that restore found empty
# go (MFL053, E9).
clean-archive: ## delete the archive volume (CONFIRM=<id of the archive>, with the product stopped); the state and the weights stay
	@$(PRODUCT); clean_archive_run "$(CONFIRM)" "$(BUILDER_GIVEN)"

# The archive and the state are on one Docker daemon (MFL053): the receipt of the checkout (.docker-daemon) names it,
# and every command that mounts them stops on another daemon, with the ways out. `CONFIRM=new` on the first start of
# this checkout on a daemon (no receipt); `CONFIRM=<the ID the receipt names>` to use the daemon in use from now on,
# without the data of the other (to bring them: `make backup` there, `make restore` here). The product stopped.
bind-daemon: ## the Docker daemon in use for the archive and the state of this checkout, with the product stopped (CONFIRM=new, or CONFIRM=<the ID of the receipt>)
	@set -eu; . scripts/env-preflight.sh; gpu_env_ready "$(ENV)"; compose_environment "$(ENV)"; \
	daemon_receipt bind "$(CONFIRM)"

# Backups and restores (MFL053): plain folders of files under MDF_COMPOSE_BACKUP_DIR (./backups, ignored by git), each
# with manifest.json and SHA256SUMS, written as <name>.partial and renamed when verified. Nothing rotates them: old ones
# are removed by hand. The containers are those of the profile `admin` (compose.yaml): no network, no key, no socket.
backup: ## a backup of the archive and the state into MDF_COMPOSE_BACKUP_DIR (./backups), with the product stopped; it prints its folder
	@$(PRODUCT); backup_run "$(BUILDER_GIVEN)"

# MFL067 B: the backup takes the spend ledgers from the ledger folder (read-only), from the state volume when it is not
# there yet; the restore never writes over a folder that is there, and stops when it does not hold the ledgers of the
# backup; without one, LEDGER=new makes it from the backup
restore: ## a backup into the volumes of this checkout, absent or empty (BACKUP=<its folder>, LEDGER=new without a ledger folder), with the product stopped; it resumes one not finished
	@$(PRODUCT); restore_run "$(call GIVEN,BACKUP)" "$(BUILDER_GIVEN)" "$(call GIVEN,LEDGER)"

backup-folders: ## only to move from the folders of before: a backup of a state folder (STATE=./state), for make restore
	@$(PRODUCT); backup_folders_run "$(call GIVEN,STATE)" "$(BUILDER_GIVEN)"

config-put: ## servers.json or a CA file <name>.pem into config/ of the state volume (FILE=...); make restart applies it
	@$(PRODUCT); config_put "$(call GIVEN,FILE)" "$(BUILDER_GIVEN)"

config-get: ## a file of config/ of the state volume into a new file of yours (NAME=servers.json OUT=...)
	@$(PRODUCT); config_get "$(call GIVEN,NAME)" "$(call GIVEN,OUT)" "$(BUILDER_GIVEN)"

# The spend ledgers with a cap in the folder of the host (MFL067 B, INF176), with the product stopped. `ledger-move`
# copies gpu-ledger/ and bench/runs/ of a state volume of before into a new folder MDF_COMPOSE_LEDGER_DIR, made aside
# and published by one rename, with the fingerprint of the volume checked before and after: the volume keeps its copy.
# Once the folder is in a backup of the home, `ledger-clean-volume` empties that copy, with the fingerprint the move
# printed: what is left are the two mount points; config/ and bench/cache stay. The folder is never removed by make.
ledger-move: ## the spend ledgers of the state volume into a new folder MDF_COMPOSE_LEDGER_DIR, with the product stopped (once, for a checkout of before)
	@$(PRODUCT); ledger_move_run "$(BUILDER_GIVEN)"

ledger-clean-volume: ## after ledger-move and a backup of the home: the copy of the spend ledgers left in the state volume, emptied (CONFIRM=<the fingerprint of the move>)
	@$(PRODUCT); ledger_clean_volume_run "$(call GIVEN,CONFIRM)" "$(BUILDER_GIVEN)"

# --- the GPUs of the user (MFL051 B): designed and tested with fake servers only --------------------------------
# The local GPU is the profile `gpu` of compose.yaml, next to the product: `make gpu-prepare` once (the vLLM image,
# 10-20 GB, and the weights of Surya, 1.4 GB), then `make gpu-up`; the preset `gpu-local` (MDF_GPU_PRESETS) and its
# endpoint in servers.json (kind `gpu`). The remote server is compose.server.yaml on the machine of the GPU, a project
# of its own: `make server-prepare` once, then `make server-up` there; on the machine of the product the preset
# `gpu-remote` and its endpoint (kind `user`, `ca_file`, the key GPU_SERVER_KEY). Both need an NVIDIA card of 24 GB,
# a driver with CUDA 13 or newer and the NVIDIA Container Toolkit (Linux) or the CUDA of WSL2, on amd64.
GPU := $(COMPOSE) --profile gpu
SERVER = $(COMPOSE) -p "$$COMPOSE_PROJECT_NAME-server" -f compose.server.yaml

gpu-prepare: ## the local GPU: the pinned vLLM image (10-20 GB) and the weights of Surya (1.4 GB), once
	@$(BOUND); gpu_host_check || exit 1; \
	echo "== the local GPU: image and weights (the first run downloads 12-22 GB)"; \
	$(COMPOSE) run --rm --no-deps -T init > /dev/null; \
	$(GPU) run --rm --no-deps -T gpu-prepare

gpu-up: ## start the local GPU of the profile `gpu` (after make up and make gpu-prepare)
	@$(BOUND); gpu_host_check || exit 1; \
	[ -n "$$($(TOOLS) ps --status running -q worker 2> /dev/null)" ] \
	  || { echo "gpu-up: the product is not running: run make up" >&2; exit 1; }; \
	$(GPU) up -d --no-deps --no-build gpu; \
	echo "gpu-up: vLLM starts (some minutes the first time); \`make status\` shows the route marker-server:gpu-local"

gpu-down: ## stop the local GPU; the weights stay
	@$(PRODUCT); $(GPU) stop gpu > /dev/null 2>&1 || true; \
	echo "gpu-down: the local GPU is stopped"

server-prepare: ## on the machine of the GPU: the weights of the remote server, once
	@$(SERVING); server_environment "$(ENV)" || exit 1; gpu_host_check || exit 1; \
	$(SERVER) --profile prepare run --rm -T server-prepare

server-up: ## on the machine of the GPU: start the remote server, TLS on MDF_COMPOSE_SERVER_ADDRESS:23467
	@$(SERVING); server_environment "$(ENV)" || exit 1; gpu_host_check || exit 1; \
	$(SERVER) up -d --no-build --remove-orphans; \
	echo "server-up: https://$$MDF_COMPOSE_SERVER_ADDRESS:$$MDF_COMPOSE_SERVER_PORT (vLLM starts in some minutes)"

server-down: ## on the machine of the GPU: stop the remote server; the weights stay
	@$(SERVING); server_environment "$(ENV)" || exit 1; $(SERVER) down --remove-orphans

# --- the checks -------------------------------------------------------------------------------------------
# The suite and the full check run in a container of the image `dev`, next to a launcher of their own
# (scripts/check.sh, docker/dev/compose.yaml): the engine starts its children only through a launcher, and a
# check (the payload gate) makes sure they run the code under test. Linux x86_64 only.
test: builder ## run the suite of tests/ on this working copy, in a container (TESTS="..." selects)
	@BUILDER="$(BUILDER_GIVEN)" scripts/check.sh test $(TESTS)

check: builder ## the full check on a clone of HEAD (a clean tree), then the tests of the components from the same clone; one at a time on a daemon
	@BUILDER="$(BUILDER_GIVEN)" scripts/check.sh check

# The component tests need a real daemon: the images are built from this working copy (from the clone of HEAD when
# `make check` runs this target there, as the last step of its gate) with tags of this invocation, a compose project of this invocation starts `init` and a dedicated launcher
# (docker/dev/compose.yaml), and pytest runs tests/container in a container of the image `dev`. What the
# invocation created (containers, volumes, the two tags) is removed at the end, whatever the outcome; nothing
# else is touched. The cleanup removes the driver first: an interrupted `compose run` leaves its container
# running, and while it runs it still asks for children, after the children were listed. Then the launcher is
# stopped, the children go by their label, and the project with its volumes. Evidence:
# .cache/test-components/<id>/. A run is green only when pytest exits 0 and its
# JUnit report, read with the function of scripts/bench_junit_guard.py, counts at least one test of
# tests/container and none skipped.
test-components: builder ## run tests/container against real containers (TESTS="..." selects; needs the toolchain image)
	@set -eu; . scripts/env-preflight.sh; \
	head=$$(git rev-parse HEAD); id="mdf-test-$$(git rev-parse --short HEAD)-$$$$"; \
	docker_identity || { echo "test-components: stopped at the identity of the Docker daemon in use" >&2; exit 1; }; \
	mdf_builder=$$(docker_builder "$(BUILDER_GIVEN)"); \
	out="$(CURDIR)/.cache/test-components/$$id"; mkdir -p "$$out/fixtures"; \
	export MDF_COMPOSE_ENGINE_IMAGE="$(IMAGE):engine-$$id" \
	  MDF_COMPOSE_DEV_IMAGE="$(IMAGE):dev-$$id" MDF_COMPOSE_SOURCE="$(CURDIR)" MDF_COMPOSE_OUT="$$out" \
	  MDF_COMPOSE_TEST_MEMORY="$(TEST_MEMORY)" MDF_COMPOSE_MODELS_NAME="$${id}_mdf-models"; \
	compose="docker compose -p $$id -f docker/dev/compose.yaml --profile suite --profile faults"; \
	cleanup() { \
	  $$compose logs --no-color launcher > "$$out/launcher.log" 2>&1 || true; \
	  docker ps -a -q --filter "label=com.docker.compose.project=$$id" --filter "label=com.docker.compose.service=suite" | while read -r driver; do \
	    docker container rm -f "$$driver" > /dev/null 2>&1 || true; done; \
	  $$compose stop -t 30 launcher > /dev/null 2>&1 || true; \
	  docker ps -a --filter "label=mdf.project" --format '{{.ID}} {{.Label "mdf.project"}}' | while read -r child project; do \
	    case "$$project" in "$$id"|"$$id"-*) docker container rm -f "$$child" > /dev/null 2>&1 || true ;; esac; done; \
	  $$compose down -v --remove-orphans > "$$out/down.log" 2>&1 || true; \
	  docker image ls --format '{{.Repository}}:{{.Tag}}' "$(IMAGE)" | while read -r image; do \
	    case "$$image" in *"-$$id") docker image rm "$$image" > /dev/null 2>&1 || true ;; esac; done; \
	}; \
	trap cleanup EXIT; trap 'exit 130' INT TERM; \
	echo "== component tests at $$head ($$id)"; echo "evidence: $$out"; \
	$(BUILD) --target engine -t "$(IMAGE):engine-$$id" . > "$$out/build-engine.log" 2>&1 \
	  || { tail -n 20 "$$out/build-engine.log" >&2; echo "TEST_COMPONENTS_FAIL build engine"; exit 1; }; \
	$(BUILD) --target dev -t "$(IMAGE):dev-$$id" . > "$$out/build-dev.log" 2>&1 \
	  || { tail -n 20 "$$out/build-dev.log" >&2; echo "TEST_COMPONENTS_FAIL build dev"; exit 1; }; \
	{ docker version --format 'docker {{.Server.Version}} api {{.Server.APIVersion}} {{.Server.Os}}/{{.Server.Arch}}'; \
	  for image in "$(IMAGE):engine-$$id" "$(IMAGE):dev-$$id"; do \
	    printf '%s %s\n' "$$image" "$$(docker image inspect --format '{{.Id}}' "$$image")"; done; } > "$$out/images.txt"; \
	cat "$$out/images.txt"; \
	$$compose config --format json > "$$out/compose-config.json"; \
	$$compose up --no-start > "$$out/up.log" 2>&1 || { cat "$$out/up.log" >&2; echo "TEST_COMPONENTS_FAIL compose"; exit 1; }; \
	$$compose up -d launcher >> "$$out/up.log" 2>&1 || { cat "$$out/up.log" >&2; echo "TEST_COMPONENTS_FAIL launcher"; exit 1; }; \
	rc=0; \
	$$compose run --rm --no-deps -T suite /bin/sh -c ' \
	  rc=0; python -B -m pytest --noconftest -p no:cacheprovider -q -rfEs --junitxml /out/junit.xml "$$@" > /out/pytest.out 2>&1 || rc=$$?; \
	  tail -n 1 /out/pytest.out; echo "pytest exit $$rc"; \
	  python -I -B -c "import sys; sys.path.insert(0, \"scripts\"); import bench_junit_guard as g; ran, problems = g.check(\"/out/junit.xml\", \"tests.container.\", \"container\"); [print(\"problem: \" + p) for p in problems]; print(\"container guard: %d run, %d problems\" % (ran, len(problems))); sys.exit(1 if problems else 0)" || rc=1; \
	  exit $$rc' sh $(or $(TESTS),tests/container) || rc=$$?; \
	if [ "$$rc" -eq 0 ]; then echo "TEST_COMPONENTS_PASS $$head"; else tail -n 60 "$$out/pytest.out" >&2 || true; echo "TEST_COMPONENTS_FAIL $$head (exit $$rc)"; fi; \
	exit $$rc
