"""The commands of the product in the Makefile (MFL051, plan r2.1 §3.7, §5.5, App. F.2).

What must stay true of the recipes, read from the Makefile itself (and from `make -n` where `make` is installed:
the container of the suite has none):
- `make clean` never names the archive, the state or the weights: it removes what the services rebuild by
  themselves, and compose never gets `-v`;
- `make restart` creates the services again without building and without downloading;
- `make down` stops everything and removes no volume;
- `make clean-archive` deletes the archive volume only by the identifier of its archive and only with the product
  stopped (scripts/env-preflight.sh, `clean_archive_run`); nothing in the Makefile removes a folder;
- compose never opens the env file of the user (`--env-file /dev/null`), and nothing starts compose.public.yaml.

MFL060 (plan r2 §3.2, §5.1, §7.4-7.5; E-1, E-4, E-7): the images are built by the capped builder of the Docker context
(`docker_builder`, in an assignment of its own), and a BUILDER given is passed on to the scripts and to `make` again;
the identity of the containers is `docker_identity`; `make help` works from a path with a space.

MFL053 (tranche B, App. C, D.2, E4): every recipe that mounts the archive or the state checks the receipt of the
Docker daemon and the two volumes (`daemon_receipt check` in BOUND and DRIVERS_READY); `make up` runs `daemon_receipt up`
before any build and makes the missing volumes with `init`, line 1a; `make bind-daemon` takes `CONFIRM=new` or the ID of
the receipt; `make backup`, `make restore`, `make backup-folders`, `make config-put` and `make config-get` are recipes
of the functions of the host; `make down` and `make clean` go on with the old lines of the env file, and say so.

MFL067 B (App. A, Q2; U4): the recipes that mount the ledger folder check it and run the second wall, each in one
place: `MOUNTED` (`ledger_wall full`) for `restart`, `MOUNTED_FREQUENT` (`ledger_wall frequent`) for `bench`,
`DRIVERS_READY` (frequent) for the drivers; `prepare` delegates its checks to scripts/prepare-toolchain.sh, which makes
them itself (frequent); `make up` has an order of its own (the folder before the receipt, `admin-mounts` after
`init`, then the new folder or the wall, full); `make server-*` run with `SERVING`, which asks for no ledger; `LEDGER`
comes from the command line alone; `ledger-move` and `ledger-clean-volume` are recipes of the functions of the host.
"""
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
TEXT = (ROOT / "Makefile").read_text()
KEPT = ("mdf-models", "mdf-cpu-server", "mdf-data", "mdf-state", "MDF_COMPOSE_DATA", "MDF_COMPOSE_STATE", "/data",
        "/state")
# a recursive removal: none in the Makefile since the archive is a volume (MFL053)
REMOVAL = "rm " + "-rf"


def recipe(target):
    """The lines of the recipe of `target`, joined."""
    match = re.search(r"^%s:[^\n]*\n((?:\t[^\n]*\n)+)" % re.escape(target), TEXT, re.M)
    if match is None:
        raise AssertionError("no recipe for " + target)
    return match.group(1)


def variable(name):
    return re.search(r"^%s\s*[:?]?=\s*(.*)$" % re.escape(name), TEXT, re.M).group(1)


class MakefileTests(unittest.TestCase):
    def test_the_commands_of_the_product_exist_and_are_listed(self):
        for target in ("up", "down", "restart", "rebuild", "status", "logs", "prepare", "install-cli", "bench", "clean",
                       "clean-archive", "test", "check", "test-components", "images", "help", "bind-daemon",
                       "backup", "restore", "backup-folders", "config-put", "config-get", "ledger-move",
                       "ledger-clean-volume"):
            with self.subTest(target=target):
                self.assertRegex(TEXT, r"(?m)^%s:.*## \S" % re.escape(target))
        phony = re.search(r"^\.PHONY:(.*)$", TEXT, re.M).group(1).split()
        for target in ("up", "down", "restart", "rebuild", "status", "logs", "prepare", "clean", "clean-archive"):
            self.assertIn(target, phony)
        phony = re.search(r"^\.PHONY:(.*?)(?<!\\)$", TEXT, re.M | re.S).group(1).replace("\\\n", " ").split()
        for target in ("bind-daemon", "backup", "restore", "backup-folders", "config-put", "config-get"):
            self.assertIn(target, phony)

    def test_the_targets_of_the_drivers_of_runpod(self):
        """MFL056 (App. E.2, SOL-R2-C1, CARBON-R3-C3, CNB-3): listed, nothing built; `runpod`, `runpod-session` and
        `run-tool` check the env file on its current path before `compose_environment` reads it, then that the product
        runs; `run-tool-tests` reads no env file, uses no compose and needs no launcher: the image `engine`, no network."""
        phony = re.search(r"^\.PHONY:(.*?)(?<!\\)$", TEXT, re.M | re.S).group(1).replace("\\\n", " ").split()
        ready = variable("DRIVERS_READY")
        self.assertLess(ready.index('gpu_env_ready "$(ENV)"'), ready.index('compose_environment "$(ENV)"'))
        self.assertLess(ready.index('compose_environment "$(ENV)"'), ready.index("gpu_drivers_ready"))
        for target in ("runpod", "runpod-session", "run-tool", "run-tool-tests"):
            with self.subTest(target=target):
                self.assertRegex(TEXT, r"(?m)^%s:.*## \S" % re.escape(target))
                self.assertIn(target, phony)
                body = recipe(target)
                self.assertNotIn("build", body)
                self.assertNotIn("chmod", body)
        for target in ("runpod", "runpod-session", "run-tool"):
            body = recipe(target)
            self.assertTrue(body.lstrip().startswith("@$(DRIVERS_READY)"), body)
            # H.8 (j) found false: `docker compose run -T` forwards no signal, so the run goes through `drivers_run`
            self.assertIn("drivers_run ", body)
            self.assertNotIn("$(TOOLS) run", body)
            self.assertIn("drivers", body)
        self.assertIn('--expect-data "$$(gpu_data_id)"', recipe("runpod"))
        self.assertIn('env_value "$(ENV)" MDF_GPU_CAP_USD_RUNPOD', recipe("runpod-session"))
        self.assertIn('run_tool_dirs "$(DIR)" "$(TOOL)"', recipe("run-tool"))
        tests = recipe("run-tool-tests")
        for absent in ("$(ENV)", "$(TOOLS)", "$(COMPOSE)", "gpu_drivers_ready", "compose_environment", "/run/mdf/env"):
            self.assertNotIn(absent, tests)
        for present in ('run_tool_dirs "$(DIR)" tests', "--network none", "--read-only", "--pids-limit 256",
                        "--cap-drop ALL", "--memory 1g --memory-swap 1g", "$(IMAGE):engine", ":/run/mdf/tool:ro"):
            self.assertIn(present, tests)

    def test_the_commands_of_the_gpus_of_the_user(self):
        """MFL051 B: listed, checked against the host before anything is pulled or started, and through compose alone;
        the remote server is a project of its own, with its own file."""
        phony = re.search(r"^\.PHONY:(.*?)(?<!\\)$", TEXT, re.M | re.S).group(1).replace("\\\n", " ").split()
        for target in ("gpu-prepare", "gpu-up", "gpu-down", "server-prepare", "server-up", "server-down"):
            with self.subTest(target=target):
                self.assertRegex(TEXT, r"(?m)^%s:.*## \S" % re.escape(target))
                self.assertIn(target, phony)
        for target in ("gpu-prepare", "gpu-up", "server-prepare", "server-up"):
            body = recipe(target)
            self.assertLess(body.index("gpu_host_check"), body.index("$(GPU)" if target.startswith("gpu") else "$(SERVER)"))
        for target in ("server-prepare", "server-up", "server-down"):
            self.assertIn('server_environment "$(ENV)"', recipe(target))
        self.assertEqual(variable("GPU"), "$(COMPOSE) --profile gpu")
        self.assertEqual(variable("SERVER"), '$(COMPOSE) -p "$$COMPOSE_PROJECT_NAME-server" -f compose.server.yaml')
        self.assertIn("worker", recipe("gpu-up"))                         # the product first
        # `down` and `clean` name the profile: without it compose leaves the container of the local GPU running
        for target in ("down", "clean"):
            self.assertIn("$(TOOLS) --profile gpu down --remove-orphans", recipe(target))

    def test_compose_never_opens_the_env_file_of_the_user(self):
        self.assertEqual(variable("COMPOSE"), "docker compose --env-file /dev/null")
        self.assertEqual(variable("TOOLS"), "$(COMPOSE) --profile tools")
        # every call of compose for the product goes through the two variables
        product = TEXT[TEXT.index("# --- the product"):TEXT.index("# --- the checks")]
        commands = [line for line in product.splitlines() if not line.startswith("#")]
        self.assertEqual([line for line in commands if "docker compose" in line], [])
        self.assertNotIn("compose.public", TEXT)

    def test_clean_never_names_the_archive_the_state_or_the_weights(self):
        body = recipe("clean")
        self.assertEqual(variable("EPHEMERAL").split(), ["mdf-work", "mdf-run", "mdf-launcher", "mdf-api", "mdf-settings"])
        for name in KEPT:
            self.assertNotIn(name, body)
            self.assertNotIn(name, variable("EPHEMERAL"))
        self.assertNotRegex(body, r"down[^\n]*\s(-v|--volumes)\b")                # compose would take every volume of the project
        self.assertNotIn(REMOVAL, body)
        self.assertNotIn("prune", TEXT)
        self.assertIn('docker volume rm "$${COMPOSE_PROJECT_NAME}_$$volume"', body)   # by exact name, of this project

    def test_down_removes_no_volume(self):
        body = recipe("down")
        self.assertIn("$(TOOLS) --profile gpu down --remove-orphans", body)
        self.assertNotRegex(body, r"\s(-v|--volumes)\b")
        self.assertNotIn("volume rm", body)
        for name in KEPT:                                                  # MFL053: the archive and the state too
            self.assertNotIn(name, body)
        # the children of the engine are not services of compose: the ones of this project only, by its label
        self.assertIn('--filter "label=mdf.project=$$COMPOSE_PROJECT_NAME"', body)

    def test_restart_creates_the_services_again_without_a_build_or_a_download(self):
        body = recipe("restart")
        self.assertIn("$(COMPOSE) up -d --force-recreate --no-build", body)
        for word in ("$(BUILD)", "buildx", "prepare", "$(MAKE)", "chmod"):
            self.assertNotIn(word, body)

    def test_up_is_the_only_recipe_that_gives_the_env_file_its_mode_and_only_in_the_state_mode(self):
        self.assertEqual(len(re.findall(r"chmod 600", TEXT)), 1)
        body = recipe("up")
        self.assertRegex(body, r'mode\) chmod 600 "\$\(ENV\)"')
        for state in ("missing", "link", "type", "owner"):
            self.assertRegex(body, r"%s\)[^;]*; exit 1 ;;" % state)
        self.assertLess(body.index("env_state"), body.index("compose_environment"))
        # the steps, in order: host, env file, the receipt of the daemon (MFL053), the builder, images, access as the
        # launcher, the volumes (init, line 1a), settings, prepare, services
        marks = ["docker_host_check", "env_state", "compose_environment", "ledger_check", "daemon_receipt up",
                 'mdf_builder=$$(docker_builder "$(BUILDER_GIVEN)");', "--target engine", "markdown_for_llms.launcher check",
                 "$(COMPOSE) run --rm --no-deps -T init > /dev/null", "volumes_made ||", "admin_run admin-mounts",
                 "ledger_new_run ||", "ledger_wall full ||", "$(GATE) 2> /dev/null) ||", "prepare ENV=",
                 "$(COMPOSE) up -d --no-build"]
        positions = [body.index(mark) for mark in marks]
        self.assertEqual(positions, sorted(positions))

    def test_an_env_file_the_archive_would_refuse_stops_the_command_before_the_services(self):
        """The `config` step is run as a gate: a service refused by its archive would be started again for ever."""
        self.assertEqual(variable("GATE"), "$(COMPOSE) run --rm -T config")
        for target, start in (("up", "$(COMPOSE) up -d --no-build"), ("restart", "$(COMPOSE) up -d --force-recreate")):
            body = recipe(target)
            # its answer is kept and shown only with a refusal
            gate = re.search(r"refused=\$\$\(\$\(GATE\) 2> /dev/null\) \|\| \{ echo \"\$\$refused\" >&2;[^}]*exit 1; \}", body)
            self.assertIsNotNone(gate, target)
            self.assertLess(gate.start(), body.index(start))
        status = recipe("status")
        self.assertIn("MDF_COMPOSE_CONFIG_MODE=--check $(COMPOSE) run --rm -T --no-deps config", status)   # it writes nothing
        self.assertNotIn("$(GATE)", status)

    def test_the_bench_runs_in_its_container_through_the_launcher_of_the_product(self):
        body = recipe("bench")
        self.assertEqual(variable("BENCH"), "run --level quick")
        self.assertIn("$(TOOLS) run --rm -T --no-deps bench mdf bench $(BENCH)", body)
        self.assertLess(body.index("ps --status running -q launcher"), body.index("run --rm"))    # no launcher, no bench
        self.assertNotIn(" up ", body)                                                            # and nothing is started

    def test_the_archive_goes_only_by_its_own_identifier_with_the_product_stopped(self):
        """MFL053: the archive is a volume; `clean_archive_run` (tests/unit/test_daemon_receipt.py) removes it by the
        identifier read from it, with the product stopped, and never the state; the Makefile removes no folder."""
        body = recipe("clean-archive")
        self.assertEqual(body.strip(), '@$(PRODUCT); clean_archive_run "$(CONFIRM)" "$(BUILDER_GIVEN)"')
        self.assertNotIn(REMOVAL, TEXT)
        self.assertNotIn("rm -r", TEXT)
        preflight = (ROOT / "scripts" / "env-preflight.sh").read_text()
        self.assertNotIn(REMOVAL, preflight)
        removals = sorted(set(re.findall(r'docker volume rm "[^"]*"', preflight)))
        self.assertEqual(removals, ['docker volume rm "${COMPOSE_PROJECT_NAME}_mdf-$mdf_which"',
                                    'docker volume rm "${COMPOSE_PROJECT_NAME}_mdf-data"'])

    def test_the_cleanup_of_the_component_tests_removes_the_driver_before_it_lists_the_children(self):
        """Seen on a real daemon (MFL051 A2 fix): `docker compose run` ends at a signal and leaves its container
        running. A driver that still runs asks for a child after the children were listed: that child stayed, and
        the work volume with it. So the driver of this invocation goes first, then the launcher is stopped, then
        the children go by their label, then the project."""
        body = recipe("test-components")
        cleanup = body[body.index("cleanup() {"):body.index("trap cleanup EXIT")]
        steps = ('docker ps -a -q --filter "label=com.docker.compose.project=$$id" '
                 '--filter "label=com.docker.compose.service=suite"',
                 'docker container rm -f "$$driver"', "$$compose stop -t 30 launcher",
                 'docker ps -a --filter "label=mdf.project"', "$$compose down -v --remove-orphans")
        order = [cleanup.index(step) for step in steps]
        self.assertEqual(order, sorted(order))
        # nothing but what carries the identifier of the invocation is removed
        self.assertEqual(cleanup.count("rm -f"), 2)
        self.assertIn('case "$$project" in "$$id"|"$$id"-*) docker container rm -f "$$child"', cleanup)

    @unittest.skipIf(shutil.which("make") is None, "no make here (the container of the suite): the recipes are read above")
    def test_what_make_would_run(self):
        def dry(*args):
            proc = subprocess.run(["make", "-n", "--no-print-directory", *args], cwd=ROOT, capture_output=True, text=True, timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            return proc.stdout
        clean = dry("clean")
        for name in KEPT[:2]:
            self.assertNotIn(name, clean)
        self.assertIn("for volume in mdf-work mdf-run mdf-launcher mdf-api mdf-settings; do", clean)
        restart = dry("restart", "ENV=some.env")
        self.assertIn('compose_environment "some.env"', restart)
        self.assertNotIn("buildx", restart)
        self.assertIn("-f", dry("logs", "FOLLOW=1", "SERVICE=worker").split("--tail=200")[1])


class DaemonAndBuilderTests(unittest.TestCase):
    """The receipt of the daemon of the archive (MFL053), the builder of the context and the identity, in the recipes."""

    # MFL067 B: `restart` and `bench` mount the ledger folder (MOUNTED, MOUNTED_FREQUENT); `prepare` delegates its
    # checks to scripts/prepare-toolchain.sh (one place, Q2)
    BOUND_TARGETS = ("status", "gpu-prepare", "gpu-up", "rebuild")
    MOUNTED_TARGETS = {"restart": "$(MOUNTED)", "bench": "$(MOUNTED_FREQUENT)"}
    # the recipes of the functions of the host: each checks the receipt itself, in its own mode (App. C.2)
    HOST_TARGETS = {"backup": 'backup_run "$(BUILDER_GIVEN)"',
                    "restore": 'restore_run "$(call GIVEN,BACKUP)" "$(BUILDER_GIVEN)" "$(call GIVEN,LEDGER)"',
                    "ledger-move": 'ledger_move_run "$(BUILDER_GIVEN)"',
                    "ledger-clean-volume": 'ledger_clean_volume_run "$(call GIVEN,CONFIRM)" "$(BUILDER_GIVEN)"',
                    "backup-folders": 'backup_folders_run "$(call GIVEN,STATE)" "$(BUILDER_GIVEN)"',
                    "config-put": 'config_put "$(call GIVEN,FILE)" "$(BUILDER_GIVEN)"',
                    "config-get": 'config_get "$(call GIVEN,NAME)" "$(call GIVEN,OUT)" "$(BUILDER_GIVEN)"',
                    "clean-archive": 'clean_archive_run "$(CONFIRM)" "$(BUILDER_GIVEN)"'}
    FREE_TARGETS = ("down", "clean", "logs", "gpu-down", "server-prepare", "server-up", "server-down", "test", "check",
                    "test-components", "run-tool-tests", "images", "builder", "install-cli")

    def test_every_recipe_that_mounts_the_archive_or_the_state_checks_the_receipt(self):
        """App. C.2: `check` after compose_environment; `up` before any build; `rebuild` before any build."""
        self.assertEqual(variable("BOUND"), "$(PRODUCT); daemon_receipt check")
        for target in self.BOUND_TARGETS:
            with self.subTest(target=target):
                body = recipe(target)
                self.assertTrue(body.lstrip().startswith("@$(BOUND);"), body)
                self.assertNotIn("$(PRODUCT)", body)
        self.assertEqual(variable("MOUNTED"), "$(BOUND); ledger_check; ledger_wall full")
        self.assertEqual(variable("MOUNTED_FREQUENT"), "$(BOUND); ledger_check; ledger_wall frequent")
        for target, start in self.MOUNTED_TARGETS.items():
            with self.subTest(target=target):
                body = recipe(target)
                self.assertTrue(body.lstrip().startswith("@%s;" % start), body)
                self.assertNotIn("$(PRODUCT)", body)
        prepare = recipe("prepare")
        self.assertTrue(prepare.lstrip().startswith("@$(PRODUCT);"), prepare)
        self.assertLess(prepare.index("scripts/prepare-toolchain.sh"), prepare.index("cli mdf prepare --weights"))
        for target, call in self.HOST_TARGETS.items():
            with self.subTest(target=target):
                self.assertEqual(recipe(target).strip(), "@$(PRODUCT); " + call)
        self.assertLess(recipe("rebuild").index("$(BOUND)"), recipe("rebuild").index("$(BUILD)"))
        up = recipe("up")
        self.assertEqual(up.count("daemon_receipt"), 1)
        self.assertLess(up.index("compose_environment"), up.index("daemon_receipt up"))
        self.assertLess(up.index("daemon_receipt up"), up.index("$(BUILD)"))
        self.assertNotIn("mkdir", up)
        ready = variable("DRIVERS_READY")
        self.assertIn('compose_environment "$(ENV)"; daemon_receipt check; ledger_check; ledger_wall frequent; '
                      'gpu_drivers_ready', ready)
        for target in self.FREE_TARGETS:
            with self.subTest(target=target):
                self.assertNotIn("daemon_receipt", recipe(target))
                self.assertNotIn("$(BOUND)", recipe(target))
        self.assertNotIn("daemon_binding", TEXT)
        self.assertNotIn("archive_folders", TEXT)

    def test_the_ledger_folder_in_the_recipes(self):
        """MFL067 B (App. A, Q2): each check of the ledger folder in one place; `full` where the volume is always
        read, `frequent` where a worker running with the binds of the folder is trusted."""
        targets = re.findall(r"(?m)^([a-z][a-z-]*):", TEXT)
        self.assertEqual(variable("SERVING"), 'set -eu; . scripts/env-preflight.sh; compose_environment "$(ENV)" server')
        self.assertEqual([t for t in targets if "$(SERVING)" in recipe(t)], ["server-prepare", "server-up", "server-down"])
        for target in ("server-prepare", "server-up", "server-down"):
            self.assertNotIn("$(PRODUCT)", recipe(target))
        # LEDGER from the command line alone, in the two recipes that make a folder
        self.assertNotRegex(TEXT, r"(?m)^LEDGER\s*[:?]?=")
        self.assertEqual([t for t in targets if "LEDGER" in recipe(t)], ["up", "restore"])
        self.assertIn('case "$(call GIVEN,LEDGER)" in', recipe("up"))
        # the callers of the wall, by mode
        self.assertEqual([t for t in targets if "ledger_wall full" in recipe(t)], ["up"])
        code = "\n".join(line for line in TEXT.splitlines() if not line.startswith("#"))
        self.assertEqual(code.count("ledger_wall full"), 2)              # up, and MOUNTED (restart)
        self.assertEqual(code.count("ledger_wall frequent"), 2)          # MOUNTED_FREQUENT (bench), DRIVERS_READY
        preflight = (ROOT / "scripts" / "env-preflight.sh").read_text()
        self.assertIn("    ledger_wall full nomounts || return 1\n", preflight)      # backup_run
        self.assertNotRegex(preflight, r"(?m)^\s+ledger_wall frequent")
        prepare = (ROOT / "scripts" / "prepare-toolchain.sh").read_text()
        steps = ('compose_environment "$env_file"\n', "daemon_receipt check\n", "ledger_check\n", "ledger_wall frequent\n",
                 "builder=$(docker_builder")
        order = [prepare.index(step) for step in steps]
        self.assertEqual(order, sorted(order))
        wrapper = (ROOT / "bin" / "mdf").read_text()
        self.assertIn("ledger_check 2>&1 && ledger_wall frequent 2>&1", wrapper)
        self.assertLess(wrapper.index("daemon_receipt check 2>&1"), wrapper.index("ledger_wall frequent"))
        self.assertLess(wrapper.index("ledger_wall frequent"), wrapper.index("exec $compose run"))
        # `make up`: the folder before the receipt and any build; the mount points after init; then the new folder or
        # the wall, before the settings and the services
        up = recipe("up")
        self.assertLess(up.index("ledger_check"), up.index("daemon_receipt up"))
        self.assertLess(up.index("volumes_made"), up.index("admin_run admin-mounts"))
        self.assertLess(up.index("admin_run admin-mounts"), up.index("ledger_new_run"))
        self.assertLess(up.index("ledger_wall full"), up.index("$(GATE)"))
        self.assertEqual(up.count("ledger_check"), 2)                    # the two arms of LEDGER, one runs

    def test_down_and_clean_go_on_with_the_old_lines_of_the_env_file(self):
        """E4: they say it and go on; every other recipe of the product stops on them (`compose_environment`)."""
        self.assertEqual(variable("STOPPING"), 'set -eu; . scripts/env-preflight.sh; compose_environment "$(ENV)" warn')
        for target in ("down", "clean"):
            self.assertTrue(recipe(target).lstrip().startswith("@$(STOPPING);"), target)
        self.assertEqual([t for t in re.findall(r"(?m)^([a-z][a-z-]*):", TEXT) if "$(STOPPING)" in recipe(t)],
                         ["down", "clean"])

    def test_the_arguments_of_the_backups_come_from_the_command_line_alone(self):
        self.assertEqual(variable("GIVEN"), "$(if $(filter command line,$(origin $(1))),$($(1)))")
        # `up` and `rebuild` check the binding before the builder is created or used: not a prerequisite of theirs
        for target in ("up", "rebuild", "prepare"):
            self.assertNotRegex(TEXT, r"(?m)^%s:[^#\n]*\bbuilder\b" % re.escape(target))

    def test_the_builder_of_the_context_in_an_assignment_of_its_own(self):
        """E-1: `$(BUILD)` in four recipes, each after `mdf_builder=$$(docker_builder ...)` alone: in `sh -e` a command
        substitution that fails inside the arguments of a command would not stop the recipe."""
        self.assertEqual(variable("BUILDER_GIVEN"), "$(if $(filter command line environment,$(origin BUILDER)),$(BUILDER))")
        self.assertLess(TEXT.index("BUILDER_GIVEN :="), TEXT.index("BUILDER := mdf-bench-toolchain"))
        build = variable("BUILD")
        self.assertIn('--builder "$$mdf_builder"', build)
        self.assertNotIn("$(BUILDER)", build)
        self.assertNotIn("$$(", build)
        assignment = 'mdf_builder=$$(docker_builder "$(BUILDER_GIVEN)");'
        for target in ("images", "up", "rebuild", "test-components"):
            with self.subTest(target=target):
                body = recipe(target).replace("\\\n", " ")
                self.assertEqual(body.count(assignment), 1)
                self.assertRegex(body, r"(^|;\s+)%s" % re.escape(assignment))       # a command of its own
                self.assertLess(body.index(assignment), body.index("$(BUILD)"))
                self.assertLess(body.index(". scripts/env-preflight.sh" if target != "rebuild" else "$(BOUND)"),
                                body.index(assignment))
        self.assertEqual(recipe("images").count("@"), 1)                 # one recipe: `set -eu` holds for both builds
        self.assertIn('docker_builder "$(BUILDER_GIVEN)"', recipe("builder"))

    def test_a_given_builder_is_passed_on(self):
        """E-1: make exports to the scripts the value its own assignment gave, not the one of the environment."""
        self.assertIn('BUILDER="$(BUILDER_GIVEN)" scripts/check.sh test $(TESTS)', recipe("test"))
        self.assertIn('BUILDER="$(BUILDER_GIVEN)" scripts/check.sh check', recipe("check"))
        self.assertIn('BUILDER="$(BUILDER_GIVEN)" scripts/prepare-toolchain.sh "$(ENV)"', recipe("prepare"))
        self.assertIn('$(MAKE) --no-print-directory prepare ENV="$(ENV)" PREPARE="$(PREPARE)" CPU_SERVER="$(CPU_SERVER)" '
                      'BUILDER="$(BUILDER_GIVEN)"', recipe("up"))
        self.assertIn('$(MAKE) --no-print-directory up ENV="$(ENV)" BUILDER="$(BUILDER_GIVEN)"', recipe("rebuild"))
        check = (ROOT / "scripts" / "check.sh").read_text()
        self.assertIn('BUILDER="$given" make -C "$src" --no-print-directory test-components', check)

    def test_the_identity_of_the_containers(self):
        """Plan r2 §3.2: no recipe computes the user itself; `docker_identity` does, for the daemon in use."""
        self.assertNotIn("id -u", TEXT)
        self.assertNotIn("id -g", TEXT)
        self.assertNotIn("ls -lnL", TEXT)
        tests = recipe("run-tool-tests")
        self.assertIn("docker_identity", tests)
        self.assertIn('--user "$$MDF_COMPOSE_UID:$$MDF_COMPOSE_GID"', tests)
        components = recipe("test-components")
        self.assertIn("docker_identity", components)
        self.assertLess(components.index("docker_identity"), components.index("$(BUILD)"))

    def test_bind_daemon(self):
        """E-7, App. C.2: the env file checked as the drivers do (no chmod), then the receipt (`CONFIRM=new` on a first
        start, the ID of the receipt to use the daemon in use from now on)."""
        body = recipe("bind-daemon")
        steps = ('gpu_env_ready "$(ENV)"', 'compose_environment "$(ENV)"', 'daemon_receipt bind "$(CONFIRM)"')
        order = [body.index(step) for step in steps]
        self.assertEqual(order, sorted(order))
        self.assertNotIn("chmod", body)
        self.assertNotIn("$(BUILD)", body)

    @unittest.skipIf(shutil.which("make") is None, "no make here (the container of the suite): the recipe is read above")
    def test_help_from_a_path_with_a_space(self):
        """E-4: the Makefile of the repository reaches awk as one argument."""
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "a folder with spaces"
            folder.mkdir()
            shutil.copy(ROOT / "Makefile", folder / "Makefile")
            proc = subprocess.run(["make", "--no-print-directory", "-f", str(folder / "Makefile"), "help"], cwd=tmp,
                                  capture_output=True, text=True, timeout=60, env=self.clean_env())
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("make up", proc.stdout)
        self.assertIn("make bind-daemon", proc.stdout)

    @staticmethod
    def clean_env(**extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("MAKE", "MFLAGS", "BUILDER", "DOCKER_", "MDF_"))}
        env.update(extra)
        return env

    @unittest.skipIf(shutil.which("make") is None, "no make here (the container of the suite): the recipes are read above")
    def test_a_builder_given_in_the_environment_or_on_the_command_line(self):
        """E-1, with a fake Docker: the same builder whether BUILDER is in the environment or on the command line, and
        the one of the context without it; `make -n` shows it passed to the scripts."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "bin").mkdir()
            log = tmp / "docker.log"
            server = socket.socket(socket.AF_UNIX)
            server.bind(str(tmp / "docker.sock"))
            self.addCleanup(server.close)
            buildkit = json.loads((ROOT / "markdown_for_llms/engine/data/toolchain.json").read_text())["builder"]["image"]
            (tmp / "bin" / "docker").write_text(FAKE_DOCKER % {"socket": tmp / "docker.sock", "buildkit": buildkit})
            (tmp / "bin" / "docker").chmod(0o755)
            env = self.clean_env(PATH="%s:%s" % (tmp / "bin", os.environ.get("PATH", "/usr/bin:/bin")), FAKE_LOG=str(log))

            def run(*args, **extra):
                log.write_text("")
                proc = subprocess.run(["make", "--no-print-directory", *args], cwd=ROOT, capture_output=True, text=True,
                                      timeout=60, env=dict(env, **extra))
                self.assertEqual(proc.returncode, 0, proc.stderr)
                return proc.stdout, [x for x in log.read_text().splitlines() if x.startswith("buildx")]

            self.assertEqual(run("builder", BUILDER="chosen-1"), ("builder: chosen-1\n", ["buildx inspect chosen-1"]))
            self.assertEqual(run("builder", "BUILDER=chosen-1"), ("builder: chosen-1\n", ["buildx inspect chosen-1"]))
            self.assertEqual(run("builder"), ("builder: mdf-bench-toolchain-rootless\n",
                                              ["buildx inspect mdf-bench-toolchain-rootless"]))
            for target, script in (("test", "scripts/check.sh test"), ("check", "scripts/check.sh check")):
                for args, extra in (((target, "-n"), {"BUILDER": "chosen-1"}), ((target, "-n", "BUILDER=chosen-1"), {})):
                    with self.subTest(args=args, extra=extra):
                        out, _ = run(*args, **extra)
                        self.assertIn('BUILDER="chosen-1" %s' % script, out)


FAKE_DOCKER = r'''#!/bin/sh
printf '%%s\n' "$*" >> "$FAKE_LOG"
case "$*" in
  "context inspect"*) echo "unix://%(socket)s" ;;
  "context show") echo rootless ;;
  "buildx inspect "*)
    printf 'Name: %%s\nDriver: docker-container\n\nNodes:\nName: %%s0\nEndpoint: rootless\n' "$3" "$3"
    printf 'Driver Options: image="%(buildkit)s" memory="6g" memory-swap="6g"\n' ;;
  *) echo "unexpected: $*" >&2; exit 9 ;;
esac
'''


if __name__ == "__main__":
    unittest.main()
