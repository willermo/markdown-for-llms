"""The product in compose, judged on what compose itself reads (MFL051, plan r2.1 §3.1, §3.3, §5.1, App. F.2).

The object is the JSON of `docker compose config` for compose.yaml (and for compose.public.yaml over it), with the
defaults of an env file that is not there. `make check` and `make test` save it among their evidence
(scripts/check.sh: `compose-product.json`, `compose-public.json`), because the container of the suite has no
Docker; on a host with Docker the test asks compose itself.

What must hold, whatever else changes in the files:
- one published port, on 127.0.0.1; nginx is the only service on a network that publishes;
- no `env_file:` anywhere, and no name of a key in any `environment:`: the keys are read from the mounted file;
- the env file of the user is mounted only where keys are read (worker, cli, bench) and in `config`; never in
  the API, in nginx, in the launcher;
- the Docker socket in the launcher alone; the API without network;
- every service as the user of the host with a read-only root, no capability and `no-new-privileges`; UID 0 and
  the capability CHOWN in `init` alone, and CAP_FOWNER nowhere; the launcher with the group of the socket;
- a memory cap without swap on every service;
- `cli` and `bench` start no other service; the launcher has no `hostname:` (it finds itself by it).

MFL051 B: the profile `gpu` (the local GPU: vLLM without network behind the front, on a socket of mdf-run) and
compose.server.yaml (the remote server: a project of its own, TLS on one port of an address that is not the loopback,
the GPU on an internal network, the keys as private files); `compose-gpu.json`, `compose-server.json`.

MFL060 (plan r2 §3.2, §4.2, §4.3, §9): the user of the services is the pair `docker_identity` gives on the daemon in
use (the user of the host on a normal daemon, `0:0` on a rootless one), read from the loaded configuration (the
arguments of `init`), never from the process that runs the suite; `init` alone is `0:0` when the pair is not; nginx
gets `docker/nginx/nginx.conf` read-only (`user root root;`); `init` has no environment, which could name another
`uid_map`; the faults profile of the suite has its own user (`MDF_COMPOSE_FAULT_USER`).

MFL067 B: the two trees of the ledger folder of the host (MDF_COMPOSE_LEDGER_DIR, mandatory: here a path that is never
there, as scripts/check.sh gives it) are bound on /state/gpu-ledger and /state/bench/runs in `worker` and `cli` (so
`bench` and `drivers`) alone, never made by Docker; `admin-mounts` makes the two mount points in the state volume.
"""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[2]
KEY_NAME = re.compile(r"(_KEY|_SECRET|_TOKEN|_TOKEN_ID|_BEARER|PASSWORD)$")
CHECK_LEDGER = "/nonexistent/mdf-check-ledger"     # scripts/check.sh: a check never names the real folder
ASK = ('MDF_COMPOSE_LEDGER_DIR=%s; export MDF_COMPOSE_LEDGER_DIR; ' % CHECK_LEDGER
       + '. scripts/env-preflight.sh && compose_environment /nonexistent/.env && '
       'docker compose --env-file /dev/null %s --profile tools config --format json')
ASK_SERVER = ('MDF_COMPOSE_LEDGER_DIR=%s; export MDF_COMPOSE_LEDGER_DIR; ' % CHECK_LEDGER
              + '. scripts/env-preflight.sh && compose_environment /nonexistent/.env && '
              'MDF_COMPOSE_SERVER_ADDRESS=192.0.2.10 MDF_COMPOSE_SERVER_TLS=/nonexistent/tls '
              'MDF_COMPOSE_SERVER_KEY=/nonexistent/key docker compose --env-file /dev/null -p check-server %s '
              'config --format json')
SERVER_ADDRESS = "192.0.2.10"                       # the documentation range: the config is read, never started
PRESET_IMAGE = "vllm/vllm-openai@sha256:f0b9a0dc75a9fca3b6811e3279367b2d6a448055a000bfd13859587d74cef268"


def load(name, files, server=False):
    proof = os.environ.get("FULL_CHECK_PROOF_DIR")
    if proof and (Path(proof) / name).is_file():
        return json.loads((Path(proof) / name).read_text())
    if shutil.which("docker") is None:
        raise unittest.SkipTest("no saved `docker compose config` (FULL_CHECK_PROOF_DIR) and no Docker here")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MDF_", "COMPOSE_"))}
    proc = subprocess.run(["sh", "-euc", (ASK_SERVER if server else ASK) % files], cwd=ROOT, capture_output=True, text=True, env=env, timeout=120)
    if proc.returncode != 0:
        raise AssertionError("docker compose config: " + proc.stderr[-500:])
    return json.loads(proc.stdout)


def mounts(service, kind=None):
    return [v for v in service.get("volumes", []) if kind is None or v["type"] == kind]


def pair(config):
    """The user of the services, as compose got it: the first two arguments of `init` (MFL060)."""
    uid, gid = config["services"]["init"]["command"][:2]
    assert uid.isdigit() and gid.isdigit(), (uid, gid)
    return uid, gid


def users_hold(case, services, uid, gid):
    """Every service as the pair; `init` as 0:0; and `init` the only 0:0 when the pair is not."""
    for name, s in services.items():
        with case.subTest(service=name):
            case.assertEqual(s["user"], "0:0" if name == "init" else "%s:%s" % (uid, gid))
    if (uid, gid) != ("0", "0"):
        case.assertEqual([name for name, s in services.items() if s["user"] == "0:0"], ["init"])


def nginx_conf(case, service):
    """docker/nginx/nginx.conf of the checkout, read-only over the one of the image, never made by Docker."""
    conf, = [v for v in mounts(service, "bind") if v["target"] == "/etc/nginx/nginx.conf"]
    case.assertTrue(conf["source"].endswith("/docker/nginx/nginx.conf"), conf["source"])
    case.assertIs(conf.get("read_only"), True)
    case.assertIs(conf["bind"]["create_host_path"], False)


class ProductComposeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load("compose-product.json", "")
        cls.services = cls.config["services"]
        cls.uid, cls.gid = pair(cls.config)

    def test_the_services_of_the_product(self):
        self.assertEqual(sorted(self.services), ["api", "bench", "cli", "config", "drivers", "init", "launcher", "nginx",
                                                 "worker"])
        self.assertEqual({name for name, s in self.services.items() if s.get("profiles")}, {"cli", "bench", "drivers"})
        for name in ("cli", "bench", "drivers"):
            self.assertEqual(self.services[name]["profiles"], ["tools"])
        self.assertEqual(sorted(self.config["volumes"]), ["mdf-api", "mdf-cpu-server", "mdf-data", "mdf-launcher", "mdf-models",
                                                          "mdf-run", "mdf-settings", "mdf-state", "mdf-vllm-models",
                                                          "mdf-work"])
        # MFL053: the archive and the state with the name of the project, which the receipt and `make backup` name
        for which in ("data", "state"):
            self.assertEqual(self.config["volumes"]["mdf-" + which]["name"], "%s_mdf-%s" % (self.config["name"], which))

    def test_one_published_port_on_the_loopback(self):
        ports = [(name, port) for name, s in self.services.items() for port in s.get("ports", [])]
        self.assertEqual(len(ports), 1)
        name, port = ports[0]
        self.assertEqual((name, port["host_ip"], port["published"], port["target"]), ("nginx", "127.0.0.1", "23465", 8080))
        self.assertTrue(23460 <= int(port["published"]) <= 23479)                    # the block of the project

    def test_networks(self):
        nets = {name: (s.get("network_mode") or sorted(s.get("networks") or {})) for name, s in self.services.items()}
        self.assertEqual(nets, {"init": "none", "config": "none", "launcher": "none", "api": "none", "nginx": ["front"],
                                "worker": ["egress"], "cli": ["egress"], "bench": ["egress"], "drivers": ["egress"]})
        for name, s in self.services.items():
            self.assertNotIn(s.get("network_mode"), ("host", "bridge"), name)

    def test_no_key_enters_the_environment_of_a_container(self):
        for name, s in self.services.items():
            with self.subTest(service=name):
                self.assertNotIn("env_file", s)
                for variable in s.get("environment") or {}:
                    self.assertIsNone(KEY_NAME.search(variable), variable)
        # the settings reach the services through settings.env: only the bench names of the one-off tools are in an environment
        mdf = {name: sorted(v for v in (s.get("environment") or {}) if v.startswith("MDF_")) for name, s in self.services.items()}
        self.assertEqual({name: names for name, names in mdf.items() if names},
                         {"cli": ["MDF_BENCH_CACHE_DIR", "MDF_BENCH_RUNS_DIR"], "bench": ["MDF_BENCH_CACHE_DIR", "MDF_BENCH_RUNS_DIR"],
                          "drivers": ["MDF_BENCH_CACHE_DIR", "MDF_BENCH_RUNS_DIR"], "nginx": ["MDF_BODY_MIB"]})

    def test_the_env_file_is_mounted_read_only_and_only_where_it_is_read(self):
        seen = {}
        for name, s in self.services.items():
            for v in mounts(s, "bind"):
                if v["source"].endswith("/.env"):
                    seen[name] = (v["target"], v.get("read_only"), (v.get("bind") or {}).get("create_host_path"))
        self.assertEqual(seen, {name: ("/run/mdf/env", True, False) for name in ("config", "worker", "cli", "bench",
                                                                                   "drivers")})
        commands = {name: s.get("command") or [] for name, s in self.services.items()}
        self.assertIn("--keys-file=/run/mdf/env", commands["worker"])
        self.assertIn("--env-file=/run/mdf/settings/settings.env", commands["worker"])
        self.assertEqual(commands["api"], ["mdf", "--env-file=/run/mdf/settings/settings.env", "serve", "--uds=/run/mdf/api/api.sock"])
        self.assertFalse(any("keys-file" in argument for argument in commands["api"]))

    def test_the_docker_socket_is_in_the_launcher_alone(self):
        holders = [name for name, s in self.services.items() for v in mounts(s) if "docker.sock" in v["target"]
                   or "docker.sock" in str(v.get("source"))]
        self.assertEqual(holders, ["launcher"])
        launcher = self.services["launcher"]
        self.assertEqual((launcher["user"], launcher.get("network_mode")), ("%s:%s" % (self.uid, self.gid), "none"))
        self.assertEqual(len(launcher["group_add"]), 1)                              # the group of the socket, nothing else
        self.assertNotIn("hostname", launcher)
        self.assertNotIn("container_name", launcher)
        # it sees the volumes of the children read-only, and names them for the children by their exact names
        shared = {v["target"]: v.get("read_only", False) for v in mounts(launcher, "volume")}
        self.assertEqual((shared["/work"], shared["/run/mdf/run"]), (True, True))
        project = self.config["name"]
        for role, volume in (("work", "mdf-work"), ("run", "mdf-run"), ("models", "mdf-models"), ("cpuserver", "mdf-cpu-server")):
            self.assertIn("--volume=%s=%s_%s" % (role, project, volume), launcher["command"])
            self.assertEqual(self.config["volumes"][volume]["name"], "%s_%s" % (project, volume))

    def test_users_capabilities_and_roots(self):
        users_hold(self, self.services, self.uid, self.gid)
        for name, s in self.services.items():
            with self.subTest(service=name):
                self.assertIs(s.get("read_only"), True)
                self.assertEqual(s.get("cap_drop"), ["ALL"])
                self.assertEqual(s.get("cap_add", []), ["CHOWN"] if name == "init" else [])
                self.assertEqual(s.get("security_opt"), ["no-new-privileges"])
                self.assertNotIn("privileged", s)
                self.assertNotIn("pid", s)
                self.assertNotIn("devices", s)
                if name != "launcher":
                    self.assertEqual(s.get("group_add", []), [])
        self.assertNotIn("FOWNER", json.dumps(self.config))
        init = self.services["init"]
        self.assertEqual(sorted(init["command"][2:]), sorted(v["target"] for v in mounts(init, "volume")))
        # MFL060: nothing in its environment names another `uid_map` (MDF_TEST_UID_MAP is of the tests alone)
        self.assertNotIn("environment", init)
        self.assertNotIn("env_file", init)
        self.assertEqual(len(init["command"]) - 2, len(self.config["volumes"]))      # the root of every named volume
        self.assertFalse([v for v in mounts(init) if v["target"] in ("/data", "/state", "/run/mdf/env")])

    def test_a_memory_cap_without_swap_on_every_service(self):
        for name, s in self.services.items():
            with self.subTest(service=name):
                self.assertTrue(int(s["mem_limit"]) > 0)
                self.assertEqual(s["memswap_limit"], s["mem_limit"])
                self.assertTrue(int(s["pids_limit"]) > 0)

    def test_the_one_off_tools_start_nothing_and_the_order_of_the_services(self):
        for name in ("cli", "bench", "drivers"):
            self.assertNotIn("depends_on", self.services[name])
            self.assertEqual(self.services[name].get("restart"), "no")
        self.assertEqual(sorted(self.services["worker"]["depends_on"]), ["config", "launcher"])
        self.assertEqual(self.services["worker"]["depends_on"]["config"]["condition"], "service_completed_successfully")
        self.assertEqual(self.services["api"]["depends_on"]["config"]["condition"], "service_completed_successfully")
        self.assertEqual(self.services["config"]["depends_on"]["init"]["condition"], "service_completed_successfully")
        self.assertEqual(self.services["launcher"]["depends_on"]["init"]["condition"], "service_completed_successfully")
        self.assertEqual({name: s.get("restart") for name, s in self.services.items()
                          if name not in ("cli", "bench", "drivers")},
                         {"init": "no", "config": "no", "launcher": "unless-stopped", "api": "unless-stopped",
                          "worker": "unless-stopped", "nginx": "unless-stopped"})
        self.assertEqual((self.services["worker"]["stop_grace_period"], self.services["launcher"]["stop_grace_period"]),
                         ("11m0s", "30s"))
        # MFL056: the drivers of RunPod are the service cli with the time of the `finally` of a session (700 s)
        self.assertEqual(self.services["drivers"]["stop_grace_period"], "11m40s")
        self.assertEqual({k: v for k, v in self.services["drivers"].items() if k != "stop_grace_period"},
                         {k: v for k, v in self.services["cli"].items() if k != "stop_grace_period"})
        self.assertNotIn("ports", self.services["drivers"])

    def test_what_each_service_sees(self):
        def seen(name):
            return {v["target"]: ("ro" if v.get("read_only") else "rw") for v in mounts(self.services[name])}
        self.assertEqual(seen("api"), {"/data": "rw", "/run/mdf/api": "rw", "/run/mdf/settings": "ro"})
        self.assertEqual(seen("nginx"), {"/etc/nginx/templates/default.conf.template": "ro", "/run/mdf/api": "ro",
                                         "/etc/nginx/nginx.conf": "ro"})
        nginx_conf(self, self.services["nginx"])
        # `config` reads the archive before any service opens it (its identity against the settings), and only reads it
        self.assertEqual(seen("config"), {"/run/mdf/env": "ro", "/run/mdf/settings": "rw", "/data": "ro"})
        self.assertEqual(self.services["config"]["command"][-1], "--write")       # `--check` only when `make status` asks
        worker = {"/data": "rw", "/state": "rw", "/run/mdf/env": "ro", "/run/mdf/settings": "ro", "/run/mdf/launcher": "ro",
                  "/work": "rw", "/run/mdf/run": "rw", "/models": "ro", "/cpu-server": "ro",
                  "/state/gpu-ledger": "rw", "/state/bench/runs": "rw"}
        self.assertEqual(seen("worker"), worker)
        # the one-off tools prepare the weights and the CPU server: those two volumes read-write, the rest as the worker
        self.assertEqual(seen("cli"), dict(worker, **{"/models": "rw", "/cpu-server": "rw"}))
        self.assertEqual(seen("bench"), seen("cli"))
        # the folders of the user are never made by Docker (it would make them as root)
        for name in ("api", "worker", "cli", "config"):
            for v in mounts(self.services[name], "bind"):
                self.assertIs(v["bind"]["create_host_path"], False, v["target"])
        # no anonymous volume: every volume has a name of the project, every bind a source
        for name, s in self.services.items():
            for v in mounts(s):
                self.assertTrue(v.get("source"), (name, v["target"]))

    def test_the_ledger_folder_of_the_host_where_the_spend_is_written(self):
        """MFL067 B: the two binds, from MDF_COMPOSE_LEDGER_DIR, in the services that write a spend ledger alone."""
        want = [{"type": "bind", "source": CHECK_LEDGER + "/gpu-ledger", "target": "/state/gpu-ledger",
                 "bind": {"create_host_path": False}},
                {"type": "bind", "source": CHECK_LEDGER + "/bench/runs", "target": "/state/bench/runs",
                 "bind": {"create_host_path": False}}]
        for name, s in self.services.items():
            with self.subTest(service=name):
                got = [v for v in mounts(s) if v["target"].startswith(("/state/", "/ledger"))
                       or v.get("source", "").startswith(CHECK_LEDGER)]
                self.assertEqual(got, want if name in ("worker", "cli", "bench", "drivers") else [])
        # after the state volume: the bind lies over its mount point
        targets = [v["target"] for v in mounts(self.services["worker"])]
        self.assertLess(targets.index("/state"), targets.index("/state/gpu-ledger"))

    def test_the_private_files_of_the_credentials_are_in_memory_and_of_the_user(self):
        for name in ("worker", "cli", "bench"):
            secrets = [t for t in self.services[name]["tmpfs"] if t.startswith("/run/mdf/secrets:")]
            self.assertEqual(len(secrets), 1)
            for option in ("mode=0700", "uid=" + self.uid, "gid=" + self.gid, "noexec"):
                self.assertIn(option, secrets[0])
        self.assertFalse([t for t in self.services["api"].get("tmpfs", []) if "secrets" in t])

    def test_nginx_by_digest(self):
        self.assertRegex(self.services["nginx"]["image"], r"^nginx:1\.30\.6-alpine@sha256:[0-9a-f]{64}$")


class GpuComposeTests(unittest.TestCase):
    """The profile `gpu` of compose.yaml (MFL051 B, J.7.2): the local GPU, never started by the suite."""

    @classmethod
    def setUpClass(cls):
        cls.config = load("compose-gpu.json", "--profile gpu")
        cls.services = cls.config["services"]
        cls.uid, cls.gid = pair(cls.config)

    def test_the_two_services_of_the_profile(self):
        gpu = {name for name, s in self.services.items() if "gpu" in (s.get("profiles") or [])}
        self.assertEqual(gpu, {"gpu", "gpu-prepare"})
        for name in gpu:
            self.assertEqual(self.services[name]["image"], PRESET_IMAGE)
            self.assertEqual(self.services[name]["entrypoint"],
                             ["python3", "-I", "-B", "/opt/mdf-front/local_front.py"])

    def test_vllm_has_no_network_and_publishes_nothing(self):
        gpu = self.services["gpu"]
        self.assertEqual(gpu.get("network_mode"), "none")
        self.assertNotIn("ports", gpu)
        self.assertEqual(gpu["command"][:3], ["serve", "--socket", "/run/mdf/run/gpu/front.sock"])
        ports = [(name, p) for name, s in self.services.items() for p in s.get("ports", [])]
        self.assertEqual([name for name, _ in ports], ["nginx"])
        # the prepare alone has a network, to download the weights once
        self.assertEqual(sorted(self.services["gpu-prepare"]["networks"]), ["egress"])

    def test_the_rules_of_every_service_hold(self):
        for name in ("gpu", "gpu-prepare"):
            with self.subTest(service=name):
                s = self.services[name]
                self.assertEqual(s["user"], "%s:%s" % (self.uid, self.gid))
                self.assertIs(s.get("read_only"), True)
                self.assertEqual(s.get("cap_drop"), ["ALL"])
                self.assertEqual(s.get("cap_add", []), [])
                self.assertEqual(s.get("security_opt"), ["no-new-privileges"])
                self.assertNotIn("privileged", s)
                self.assertNotIn("env_file", s)
                for variable in s.get("environment") or {}:
                    self.assertIsNone(KEY_NAME.search(variable), variable)
                self.assertEqual(s["memswap_limit"], s["mem_limit"])
                self.assertTrue(int(s["pids_limit"]) > 0)
                self.assertFalse([v for v in mounts(s) if v["target"] in ("/run/mdf/env", "/data", "/state")])
        devices = self.services["gpu"]["deploy"]["resources"]["reservations"]["devices"]
        self.assertEqual([(d["driver"], d["capabilities"]) for d in devices], [("nvidia", ["gpu"])])

    def test_what_the_front_sees(self):
        def seen(name):
            return {v["target"]: ("ro" if v.get("read_only") else "rw") for v in mounts(self.services[name])}
        code = {"/opt/mdf-front/local_front.py": "ro", "/opt/mdf-front/watchdog.py": "ro"}
        self.assertEqual(seen("gpu"), dict(code, **{"/models": "ro", "/run/mdf/run": "rw"}))
        self.assertEqual(seen("gpu-prepare"), dict(code, **{"/models": "rw"}))
        for name in ("gpu", "gpu-prepare"):
            for v in mounts(self.services[name], "bind"):
                self.assertIs(v["bind"]["create_host_path"], False, v["target"])
        volume = [v for v in mounts(self.services["gpu"], "volume") if v["target"] == "/models"][0]
        self.assertEqual(self.config["volumes"][volume["source"]]["name"], "%s_mdf-vllm-models" % self.config["name"])
        # the root of the volume of the weights is given to the user by `init`, as every named volume
        self.assertIn("/volumes/vllm-models", self.services["init"]["command"])


class ServerComposeTests(unittest.TestCase):
    """compose.server.yaml (MFL051 B, J.7.4): the remote GPU server, a project of its own on the machine of the GPU."""

    @classmethod
    def setUpClass(cls):
        cls.config = load("compose-server.json", "-f compose.server.yaml --profile prepare", server=True)
        cls.services = cls.config["services"]
        cls.uid, cls.gid = pair(cls.config)

    def test_the_services(self):
        self.assertEqual(sorted(self.services), ["gpu", "init", "nginx", "server-prepare"])

    def test_one_port_on_the_address_of_the_server_behind_tls(self):
        ports = [(name, p) for name, s in self.services.items() for p in s.get("ports", [])]
        self.assertEqual(len(ports), 1)
        name, port = ports[0]
        self.assertEqual((name, port["published"], port["target"]), ("nginx", "23467", 8443))
        self.assertEqual(port["host_ip"], SERVER_ADDRESS)
        self.assertNotEqual(port["host_ip"], "127.0.0.1")
        self.assertTrue(23460 <= int(port["published"]) <= 23479)                    # the block of the project

    def test_the_gpu_has_no_way_out(self):
        gpu = self.services["gpu"]
        self.assertEqual(sorted(gpu["networks"]), ["server"])
        self.assertIs(self.config["networks"]["server"].get("internal"), True)
        self.assertNotIn("ports", gpu)
        self.assertEqual(sorted(self.services["nginx"]["networks"]), ["public", "server"])
        self.assertEqual(gpu["command"][:5], ["serve", "--listen", "0.0.0.0:8000", "--key-file", "/run/mdf/server/key"])

    def test_the_keys_are_private_files_never_an_environment(self):
        users_hold(self, self.services, self.uid, self.gid)
        self.assertNotIn("environment", self.services["init"])            # MFL060: no other `uid_map` for `init`
        for name, s in self.services.items():
            with self.subTest(service=name):
                self.assertNotIn("env_file", s)
                for variable in s.get("environment") or {}:
                    self.assertIsNone(KEY_NAME.search(variable), variable)
                self.assertEqual(s.get("cap_add", []), ["CHOWN"] if name == "init" else [])
                self.assertIs(s.get("read_only"), True)
                self.assertEqual(s["memswap_limit"], s["mem_limit"])
        key = [v for v in mounts(self.services["gpu"], "bind") if v["target"] == "/run/mdf/server/key"][0]
        self.assertIs(key.get("read_only"), True)
        tls = [v for v in mounts(self.services["nginx"], "bind") if v["target"] == "/etc/mdf/tls"][0]
        self.assertIs(tls.get("read_only"), True)
        self.assertFalse([v for v in mounts(self.services["nginx"]) if "key" in v["target"]])

    def test_nginx_gets_the_configuration_of_the_checkout(self):
        nginx_conf(self, self.services["nginx"])


class PublicComposeTests(unittest.TestCase):
    """compose.public.yaml is never started: it has to stay a valid shape over compose.yaml, and keep its rules."""

    @classmethod
    def setUpClass(cls):
        cls.config = load("compose-public.json", "-f compose.yaml -f compose.public.yaml")
        cls.services = cls.config["services"]

    def test_the_archive_and_the_state_are_named_volumes(self):
        """MFL053: they are in compose.yaml itself; the public file changes nginx alone."""
        for name in ("api", "worker", "cli", "bench", "drivers"):
            kinds = {v["target"]: (v["type"], v["source"]) for v in mounts(self.services[name]) if v["target"] in ("/data", "/state")}
            self.assertEqual(kinds["/data"], ("volume", "mdf-data"), name)
            if name != "api":
                self.assertEqual(kinds["/state"], ("volume", "mdf-state"), name)
        init = self.services["init"]
        self.assertEqual(sorted(init["command"][2:]), sorted(v["target"] for v in mounts(init, "volume")))
        self.assertEqual(len(init["command"]) - 2, len(self.config["volumes"]))

    def test_the_rules_of_the_local_file_still_hold(self):
        ports = [(name, port) for name, s in self.services.items() for port in s.get("ports", [])]
        self.assertEqual([(name, port["host_ip"]) for name, port in ports], [("nginx", "127.0.0.1")])
        for name, s in self.services.items():
            self.assertNotIn("env_file", s)
            self.assertEqual(s.get("cap_drop"), ["ALL"])
        nginx = {v["target"]: v["source"] for v in mounts(self.services["nginx"], "bind")}
        self.assertTrue(nginx["/etc/nginx/templates/default.conf.template"].endswith("/docker/nginx/public.conf.template"))

    def test_nothing_starts_it(self):
        for name in ("Makefile", "scripts/prepare-toolchain.sh", "scripts/env-preflight.sh"):
            text = (ROOT / name).read_text()
            self.assertNotIn("compose.public.yaml", text, name)
        self.assertEqual(len(re.findall(r"compose\.public\.yaml", (ROOT / "scripts/check.sh").read_text())), 1)   # `config` only


class AdminComposeTests(unittest.TestCase):
    """MFL053: the services of the profile `admin` (`make backup`, `make restore`, `make backup-folders`, `make
    config-put`, `make config-get`, what `make clean-archive` reads), as text of compose.yaml: scripts/check.sh saves
    the configuration of the profile `tools`, which does not hold them. One base without network, key, socket,
    setting or volume; each of the other three mounts what its name says, and only that (P5, step 1b: `compose run
    -v NAME:PATH` would not give the name of the project to the volume, so the mounts are services)."""

    @classmethod
    def setUpClass(cls):
        text = (ROOT / "compose.yaml").read_text()
        cls.blocks = {}
        for name in ("admin", "admin-data", "admin-state", "admin-archive", "admin-mounts"):
            found = re.search(r"(?m)^  %s:.*\n((?:(?:    .*)?\n)+)" % re.escape(name), text)
            assert found, name
            cls.blocks[name] = found.group(1).rstrip("\n") + "\n"
        cls.text = text

    def test_one_base_without_network_key_socket_or_setting(self):
        base = self.blocks["admin"]
        self.assertRegex(self.text, r"(?m)^  admin: &admin$")
        lines = [line.strip() for line in base.splitlines() if line.strip()]
        self.assertEqual(lines, ["<<: *engine", "profiles: [admin]", "network_mode: none",
                                 "mem_limit: ${MDF_COMPOSE_CLI_MEMORY:-4g}", "memswap_limit: ${MDF_COMPOSE_CLI_MEMORY:-4g}",
                                 "pids_limit: 64", 'restart: "no"', "environment:", "HOME: /tmp", "tmpfs: [*tmp]",
                                 'command: ["mdf", "--help"]'])

    def test_each_mounts_what_its_name_says(self):
        def lines(name):
            return [line.strip() for line in self.blocks[name].splitlines() if line.strip()]
        self.assertEqual(lines("admin-data"), ["<<: *admin", "volumes:", "- type: volume", "source: mdf-data",
                                               "target: /data", "read_only: true"])
        self.assertEqual(lines("admin-state"), ["<<: *admin", "volumes:", "- type: volume", "source: mdf-state",
                                                "target: /state", "read_only: true"])
        self.assertEqual(lines("admin-archive"), ["<<: *admin", "volumes:", "- *data", "- *state"])
        # MFL067 B: the two mount points of the ledger folder, as the pair of the services (`*admin`), private
        self.assertEqual(lines("admin-mounts"), ["<<: *admin", 'command: ["sh", "-c", "umask 077 && mkdir -p '
                                                 '/state/gpu-ledger /state/bench/runs"]', "volumes:", "- *state"])
        for name, block in self.blocks.items():
            for word in ("docker.sock", "env_file", "env-file", "networks", "group_add", "cap_add", "MDF_", "ports"):
                self.assertNotIn(word, block.replace("MDF_COMPOSE_CLI_MEMORY", ""), (name, word))

    def test_the_anchors_they_take_hold_no_volume_and_no_network(self):
        """`*engine` and `*service` give the image, the user and the rules of every service: nothing to mount."""
        for anchor in ("x-service: &service", "x-engine: &engine"):
            found = re.search(r"(?m)^%s\n((?:    .*\n|  .*\n)+)" % re.escape(anchor), self.text)
            self.assertIsNotNone(found, anchor)
            for word in ("volumes", "networks", "environment", "env_file", "group_add", "cap_add"):
                self.assertNotRegex(found.group(1), r"(?m)^  %s:" % word, (anchor, word))
        volumes = re.search(r"(?m)^volumes:\n((?:  .*\n)+)", self.text).group(1)
        self.assertRegex(volumes, r"(?m)^  mdf-data:$")
        self.assertRegex(volumes, r"(?m)^  mdf-state:$")


class TemplateTests(unittest.TestCase):
    def test_the_configuration_of_nginx_as_the_image_with_its_user(self):
        """MFL060 (plan r2 §4.3): the main configuration of the image, with `user root root;` alone in place of its
        user: as UID 0 of a rootless daemon, without capabilities, nginx changes to no other user; as the user of the
        host on a normal daemon, the directive is ignored."""
        text = (ROOT / "docker/nginx/nginx.conf").read_text()
        lines = [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]
        self.assertEqual([line for line in lines if line.startswith("user ")], ["user root root;"])
        for line in ("worker_processes auto;", "pid /run/nginx.pid;", "include /etc/nginx/mime.types;",
                     "include /etc/nginx/conf.d/*.conf;"):
            self.assertIn(line, lines)
        self.assertNotIn("listen", text)                                   # the servers are in the templates

    def test_the_files_of_compose_without_an_environment_for_init_and_the_user_of_the_faults(self):
        """MFL060 (plan r2 §4.2, §9): the three compose files, as text: `init` has no `environment` nor `env_file`;
        the service `no-group` of the suite is MDF_COMPOSE_FAULT_USER, which `docker_identity` exports."""
        for name in ("compose.yaml", "compose.server.yaml", "docker/dev/compose.yaml"):
            with self.subTest(file=name):
                text = (ROOT / name).read_text()
                init = re.search(r"(?m)^  init:\n((?:(?:    .*)?\n)+)", text)
                if init is None:
                    continue
                self.assertNotRegex(init.group(1), r"(?m)^    (environment|env_file):")
        dev = (ROOT / "docker/dev/compose.yaml").read_text()
        group = re.search(r"(?m)^  no-group:\n((?:(?:    .*)?\n)+)", dev).group(1)
        self.assertRegex(group, r'(?m)^    user: "\$\{MDF_COMPOSE_FAULT_USER:\?[^}]*\}"$')

    def test_the_door_answers_to_the_loopback_names_and_closes_the_others(self):
        text = (ROOT / "docker/nginx/local.conf.template").read_text()
        self.assertIn("server_name 127.0.0.1 localhost;", text)
        self.assertRegex(text, r"listen 8080 default_server;\s+server_name _;\s+return 444;")
        self.assertIn("proxy_pass http://unix:/run/mdf/api/api.sock:;", text)
        self.assertIn("proxy_set_header Host $http_host;", text)              # the API checks Host, Origin and CSRF itself
        self.assertIn("client_max_body_size ${MDF_BODY_MIB}m;", text)
        for line in ("proxy_request_buffering off;", "proxy_buffering off;"):
            self.assertIn(line, text)
        self.assertNotRegex(text, r"listen\s+(?!8080)")
        # the only names the image substitutes are the ones of the service (NGINX_ENVSUBST_FILTER ^MDF_)
        self.assertEqual(set(re.findall(r"\$\{(\w+)\}", text)), {"MDF_BODY_MIB"})


if __name__ == "__main__":
    unittest.main()
