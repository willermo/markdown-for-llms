# Run the product in containers

For someone who wants to convert documents on their own computer, from the browser or from a terminal. The whole product runs in containers started by `make`: nothing of it needs a Python, a virtual environment or `systemd` on the host.

**Tested**: one user on Linux x86_64 with a rootless Docker Engine 29, the CPU only, the loopback address. **Expected to work, not proven**: the normal Docker daemon (tested before the rootless change, now with fake daemons), Linux arm64, macOS and Windows through Docker Desktop (on Windows keep the checkout in the filesystem of WSL). On arm64 the tools of the toolchain image run emulated and the local CPU server of the `marker-server` route is not available. **Designed and tested with fake servers only**: your own GPU, on this computer or on another machine ([below](#your-own-gpu-on-this-computer-or-on-another-machine)). Public, LAN and multi-user use are not supported.

## What you need

- `git`, `make` and Docker Engine 26 or newer with the `buildx` and `compose` plugins, with cgroup v2, normal or rootless (a rootless one with the memory, cpu, io and pids controllers delegated to your user, for the caps of the containers), reachable by your user through a local socket;
- about 12 GB of memory for a conversion with Marker (or a lower `MDF_MEMORY_MIB`), and 6-7 GB of disk for the images, the toolchain image and the weights.

## Start it

```bash
git clone <repository> markdown-for-llms && cd markdown-for-llms
cp .env.example .env        # every line is a default: edit only what you need
make up
```

`make up` does, in order, skipping what is already done: the checks of the host and of `.env`, and the Docker daemon of the archive; the images of the product (the first build downloads 2-3 GB); the check that the launcher will reach the Docker socket as your user; the volumes of the archive and of the state; the settings (`.env` validated against the archive); the toolchain image and the 18 weight files of the Marker route (about 111 MB); then the services. It waits for the worker and prints the address, `http://127.0.0.1:23465` by default, with the state of every route. A second `make up` takes some tens of seconds.

The archive (your documents and their conversions) and the state (the spend ledger of the rented GPUs, `config/servers.json`, the runs of the bench) are two named volumes of Docker, `<project>_mdf-data` and `<project>_mdf-state`, where `<project>` is the name of the checkout directory. `make down` and `make clean` never remove them; `make backup` copies them into a folder of plain files ([Back up and restore](#back-up-and-restore)). Two checkouts in two directories share nothing but the images. The name of the directory is the name of the volumes: a checkout moved to a directory of another name finds no volumes, and its next `make up` makes a new, empty archive (it says `new` for each volume). Before such a move run `make backup`, and after it `make restore BACKUP=<folder>`; the volumes of the old name stay until you remove them.

The first `make up` of a checkout on a Docker daemon stops once, before it creates anything:

```text
up: no archive and no receipt of this checkout on the Docker daemon <id> (context <c>). If this is the first start on this machine: make bind-daemon CONFIRM=new, then make up. If the archive is on another daemon: DOCKER_CONTEXT=<its context> make up. To bring a backup here: make restore BACKUP=<folder>.
```

On a first start run `make bind-daemon CONFIRM=new`, then `make up`: it says `archive: volume <project>_mdf-data, new (context <c>, daemon <id>)`, the same for the state, and goes on. `make bind-daemon` writes the receipt of the checkout, `.docker-daemon` (mode 0600, ignored by git, never mounted in a container): the daemon of the two volumes. From then on every command that uses them stops on another daemon, and says how to go on ([Change of Docker daemon](#change-of-docker-daemon)). A new worktree or clone of the repository has no receipt: its first `make up` is a first start too.

That sharing is a limit, for whoever keeps two working copies on one Docker daemon. All of them build and use the same two tags, `mdf-app:engine` and `mdf-app:api`: a `make up` or `make rebuild` in one copy changes the images that `make restart` and `mdf` (`bin/mdf`) use in the other, so the services created again there, and the one-off container of `mdf`, run the code of the other copy. The worker compares its code with that of the launcher at every check of the routes and takes no job while they differ (`isolation_unavailable`, `stale engine image`), but that covers a difference between those two alone: it does not see a `make restart` that created both again from the tag of the other copy, nor an `mdf convert` whose container comes from it. With two copies on one daemon, run `make up` again in the copy you are about to use. `make check`, `make test` and `make test-components` have tags of their own for each invocation and are not concerned.

With a rootless daemon the containers run as UID 0 of your user namespace, which is you on the host: the files of a backup are yours. Images, weights, volumes and the builder of the images (`mdf-bench-toolchain-<context>`, `mdf-bench-toolchain` for the context `default`) belong to each daemon: the first `make up` on the new one builds and downloads them again (2-3 GB). With two daemons on one machine (`docker context ls`), name the one to use: `DOCKER_CONTEXT=rootless make up`.

## The commands

| Command | What it does |
| --- | --- |
| `make up` | checks, builds, prepares and starts; safe to run again |
| `make status` | the services, the state of every route with what is missing, and a service that Docker had to start again |
| `make restart` | creates the services again, after a change of `.env`; builds and downloads nothing |
| `make down` | stops everything; the archive, the state and the weights stay |
| `make logs` | the logs (`SERVICE=worker` for one, `FOLLOW=1` to follow) |
| `make prepare` | the toolchain image and the weights alone (`PREPARE=--no-cache` builds the image again; `CPU_SERVER=1` adds the local CPU server, 1.4 GB, x86_64 only) |
| `make rebuild` | builds the images without the cache of the layers, then `make up` |
| `make install-cli` | puts `mdf` on your PATH (`BIN=DIR`, default `~/.local/bin`) |
| `make bench` | the bench of the local routes (`BENCH="..."` for other arguments; see [the bench guide](bench.md)) |
| `make clean` | removes the containers, the networks and the work volumes; never the archive, the state or the weights |
| `make backup` | copies the archive and the state into a new folder of `MDF_COMPOSE_BACKUP_DIR` (`./backups`), with the product stopped, and prints it ([Back up and restore](#back-up-and-restore)) |
| `make restore BACKUP=<folder>` | brings a backup into the volumes of this checkout, absent or empty, with the product stopped; it resumes one that did not finish |
| `make config-put FILE=<file>`, `make config-get NAME=<name> OUT=<file>` | writes `servers.json` or a CA file `<name>.pem` into `config/` of the state, or copies one into a new file ([The files of config](#the-files-of-config)) |
| `make clean-archive CONFIRM=<id>` | deletes the archive volume, only with the identifier of its archive and the product stopped; the state stays |
| `make bind-daemon CONFIRM=new` | the first start of this checkout on the Docker daemon in use (`CONFIRM=<the ID of the receipt>` to use this daemon from now on, without the data of the other), with the product stopped |
| `make backup-folders STATE=<folder>` | only to move from the folders of before ([Move from the folders data and state](#move-from-the-folders-data-and-state)) |
| `make gpu-prepare`, `make gpu-up`, `make gpu-down` | the local GPU: image and weights once, start, stop ([your own GPU](#your-own-gpu-on-this-computer-or-on-another-machine)) |
| `make server-prepare`, `make server-up`, `make server-down` | on another machine: the remote GPU server, from a checkout there |
| `make check`, `make test`, `make test-components` | the checks of a developer ([the full check](uv-environment.md#run-the-full-check)) |

## The env file and the keys

`.env` is the one file of settings and keys. `make up` gives it mode 0600 and refuses a link, something that is not a regular file, or a file of another user.

- The settings (the `MDF_` lines) are validated by the `config` step and given to the services. A path of a container (`MDF_DATA_ROOT`, `MDF_MODEL_ROOT`, `MDF_SERVERS`, `MDF_GPU_LEDGER_DIR`) is fixed by compose: leave those lines commented, a value stops `make up` with its name.
- `MDF_COMPOSE_DATA` and `MDF_COMPOSE_STATE`, the folders of the archive and of the state before the named volumes, stop every command but `make down` and `make clean`, which say so and go on ([Move from the folders data and state](#move-from-the-folders-data-and-state)).
- The keys are read by name, by the worker and by `mdf` only, each time one is used. No key is in the environment of a container, in `docker inspect`, in a log or in the archive. The API never sees the file.
- **After any change run `make restart`.** A running container keeps the file it was started with. When the file is replaced on the host (the atomic save of an editor, `sed -i`) or removed, the file the container holds has no name left and is refused: the routes with a key become `broken` and `make status` says to run `make restart`. A replacement always needs `make restart`; and if the old file is still named by a backup (a hard link, or a copy made by renaming it), it can still be read until the restart.
- A file with another mode does not stop the worker: the local routes go on and the routes with a key are `broken` (`datalab_key_unsafe`, `server_key_unsafe`) until `make up` gives the file its mode.

### Settings that cannot change

Most settings of the archive and of the engine are part of the **identity** of an archive (`.env.example` lists them). Once an archive exists, `make up` and `make restart` stop when one of them differs, name the ones that changed since the last start, and touch no running service. Put the value back, or keep the archive with `make backup` and start a new one (`make clean-archive CONFIRM=<id>`, then `make up`).

Only the quota `MDF_STORAGE_MIB` can change, with the product stopped. In this order:

1. `make down`. `mdf configure` changes the archive itself, and the archive refuses it while a service holds it open (`Stop API, worker and CLI before changing configuration`).
2. Write the new `MDF_STORAGE_MIB=N` in `.env` and run `make up`. It stops at "settings", starts nothing, and its message gives the command of the next step with the identity of the archive: `mdf configure --expected-config <identity> --storage-mib N`. The identity is the value of `"config"` in `identity.json`, which is in the archive volume, not in a folder of the host.
3. `mdf configure --expected-config <that identity> --storage-mib N`, with the new quota in MiB. It answers with the identity of before, the new one and the settings. `mdf configure` and `mdf downgrade-storage` are the two commands of `mdf` that run without the launcher: they convert nothing. They open the archive with the settings of the last start (`settings.env`, which `make down` keeps), so `.env` may already have the new quota.
4. `make up`. The archive is accepted with its documents; with another value than N it is refused as above.

Two limits. `make clean` removes the settings of the last start: `mdf configure` then refuses and says what to do (put `.env` back as it was, `make up`, `make down`, then the command again). And one change at a time: after `mdf configure`, run `make up` before another change, because until then the settings of the last start are those of the quota of before, which the archive now refuses.

## Keep, remove and look back

- **Retention**: a conversion that has ended and is not pinned is removed, with its source and its result, `MDF_RETENTION_DAYS` days after its end (30 by default; 0 keeps every conversion). `mdf pin RUN` keeps one, `mdf unpin RUN` gives it back to the retention, `mdf delete RUN` removes it now. A removed conversion stays in the history; its source and its result answer `run_removed`.
- **History**: `mdf history` lists the conversions, kept and removed, the newest first (`--state`, `--route`, `--archive kept|expired|deleted`, `--since` and `--until` in ISO 8601, `--limit`), with the bounds of the spend of a GPU session, which are not a bill. The API is `GET /api/v1/history`.
- **Quota of a user**: `MDF_USER_STORAGE_MIB` (0 = the quota of the archive); `mdf quota --storage-mib N` gives one user an exception, `--default` takes it away. An upload over it is refused with `user_quota_exceeded`.
- **A limit of the Web UI of today**: the detail of a conversion that was removed while it was open stays on the page until you choose another conversion or reload the page.

## The state of the routes

`make status`, `mdf routes` and `GET /api/v1/routes` show the same thing, computed by the worker every minute (`mdf routes --refresh` asks for it now):

| State | Meaning |
| --- | --- |
| `available` | the route can convert |
| `disabled` | everything is there and a cap is 0 (for example `MDF_DATALAB_CAP_USD=0`) |
| `not_configured` | something is missing: its name, where to write it and its kind (a key, a setting, an entry of `servers.json`, a command such as `make prepare`), never a value |
| `broken` | a check fails, with its closed code and what to do: the keys file is not safe, the launcher does not answer, the weights differ |

For Datalab, the rented GPUs and the remote GPU server, `transit` says whether a document or its page images would leave the machine. It is a property of the route: the confirmation is asked for each job. The local GPU has no transit and no spend; the remote server has a transit and no spend. `mdf routes --refresh` also reads, through the worker, the state of each rented provider (its workers or containers, from the management API alone, never its service URL) and the balance of RunPod with the key of `.env` (none when that key does not read it; Modal has no balance), and asks `/v1/models` of the GPUs of the user: `live` holds those readings with their time, until the next refresh.

## The command line

```bash
make install-cli
cd ~/Documents/papers
mdf convert paper.pdf --out paper-md
mdf convert --preset local-fast letter.docx --out letter-md
mdf submit --wait paper.pdf        # through the archive, like the browser
mdf routes
```

`mdf` (the file `bin/mdf` of the checkout) runs the CLI in a one-off container, as you, with the current directory mounted at its own path: paths under the current directory work as they are, and the files written there are yours. A path outside it is not visible to the command.

- The product must be running: the engine starts its children only through the launcher. Without it `mdf` answers `{"error": "the product is not running: run make up", "code": "isolation_unavailable"}` with exit 1; nothing is started for you and nothing runs on the host. The two commands that change the archive itself, `mdf configure` and `mdf downgrade-storage`, are the exception: they need the product stopped ([Settings that cannot change](#settings-that-cannot-change)) and convert nothing.
- `mdf --env-file FILE convert ...` reads the keys from another file of yours; the settings stay those of the product.
- `--preset NAME` takes the route and the options of a conversion preset (`mdf presets list`), with only `--lang` and `--confirm-transit` beside it. A preset on a rented GPU needs the session and the ledger of the worker: `mdf convert` refuses it with `preset_needs_archive`, and the command is `mdf submit --preset NAME --wait FILE`.
- The weights of the Marker route are those of the models volume (`/models/marker`) and the local CPU server is the one of its volume (`/cpu-server`): the children of the engine read them from the volumes alone, so `--model-root` with another folder is refused with `invalid_setting`, and another root of the CPU server with `server_not_configured`.
- Exit codes: 0, 1, 2 and 130 as before; 127 when Docker or the checkout is missing. If the checkout is moved or removed, the installed `mdf` says `checkout not found: run make install-cli again`.

## Datalab and the rented GPUs

- **Datalab**: put `DATALAB_API_KEY` in `.env` and a cap above 0 in `MDF_DATALAB_CAP_USD`, then `make restart`. A document leaves the machine only for a job that chose Datalab and confirmed the transit, under that cap.
- **Rented GPUs** (`marker-server` route): enable the presets in `MDF_GPU_PRESETS`, set the caps, copy `servers.example.json` to a file of yours, put your endpoint in it and write it into the state with `make config-put FILE=servers.json` ([The files of config](#the-files-of-config)), and put the keys in `.env`. For Modal the token of the SDK is `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`: the worker gives it to each process of the Modal CLI in a private file of its own, and no `~/.modal.toml` is read. An endpoint of kind `local` (a server on the loopback of the host) is refused from a container with `server_not_configured`.

## The RunPod presets on a global volume

1. **What it is and its status.** The workers of `runpod-serverless-global` run in the data centers of its list (`gpu/data/presets.json`), and the weights of Surya and the compile cache live on a RunPod global volume, `mdf-surya-weights-global`, copied to the disk of each worker before vLLM starts. It is the supported RunPod preset: its measures, from cold starts on 30 November and 1 December 2026, are in `measures` and in the estimate before a conversion; the seconds are provisional. What leaves this machine is what leaves with every rented GPU: the page images, after you confirm the transit. The wider preset, `runpod-serverless-global-wide` (every Secure data center of the pool), is designed and cannot be enabled until a run tries it (`gpu_preset_unverified`).
2. **The permissions of the key.** `RUNPOD_API_KEY` reads and writes the serverless endpoints and the volumes (`volumes:write` creates the global volume), and reads the billing and the catalogue. No other permission is used.
3. **The caps first.** Put `MDF_GPU_CAP_USD_RUNPOD` and `MDF_GPU_SESSION_CAP_USD` in `.env`, above 0, and leave the preset out of `MDF_GPU_PRESETS` for now; then `make up` (or `make restart`). Every paid step below runs in a session under these caps, with its window in the ledger of the instance.
4. **Create the volume and the endpoint.** `make runpod ARGS="create --preset runpod-serverless-global --name mdf-surya-global --dry-run"` shows what would be created; without `--dry-run` it creates the global volume when missing (or reuses it), then the endpoint, disarmed, under a new name `mdf-surya-global-<6 hex digits>` at every creation, and prints the entry for `servers.json` (`make config-put`).
5. **Populate.** `make runpod-session ARGS="run --preset runpod-serverless-global --name <endpoint> --cap-usd 0.60 --allow-download --levers compile-cache-populate -- populate"`: one worker downloads the nine files of the weights to the volume with curl (resuming a file cut short once, then downloading it whole), checks the SHA-256 of each against the manifest `gpu/data/surya-weights.json`, writes the sentinel last, starts vLLM from a copy on its own disk and writes the compile cache to the volume; no document is sent, and the proxy refuses every inference meanwhile. It costs at most the reserve of the window (0.60 $ here; about 15-27 cents expected). If it stops, run it again: what is already right is kept.
6. **Verify.** `make runpod-session ARGS="run --preset runpod-serverless-global --name <endpoint> --cap-usd 0.30 -- verify-volume"`: a new worker, without any download, finds the sentinel, no file outside the manifest, and copies every file with its SHA-256; this step writes the verification the product asks for (in the ledger folder, `volumes/`). Without it a conversion is refused with `gpu_volume_unverified`.
7. **Enable it.** Add the preset to `MDF_GPU_PRESETS`, then `make restart` and `mdf routes`: the route says `available`, or what is missing.
8. **Use it.** Make a conversion preset of your own with it (`mdf presets add …`; those of the instance do not change), then `mdf submit --preset … --confirm-transit --wait FILE`.
9. **When something is wrong.** `gpu_volume_unverified`: run the verification again (step 6), or the populate (step 5) when the worker found the volume incomplete. `worker_outside_data_centers`: a worker was placed outside the data centers admitted at that arm; the session was closed: retry later. A worker outside the list never receives a page: it opens no port and stops. RunPod does not bring the endpoint to zero by itself: if the session cannot close (the client dies) while such a worker is refused, RunPod tries it again with growing delays for up to 7 days, at intervals it does not publish, each try about 33 s of GPU; close the endpoint as below. When a session could not close, it prints the commands of the recovery as `make runpod-session ARGS="disarm --name N"` and `make bench BENCH="spend reconcile …"`.
10. **Delete.** `make runpod ARGS="delete --name <endpoint>"` deletes the endpoint, never the volume. The volume goes only with `make runpod ARGS="delete-volume --preset runpod-serverless-global --confirm mdf-surya-weights-global"`, refused while an endpoint mounts it. **RunPod deletes a global volume 15 days after the balance of the account reaches zero.**
11. **Limits.** Supported on the measures of November and December 2026, a feature in Beta at RunPod; the storage and the requests of a global volume are billed by RunPod as its documentation says (a global volume has no route of its own in the billing of the REST v2).

## Your own GPU: on this computer, or on another machine

**Designed and tested with fake servers only.** Nobody has run these two on a real GPU yet: the front, the relay, the presets, the compose files and the commands are tested with a fake vLLM and synthetic TLS, never with the vLLM image or the weights. Expect to be the first.

Both run Surya on vLLM with the image and the model of the rented presets (`vllm/vllm-openai` pinned by digest, `datalab-to/surya-ocr-2.5` at its pinned revision), behind a small front of the project (`markdown_for_llms/gpu/local_front.py`) that forwards only what Surya asks: the list of the models, the version, the metrics and the completions. They cost nothing: no session, no spend ledger, no cap.

What they need: an NVIDIA card with 24 GB (the arguments of vLLM are those of a 24 GB card), a driver with CUDA 13 or newer, the NVIDIA Container Toolkit (Linux) or the CUDA of WSL2, an amd64 machine; never a Mac. The vLLM image is 10-20 GB, the weights 1.4 GB. With a rootless daemon the NVIDIA Container Toolkit must be configured for it (`no-cgroups = true`, a setting of the whole machine, made by its administrator): designed, not tested.

### The local GPU (`gpu-local`)

The `gpu` profile of `compose.yaml`, next to the product. vLLM runs **without a network**; the front, in the same container, listens on a Unix socket of the volume `mdf-run`, which the worker reaches as it reaches the local CPU server. No port, and the page images never leave this computer.

1. `make up`, then `make gpu-prepare` once (the image and the weights; it stops with the reason when the NVIDIA runtime is not configured for Docker).
2. In `.env`: `MDF_GPU_PRESETS=gpu-local` (with your other presets, comma-separated). No cap is needed.
3. In `servers.json` (`make config-get NAME=servers.json OUT=servers.json` gives you the one in use, `make config-put FILE=servers.json` writes it back), the endpoint of the preset:

   ```json
   "gpu": {"kind": "gpu", "preset": "gpu-local", "socket": "/run/mdf/run/gpu/front.sock"}
   ```

4. `make restart`, then `make gpu-up`. vLLM takes some minutes to start the first time; `make status` shows `marker-server:gpu-local` as `broken` with `make gpu-up` while the front is not there, and `available` once it is. `make gpu-down` stops it.

From the command line: `mdf submit --preset local-gpu --wait FILE`, **without** `--confirm-transit`: nothing leaves the machine, and a confirmation is refused (`route_option_unsupported`). The Web UI of today asks for the confirmation of every GPU preset and sends it: from the browser the preset `local-gpu` is refused with that code until the new UI. Use the command line.

### The remote server (`gpu-remote`)

`compose.server.yaml`, on the machine of the GPU, from a checkout of this repository: vLLM and the front on an internal network with no way out, and nginx with TLS in front, on port 23467 of an address of that machine on your LAN or VPS. Every request needs the key of the server, which the front compares in constant time, except `GET` and `HEAD /health`, which answer without it with the readiness alone (`{"ready": true}` or `{"ready": false}`).

On the machine of the GPU:

1. A private key file and a certificate, for example a self-signed one for the name the product will use (`gpu.lan` here; an IP address goes in `subjectAltName` as `IP:192.168.1.20`):

   ```bash
   mkdir -p state/server/tls && chmod 700 state/server
   (umask 077; openssl rand -hex 32 > state/server/key)
   (umask 077; openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -days 365 -nodes \
      -keyout state/server/tls/server.key -out state/server/tls/server.crt \
      -subj /CN=gpu.lan -addext subjectAltName=DNS:gpu.lan)
   ```

2. In its `.env`: `MDF_COMPOSE_SERVER_ADDRESS=` the address of that machine, an IPv6 one between brackets (`[2001:db8::10]`); never the loopback nor every address, in IPv4 or in IPv6 (`127.0.0.1`, `0.0.0.0`, `[::1]`, `[::]` and their other forms are refused); `MDF_COMPOSE_SERVER_PORT=23467`, `MDF_COMPOSE_SERVER_TLS=./state/server/tls` and `MDF_COMPOSE_SERVER_KEY=./state/server/key` are the defaults.
3. `make server-prepare` once, then `make server-up`; `make server-down` stops it.

On the machine of the product:

1. Copy `server.crt` (the certificate, never `server.key`) to this machine as `gpu-server-ca.pem` and write it into the state with `make config-put FILE=gpu-server-ca.pem`; copy the content of `state/server/key` to `.env` as `GPU_SERVER_KEY=...`.
2. `MDF_GPU_PRESETS=gpu-remote` in `.env`, and the endpoint in `servers.json` (`make config-put FILE=servers.json`):

   ```json
   "remote": {"kind": "user", "preset": "gpu-remote", "url": "https://gpu.lan:23467",
              "ca_file": "/state/config/gpu-server-ca.pem"}
   ```

   `ca_file` pins the authorities the relay trusts for that server, on both of its clients, in place of those of the system; the name in the URL must be a name of the certificate, and a redirect is never followed.
3. `make restart`. The page images leave this computer for your server: the transit is declared and confirmed for every job (`mdf submit --preset remote-gpu --confirm-transit --wait FILE`, or the box of the Web UI). The client does not verify the weights on the remote machine; it checks the version of vLLM and the model at the readiness of every attempt.

## Back up and restore

`make backup`, with the product stopped (`make down` first: it refuses while any container of the project runs, the profiles `tools` and `gpu` and the children of the engine included), writes a new folder under `MDF_COMPOSE_BACKUP_DIR` (`./backups` by default, ignored by git; a folder of yours, mode 0700, made when missing; a link, or a folder of another user or writable by others, is refused) and prints it on its last line: `backup: <folder>`. The folder is named `<date and time, UTC>-<identifier of the archive>`, is written as `<name>.partial` and renamed only when every file is verified: a folder without `.partial` is complete. Inside, plain files of yours (0600, folders 0700):

- `data/`: the database (a consistent copy, checked with `integrity_check`), `identity.json`, the sources, the results and the attempts kept;
- `state/`: `config/`, `gpu-ledger/` whole and `bench/runs/`;
- `manifest.json` (the files with their sizes and SHA-256, what was left out, the archive, and the Docker daemon, context and project it comes from) and `SHA256SUMS`, which `sha256sum -c SHA256SUMS` checks from inside the folder.

Left out: the downloads being prepared, the uploads not finished, the locks and the cache of the bench. Nothing rotates the backups: remove the old ones by hand; your own backup of that folder keeps their history.

`make restore BACKUP=<folder>`, with the product stopped, brings a backup back:

1. it verifies the whole backup first, and stops on any difference without writing anything or making a volume;
2. it shows where the backup comes from (`restore: the backup of the archive <id> from the Docker daemon <d> (context <c>), made <date>`, with `it moves here` when that daemon is not the one in use); this never stops it;
3. the two volumes of this checkout must be absent or empty: a restore never writes over an archive. `init` makes the missing ones (one line each, as at a first start);
4. it writes the state, the files of the archive, its database and its identity, verifies each file again, and writes the receipt of the checkout for the daemon in use. It ends with `state: N files verified and written; data: M files`, or `data: none (a new archive at the first start)` for a backup of the state alone. Then `make up`.

A restore that did not finish (the machine stopped, a disk full) leaves a mark in the archive volume and in the receipt, and every command stops on it with the two ways out: `make restore BACKUP=<the same folder>` resumes it, writing every file again from the backup and verifying it; `make clean-archive CONFIRM=<id>`, with the identifier the message gives, undoes it, and removes only the volumes that restore found empty, never one that held data before it.

To replace an archive with a backup: `make backup` first, then `make clean-archive CONFIRM=<id>` and `docker volume rm <project>_mdf-state` (the state goes only by hand), then `make restore BACKUP=<folder>`.

### Change of Docker daemon

The archive and the state stay on their daemon; a backup moves them, and the receipt follows. From the checkout:

1. On the old daemon: `DOCKER_CONTEXT=<old> make down`, then `DOCKER_CONTEXT=<old> make backup`; it prints the folder.
2. On the new daemon: `DOCKER_CONTEXT=<new> make restore BACKUP=<folder>`. It shows the daemon the backup comes from and writes the receipt for the new one.
3. `DOCKER_CONTEXT=<new> make up`, then `DOCKER_CONTEXT=<new> make status`; `DOCKER_CONTEXT=<new> bin/mdf history` shows the conversions, and `DOCKER_CONTEXT=<new> bin/mdf download <id> --output <file>` downloads the ZIP of one. Every command of this step names the new context: without it a command uses the context selected, which may still be the old one, and stops on the receipt.
4. **Last, on the old daemon**: `DOCKER_CONTEXT=<old> make clean-archive CONFIRM=<identifier of the archive>` and `DOCKER_CONTEXT=<old> docker volume rm <project>_mdf-state`. The backup stays. Until this step the old volumes are still there: if the receipt is lost in the meantime (`git clean -fdX` removes the files git ignores) and a command runs with the old context, the receipt is written again for the old daemon, where the volumes are, and two archives with two spend ledgers would diverge. Do this step as soon as step 3 is verified.

On a daemon that is not the one of the receipt every command stops with the three ways out: run it on the daemon of the receipt (`DOCKER_CONTEXT=<its context>`), move the data as above, or use the daemon in use from now on without them, `make bind-daemon CONFIRM=<the ID of the receipt>` with the product stopped. When the receipt is missing and the two volumes are on the daemon in use, it is written again by itself, and the command says so.

### Move from the folders data and state

Before the named volumes the archive was `./data` and the state `./state` (`MDF_COMPOSE_DATA`, `MDF_COMPOSE_STATE`). Their contents are not opened by this version, and nothing removes them. To bring the state into the new volume (the spend ledger of the rented GPUs and the files of `config/`), with the product stopped:

1. Comment out the lines `MDF_COMPOSE_DATA=` and `MDF_COMPOSE_STATE=` of `.env`, in every form (`export`, spaces around `=`): until then every command but `make down` and `make clean` stops on them.
2. `make backup-folders STATE=./state`: a backup of the state alone, with `config/servers.json`, the `config/*.pem` and `gpu-ledger/` whole; every other entry is left out and listed in its manifest (`docker-daemon`, the copies `*.before-*`, the folders of past runs). It prints the folder.
3. `make restore BACKUP=<that folder>`: the two volumes are made, the state is written and verified, and the archive is left empty (`data: none (a new archive at the first start)`).
4. `make up`: the first start makes a new archive in the empty volume.

The documents of the old archive do not move: keep `./data` as long as you need it, and remove `./data` and `./state` by hand when you no longer do.

### The files of config

The state holds the endpoints of the instance (`config/servers.json`, without secrets) and the CA files of the GPU servers of the user (`config/<name>.pem`). They are written and read from the host with two commands; the workers read them at their start, so `make restart` applies a change:

- `make config-put FILE=<file>`: the file must be named `servers.json` or `<name>.pem` (letters, digits, `.`, `_`, `-`), be a regular file of yours of at most 1 MiB and not a link. A file with a private key is refused, a `.pem` must hold a certificate, and `servers.json` is read by the same reader as the worker's and refused with its reason when that reader would refuse it. It is written whole or not at all, mode 0600, and the command prints only its name and size.
- `make config-get NAME=<name> OUT=<file>`: copies `config/<name>` into a new file of yours (never over an existing one), mode 0600, without printing it.

## How a conversion is isolated

Every child of the engine (a tool of the toolchain image, the Marker process, the local CPU server) is a container without network, with a read-only root, no capability, your user, a memory cap without swap and only the folders of that one call. They are started by the **launcher**, the only process with the Docker socket: it accepts a closed request and builds the container itself. Three things stop a child, each independent of the next: the limits of the kernel; a small supervisor that is PID 1 of the container and ends it at a stop, at a lease that the caller no longer renews, or at its term; and the launcher, which removes from outside what outlived its lease.

Limits you should know:

- The supervisor contains a child that fails, hangs or uses too much; it is not a security boundary against arbitrary code running inside the child. For that the kernel limits and the launcher remain.
- When the launcher is stopped while it is killing a child (between the kill and the removal, which can take long when the removal is slow or fails), the reason of the kill can be lost: the conversion still ends as failed or interrupted, but its code may be less precise.
- With a long term, the last metrics of a child may be missing: an outcome by timeout never certifies a final sample of memory and CPU.
- When the launcher does not answer, the worker stops taking jobs until Docker confirms that the children of the previous conversion are gone (`make status` says so; `make restart` if it lasts).

## When something is wrong

| What you see | What to do |
| --- | --- |
| `make up` stops at "access to Docker as the launcher" | your user does not reach the Docker socket of the context in use (with the normal daemon through the group of that socket, with a rootless daemon as its owner); the message names the socket and the group |
| `make up` stops with "no archive and no receipt of this checkout on the Docker daemon" | a first start on this daemon: `make bind-daemon CONFIRM=new`, then `make up`; if the archive is on another daemon, run there |
| a command stops with "the archive and the state of this checkout are on the Docker daemon …, not on the one in use" | run the command there (`DOCKER_CONTEXT=<its context>`), or move them ([Change of Docker daemon](#change-of-docker-daemon)); the message gives the commands |
| a command stops with "a restore of … is not finished" | `make restore BACKUP=<the same folder>` resumes it; `make clean-archive CONFIRM=<id>` undoes it ([Back up and restore](#back-up-and-restore)) |
| a command stops on `MDF_COMPOSE_DATA` or `MDF_COMPOSE_STATE` | the folders of before: [Move from the folders data and state](#move-from-the-folders-data-and-state) |
| a build stops with "the builder … builds on another daemon, or without its caps" | a builder of that name has a node on another daemon, or other limits: remove it with `docker buildx rm <name>` (never done for you), or name another one with `BUILDER=` |
| `make up` or `make restart` stops at "settings" | the env file is refused: the message names the setting, or says that the archive was created with other settings |
| `make status`: `stale engine image: run make up` | the images were rebuilt while a worker of the old image went on: `make up` |
| `make status`: a service "started again by Docker" | the service leaves with an error and Docker starts it again (it does so for ever): the line shows the last error of its log, `make logs SERVICE=...` the rest |
| a route with a key is `broken` after an edit of `.env` | `make restart` |
| `mdf`: `the product is not running` | `make up` |

## Remove it

`make down` stops the product, the local GPU with it. `make clean` also removes the work volumes. What stays, and how to remove it by hand: the archive (`make clean-archive CONFIRM=<id>`, after `make backup` if you want to keep it) and the state (`docker volume rm <project>_mdf-state`, where `<project>` is the name of the checkout directory), the images (`docker image rm mdf-app:engine mdf-app:api mdf-app:dev`, the toolchain image `mdf-bench-toolchain:<tag>`, and after `make gpu-prepare` the vLLM image `vllm/vllm-openai`), the volumes of the weights and of the CPU server (`docker volume rm <project>_mdf-models <project>_mdf-cpu-server <project>_mdf-vllm-models`), the receipt `.docker-daemon`, the folder of the backups, and the folders `./data` and `./state` of a version before the named volumes.

[Index](../README.md).
