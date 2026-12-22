# AGENTS.md — markdown-for-llms

Shared instructions for every agent working in this repository, whatever the model (Claude, Sol, Gemini) and tool (Claude Code, Codex, Antigravity in Antigravity IDE or VS Code). Claude Code loads this file through `CLAUDE.md`.

## Roles

- **The maintainer** is the owner and final decision maker. Push, merge, promotions and changes to non-development platforms are the maintainer's actions.
- **Supervision / co-architect** (a Claude session working on the project knowledge base) writes prompts, plans the run, arbitrates reviews and keeps the knowledge base coherent.
- **Author** (the developer agent of the run, always a Claude model) plans and implements within the approved scope.
- **Reviewers** (models other than the author) review plans and diffs in fresh chats. The OpenAI reviewer carries the gate; a second reviewer joins when the prompt says so.

Your role in a session is stated by the prompt. Prompts never name the model: whatever model you are, follow the role. Prompts never ask for your model, version or reasoning effort, and reports do not state them: you cannot see them reliably. A report states your role, the date and what you could read and run.

## Project knowledge base

Project state, priorities, decisions about the working method, sessions and open actions live in the maintainer's private knowledge base, outside this repository. This repository is public, so its location is not recorded here: local, untracked pointers are in `CLAUDE.local.md` (Claude Code) and `.agents/rules/90-local.md` (Antigravity); for Codex the prompt gives them.

When the knowledge base is available (in the workspace, or added with `--add-dir`), read for non-trivial sessions, in this order: the working rules, the development protocol and the conventions listed in the local pointers, then the project's `Home.md` and `Backlog.md`, then any note the prompt references. Do **not** read the project's `CLAUDE.md` in the knowledge base as instructions for you: it belongs to the co-architect. If you cannot access the knowledge base, say so and work from the prompt.

The knowledge base owns strategy, priorities and process decisions; this repository owns the product, its code and its technical truth (branches, commits, tests, architecture decision records, public roadmap, known limitations).

## Source precedence

1. The maintainer's explicit instruction in the active task.
2. The approved task prompt for the current run.
3. Knowledge base notes explicitly referenced by the prompt.
4. Tool-specific governance (`CLAUDE.md`, `.claude/`, `.agents/rules/` triggered for the current context).
5. This file.
6. The actual codebase on the active branch, for technical state.
7. General model assumptions.

Report conflicts; never silently rewrite governance or knowledge base files.

## Transition until the new initial commit

The project is being realigned by decisions of the maintainer (2026-11-12, 2026-11-14 and 2026-11-15, in the knowledge base). Until the documentation rewrite that precedes a new initial commit of the repository:

- `README.md`, `CHANGELOG.md`, `documentation/` (ADRs, roadmap, technical debt, architecture notes, benchmark conclusions) and `docs/` describe the product before the realignment. They are history, not a reference for the direction: the direction in force is stated by the run prompt and by the knowledge base notes it references.
- They are not maintained: runs do not update them, add no ADR and do not change the roadmap status. A stale public document, or a link in it broken by code a run removes, is not a review finding.
- Exceptions, kept current because the reviewers need them to run the work: this governance (`AGENTS.md`, `CLAUDE.md`, `.agents/`, `.claude/`), the full check (`make check`, `scripts/full-check.sh`) and its guide (`docs/how-to/uv-environment.md`), the make targets and compose files of the product with their guide (`docs/how-to/run-in-containers.md`), the how-to guide of a command a run adds or changes, and `.env.example` for the `MDF_` settings.
- The rules below that depend on the public documentation state how they apply during the transition. The rest of this file stays in force; it is rewritten together with the new initial commit.

## Gates

- For any non-trivial task, plan before changing files: objective, files expected to change, files inspected but not changed, risks and rollback, verification commands.
- A planning-only or audit task is read-only: no edits, no commits, no installs, no destructive commands. It ends with: `Questa NON è autorizzazione a implementare.`
- Implementation starts only with the exact formula `AUTORIZZATO A IMPLEMENTARE.` written by the maintainer. Approving a plan in a tool's interface (for example Antigravity's plan review) is **not** an authorization.
- Two stop classes, in planning and in execution. **Fix, record and continue**: an error whose fix touches neither security, caps, limits, scope nor decisions, and is the first one for that cause; record cause, fix and proof in the run's `stato.md` or in the report. **Stop for the maintainer**: a security or privacy risk; caps or limits at risk; a disproved assumption that changes the approved plan or the answers; a new or irreversible decision not covered; a dependency or a cost not authorized; a growing scope; a cause already seen in the run.
- Complete required checks within the run: never call a gate green without the command and its result, never leave checks "queued" or running in the background.
- Sub-agents, background tasks and worktree/branch modes only when declared in the prompt or approved plan.

## Branches, environments and promotion

This project has no `staging` branch: there is no remote environment yet (see "Environments and deployment"). When one exists, the default model with `staging` applies.

| Branch | Meaning | Who updates it |
| --- | --- | --- |
| `main` | releases | the maintainer only, by promotion from `dev` |
| `dev` | local development and integration | merges of feature branches (the maintainer, or a supervised executor) |
| `feature/…`, `fix/…`, `chore/…` | one run, created from `dev` | the author |

Promotion: feature branch -> merge into `dev` (squash; fast-forward for a single commit) -> local verification (the full check on the merged `dev`, before any push) -> fast-forward to `main` when the maintainer decides a release. The roadmap is never an instruction to merge, release or deploy.

A run that commits works in its own worktree; the main checkout stays on `dev`. The prompt declares path and branch. From the up-to-date main checkout:

```bash
git worktree add "<worktrees>/markdown-for-llms/<run>" -b <feature|fix|chore>/<short-name> dev
ln -s "$PWD/temp" "<worktrees>/markdown-for-llms/<run>/temp"
grep -qx '/temp' "$(git rev-parse --git-common-dir)/info/exclude" || echo '/temp' >> "$(git rev-parse --git-common-dir)/info/exclude"
```

`<worktrees>` is the folder of the worktrees of the maintainer, named in the local pointers. `.gitignore` ignores the folder `temp/`, not a link named `temp`: hence the line in the common `info/exclude`. A worktree has no local pointer files (`CLAUDE.local.md`, `.agents/rules/90-local.md`): the prompt gives them.

- Remove a worktree only with `git worktree remove "<path>"` from the main checkout, never with `rm -r`; never run `git worktree prune` (a sandbox that cannot see the path reports a live worktree as prunable). Before that, run `make down` and `make clean` in the worktree, on the Docker context its product ran on, and remove the volumes that `make clean` keeps, by their exact names: the weights, the CPU server, the archive (`make clean-archive CONFIRM=<id>`) and the state (`<worktree>_mdf-state`); `git worktree remove` takes its receipt `.docker-daemon` with the folder, and never the folder of the spend ledgers.
- Keys and `.env` files are never copied into a worktree; a link to the main checkout's file only when the prompt declares it. The `.env` of a worktree is a copy of `.env.example`, without keys; its `MDF_COMPOSE_LEDGER_DIR` is given by the run prompt or written by the maintainer: the real folder, because the GPU sessions of a worktree spend real money. An agent never reads or copies the `.env` of the main checkout. A worktree whose state volume holds spend ledgers stops until they are moved into a folder of its own or its volumes are removed; tests always use temporary folders.
- The product of a worktree is a compose project of its own, named after the worktree's directory, with its own containers, volumes (its archive and its state among them), networks and receipt of its Docker daemon (`.docker-daemon`), which `git worktree add` does not create: its first `make up` asks for `make bind-daemon CONFIRM=new`. It publishes `127.0.0.1:23465`, like the main checkout: one copy of the product runs at a time on a machine, and a second one stops on the busy port.
- Never work directly on `dev` or `main`.
- No push, pull request, merge, rebase, squash or force-push unless the maintainer explicitly asks. Prepare exact commands with the expected output instead.
- No refactors or reformatting outside the approved scope.

## Environments and deployment

- The tested target is a single user on Linux x86_64 with a rootless Docker Engine 26 or later (cgroup v2 with the memory, cpu, io and pids controllers delegated, a local socket), CPU only on the host, loopback access (`127.0.0.1`). The normal daemon is designed and covered by tests with fake daemons, not proven since the rootless change; so are `make server-up` on either daemon and the local GPU on a rootless daemon, which needs the NVIDIA Container Toolkit configured for it by the administrator of the machine (`no-cgroups = true`). macOS and Windows (WSL2) with Docker Desktop, and the arm64 image of the application, are designed but not tested (`docs/how-to/run-in-containers.md`, checklist). Public, LAN or multi-user use and GPU profiles of the host are not supported until verified. The `marker-server` route (engine, `mdf convert`, `mdf bench` and, on the GPU presets of the instance, the product) may send the inference of Surya to an OpenAI-compatible server the user names (the local CPU server, the user's own GPU, a RunPod or Modal endpoint); such a GPU server is an external service of the user, not a supported profile of this host. The local GPU (`make gpu-up`) and the remote server (`make server-up`) are designed and tested with fake servers only.
- The product (`markdown_for_llms/`) runs in Docker Compose (`compose.yaml`, `make up`), every service as the user of the host, never the root of the host: its UID and GID with the normal daemon, UID 0 of the user namespace with a rootless daemon, which is that user on the host. With the normal daemon the only exceptions are two, each for its reason: the one-shot `init` (UID 0 with `CAP_CHOWN` alone, no network), which hands the root of each named volume, created by Docker as root, to that user; and the regeneration of the manifest of the toolchain (UID 0 without capabilities, network or writable volume), because some files of the conda environment are readable by their owner only. nginx has `user root root;`, which it ignores when it does not run as UID 0. The services: nginx in front of the API, the API (no network, a Unix socket), the worker, and the launcher, the one intermediary of the Docker socket: a closed API, with the path of the socket taken from the Docker context in use. The launcher runs as UID 0, and gives UID 0 to a child outside the regeneration of the manifest, only when the daemon says it is rootless (`GET /info`) and its own `uid_map` maps 0 to a user of the host other than root; with a rootless daemon it reaches the socket as its owner, with no extra group. Besides the launchers (of the product and of the checks), the only containers that mount the socket are the test driver and the `no-group` fault launcher of `make test-components`, test tools that no compose file of the product contains. The archive and the state are the named volumes `<project>_mdf-data` and `<project>_mdf-state` of the Docker daemon that the receipt of the checkout names (`.docker-daemon`, mode 0600, ignored by git): every command that mounts them stops on another daemon, and on the daemon of the receipt without them; the first start on a daemon asks for `make bind-daemon CONFIRM=new` once, a wanted change of daemon is `make bind-daemon CONFIRM=<the ID of the old one>`, and a receipt written again is said. The spend ledgers with a cap are the folder `MDF_COMPOSE_LEDGER_DIR` of the host (see "Project waivers"). `make ledger-move` moves them from a state volume of before, with fingerprints, and `make ledger-clean-volume CONFIRM=<fingerprint>` empties that copy afterwards. `make down`, `make clean`, `make clean-archive` and the removal of a worktree never touch the folder. `make backup` reads the ledgers from it; `make restore` writes them only into an absent folder, with `LEDGER=new`. They move between daemons and machines only as files, with the product stopped: `make backup` (a folder of plain files with `SHA256SUMS`) and `make restore`, which writes into empty volumes under a marker and resumes after a stop. These and `make backup-folders`, `make config-put`, `make config-get` run in the one-off services of the profile `admin` (no network, key, socket or setting; each mounts only what it names). `make down` and `make clean` never remove the two volumes; `make clean-archive CONFIRM=<id>` removes the archive. The folders of before (`MDF_COMPOSE_DATA`, `MDF_COMPOSE_STATE`) stop every command but `make down` and `make clean`. The worker, the CLI (`mdf`, a thin command that runs it in a container, `make install-cli`), the tests and the bench convert with the engine `markdown_for_llms/engine/`, whose children (the tools of the native and DjVu routes in the toolchain image; the package audit, the PDF preparation, the raster check, Marker 2.2.0 and the local CPU server in the application image) each run in a sibling container started by the launcher: no network, a read-only root, no capabilities, no new privileges, the user of the services, never the root of the host (with the normal daemon UID 0 without capabilities only to regenerate the manifest of the toolchain, with no writable volume), a memory cap without swap, process and file limits, and only the directories of the call mounted, each one read-only or writable by its role: the request to the launcher names no path. The launcher builds every container itself from a closed request, starts the image it runs from (by ID) or the verified toolchain image, verifies the container after creation and never forwards the Docker API. A supervisor is the first process of every child: it ends the container when its caller stops renewing a lease, at its term or on request, also while the launcher is down, and it reports the peak memory and the CPU time of its own cgroup; a kill for memory is read from Docker. The reason of a kill by the launcher can be lost when the launcher dies between the kill and the removal of the container, and with a long term the last metrics may be missing: an outcome by timeout never attests a final sample. It contains a child that fails, hangs or grows, not arbitrary code running in the child, for which the caps of the container and the launcher remain. The end of a child counts only when Docker attests it: when it cannot (the launcher or the daemon unreachable), the job fails with `isolation_unavailable`, the space commitment of its attempt and the directory of the call are kept, and the worker claims no job until Docker attests that no container of the attempt is left, also after a restart. On the `marker-server` route the Marker child reaches the server only through the relay of the worker on a Unix socket of a volume; it never sees a key. Images are built locally with the capped builder of `engine/data/toolchain.json` from pinned inputs (`uv.lock`, `pixi.lock`, digests and checksums); no image is published. The capped builder belongs to the Docker context: `mdf-bench-toolchain` for `default`, `mdf-bench-toolchain-<context>` for the others; a builder on another daemon, or without its caps, stops the build. Datalab, only when the user chooses it, is called over HTTPS from the worker, `mdf convert` or `mdf bench run`.
- Host ports: this project's block is `23460-23479`, the same on every host of the maintainer's infrastructure, assigned by the infrastructure port registry (see the development protocol, shared infrastructure resources). Today it applies only to the laptop, because the project has no remote environment; the only published port is the one of nginx, on `127.0.0.1`: the API listens on a Unix socket and the worker publishes nothing. Every host port in compose files, `.env.example` and nginx configuration comes from `.env`, lies within the block and binds to `127.0.0.1` unless a reason is stated here; a compose fallback, if any, is a port of the block. A new or changed port outside the block, or missing from the list below, is a review finding.
  - `23465`: Web UI and API of `mdf`, published by nginx on `127.0.0.1:${MDF_PORT}` (`MDF_PORT`, default in `markdown_for_llms/settings.py` and `.env.example`), laptop only; odd port of the pair `23464`/`23465` (odd on the laptop and in staging, even in production, by the rule of the infrastructure port registry). No other container publishes a port. The product of a worktree uses it too: one copy of the product at a time (see "Branches, environments and promotion").
  - `23461`: reserved for a relay towards an inference server (`MDF_BENCH_RELAY_PORT`, default in `markdown_for_llms/bench/settings.py`, commented in `.env.example`), laptop only, `127.0.0.1`; unused since MFL033: the relay listens on a Unix socket.
  - `23463`: reserved for a local inference server on the loopback (`MDF_BENCH_INFERENCE_PORT`, same defaults), laptop only, `127.0.0.1`; a container cannot reach the loopback of the host, so in the containers a `local` endpoint is refused (`server_not_configured`). The local GPU is the `gpu` profile of compose, on a Unix socket.
  - `23467`: the remote inference server of `make server-up` (`MDF_COMPOSE_SERVER_PORT`, `.env.example`), only on the remote machine of the user, bound to its address on the LAN or VPS (not the loopback: the product reaches it from another machine), behind TLS and a bearer key; never on the laptop.
- No public deploy, no weakening of the sandbox isolation, no persistent privilege as a side effect of a run. Deploys and operations on remote machines need an explicit operational scope from the maintainer.

## Protected files

Unless the prompt explicitly authorizes governance work, do not modify `AGENTS.md`, `CLAUDE.md`, `.agents/`, `.claude/` or knowledge base files (except the session-close updates your role requires). Report inconsistencies instead of fixing them.

## Rules and skills: one source, N tools

```text
.agents/rules/<nn>-<topic>.md     canonical topic rules (Antigravity loads them through their trigger frontmatter)
.claude/rules/<nn>-<topic>.md     thin Claude Code pointers to the canonical rule
.agents/skills/<name>/SKILL.md    canonical skills (Antigravity, Codex)
.claude/skills/<name>/SKILL.md    thin Claude Code wrappers pointing to the canonical skill
```

Always edit the canonical source under `.agents/`, never the wrappers. Codex does not load `.agents/rules/` automatically: read the rules listed below when the task touches their area.

Rules: `00-run-discipline` (always), `05-antigravity` (Antigravity only), `90-local` (local and untracked: knowledge base pointers).

Skills: `plan-before-code`, `session-start`, `session-handover`, `record-architecture-decision`, `verify-conversion-fidelity`, `write-diataxis-docs`, `prepare-release`.

There is no `GEMINI.md` and no `.agents/workflows/` in this repository: procedures are skills.

## Dependencies and versions

- No new dependency without the maintainer's explicit approval.
- Images, services and dependencies are pinned to an exact version or to a range that never crosses a major version: never `latest`, never an open upper bound. The lockfile is committed (`uv.lock`, `package-lock.json` or equivalent) and installs use it (`uv sync --locked`, `npm ci`).
- System packages in Dockerfiles (`apt`, `apk`) are not pinned: the base image pins the distribution release (for example `bookworm`), and each rebuild picks up that release's security fixes. Allowed alternative, where an identical rebuild is needed: packages from `snapshot.debian.org` at a fixed date, with the base image by digest; the date moves in a dedicated run at least monthly, and at once for a security fix that affects the image, released as a patch version.
- This project takes that alternative, because the toolchain image is identified by the hash of its content, Debian package versions included (`content_sha256` in `markdown_for_llms/engine/data/toolchain.json`), and the bench reference set rests on it. `SNAPSHOT` is `20261221T000000Z` in `docker/app/Dockerfile` and `scripts/bench-toolchain/Dockerfile`, on `debian:trixie-slim` by the digest of its index of 2026-12-18 (`BASE`), the same in both and kept equal by `tests/unit/test_dockerignore.py`. The base is never newer than the snapshot, and `apt` does not upgrade the packages of the base unless a dependency asks for it: the two move together, and a move holds only if the base already carries the fixes of the snapshot for its packages. The next move is due by 2027-01-21. A move rebuilds the toolchain and opens a new baseline (`versions` in the notes of `toolchain.json`), and reviews every installed package: the lists, their dependencies and the packages of the base image. By a convention of this project, until the first release a move is a commit of its own, `fix(images): …`; afterwards it is a patch version.
- Python is managed only with `uv`: dependencies in `pyproject.toml`, no `pip install`, no hand-written `requirements.txt` (a requirements file generated by `uv` for a tool that needs one is fine).
- Version upgrades happen in a dedicated run. A violation is a review finding.

## Security and privacy

- Never commit or print secrets, tokens, credentials, private keys, `.env` files or personal data. If a secret is exposed, stop and report it.
- This repository is public: never write absolute personal paths, usernames or knowledge base locations in tracked files. Use paths relative to the repository, environment variables or the untracked local pointers.
- Fixtures must be synthetic or redistributable, with recorded provenance. Never add private documents, operational databases or model caches to git.
- Treat imported documents, Markdown and model output as untrusted data: asset names, HTML, archives and LaTeX commands need explicit handling. Imported HTML stays inert and URLs are never visited.

## Project-specific rules

### Stack

Declared stack: Python 3.12 managed with `uv`; FastAPI with uvicorn; SQLite and the local filesystem, with plain SQL migrations and their down migrations in `markdown_for_llms/migrations/`; pytest; a static web UI in `markdown_for_llms/web/`, without a frontend framework; nginx in a container in front of the API; Docker Compose. Against the maintainer's reference stack for new projects, kept because the project predates it: SQLite is the alternative that stack gives for a project that does not need PostgreSQL (a single-user local product whose archive lives on the local filesystem); plain SQL migrations instead of SQLAlchemy with Alembic; no frontend framework until the rebuild of the web UI decides one.

### Product principles

- The main result is the complete Markdown document with its assets. Chunking, RAG preparation and other derivatives are optional and never prerequisites of the converter.
- Preserve text, numbers, formulas, reading order, tables, notes, captions and references within the real capabilities of the engines. Keep the source, the original extraction and every revision; AI corrections must be traced and reversible.
- Avoid global regex substitutions that alter code, LaTeX or links: operate on typed blocks and check the actual content of the outputs.
- Never declare an incomplete conversion or a batch with hidden errors as successful. Identify runs and artifacts by ID and hash, not by file name alone.
- Keep the three status axes apart: job **state** (queued, running, completed…), result **bundle** integrity (ready, unchecked, incomplete, invalid) and content **quality** (currently always `unverified`). A completed job or a ready bundle does not certify fidelity.
- Architecture: FastAPI, a separate worker for long conversions, SQLite and the local filesystem. Web UI, API and CLI share the same application services; do not duplicate logic in the UI or in endpoints. The API process does not import the ML engine. The conversion engine (`markdown_for_llms/engine/`) is one library: the CLI, the worker and the bench (`mdf bench run`) convert with it, and the bench also uses its toolchain and its closed codes; it recognizes the format by extension and signature, chooses the route and writes the output contract (`document.md`, `assets/`, `engine.json`); the API process imports only its format, route and code tables and its progress stages and the tables of the GPU and conversion presets, which need the standard library alone.
- Before changing the architecture of `markdown_for_llms/`, read the direction stated by the run prompt and the knowledge base notes it references; during the transition the ADR index and the public roadmap describe the product before the realignment. Distinguish what is proven, what works with unverified quality and what is only planned, and never present planned work as available.
- Conversion and AI review have separate providers and configuration. Local mode never sends documents to remote services through implicit fallbacks: Datalab is used only when the user chooses it for a document and confirms the transit, under a spending cap per conversion (`--datalab-cap-usd` for `mdf convert`, `MDF_DATALAB_CAP_USD` in the service). Its key `DATALAB_API_KEY` is never a setting and never in the environment of a container: `mdf convert` and the worker read it by name from the `.env` mounted read-only in their container (a regular file of the user with mode 0600), reading the mounted file again at each use; a container keeps the file it started with: a file left without a name on the host (an editor that saves a new file in its place, `rm`) is refused from then on, a replacement always needs `make restart`, and an old file that a backup still names can still be read until the restart; `make` and `mdf` refuse a `.env` that is a link, of another owner or not a regular file before they mount it. A non-loopback inference server (the user's own GPU, RunPod or Modal) receives the page images only on the `marker-server` route, chosen by the user, after the confirmed transit, under a spending cap and a ledger for rented endpoints; its keys (`RUNPOD_API_KEY`, the Modal proxy token, a server key) are read by name from the same file and never passed in the environment of a child; the token of the Modal SDK (`MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`) reaches the Modal CLI only through a private file named by `MODAL_CONFIG_PATH`, one per process of the CLI. A key file that is not safe leaves the worker running and makes the routes that need a key unavailable (`datalab_key_unsafe`, `server_key_unsafe`); nginx and the API never see the file. The product takes the route only on a GPU preset of the instance (`route_not_in_product` otherwise); a preset whose server is on this machine asks for no transit.
- Configuration is typed (`MDF_` prefix), documented in `.env.example` and recorded per run. Never store secrets in logs or snapshots.
- The legacy script pipeline (root modules, the `markdown-*` entry points, the legacy Marker server with its Docker and Compose files, and its packaging and Docker test suites) was removed by the maintainer's decision of 2026-11-12, without compatibility. Do not reintroduce it: useful functions (for example chunking) come back later inside the product, by an explicit decision.

### Priorities and accepted debt

The maintainer's decision of 2026-10-16, whose direction the decisions of 2026-11-12 to 2026-11-15 supersede (see "Transition until the new initial commit"): move towards a usable converter and Web UI through the roadmap increments, with uncertified quality and explicit limits. The a002/a003 reader and comparator, the parser/trace work and advanced validation are recognized technical debt (`documentation/development/technical-debt.md`, `documentation/benchmarks/a002-residual-debt.md`, ADR 0008); they are not prerequisites of the experimental product, and the a002 benchmark code was removed in 2026-11.

- Do not restart the parser/trace cycle automatically and do not link the experimental Pandoc fork as an implicit dependency.
- Do not turn old `NO_GO` results into `GO`, and do not invent retroactive reviews.
- Keep the operational checks on files, paths, errors and storage.
- Check resource availability before reusing old environments or snapshots: the cleanup of 2026-10-17 removed part of the historical evidence and environments, and an old hash does not make deleted evidence available.

### Costs, resources and permissions

- Free resources needed by the task are authorized; no monetary cost without the maintainer's explicit approval. No paid remote benchmarks and no heavy model downloads as an implicit part of tests.
- A permission error during execution (`EPERM`, `EACCES`) is not a refusal by the approval system. Diagnose it and, when available, request the escalation the tools provide for an action already authorized, keeping the project's isolation. Stop at an actual refusal, or when recovery changes costs, privileges or boundaries; never work around a negative decision.

### Run conduct

- The author's mandate covers a complete result and its fixes within the authorized scope: ordinary errors, red tests and tool defects are fixed in the same chat and invalidated checks are repeated, without asking the supervision at every failure. Substantial deviations (method, scope, cost, boundaries) go back to the supervision.
- Technical choices that are reversible and within requirements, costs and boundaries are allowed even if the prompt does not list them: record choice, reason, risks and evidence for the reviewers.
- Reviewers work in fresh, independent chats, on the same object and with the same criteria, without reading the other review first. For each finding verify reachability on admitted inputs, impact, attribution to the baseline and the requirement violated; synthetic cases are valid for fidelity, boundaries and security.
- Prefer the decisive minimal proof and the diagnosis of a recurring cause to large test matrices or repeated evidence bundles. Do not duplicate archives at every round: raw evidence stays in `temp/<run>/` and is cleaned selectively, only after the run's validation and after checking that nothing still active depends on it.
- For UI changes, test in a browser including refresh, a failed job and persistence. When a change affects configuration, update `.env.example`; during the transition the reference docs and the roadmap status are not updated (see "Transition until the new initial commit").

### Verification

- Run checks proportionate to the change, keeping unit tests, integration tests and real benchmarks separate. For conversions, verify text, formulas, assets and order, not only the presence of files or metadata (skill `verify-conversion-fidelity`).
- The package runs from images built from the checkout: the launcher starts the children from the image it runs from, and a check compares the code of the wheel, of the test environment, of the launcher and of a child, with the build inputs and the dependencies of the engine image (the payload gate), before any suite. The host venv, when present, is for convenience only: it runs no child of the engine. Procedure in `docs/how-to/uv-environment.md`.
- Fast suite, the check of the development cycle: `make test`. It builds the images from the working tree and runs, in a container without network, the installation preflight of the full check (O, P, S, B, the installation of the canonical wheel with a RECORD check, I, F, the payload gate) and then the suite of `tests/` with its receipts, through a launcher of its own. The selected suite is not a full acceptance test, and historical legacy results do not transfer to new code. Do not install or download anything to repair a failed collection.
- Repository hygiene guard: `tests/unit/test_repository_hygiene.py` (no personal home paths in tracked files, local pointer files untracked) runs in the fast suite; for documentation-only changes run it alone with `make test TESTS="--noconftest -p no:cacheprovider tests/unit/test_repository_hygiene.py"`.
- Full check: `make check`. On the host it stops on a dirty tree, clones `HEAD` into a directory of its own under `.cache/full-check/`, writes the compose configuration of every profile to its evidence, builds the images from the clone of `HEAD` with the capped builder, reserves the container of the check by creating it and only then starts a launcher of its own; then `scripts/full-check.sh` runs on the clone in a container without network and with a memory cap (`MDF_COMPOSE_CHECK_MEMORY`, default 12g): the installation preflight (O, P, S, B, the installation of the canonical wheel with a RECORD check, I, F), the payload gate (C), the preconditions X (the toolchain image, through the launcher) and W (the 18 weight files of the Marker route in the models volume, against `markdown_for_llms/engine/data/weights.json`), then the fast suite with the bench JUnit guard (`scripts/bench_junit_guard.py`: at least one bench test and one engine test run, none skipped). Then, as a step of the same gate, it runs `make test-components`: the tests of `tests/container` against real containers, which need a driver with the Docker socket that the container of the check never has; `make check` is green only when both are. No lint. Linux x86_64 only. Its evidence goes to `.cache/full-check/` (ignored by git), in a directory mounted inside the clone, and it exits nonzero when a step or a suite fails.
- The full check runs on the commit handed to the diff review and again before the merge, with a clean tree; a selected run never stands for it in a report. The author saves its output and reports the file's path and SHA256:

  ```bash
  mkdir -p temp/<run>/checks
  f=temp/<run>/checks/full-check-$(git rev-parse --short HEAD).txt
  { git rev-parse HEAD; git status --short; make check; echo "exit $?"; } > "$f" 2>&1
  sha256sum "$f"
  ```

  One reviewer per review round, named by the supervision, reruns it on the same commit and reports the result next to the author's; the other reads the saved output, runs only the tests their findings need and never calls green a check they did not run. A different hash, a tracked file in `git status --short`, or a missing or incomplete output reopens the gate; a fix round repeats this on the new commit.
- One full check at a time on a Docker daemon: its container has a fixed name and is created before anything else of the check starts, so a second `make check` stops there, from any checkout, and removes only what it made. Each check has its own clone, images, launcher and volumes; it does not touch the containers of the product. With two daemons on one machine, one at a time on the machine: look at `docker ps` of each context first.
- Memory caps: every container of the product, of the tests and of the bench has a memory cap without swap, and every image is built with the capped builder. `scripts/run-capped.sh NAME MAX_MEMORY -- COMMAND` stays for long commands on the host (Linux with a systemd user manager).
- For documentation-only changes: local links, consistency of statuses and `git diff --check`. Report what was verified and what remains unverified.

### Documentation

- During the transition the entries below describe the layout of the documentation, not content to maintain (see "Transition until the new initial commit").
- `documentation/`: public project documentation of the product (architecture decision records, roadmap, known limitations and technical debt, architecture notes, benchmark conclusions). No evidence trees, review bundles, test dumps, runtimes or recursive copies of runs. A hash records an identity; it does not make deleted evidence available.
- `docs/`: user and developer documentation of the available behaviour, organized by Diátaxis (skill `write-diataxis-docs`).
- `README.md`: entry point to the product and its guides; run outcomes do not belong there.
- Significant architecture choices: during the transition no ADR is added or changed (skill `record-architecture-decision` suspended); report them to the supervision, which records them in the knowledge base. Superseded ADRs are linked, not rewritten.
- Run plans, prompts, reviews, arbitrations, handovers and raw evidence live in `temp/<run>/`, ignored by git.
- Language: code, comments, docstrings, commit messages, branch names and all repository documentation in **English**. Declared exceptions: test fixtures and corpus data under `tests/fixtures/`; code whose behaviour depends on Italian text; Italian comments, docstrings and messages still present in existing code, including build and configuration files (`MANIFEST.in`, `pyproject.toml`), translated when that code next changes; ADR 0007, superseded and kept unchanged; the mandatory gate formulas `AUTORIZZATO A IMPLEMENTARE.` and `Questa NON è autorizzazione a implementare.`. Do not rewrite historical commits.
- Run documents under `temp/` (prompts, plans, review reports, arbitrations, `stato.md`, handovers) are written in **Italian**, the owner's language; quotations from the repository, identifiers, paths and commands stay verbatim.

## Project waivers

- The full check installs the wheel under test into its development environment with `uv pip install --offline --no-deps --no-build` (`scripts/full-check.sh`; the same step in `docs/how-to/uv-environment.md`), not with `uv sync --locked` ("Dependencies and versions"). Reason: that wheel is built by the check after the checkout (step B) and identified by it, so it cannot be an input of the lock of the commit it is built from. It is not a general waiver to install the project with pip: the dependencies of that environment come from `uv sync --locked`, and the images install the project with `uv sync --locked --no-editable`. Alternative: none that keeps step I intact, which proves that what is installed is that wheel (its URI, its digest and every byte); a targeted variant that accepts an installation from the directory, not editable, with the byte-for-byte comparison kept, was set aside because it changes the provenance invariant of the full check: it would test a build of the tree, no longer the wheel. Decided by the maintainer on 2026-12-20.
- The spend ledgers that carry a cap (`gpu-ledger/` and `bench/runs/`) are not in the named volume of the state: they are a folder of the host, `MDF_COMPOSE_LEDGER_DIR`, bind-mounted on `/state/gpu-ledger` and `/state/bench/runs` of `worker` and `cli` ("Environments and deployment"; the protocol rule that data written by containers live in named volumes). The rule holds for everything else: the archive, the conversions, `config/` and the cache of the bench stay in the volumes. Reason: the backup of the home on the maintainer's laptop leaves out the volumes of rootless Docker, and a ledger of money cannot be rebuilt, so it must be in that backup while the product runs, without manual backups. Conditions, checked by `scripts/env-preflight.sh` before every command that mounts it, and pinned by tests: the variable is mandatory, without a default (a wrong default is an empty ledger, so caps reset); an absolute path without a link, outside every git work tree, whose parents are of root or of the user and not writable by others (save a root folder with the sticky bit); never created by Docker (`create_host_path: false`), only by `make up LEDGER=new`, `make ledger-move` or `make restore BACKUP=... LEDGER=new`, each built aside and published with one rename, its receipt written last; the folder, `bench/` and `bench/runs/` 0700, everything in `gpu-ledger/` 0700/0600, nothing under `bench/runs/` writable by group or others and its `spend.jsonl*` 0600; a command stops while a ledger operation is unfinished, and when the state volume holds ledger files the folder does not account for; on a rootless daemon only services running as UID 0 of the user namespace mount and write it, never the launcher or a child of the engine; `make restore` never writes over a ledger that is present: it stops when the folder lacks or changed a file of the backup. Alternatives considered: a reminder or a timer for `make backup` (a manual backup, or a product stopped by a timer); the folder of the Docker volumes added to the backup of the home (Docker internals, and a hot copy of the database). Decided by the maintainer on 2026-12-21.

## Final report

1. branch and commits;
2. files changed and inspected;
3. commands and tests executed, with results;
4. deviations from the approved plan;
5. risks, decisions needed, follow-ups;
6. suggested commit message if no commit was made.

Planning and audit reports also confirm that nothing was implemented.
