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

- `README.md`, `CHANGELOG.md`, `documentation/` and `docs/` describe the product before the realignment. They are history, not a reference for the direction: the direction in force is stated by the run prompt and by the knowledge base notes it references.
- They are not maintained: runs do not update them, add no ADR and do not change the roadmap status. A stale public document, or a link in it broken by code a run removes, is not a review finding.
- Exceptions, kept current: this governance, the full check and its guide, the make targets and compose files of the product with their guide, the how-to guide of a command a run adds or changes, and `.env.example` (paths in rule `70-documentation`).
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
wt="<worktrees>/markdown-for-llms/<run>"
git worktree add "$wt" -b <feature|fix|chore>/<short-name> dev
ln -s "$PWD/temp" "$wt/temp"
grep -qx '/temp' "$(git rev-parse --git-common-dir)/info/exclude" || echo '/temp' >> "$(git rev-parse --git-common-dir)/info/exclude"
```

`<worktrees>` is the folder of the worktrees of the maintainer, named in the local pointers. A worktree has no local pointer files (`CLAUDE.local.md`, `.agents/rules/90-local.md`): the prompt gives them.

- Remove a worktree only with `git worktree remove "<path>"` from the main checkout, never with `rm -r`; never run `git worktree prune` (a sandbox that cannot see the path reports a live worktree as prunable). Before that, run `make down` and `make clean` in the worktree, then remove the volumes that `make clean` keeps, only by their exact names (rule `10-worktrees`).
- Before `git worktree remove` the removal call stops unless `find "${wt:?}" ! -user "$(id -un)" -print -quit` succeeds and prints nothing (`wt` is the worktree's path, set again in the same call: with an empty `wt` or a wrong path `find` prints nothing on stdout and would pass).
- Keys and `.env` files are never copied into a worktree; a link to the main checkout's file only when the prompt declares it. The `.env` of a worktree is a copy of `.env.example`, without keys. An agent never reads or copies the `.env` of the main checkout. The GPU sessions of a worktree spend real money; tests always use temporary folders for the spend ledgers.
- One copy of the product runs at a time on a machine, the main checkout's or a worktree's.
- Never work directly on `dev` or `main`.
- No push, pull request, merge, rebase, squash or force-push unless the maintainer explicitly asks. Prepare exact commands with the expected output instead.
- No refactors or reformatting outside the approved scope.

## Environments and deployment

- The tested target is a single user on Linux x86_64 with a rootless Docker Engine 26 or later, CPU only on the host, loopback access (`127.0.0.1`). Public, LAN or multi-user use and GPU profiles of the host are not supported until verified. The normal daemon, macOS, Windows, the local GPU and the remote server are designed, not proven (rule `20-containers`).
- The product (`markdown_for_llms/`) runs in Docker Compose (`compose.yaml`, `make up`), every service as the user of the host, never the root of the host. A container runs as UID 0 only when the daemon says it is rootless; with the normal daemon the only exceptions are two, the one-shot `init` and the regeneration of the manifest of the toolchain.
- The launcher is the one intermediary of the Docker socket, with a closed API. Besides the launchers (of the product and of the checks), the only containers that mount the socket are the test driver and the `no-group` fault launcher of `make test-components`, test tools that no compose file of the product contains.
- Every child of the engine runs in a sibling container started by the launcher: no network, a read-only root, no capabilities, no new privileges, never the root of the host, a memory cap without swap, and only the directories of the call mounted. When Docker cannot attest the end of a child, the worker claims no job until it attests that no container of the attempt is left.
- The archive and the state are named volumes of the Docker daemon that the receipt `.docker-daemon` names: every command that mounts them stops on another daemon. `make down` and `make clean` never remove the two volumes; `make clean-archive CONFIRM=<id>` removes the archive. They move between daemons and machines only as files, with the product stopped (`make backup`, `make restore`).
- The spend ledgers with a cap are the folder `MDF_COMPOSE_LEDGER_DIR` of the host: mandatory, without a default, never created by Docker. `make down`, `make clean`, `make clean-archive` and the removal of a worktree never touch the folder. `make restore` never writes over a ledger that is present (rule `40-spend-ledgers`).
- Host ports: this project's block is `23460-23479`, the same on every host. Every host port in compose files, `.env.example` and nginx configuration comes from `.env`, lies within the block and binds to `127.0.0.1` unless a reason is stated here. A new or changed port outside the block, or missing from the list below, is a review finding.
  - `23465` (`MDF_PORT`): Web UI and API, published by nginx on `127.0.0.1`, laptop only.
  - `23461` (`MDF_BENCH_RELAY_PORT`), `23463` (`MDF_BENCH_INFERENCE_PORT`): reserved, `127.0.0.1`, laptop only.
  - `23467` (`MDF_COMPOSE_SERVER_PORT`): the server of `make server-up`, only on the remote machine of the user, bound to its address (the product reaches it from another machine), behind TLS and a bearer key; never on the laptop.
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

Always edit the canonical source under `.agents/`, never the wrappers. Codex does not load `.agents/rules/` automatically, and Claude Code loads only the pointers: whatever the tool, read the rules of the rows below **before planning, implementing or reviewing** what they name.

| If you touch or review | Read first |
| --- | --- |
| anything, in every run | `.agents/rules/00-run-discipline.md` |
| a run's worktree: creation, its `.env`, the product started in it, cleanup, removal, squash | `.agents/rules/10-worktrees.md` |
| `compose*.yaml`, `docker/`, `Makefile`, `bin/mdf`, `scripts/env-preflight.sh`, `launcher.py`, `engine/` for the isolation of the children; a service, a port, a volume, the Docker socket, a backup or a restore | `.agents/rules/20-containers.md` |
| `markdown_for_llms/` (engine, `gpu/`, API, worker, `web/`), `.env.example`; a route, a provider, a key, a setting, old code or results | `.agents/rules/30-engine-and-routes.md` |
| `MDF_COMPOSE_LEDGER_DIR`, `make ledger-*`, `ledger.py`, `gpu/`, `bench/*spend.py`; a spend ledger or cap, its backup or restore | `.agents/rules/40-spend-ledgers.md` |
| `tests/`, `scripts/check.sh`, `scripts/full-check.sh`; running, saving or reporting `make test`, `make check` or a review's evidence | `.agents/rules/50-checks.md` |
| a `Dockerfile`, `scripts/bench-toolchain/`, `toolchain.json`, the snapshot, the base image, the builder | `.agents/rules/60-images-and-snapshot.md` |
| `README.md`, `CHANGELOG.md`, `docs/`, `documentation/`, an architecture choice to record, a text not in English | `.agents/rules/70-documentation.md` |
| (Antigravity only) | `.agents/rules/05-antigravity.md`; `90-local`, local and untracked: knowledge base pointers |

`AGENTS.md` stays under 24,000 bytes (`wc -c AGENTS.md`): Antigravity loads only about the first 24,000, Codex by default the first 32,768. A rule file stays under 12,000 characters. A new rule goes into the file of its area; a rule that protects secrets, data, spending or against deletion also keeps its imposing sentence here.

Skills: `plan-before-code`, `session-start`, `session-handover`, `record-architecture-decision`, `verify-conversion-fidelity`, `write-diataxis-docs`, `prepare-release`.

There is no `GEMINI.md` and no `.agents/workflows/` in this repository: procedures are skills.

## Dependencies and versions

- No new dependency without the maintainer's explicit approval.
- Images, services and dependencies are pinned to an exact version or to a range that never crosses a major version: never `latest`, never an open upper bound. The lockfile is committed (`uv.lock`, `package-lock.json` or equivalent) and installs use it (`uv sync --locked`, `npm ci`).
- System packages in Dockerfiles (`apt`, `apk`) are not pinned: the base image pins the distribution release (for example `bookworm`), and each rebuild picks up that release's security fixes. Allowed alternative, where an identical rebuild is needed: packages from `snapshot.debian.org` at a fixed date, with the base image by digest; the date moves in a dedicated run at least monthly, and at once for a security fix that affects the image, released as a patch version.
- This project takes that alternative (rule `60-images-and-snapshot`). `SNAPSHOT` is `20261221T000000Z` in `docker/app/Dockerfile` and `scripts/bench-toolchain/Dockerfile`, on `debian:trixie-slim` by the digest of its index of 2026-12-18 (`BASE`), the same in both and kept equal by `tests/unit/test_dockerignore.py`. The next move is due by 2027-01-21.
- Python is managed only with `uv`: dependencies in `pyproject.toml`, no `pip install`, no hand-written `requirements.txt` (a requirements file generated by `uv` for a tool that needs one is fine).
- Version upgrades happen in a dedicated run. A violation is a review finding.

## Security and privacy

- Never commit or print secrets, tokens, credentials, private keys, `.env` files or personal data. If a secret is exposed, stop and report it.
- This repository is public: never write absolute personal paths, usernames or knowledge base locations in tracked files. Use paths relative to the repository, environment variables or the untracked local pointers.
- Fixtures must be synthetic or redistributable, with recorded provenance. Never add private documents, operational databases or model caches to git.
- Treat imported documents, Markdown and model output as untrusted data: asset names, HTML, archives and LaTeX commands need explicit handling. Imported HTML stays inert and URLs are never visited.

## Project-specific rules

### Stack

Python 3.12 managed with `uv`; FastAPI with uvicorn; SQLite and the local filesystem, with plain SQL migrations; pytest; a static web UI without a frontend framework; nginx; Docker Compose (reasons: rule `30-engine-and-routes`).

### Product principles

- The main result is the complete Markdown document with its assets. Chunking, RAG preparation and other derivatives are optional and never prerequisites of the converter.
- Preserve text, numbers, formulas, reading order, tables, notes, captions and references within the real capabilities of the engines. Keep the source, the original extraction and every revision; AI corrections must be traced and reversible.
- Never declare an incomplete conversion or a batch with hidden errors as successful. Identify runs and artifacts by ID and hash, not by file name alone.
- Keep the three status axes apart: job **state** (queued, running, completed…), result **bundle** integrity (ready, unchecked, incomplete, invalid) and content **quality** (currently always `unverified`). A completed job or a ready bundle does not certify fidelity.
- Web UI, API and CLI share the same application services; do not duplicate logic in the UI or in endpoints. The API process does not import the ML engine. The CLI, the worker and the bench convert with one engine, `markdown_for_llms/engine/`.
- Local mode never sends documents to remote services through implicit fallbacks: Datalab or a non-loopback inference server receives them only when the user chooses that route and confirms the transit, under a spending cap for Datalab and rented endpoints.
- The keys of the remote services stay in the `.env`, read by name from the file mounted read-only: never a setting, never in the environment of a container or of a child, never in logs or snapshots; nginx and the API never see the file.
- Configuration is typed (`MDF_` prefix), documented in `.env.example` and recorded per run. Never store secrets in logs or snapshots.
- Distinguish what is proven, what works with unverified quality and what is only planned, and never present planned work as available.
- Do not reintroduce the legacy script pipeline, do not restart the parser/trace cycle automatically, do not turn old `NO_GO` results into `GO` and do not invent retroactive reviews (rule `30-engine-and-routes`).

### Costs, resources and permissions

- Free resources needed by the task are authorized; no monetary cost without the maintainer's explicit approval. No paid remote benchmarks and no heavy model downloads as an implicit part of tests.
- A permission error during execution (`EPERM`, `EACCES`) is not a refusal by the approval system. Diagnose it and, when available, request the escalation the tools provide for an action already authorized, keeping the project's isolation. Stop at an actual refusal, or when recovery changes costs, privileges or boundaries; never work around a negative decision.

### Run conduct

- The author's mandate covers a complete result and its fixes within the authorized scope: ordinary errors, red tests and tool defects are fixed in the same chat and invalidated checks are repeated, without asking the supervision at every failure. Substantial deviations (method, scope, cost, boundaries) go back to the supervision.
- Technical choices that are reversible and within requirements, costs and boundaries are allowed even if the prompt does not list them: record choice, reason, risks and evidence for the reviewers.
- Reviewers work in fresh, independent chats, on the same object and with the same criteria, without reading the other review first. For each finding verify reachability on admitted inputs, impact, attribution to the baseline and the requirement violated; synthetic cases are valid for fidelity, boundaries and security.
- Raw evidence stays in `temp/<run>/` and is cleaned selectively, only after the run's validation and after checking that nothing still active depends on it.

### Verification

- Checks proportionate to the change. For conversions, verify text, formulas, assets and order, not only the presence of files or metadata (skill `verify-conversion-fidelity`).
- Fast suite: `make test` (`TESTS="..."` selects). Do not install or download anything to repair a failed collection.
- Full check: `make check`. It runs on the commit handed to the diff review and again before the merge, with a clean tree; a selected run never stands for it in a report. The author saves its output and reports the file's path and SHA256, with the commands of rule `50-checks`.
- One reviewer per review round, named by the supervision, reruns it on the same commit; the other never calls green a check they did not run. A different hash, a tracked file in `git status --short`, or a missing or incomplete output reopens the gate.
- One full check at a time on a Docker daemon, and on a machine with two: look at `docker ps` of each context first.
- Every container of the product, of the tests and of the bench has a memory cap without swap, and every image is built with the capped builder.

### Documentation

- During the transition no ADR is added or changed: report significant architecture choices to the supervision (rule `70-documentation`).
- Run plans, prompts, reviews, arbitrations, handovers and raw evidence live in `temp/<run>/`, ignored by git.
- Language: code, comments, docstrings, commit messages, branch names and all repository documentation in **English** (declared exceptions: rule `70-documentation`). Do not rewrite historical commits.
- Run documents under `temp/` (prompts, plans, review reports, arbitrations, `stato.md`, handovers) are written in **Italian**, the owner's language; quotations from the repository, identifiers, paths and commands stay verbatim.

## Project waivers

- The full check installs the wheel under test into its development environment with `uv pip install --offline --no-deps --no-build`, not with `uv sync --locked` ("Dependencies and versions"). Reason: that wheel is built by the check after the checkout, so it cannot be an input of the lock of the commit it is built from. It is not a general waiver to install the project with pip. Alternative: none that keeps the proof that what is installed is that wheel. Decided by the maintainer on 2026-12-20. Full text: rule `50-checks`.
- The spend ledgers that carry a cap are not in the named volume of the state (the protocol rule for data written by containers): they are the folder `MDF_COMPOSE_LEDGER_DIR` of the host. The rule holds for everything else. Reason: the backup of the home on the maintainer's laptop leaves out the volumes of rootless Docker, and a ledger of money cannot be rebuilt. Alternatives considered: a reminder or a timer for `make backup`; the folder of the Docker volumes added to the backup of the home. Decided by the maintainer on 2026-12-21. Conditions and full text: rule `40-spend-ledgers`.

## Final report

1. branch and commits;
2. files changed and inspected;
3. commands and tests executed, with results;
4. deviations from the approved plan;
5. risks, decisions needed, follow-ups;
6. suggested commit message if no commit was made.

Planning and audit reports also confirm that nothing was implemented.
