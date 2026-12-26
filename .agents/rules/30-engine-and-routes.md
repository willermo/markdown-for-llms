---
trigger: model_decision
description: Read before planning, changing or reviewing the engine, the API, the worker, the GPU code or the web UI, a conversion route, a provider, a key, a setting or .env.example, and before reusing old code, results or environments.
---

# Stack, engine, routes, keys and accepted debt

Completes "Project-specific rules" of `AGENTS.md`, whose sentences apply too. A title between quotes below is a section of `AGENTS.md`.

## Stack

Declared stack: Python 3.12 managed with `uv`; FastAPI with uvicorn; SQLite and the local filesystem, with plain SQL migrations and their down migrations in `markdown_for_llms/migrations/`; pytest; a static web UI in `markdown_for_llms/web/`, without a frontend framework; nginx in a container in front of the API; Docker Compose. Against the maintainer's reference stack for new projects, kept because the project predates it: SQLite is the alternative that stack gives for a project that does not need PostgreSQL (a single-user local product whose archive lives on the local filesystem); plain SQL migrations instead of SQLAlchemy with Alembic; no frontend framework until the rebuild of the web UI decides one.

## Architecture

- Architecture: FastAPI, a separate worker for long conversions, SQLite and the local filesystem. Web UI, API and CLI share the same application services; do not duplicate logic in the UI or in endpoints. The API process does not import the ML engine. The conversion engine (`markdown_for_llms/engine/`) is one library: the CLI, the worker and the bench (`mdf bench run`) convert with it, and the bench also uses its toolchain and its closed codes; it recognizes the format by extension and signature, chooses the route and writes the output contract (`document.md`, `assets/`, `engine.json`); the API process imports only its format, route and code tables and its progress stages and the tables of the GPU and conversion presets, which need the standard library alone.
- Before changing the architecture of `markdown_for_llms/`, read the direction stated by the run prompt and the knowledge base notes it references; during the transition the ADR index and the public roadmap describe the product before the realignment. Distinguish what is proven, what works with unverified quality and what is only planned, and never present planned work as available.
- Avoid global regex substitutions that alter code, LaTeX or links: operate on typed blocks and check the actual content of the outputs.
- For UI changes, test in a browser including refresh, a failed job and persistence. When a change affects configuration, update `.env.example`; during the transition the reference docs and the roadmap status are not updated (see "Transition until the new initial commit").

## Routes, providers and keys

- Conversion and AI review have separate providers and configuration. Local mode never sends documents to remote services through implicit fallbacks: Datalab is used only when the user chooses it for a document and confirms the transit, under a spending cap per conversion (`--datalab-cap-usd` for `mdf convert`, `MDF_DATALAB_CAP_USD` in the service). Its key `DATALAB_API_KEY` is never a setting and never in the environment of a container: `mdf convert` and the worker read it by name from the `.env` mounted read-only in their container (a regular file of the user with mode 0600), reading the mounted file again at each use; a container keeps the file it started with: a file left without a name on the host (an editor that saves a new file in its place, `rm`) is refused from then on, a replacement always needs `make restart`, and an old file that a backup still names can still be read until the restart; `make` and `mdf` refuse a `.env` that is a link, of another owner or not a regular file before they mount it. A non-loopback inference server (the user's own GPU, RunPod or Modal) receives the page images only on the `marker-server` route, chosen by the user, after the confirmed transit, under a spending cap and a ledger for rented endpoints; its keys (`RUNPOD_API_KEY`, the Modal proxy token, a server key) are read by name from the same file and never passed in the environment of a child; the token of the Modal SDK (`MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`) reaches the Modal CLI only through a private file named by `MODAL_CONFIG_PATH`, one per process of the CLI. A key file that is not safe leaves the worker running and makes the routes that need a key unavailable (`datalab_key_unsafe`, `server_key_unsafe`); nginx and the API never see the file. The product takes the route only on a GPU preset of the instance (`route_not_in_product` otherwise); a preset whose server is on this machine asks for no transit.
- Datalab, only when the user chooses it, is called over HTTPS from the worker, `mdf convert` or `mdf bench run`.
- Configuration is typed (`MDF_` prefix), documented in `.env.example` and recorded per run. Never store secrets in logs or snapshots.

## Legacy, priorities and accepted debt

- The legacy script pipeline (root modules, the `markdown-*` entry points, the legacy Marker server with its Docker and Compose files, and its packaging and Docker test suites) was removed by the maintainer's decision of 2026-11-12, without compatibility. Do not reintroduce it: useful functions (for example chunking) come back later inside the product, by an explicit decision.

The maintainer's decision of 2026-10-16, whose direction the decisions of 2026-11-12 to 2026-11-15 supersede (see "Transition until the new initial commit"): move towards a usable converter and Web UI through the roadmap increments, with uncertified quality and explicit limits. The a002/a003 reader and comparator, the parser/trace work and advanced validation are recognized technical debt (`documentation/development/technical-debt.md`, `documentation/benchmarks/a002-residual-debt.md`, ADR 0008); they are not prerequisites of the experimental product, and the a002 benchmark code was removed in 2026-11.

- Do not restart the parser/trace cycle automatically and do not link the experimental Pandoc fork as an implicit dependency.
- Do not turn old `NO_GO` results into `GO`, and do not invent retroactive reviews.
- Keep the operational checks on files, paths, errors and storage.
- Check resource availability before reusing old environments or snapshots: the cleanup of 2026-10-17 removed part of the historical evidence and environments, and an old hash does not make deleted evidence available.
