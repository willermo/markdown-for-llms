---
trigger: model_decision
description: Read before planning, changing or reviewing a spend ledger or a spending cap, MDF_COMPOSE_LEDGER_DIR, the make ledger-* targets, and a backup or a restore that holds ledgers.
---

# Spend ledgers with a cap

Completes "Environments and deployment" and "Project waivers" of `AGENTS.md`, whose sentences apply too. A title between quotes below is a section of `AGENTS.md`.

- The spend ledgers with a cap are the folder `MDF_COMPOSE_LEDGER_DIR` of the host (see "Project waivers").
- `make ledger-move` moves them from a state volume of before, with fingerprints, and `make ledger-clean-volume CONFIRM=<fingerprint>` empties that copy afterwards.
- `make down`, `make clean`, `make clean-archive` and the removal of a worktree never touch the folder.
- `make backup` reads the ledgers from it; `make restore` writes them only into an absent folder, with `LEDGER=new`.

## The waiver, in full

- The spend ledgers that carry a cap (`gpu-ledger/` and `bench/runs/`) are not in the named volume of the state: they are a folder of the host, `MDF_COMPOSE_LEDGER_DIR`, bind-mounted on `/state/gpu-ledger` and `/state/bench/runs` of `worker` and `cli` ("Environments and deployment"; the protocol rule that data written by containers live in named volumes). The rule holds for everything else: the archive, the conversions, `config/` and the cache of the bench stay in the volumes. Reason: the backup of the home on the maintainer's laptop leaves out the volumes of rootless Docker, and a ledger of money cannot be rebuilt, so it must be in that backup while the product runs, without manual backups. Conditions, checked by `scripts/env-preflight.sh` before every command that mounts it, and pinned by tests: the variable is mandatory, without a default (a wrong default is an empty ledger, so caps reset); an absolute path without a link, outside every git work tree, whose parents are of root or of the user and not writable by others (save a root folder with the sticky bit); never created by Docker (`create_host_path: false`), only by `make up LEDGER=new`, `make ledger-move` or `make restore BACKUP=... LEDGER=new`, each built aside and published with one rename, its receipt written last; the folder, `bench/` and `bench/runs/` 0700, everything in `gpu-ledger/` 0700/0600, nothing under `bench/runs/` writable by group or others and its `spend.jsonl*` 0600; a command stops while a ledger operation is unfinished, and when the state volume holds ledger files the folder does not account for; on a rootless daemon only services running as UID 0 of the user namespace mount and write it, never the launcher or a child of the engine; `make restore` never writes over a ledger that is present: it stops when the folder lacks or changed a file of the backup. Alternatives considered: a reminder or a timer for `make backup` (a manual backup, or a product stopped by a timer); the folder of the Docker volumes added to the backup of the home (Docker internals, and a hot copy of the database). Decided by the maintainer on 2026-12-21.
