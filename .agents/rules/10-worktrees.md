---
trigger: model_decision
description: Read before creating, using, cleaning or removing a run's worktree, before preparing its .env or starting the product in it, and before a squash.
---

# Run worktrees

Completes "Branches, environments and promotion" of `AGENTS.md`, whose sentences apply too. A title between quotes below is a section of `AGENTS.md`.

- `.gitignore` ignores the folder `temp/`, not a link named `temp`: hence the line in the common `info/exclude`.
- Keys and `.env` files are never copied into a worktree; a link to the main checkout's file only when the prompt declares it. The `.env` of a worktree is a copy of `.env.example`, without keys; its `MDF_COMPOSE_LEDGER_DIR` is given by the run prompt or written by the maintainer: the real folder, because the GPU sessions of a worktree spend real money. An agent never reads or copies the `.env` of the main checkout. A worktree whose state volume holds spend ledgers stops until they are moved into a folder of its own or its volumes are removed; tests always use temporary folders.
- The product of a worktree is a compose project of its own, named after the worktree's directory, with its own containers, volumes (its archive and its state among them), networks and receipt of its Docker daemon (`.docker-daemon`), which `git worktree add` does not create: its first `make up` asks for `make bind-daemon CONFIRM=new`. It publishes `127.0.0.1:23465`, like the main checkout: one copy of the product runs at a time on a machine, and a second one stops on the busy port.
- Remove a worktree only with `git worktree remove "<path>"` from the main checkout, never with `rm -r`; never run `git worktree prune` (a sandbox that cannot see the path reports a live worktree as prunable). Before that, run `make down` and `make clean` in the worktree, on the Docker context its product ran on, and remove the volumes that `make clean` keeps, by their exact names: the weights, the CPU server, the archive (`make clean-archive CONFIRM=<id>`) and the state (`<worktree>_mdf-state`); `git worktree remove` takes its receipt `.docker-daemon` with the folder, and never the folder of the spend ledgers.
- The worktree path may contain a space: scripts and Makefiles quote every path. A script that fails from the worktree is fixed in the repository, never worked around by running it from the main checkout.
- When a squash conflicts only on `CHANGELOG.md` entries, the integrator may resolve it with `git merge-file --union` on the three stages (`:1:`, `:2:`, `:3:`), then checks that no conflict markers remain and that the diff adds only the run's entries.
