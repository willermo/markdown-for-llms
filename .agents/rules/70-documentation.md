---
trigger: model_decision
description: Read before writing or changing README, CHANGELOG, docs/ or documentation/, before recording an architecture choice, and before writing or translating a text that is not in English.
---

# Layout and language of the documentation

Completes "Transition until the new initial commit" and "Documentation" of `AGENTS.md`, whose sentences apply too. A title between quotes below is a section of `AGENTS.md`.

- `README.md`, `CHANGELOG.md`, `documentation/` (ADRs, roadmap, technical debt, architecture notes, benchmark conclusions) and `docs/` describe the product before the realignment. They are history, not a reference for the direction: the direction in force is stated by the run prompt and by the knowledge base notes it references.
- Exceptions, kept current because the reviewers need them to run the work: this governance (`AGENTS.md`, `CLAUDE.md`, `.agents/`, `.claude/`), the full check (`make check`, `scripts/full-check.sh`) and its guide (`docs/how-to/uv-environment.md`), the make targets and compose files of the product with their guide (`docs/how-to/run-in-containers.md`), the how-to guide of a command a run adds or changes, and `.env.example` for the `MDF_` settings.
- During the transition the entries below describe the layout of the documentation, not content to maintain (see "Transition until the new initial commit").
- `documentation/`: public project documentation of the product (architecture decision records, roadmap, known limitations and technical debt, architecture notes, benchmark conclusions). No evidence trees, review bundles, test dumps, runtimes or recursive copies of runs. A hash records an identity; it does not make deleted evidence available.
- `docs/`: user and developer documentation of the available behaviour, organized by Diátaxis (skill `write-diataxis-docs`).
- `README.md`: entry point to the product and its guides; run outcomes do not belong there.
- Significant architecture choices: during the transition no ADR is added or changed (skill `record-architecture-decision` suspended); report them to the supervision, which records them in the knowledge base. Superseded ADRs are linked, not rewritten.
- Language: code, comments, docstrings, commit messages, branch names and all repository documentation in **English**. Declared exceptions: test fixtures and corpus data under `tests/fixtures/`; code whose behaviour depends on Italian text; Italian comments, docstrings and messages still present in existing code, translated when that code next changes; ADR 0007, superseded and kept unchanged; the mandatory gate formulas `AUTORIZZATO A IMPLEMENTARE.` and `Questa NON è autorizzazione a implementare.`. Do not rewrite historical commits.
