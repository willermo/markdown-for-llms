---
trigger: model_decision
description: Read before planning, changing or reviewing a Dockerfile, the toolchain image, its lock or toolchain.json, the Debian snapshot, the base image or the builder.
---

# Images, toolchain and Debian snapshot

Completes "Dependencies and versions" of `AGENTS.md`, whose sentences apply too. A title between quotes below is a section of `AGENTS.md`.

The alternative named below is the one of that section: packages from `snapshot.debian.org` at a fixed date. The dates of the snapshot and of the next move are written only there, because a test reads them.

- Images are built locally with the capped builder of `engine/data/toolchain.json` from pinned inputs (`uv.lock`, `pixi.lock`, digests and checksums); no image is published.
- The capped builder belongs to the Docker context: `mdf-bench-toolchain` for `default`, `mdf-bench-toolchain-<context>` for the others; a builder on another daemon, or without its caps, stops the build.
- This project takes that alternative, because the toolchain image is identified by the hash of its content, Debian package versions included (`content_sha256` in `markdown_for_llms/engine/data/toolchain.json`), and the bench reference set rests on it.
- The base is never newer than the snapshot, and `apt` does not upgrade the packages of the base unless a dependency asks for it: the two move together, and a move holds only if the base already carries the fixes of the snapshot for its packages.
- A move rebuilds the toolchain and opens a new baseline (`versions` in the notes of `toolchain.json`), and reviews every installed package: the lists, their dependencies and the packages of the base image.
- By a convention of this project, until the first release a move is a commit of its own, `fix(images): …`; afterwards it is a patch version.
