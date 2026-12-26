---
trigger: always_on
---

# Antigravity-specific rules

These rules apply to the Antigravity agent (Antigravity IDE, VS Code extension, app, `agy`). Other tools ignore this file.

- `AGENTS.md` is the shared governance of this repository: read it as your primary instructions. Your context holds only about its first 24,000 bytes, closed by a `<truncated N bytes>` note: when you see that note, before any other step, planning and reviews included, open `AGENTS.md` with the file tool and read from the last line you can see to the end. The missing part holds binding rules.
- Approving an implementation plan in the Antigravity interface is **not** authorization to implement. Only the exact formula `AUTORIZZATO A IMPLEMENTARE.`, written by the maintainer in the conversation, authorizes implementation.
- Do not spawn sub-agents, background tasks or `branch`/worktree workspace modes unless the prompt or the approved plan declares them.
- Procedures are skills in `.agents/skills/`. There are no workflows in this repository.
- If the session needs a file outside the workspace (for example a knowledge base note not in the workspace), ask the maintainer instead of working around the access policy.
- In a project with several folders, the conversation's default working directory can be a folder other than this repository (for example the knowledge base). The working repository is the worktree declared in the prompt, or else the folder that contains this `AGENTS.md`: run every command, git included, with that folder as the command's working directory, and before the first git command check that `git rev-parse --show-toplevel` returns it. If it returns another folder, stop and say so.
- If the sandboxed terminal cannot see the run's worktree, read its files with the file tool and the diff from the main checkout (`git -C <main checkout> diff dev...<branch>`), and ask the maintainer to leave the sandbox only for commands that must run in the worktree.
