---
name: quarkdown
description: "Quarkdown typesetting: author and edit .qd documents that compile to HTML, PDF, slides, or plaintext. Use for typeset output beyond plain Markdown."
version: 1.0.0
triggers: [quarkdown, .qd, qd]
pinned: false
---

# Quarkdown

Quarkdown is a Markdown flavor and typesetting system. It compiles `.qd` source files to HTML, PDF, or plaintext, extending CommonMark/GFM with function calls, variables, layouts, math, custom themes, and document types. Think of it as a more readable LaTeX.

## When to Use

Use this skill when the user wants to write or edit a `.qd` file, or asks for typeset output (PDF, slides, paged article, themed wiki) instead of plain Markdown. Also when they want a polished, shareable version of a plan or report.

Do **not** use it when plain Markdown is the final target (chat, READMEs, GitHub issues).

## Available Tools

This skill is knowledge-only: no Python toolkit is provided. Carry out the workflow below with your existing shell and filesystem tools.

| Purpose | Command |
|---|---|
| Create a new project | `quarkdown create <dir>` (interactive wizard — never scaffold by hand) |
| Locate install dir | `quarkdown doctor get install-dir` |
| Compile / verify | `quarkdown c <main>.qd --strict --out /tmp/quarkdown-verify` |
| PDF export | add `--pdf` to the compile command (slow: headless browser) |
| Live preview | suggest `-p` / `-w` to the user — do not run it yourself |

## Guidelines

1. **Locate** the install dir once:
   ```bash
   QUARKDOWN_INSTALL="$(quarkdown doctor get install-dir)"
   ```
2. **Read** `docs/wiki/_nav.qd` (the wiki index) to find pages by topic, then `docs/wiki/quickstart.qd` if the syntax is unfamiliar.
3. **Read** the specific wiki pages relevant to the task, plus stdlib API pages under `docs/quarkdown-stdlib/` when exact function signatures, parameters, or return types are needed.
4. **Write** the `.qd` file.
5. **Compile to verify**:
   ```bash
   quarkdown c <main>.qd --strict --out /tmp/quarkdown-verify
   ```
   `<main>` is usually `main.qd`, but confirm against the project. `--strict` surfaces errors; `--out /tmp/quarkdown-verify` keeps build artifacts out of the user's project (otherwise output lands in `./quarkdown-output` relative to your CWD).
6. **Report** any compile errors back to the user.

## Project Creation

If the user wants to start a new Quarkdown project, tell them to run `quarkdown create [dir]` themselves. It is an interactive wizard that prompts for values — do not scaffold project files by hand.

## Never Do

- **Never** run live preview (`-p`, `-w`) yourself; it starts a long-running web server. Suggest the command to the user instead.
- **Never** scaffold a new project by hand; `quarkdown create` is interactive.
- Use `--pdf` only when the user explicitly asks for a PDF — it spins up a headless browser and is much slower.
