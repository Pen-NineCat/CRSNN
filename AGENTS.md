# Workspace Rules

## Document

- When writing math formulas and operators in markdown file, don't use `` and ``` code blocks; use LaTeX blocks instead.

## Handoff

A handoff describes the code as it stands, not the task retold as stages. Context travels in two things: a stable map of the code, and incremental records of what changed.

### Code state card

Lives in `Docs/Handoff/Current.md`. It is edited in place as work proceeds — never regenerated per phase.

```markdown
## Code State Card
### A. Stable Core (interfaces frozen; confirm before changing)
- path | responsibility | contract signature (params/returns)
### B. Evolving Area (current focus; main changes this task)
- path | what's changing | status
### C. Glue / Coupling Points (implicit cross-module deps; flag prominently)
- shared mutable state: global cfg / seed / cache / hardcoded paths
- implicit call chains: who relies on whose side effects
```

Zone A holds interfaces other code depends on; touching them needs confirmation first. Zone B is where the current task actually works. Zone C holds what no single file reveals — global config, seeds, caches, hardcoded paths, and side effects other modules silently lean on. Read Zone C first: it is what decides whether a change is safe.

Filling it in means scanning `src/` and producing one row per file — path, one-line responsibility, public signatures, call relationships — as a markdown table, with function bodies left out.

### File header anchors

Key files carry a short machine-readable header so that a single `grep ANCHOR` gives the whole picture:

```
# ANCHOR: responsibility | dependent symbols | outputs
# STATUS: stable / evolving | DO-NOT-TOUCH: none / reason
```

### Dependency summary

The card carries one dependency table — who calls whom, where shared state lives — instead of a phase-by-phase narrative. `grep -rn "symbol\|entry" src/` fills it in.

### Changesets

Carry context by what changed, not by which stage:

```markdown
## Changeset: date topic
- Motivation: link to experiment doc section
- Files touched: ...
- Contract impact: none / yes (list)
- Verification: runnable command + result
- Leftovers: → record in Zone B of the state card
```

### Opening a session

Read only `docs/handoff/current.md` and the latest changeset, then grep the key symbols to confirm they still exist. Do not traverse directories or read function bodies until approved; when a detail is genuinely needed, name the files and say why first.

Before editing anything, answer two questions: does this touch Zone A contracts, and does it touch Zone C shared state?

### Before handing off

- [ ] State card Zones A/B/C updated
- [ ] ANCHOR headers added to key files
- [ ] Current changeset written (motivation / touched / contract / verification / leftovers)
- [ ] One runnable command verified
- [ ] Opening instruction prepared for the next session (read card → grep → read on demand)

### What not to do

- Slicing handoff docs into fictitious stage1/2/3.
- Pasting function bodies into context.
- Duplicating experiment-doc content in the handoff card.
- Letting the model traverse the whole directory at the start.
- Recording what was done without recording whether contracts changed and what is left.

Phases are task narrative, not code coordinates. A handoff is the stable/evolving/coupling map plus a dependency graph and changeset increments.

