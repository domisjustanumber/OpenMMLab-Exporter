# 0038 — `plans/` is a local working folder; D1 to D32 move to the decision log

**Status:** accepted, 2026-10-21 (user); superseded by [29WB](29WB-kit-migration.md), 2026-11-04 (main).

## Decision

- `plans/` is a local working folder. Git ignores it. Do not commit it.
- The two tracked plans (`architecture-migration-PLAN.md`, `RESUME-schema3-PLAN.md`) left git in
  commit `dd46731`. Their last tracked state is in the commit before it.
- The migration decisions D1 to D32 are in [migration-decisions.md](../migration-decisions.md). It is a
  verbatim copy of section 1 of the migration plan. Code, contracts and entries refer to these numbers.
- `nms-tool-PLAN.md` (in-graph NMS variants) moved to `../freemocap/skellytracker/plans/`. It is out
  of scope here. It conflicts with [0008](0008-cut-nms-tail.md) and
  [0016](0016-ingraph-nms-at-runtime-thresholds.md) unless it uses separate identities.
- `CLAUDE.md` only imports `AGENTS.md`. `AGENTS.md` is the single instructions file for coding agents.
  The `.cursor/` and `.opencode/` folders are removed. Their one rule (Playwright screenshots go to
  `temp/playwright/`) is in `AGENTS.md`.

## Reason

Plans are working notes for a session. They go out of date and are not a record. A decision that code
refers to must be in a tracked file, so that a clone can resolve it.

## Not repeated

- Do not link to `plans/` from a tracked file. Link to a decision entry.

_Edited 2026-11-04 (main): link repair._
