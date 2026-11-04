# 29WB — Migration of the decision log to the skellytracker kit

**Status:** accepted, 2026-11-04 (user).

## Decision

This entry supersedes [ADR-0038](0038-plans-local-only.md) in full. It applies
[ADR-YA3F](YA3F-decision-log-agents-md-and-private-data.md) to this repo.

1. **Move.** The log moved from `notes/decisions/` to `decisions/`, with the entries in
   `decisions/entries/` and the scripts in [`decisions/scripts/`](../scripts/README.md). The index,
   [migration-decisions.md](../migration-decisions.md) and the two RTMO sidecar examples are in
   `decisions/`. The move kept each ID, file name and status. No stub stays at the old path.
   `OLD_LOG_DIRS` of `tools/check_decision_log.py` lists `notes/decisions` for `--new`.
2. **Old references.** A plain-text path `notes/decisions/<file>` in a decided entry stays, and means
   the same file at its new path. Each broken link got a link repair and one `_Edited` line. In a text
   written before 2026-11-04, "AGENTS.md section N" means the old numbering: section 4 is now
   [Dependency rules](../../AGENTS.md#dependency-rules), section 5 is now
   [Contracts](../../AGENTS.md#contracts), section 6 is now
   [Export and accuracy rules](../../AGENTS.md#export-and-accuracy-rules) and, for the push, commit
   and publish rules, [section 6](../../AGENTS.md#6-git-rules), and section 7 is now
   [section 5](../../AGENTS.md#5-decision-log).
3. **IDs.** The entries 0001 to 0060 keep their numbers. A new entry gets a random ID from `--new`.
   `LAST_UNLIMITED_ENTRY` is 60, so the old entries keep their length. The kit entry 0001 has the ID
   YA3F here, because [ADR-0001](0001-coco-scorer-category-mapping.md) exists.
4. **Scripts.** The move changed the folder depth of the scripts. In the migration only, each script
   got the new depth of the repo root (`parents[2]`) and the new log paths. No other line changed. A
   script hash in an entry is the hash of the file at the commit that the entry names. After the
   migration, a script does not change after its entry is decided.
5. **Statuses.** Each Status cell holds one status form. The consolidations
   [ADR-F5VE](F5VE-docker-image.md), [ADR-T05Z](T05Z-person-detectors-and-nms-cut.md),
   [ADR-04Q8](04Q8-accuracy-gates-and-reuse.md), [ADR-TXP5](TXP5-dependencies-and-host-decoder.md),
   [ADR-W9RE](W9RE-fps-and-stage-timings.md), [ADR-5MH4](5MH4-pose-family-contracts.md),
   [ADR-8RJP](8RJP-architecture-and-legacy-cutover.md), [ADR-M4HF](M4HF-cli-and-model-selection.md)
   and [ADR-CT0V](CT0V-detector-output-and-decode.md) repair the partial supersessions. AGENTS.md
   states all rules of 0007, 0010 and 0012, so these entries are absorbed.
6. **D rows.** `migration-decisions.md` is a frozen copy. Do not change a row. Later entries changed
   these rows, and the current rule is in the entry: D6 and D26
   ([ADR-5MH4](5MH4-pose-family-contracts.md), [ADR-0039](0039-keypoint-model-id-format.md),
   [ADR-0050](0050-no-sidecar-while-spec-pending.md), [ADR-0054](0054-rtmpose-halpe26-export-only.md),
   [ADR-0055](0055-dwpose-wholebody133-ubody-export-only.md),
   [ADR-0058](0058-yolox-person-export-only.md)), D9 ([ADR-T05Z](T05Z-person-detectors-and-nms-cut.md),
   [ADR-0060](0060-rtmo-masked-score.md)), D11 ([ADR-04Q8](04Q8-accuracy-gates-and-reuse.md)), D12
   ([ADR-TXP5](TXP5-dependencies-and-host-decoder.md)), D17
   ([ADR-M4HF](M4HF-cli-and-model-selection.md)), D24 ([ADR-F5VE](F5VE-docker-image.md)) and D25 item 3
   ([ADR-0032](0032-rtmw-l-config-pairing-and-backbones.md)). The other rows apply as written.
7. **Rules of 0038 that stay.** `plans/` is a local working folder
   ([section 6](../../AGENTS.md#6-git-rules)). The two tracked plans
   (`architecture-migration-PLAN.md`, `RESUME-schema3-PLAN.md`) left git in commit
   [`dd46731`](https://github.com/domisjustanumber/OpenMMLab-Exporter/commit/dd467316bdf110dc31e8f657e2f065627b5aea8b).
   Their last tracked state is in the commit before it. `nms-tool-PLAN.md` (in-graph NMS variants) is
   in the skellytracker checkout and out of scope here. It conflicts with
   [ADR-T05Z](T05Z-person-detectors-and-nms-cut.md) and
   [ADR-0016](0016-ingraph-nms-at-runtime-thresholds.md) unless it uses separate identities.
   `CLAUDE.md` only imports `AGENTS.md`. The `.cursor/` and `.opencode/` folders stay removed.
8. **Git and tools.** Commit to `main`, one kind of change in each commit. A push needs no approval.
   A force-push needs the approval of the user. No AI attribution
   ([section 6](../../AGENTS.md#6-git-rules)). `pytest` and `pre-commit` 4.7.0 are in the `dev`
   group. `exclude-newer-package` in `pyproject.toml` keeps the new `pre-commit` dependencies at
   releases at least 14 days old. The doc-checks workflow syncs only the `dev` group.
9. **The migration commits.** The five migration commits before the commit that adds this entry cite
   YA3F and 29WB before these files exist, and their subjects have no `(ADR-<ID>)`. Another session
   had started work on them, so they were not rewritten. The commit rules apply from the commit that
   adds this entry.

## Reason

- The user asked to match the process of the skellytracker kit. Its checker reads only
  `<log>/entries/`.
- Partial supersessions made a reader join two or three entries to find a rule.
- An evidence script that does not run at the current commit needs a checkout of an old commit.

## Alternatives rejected

- **Keep the log in `notes/decisions/` with an older checker.** The kit gives each log the folder
  name `decisions/`.
- **New random IDs for the old entries.** Code, contracts and `Readme.md` cite the numbers.
- **The drafts on the branches `decision-log-sync`, `decision-log-consolidation` and
  `private-data`.** They follow an older kit, before 0050 to 0060. Their numbers 0043 to 0049 are not
  used.

## Not repeated

- Do not take the next number for a new entry. Run `--new`.
- Do not put a dated status in `AGENTS.md`. The old section 9 said that PR #1 was open after it was
  merged.
