# SY9S — Bootstrap kit commit and the answers to the kit questions

**Status:** superseded by [G4GM](G4GM-kit-answers-after-v2-landed.md), 2026-12-08 (branch main). Was: accepted, 2026-12-02 (user).

## Decision

1. **Kit commit.** The agent files, the decision log and the doc checks come from the agents and
   ADR kit of freemocap/project, folder `agents-and-adr-process/`, at commit
   `2caee87fc595d122eaaf0c9d91a1cd2f9bbd36fc` (branch `dom/agents-and-adr-kit`). The kit checkout
   is in `../freemocap/project` (`[sync] kit` of `kit.toml`).
2. **Answers to the kit questions.**
   1. The repo is public, or it can become public.
   2. PRs target `main`.
   3. Code, docs and CI go in separate PRs.
   4. There are no normative documents in addition to `AGENTS.md` and the skills.
   5. No sibling repo shares the log rules.
   6. The docs use ASD-STE100 Simplified Technical English.
   7. The agent can push to `origin` without asking each time. A force-push, a PR and each other
      action outside the machine need the approval of the user.
   8. The repo has no product modules. It has the research module `research/` with its own log
      `research/decisions/`, as the kit gives to each repo.
3. **Values.** `AREAS` is "the export code, the sidecar writer, the parity code, the Docker files,
   the CI". `SECRET_SCAN_BRANCHES` is `[main, v2]`. `allowed_emails` is empty. `golden_paths` is
   empty.
4. **Skipped kit units.** The repo has no self-test and no certify contract. It skips the
   other-systems rule: `AGENTS.md#other-systems`, `.pre-commit-config.yaml#other-systems-hook`,
   `tools/check_other_systems.py`, `tools/tests/test_other_systems.py` and
   `.claude/skills/verify-on-other-systems/SKILL.md`. It also skips
   `AGENTS.md#push-and-attribution`, because answer 7 changes its push rule. Section 6 of
   `AGENTS.md` states the push and attribution rules as repo text.
5. **Target branch during the rebuild.** `target_branch` in `[check_decision_log]` of `kit.toml`
   is `v2` until `v2` lands on `main`. Then it changes back to `main`.

## Reason

- The kit is not on the default branch of freemocap/project. The user chose the commit.
- The user answered each kit question in the session of 2026-12-02.
- Item 5: the old decision log on `main` has an entry `0001`. With `target_branch = "main"`,
  `check_decision_log.py --collisions` gives the kit entry 0001 of this branch a `re-ID:` verdict,
  and the pre-push hook stops each push of `v2`. A re-ID would leave the kit text
  "(decision 0001)" with no entry.

## Evidence

- `uv run --no-project --python 3.13.18 python tools/check_decision_log.py --collisions` on
  2026-12-02, after `git fetch`: `re-ID: 0001-decision-log-agents-md-and-private-data.md;
  0001-coco-scorer-category-mapping.md also uses 0001 (on main, origin/main)`, exit 1.

## Alternatives rejected

- **Re-ID of the kit entry 0001:** the kit text cites "(decision 0001)" in kit units that the repo
  cannot change.
- **A push hook that fails until `main` changes:** it blocks each push of `v2`.
