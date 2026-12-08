# G4GM — Kit commit and the answers to the kit questions, after `v2` landed on `main`

**Status:** superseded by [VV49](VV49-kit-commit-certify-skips-and-frozen-doc-checks.md), 2026-12-08 (branch main). Was: accepted, 2026-12-08 (user).

This entry supersedes [ADR-SY9S](SY9S-bootstrap-kit-commit-and-answers.md) in full. Item 3 changes:
the secret scan runs on each pull request, with no branch filter. Item 5 changes: `v2` landed on
`main`, so `target_branch` is `main`. The other items are the kept rules of SY9S.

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
3. **Values and the secret scan (changed).** `AREAS` is "the export code, the sidecar writer, the
   parity code, the Docker files, the CI". `allowed_emails` is empty. `golden_paths` is empty.
   `.github/workflows/secrets.yml` runs on each push and on each pull request, with no branch
   filter, so `SECRET_SCAN_BRANCHES` fills no line. This is a change of kit text:
   `tools/kit_sync.py propose` writes it into the kit checkout, and the kit change needs its own PR
   to freemocap/project.
4. **Skipped kit units.** The repo has no self-test and no certify contract. It skips the
   other-systems rule: `AGENTS.md#other-systems`, `.pre-commit-config.yaml#other-systems-hook`,
   `tools/check_other_systems.py`, `tools/tests/test_other_systems.py` and
   `.claude/skills/verify-on-other-systems/SKILL.md`. It also skips
   `AGENTS.md#push-and-attribution`, because answer 7 changes its push rule. Section 6 of
   `AGENTS.md` states the push and attribution rules as repo text.
5. **Target branch (changed).** `target_branch` in `[check_decision_log]` of `kit.toml` is `main`.

## Reason

- Item 3: a push scan runs only in the repository of the push. A pull request from a fork has no
  push scan here, so the pull request trigger is its only scan. With a branch filter, a pull request
  from a fork into another base branch has no scan. The user chose no filter on 2026-12-08.
- Item 5: the user had `v2` force-pushed onto `main` on 2026-12-08 and deleted the branch `v2`.
  The old `main` is the branch `main-pre-v2`.
- The other items: the reasons of SY9S. The user chose the kit commit and answered each kit
  question on 2026-12-02.

## Consequences

- `--collisions` now reads the old entry `0001` on `origin/main-pre-v2` and gives the verdict
  `keep`, so no push stops.

## Alternatives rejected

- **`SECRET_SCAN_BRANCHES = [main]`:** a value change with no kit change, but a pull request from a
  fork into another base branch has no scan.
