# VV49 — Kit commit, the certify skips and a frozen sync in the doc checks

**Status:** accepted, 2026-12-08 (user).

This entry supersedes [ADR-G4GM](G4GM-kit-answers-after-v2-landed.md) in full. Item 1 changes: the
kit commit is new. Item 4 changes: the repo also skips the tree rule of certify. Item 6 is new: the
doc checks sync with `--frozen`. The other items are the kept rules of G4GM.

## Decision

1. **Kit commit (changed).** The agent files, the decision log and the doc checks come from the
   agents and ADR kit of freemocap/project, folder `agents-and-adr-process/`, at the commit that
   `[kit] commit` of `kit.toml` gives (branch `dom/agents-and-adr-kit`). The kit checkout is in
   `../freemocap/project` (`[sync] kit` of `kit.toml`).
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
3. **Values and the secret scan.** `AREAS` is "the export code, the sidecar writer, the parity
   code, the Docker files, the CI". `allowed_emails` is empty. `golden_paths` is empty.
   `.github/workflows/secrets.yml` runs on each push and on each pull request, with no branch
   filter. The kit has this text since kit commit `1d1a0c47bb2a4e4a626421da05afd3a7f85ae1ec`.
4. **Skipped kit units (changed).** The repo has no self-test and no certify contract. It skips the
   other-systems rule: `AGENTS.md#other-systems`, `.pre-commit-config.yaml#other-systems-hook`,
   `tools/check_other_systems.py`, `tools/tests/test_other_systems.py` and
   `.claude/skills/verify-on-other-systems/SKILL.md`. It also skips the tree rule of certify:
   `certify-tree-rule.toml#certify-tree-rule` and `certify-tree-rule-cases.toml`. It also skips
   `AGENTS.md#push-and-attribution`, because answer 7 changes its push rule. Section 6 of
   `AGENTS.md` states the push and attribution rules as repo text.
5. **Target branch.** `target_branch` in `[check_decision_log]` of `kit.toml` is `main`.
6. **Frozen sync in the doc checks (new).** `.github/workflows/doc-checks.yml` runs
   `uv sync --only-group dev --frozen`. This is a change of kit text.

## Reason

- Item 1: the kit pull of 2026-12-08 took the kit commit with the secret scan change of G4GM item 3.
- Item 4: the kit README says that a repository with no certify self-test skips the tree rule of
  certify. The pull stopped on these two units.
- Item 6: until the skellytracker 2.0.0 pre-release, `pyproject.toml` takes skellytracker from the
  path source `../freemocap/skellytracker`. The CI runner has no such folder. Without `--frozen`,
  `uv sync --only-group dev` checks the lock against each source and stops with "Failed to generate
  package metadata for skellytracker". So each run of the doc checks on `main` failed after `v2`
  landed. The doc checks need only the dev group of `uv.lock`.
- The other items: the reasons of G4GM and SY9S.

## Consequences

- The doc checks in CI do not find a `uv.lock` that does not agree with `pyproject.toml`. A local
  `uv sync` or `uv lock --check` still finds it.
- A repo of the kit must track `uv.lock`. With no lock file, `uv sync --frozen` stops. On
  2026-12-08, each git checkout of a kit repo on this machine tracked `uv.lock`.

## Evidence

- uv 0.13.7, a clone of this repo with no `../freemocap/skellytracker` beside it, one run of each:
  `uv sync --only-group dev` stops with the error above. `uv sync --only-group dev --frozen`
  installs the dev group, and `uv run --no-sync pytest tools/tests` gives 272 passed.

## Alternatives rejected

- **Skip `.github/workflows/doc-checks.yml` and change it as repo text:** the kit would then not
  give a later change of that file to this repo, and other repos with a path source have the same
  failure.
- **`--no-sources`:** uv then looks for skellytracker on the index, where 2.0.0 is not published.
