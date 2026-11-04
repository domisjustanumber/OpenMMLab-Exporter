# 0057 — Model selection: the `--sizes` prefix rule and `--models`

**Status:** accepted, 2026-10-28 (user, T16 and T18 of 2026-10-23; the current behaviour confirmed on 2026-10-28); superseded by [M4HF](M4HF-cli-and-model-selection.md), 2026-11-04 (main).
Code: `export_all.py`. Extends D17. D17 stays as written.

This entry uses ASD-STE100 Simplified Technical English.

## Decision

1. **The `--sizes` prefix rule (T16 (1)).** A size token selects the size with the same key and each
   size `<token>-<suffix>` in every selected family. `--sizes m` selects `m`, `m-256` and `m-384`.
   `--sizes l` selects RTMO `l`, and `l-256` and `l-384` of RTMW, Halpe26 and DWPose. A full key such as
   `m-256` selects only that size. `m` does not select `medium` (`rtmdet-person`), because the next
   character must be `-`. The rule applies to the current families too.
2. **`--models` (T16 (2) and (4)).** `--models` takes a comma list of size ids. A size id is
   `<model_id>-<size>`, for example `rtmpose-halpe26-m-256`. Each size id names its family, so
   `--models` needs no role flag. It finds its models in all families of `FAMILY_PACKAGES`.
3. **Wildcards (T18).** An item of `--models` can be a pattern with `*` and `?`. The match uses
   `fnmatch.fnmatchcase`, so it is case-sensitive on every platform. A `*` also matches `-`, so one
   pattern can match more than one token. Quote the list: Git Bash expands an unquoted `*` against files.
4. **Exit 2.**
   - `--models` with `--sizes` exits 2.
   - `--models` with `--detectors` or `--pose` exits 2 (user, 2026-10-28: the current behaviour).
   - Each id or pattern that matches nothing exits 2 and lists the known ids (user, 2026-10-28: the
     current behaviour). The docs use `"rtmw-*-m,rtmo-*-m"`, not the T18 example `rtmw-*-m-*`, which
     matches nothing.
5. **Order.** The selected pairs are in family order, then in size-rank order, with no duplicates.

## Deferred

- T17 (the size-code table, and the `rtmdet-person` rename `nano` > `n` and `medium` > `m`) is not in
  this change. The `rtmdet-person` keys stay `nano` and `medium`. The code-table test is not added yet.

## Rejected

1. A separate family filter. T18 uses wildcards in `--models`.
2. Ignore a role flag with `--models`. An exit 2 shows the conflict.
