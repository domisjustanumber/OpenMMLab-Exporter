# 0042 — The sidecar writes `source` and the `sha256` of each artifact

**Status:** accepted, 2026-10-24 (user); superseded by [9JQK](9JQK-sidecar-spec-2-0-0-writers.md), 2026-11-04 (main). Code: `pipeline/sidecar.py`, `rtmdet_person/sidecar.py`,
`rtmw/sidecar.py`. Amends the "Sidecar" section of
[`pipeline/ARTIFACT_CONTRACT.md`](../../pipeline/ARTIFACT_CONTRACT.md).

## Decision

A `vNEXT` sidecar of this exporter has a top-level `source` and a `sha256` on each artifact.

1. `pipeline.sidecar.with_source` adds `source: {name: openmmlab-exporter, version: <version>}` after
   `schema_version`. The version comes from the package metadata
   (`importlib.metadata.version("openmmlab-exporter")`, `pyproject.toml:3`). The pipeline writes
   `source` for each family, so no adapter has a copy. An adapter that writes `source` itself gets a
   `ValueError`.
2. `rtmdet_person/sidecar.py` and `rtmw/sidecar.py` write `{filename, sha256}` for each precision
   artifact. The hash is the `sha256` that `discover_artifacts` computes from the file.
3. Before the pipeline writes the file, `pipeline.sidecar.check_artifact_hashes` checks each artifact
   of the sidecar. The `sha256` must be present and equal to the hash of the file that the pipeline
   found. An artifact that the pipeline did not find also fails. The check raises `ValueError` and
   stops the run, because only a writer defect can cause it.
4. The tests use the real hash of each temporary file. They do not use the placeholder hash
   (64 zeros).

## Context

- The skellytracker spec (`specs/sidecar-spec.md` of the skellytracker repo) requires these fields at
  `vNEXT`: `V-common.identity-4` to `V-common.identity-6` (`source`) and
  `V-common.sizes_and_artifacts-10` to `V-common.sizes_and_artifacts-12` (the artifact hashes, and no
  placeholder outside the spec examples). The exporter guide of the spec, section "`source` and
  hashes", gives the same rule.
- The review of 2026-10-24 found that the writers left out both fields. `discover_artifacts`
  computed each hash, but `build_sidecar` dropped it.
  `tools/sidecar_refs.py --check` (skellytracker, `cc0d4d0`) failed on both sidecars on disk:
  12 artifacts with no `sha256` in `rtmdet-person.yaml` and 30 in `rtmw-wholebody.yaml`.
- After the change, a `rtmdet-person` sidecar made from the 12 artifacts in `exports/` (in a scratch
  folder, with copies of the ONNX files) passes `tools/sidecar_refs.py --check`.

## Rejected

1. Run `tools/sidecar_refs.py --write` after each export, as the guide suggests. That makes the
   exporter depend on a skellytracker checkout at run time. The pipeline already has the hashes.
2. Write `source` in each adapter. The value is the same for each family of this exporter.
3. Leave out the hash check. Then a writer that drops a hash writes a sidecar that fails
   `V-common.sizes_and_artifacts-10` with no sign.

## Effects on existing outputs

- The next run that writes the `rtmdet-person` sidecar writes it again with `source` and the hashes.
  No key changes: no export key, source key or report key has a sidecar input.
- `exports/detectors/keypoint_detectors/rtmw/wholebody/rtmw-wholebody.yaml` has the old id (0039). The
  adapter no longer writes to that folder, so the run does not change it. The next `--pose` run writes
  `rtmw/wholebody133/rtmw-wholebody133.yaml` with the new fields.

## Not repeated

- `rtmo/sidecar.py` still writes no `sha256` (0040: RTMO writes no sidecar). When a later decision sets
  RTMO to `"sidecar": True`, that change must carry the hash too. If it does not, the hash check stops
  the run.
- Do not write the placeholder hash, also in a test of a writer that runs `check_artifact_hashes`.
