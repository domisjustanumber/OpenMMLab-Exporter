# TA7S — skellytracker from GitHub, the commits with the GPU limits of an fp16 file, and the declared format version

**Status:** superseded by [WBY3](WBY3-final-pair-with-the-deciding-eps-of-an-fp16-file.md), 2026-12-26 (user, through the coordinating skellytracker session; no PR).

This entry supersedes [ADR-30H0](30H0-final-commits-of-the-more-models-pass.md) in full. Only the commits of
items 1 and 5 change. The other items are the kept rules of 30H0.

## Decision

1. **skellytracker (changed).** The exporter environment takes skellytracker from
   `https://github.com/domisjustanumber/skellytracker` as a uv git source at one full commit SHA of
   the branch `dom/more-models`. `pyproject.toml` holds the commit. This pass uses
   `6b0d709c91228293570096d5dd057f36780fe4b0`. skellytracker brings ONNX Runtime. The exporter has
   no `onnxruntime*` dependency. When the 2.0.0 pre-release is published, the exact pin of the
   release replaces the git source ([open work](../open-work.md)).
2. **Pins.** Python is `==3.13.18`. Each dependency has an exact pin. A package that skellytracker
   also uses takes its version in the `uv.lock` of the commit of item 1. `tests/test_pyproject.py`
   checks the Python pin, the exact pins and the ONNX Runtime rule.
3. **Package name and version.** The distribution is `openmmlab-exporter`. This name is the
   `source.name` of each sidecar. The package version is the `source.version`, and it only goes up.
4. **Folders.** `openmmlab_exporter/` is the Python package, with the sub-packages
   `families/<family>/`, `export/`, `sidecar/` and `parity/`. `tests/` has the tests. Each new
   top-level folder gets a row in the path table of `AGENTS.md`.
5. **Declared format version (changed).** `[tool.skellyspecs]` of `pyproject.toml` holds the
   skellyspecs commit, for this pass `284513f321ea705b20a228169d43e38cb965f4a0`, and the sidecar
   format version that the writer writes. `tests/test_skellyspecs.py` is an unchanged copy of the
   launcher of skellyspecs, and it checks the declaration. The table has no conformance suite,
   because the exporter has no host code.
6. **Local tools.** The writer, the fields file, input B and the batch-conversion check read
   and run clones at exactly the commits of items 1 and 5. The clones are `temp/pins/skellytracker`
   and `temp/pins/skellyspecs`. Git ignores them. `openmmlab_exporter/sidecar/__init__.py` holds the
   path. The paths of the fields file stay relative to the checkout that gets the bundle,
   `../freemocap-project/worktrees/more-models/skellytracker`.
7. **Batch-conversion check.** The commit of item 1 has
   `skellytracker/tests/repo_tools/intake_gate.py`. Use the tool of that clone, in its own `.venv`.
   The evidence entry of each run gives the commit.

## Reason

- Items 1 and 5: skellyspecs now has limits for the comparison of an fp16 file with its fp32 file on a GPU EP
  (skellyspecs ADR-V59Y). The new fields of the two formats do not apply to a model of this repository. The format
  versions do not change.
- The other items: the reasons of 30H0.

## Consequences

- The comparison runs again for each fp16 file with [`fp16_gpu_limits.py`](../scripts/fp16_gpu_limits.py). The earlier
  comparisons counted only the keypoints with a confidence of 0.4 or more. The new rule counts each keypoint.
- Parity and the batch-conversion check run again, because the preprocessing and decode code of skellytracker changed.

## Evidence

- `uv lock` changed only skellytracker.
- `[tool.skellyspecs] commit` of skellytracker at the commit of item 1 is the commit of item 5.
- The sidecar writer and the pipeline writer give the same bytes at the new commits as at the commits of 30H0: four
  sidecars and two pipeline files.
