# WBY3 — skellytracker from GitHub, the commits with the deciding EPs of an fp16 file, and the declared format version

**Status:** superseded by [G9SM](G9SM-final-pair-with-the-accepted-review-answers.md), 2026-12-27 (user, through the coordinating skellytracker session; no PR).

This entry supersedes [ADR-TA7S](TA7S-commits-with-the-gpu-limits-of-an-fp16-file.md) in full. Only the commits of
items 1 and 5 change. The other items are the kept rules of TA7S.

## Decision

1. **skellytracker (changed).** The exporter environment takes skellytracker from
   `https://github.com/domisjustanumber/skellytracker` as a uv git source at one full commit SHA of
   the branch `dom/more-models`. `pyproject.toml` holds the commit. This pass uses
   `1334066d000f6c22568e33c18c813225d69cf7a6`. skellytracker brings ONNX Runtime. The exporter has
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
   skellyspecs commit, for this pass `4f87fabe8d0da68f40b97fb11821921c509fc10c`, and the sidecar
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

- Items 1 and 5: skellyspecs now names the deciding EPs of the two fp16 checks: `cuda`, `trt-rtx` and `coreml`
  (skellyspecs ADR-S6PW). A result on `directml` is a record. An fp16 file that loses an input on a deciding EP
  fails (skellyspecs ADR-A1C0). The other changes are on depth values, chains of models and node types that no file of
  this repository uses.
- The other items: the reasons of TA7S.

## Consequences

- The check of the lost inputs runs for each fp16 file on `cuda` and `trt-rtx` with
  [`fp16_lost_inputs.py`](../scripts/fp16_lost_inputs.py).
- Parity and the batch-conversion check run again. Parity reads `keypoint_detector.py` of skellytracker, which changed.
- The limits of skellyspecs ADR-V59Y and of step 9 did not change, so these comparisons do not run again.
- A chain reference (skellyspecs ADR-5WFS) does not apply: the upstream library gives the output of each model.

## Evidence

- `uv lock` changed only skellytracker.
- `[tool.skellyspecs] commit` of skellytracker at the commit of item 1 is the commit of item 5.
- The sidecar writer and the pipeline writer give the same bytes at the new commits as at the commits of TA7S: four
  sidecars and two pipeline files.
