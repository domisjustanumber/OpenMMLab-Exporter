# G9SM — skellytracker from GitHub, the commits with the accepted review answers, and the declared format version

**Status:** accepted, 2026-12-27 (user, through the coordinating skellytracker session).

This entry supersedes [ADR-WBY3](WBY3-final-pair-with-the-deciding-eps-of-an-fp16-file.md) in full. Only the commits of
items 1 and 5 change. The other items are the kept rules of WBY3.

## Decision

1. **skellytracker (changed).** The exporter environment takes skellytracker from
   `https://github.com/domisjustanumber/skellytracker` as a uv git source at one full commit SHA of
   the branch `dom/more-models`. `pyproject.toml` holds the commit. This pass uses
   `54c3891f7a9e5d68b45d9a1d595d5124aaedbe51`. skellytracker brings ONNX Runtime. The exporter has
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
   skellyspecs commit, for this pass `1afdfa1ec4c22b30463aa90953e4821aa6da359e`, and the sidecar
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

- Items 1 and 5: skellyspecs now records the answers of the user to its review questions. The rules that this
  repository uses are now accepted: the accepted near-misses (skellyspecs ADR-1DGM) and the deciding EPs with the lost
  inputs (skellyspecs ADR-A1C0). No text of these rules changed.
- The changed rules are on the outputs `crop_score` and `binary_class`, on `nms.method: weighted`, and on the nodes
  `union_boxes` and `unique_keypoints`. No sidecar and no pipeline file of this repository uses them.
- The other items: the reasons of WBY3.

## Consequences

- Parity and the batch-conversion check run again. skellytracker changed the code that decodes SimCC keypoints and
  the code of the hard NMS, and the hand-over must name the package that ran.
- The comparison of fp16 with fp32, the check of the lost inputs and step 9 do not run again. Their files, inputs and
  limits did not change, and the sessions on `cuda` and `trt-rtx` did not change.
- skellytracker now opens each `coreml` session in the ML Program format (skellytracker ADR-5CMF). The checks on `coreml`
  did not run before, so no result changes.

## Evidence

- `uv lock` changed only skellytracker.
- `[tool.skellyspecs] commit` of skellytracker at the commit of item 1 is the commit of item 5.
- The sidecar writer and the pipeline writer give the same bytes at the new commits as at the commits of WBY3: four
  sidecars and two pipeline files.
