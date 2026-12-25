# 5HT6 — skellytracker from GitHub, the second commits of the more-models pass, and the declared format version

**Status:** superseded by [V01K](V01K-third-commits-of-the-more-models-pass.md), 2026-12-25 (user; no PR).

This entry supersedes [ADR-D54Y](D54Y-commits-of-the-more-models-pass.md) in full. The commits of items 1 and 5
change. The other items are the kept rules of D54Y.

## Decision

1. **skellytracker (changed).** The exporter environment takes skellytracker from
   `https://github.com/domisjustanumber/skellytracker` as a uv git source at one full commit SHA of
   the branch `dom/more-models`. `pyproject.toml` holds the commit. This pass uses
   `a5e46ff45bd73869909d4b44314b274983e1d812`. skellytracker brings ONNX Runtime. The exporter has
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
   skellyspecs commit, for this pass `67f41c00f9b8dcc1e49ad597874aa8a43e13ae4c`, and the sidecar
   format version that the writer writes. `tests/test_skellyspecs.py` is an unchanged copy of the
   launcher of skellyspecs, and it checks the declaration. The table has no conformance suite,
   because the exporter has no host code.
6. **Local tools.** The writer, the fields file and input B run tools and read files of the
   checkouts in `../freemocap-project/worktrees/more-models/`. These checkouts are at the commits of
   items 1 and 5. `openmmlab_exporter/sidecar/__init__.py` holds the paths.
7. **Batch-conversion check.** The commit of item 1 does not have
   `skellytracker/tests/repo_tools/intake_gate.py`. For this tool only, use the branch
   `dom/sidecars-pipelines-jpegs`. The evidence entry of each run gives the commit of the tool.

## Reason

- Items 1 and 5: skellyspecs applies the fit procedure of the score map to each landmark schema
  (skellyspecs ADR-741C, status `proposed`, on its branch `dom/more-models`). The package has the
  landmark schemas `COCO17` and `Halpe26` that the two RTMPose families need.
- The other items: the reasons of D54Y.

## Evidence

- skellytracker at the commit of item 1 pins the skellyspecs commit of item 5.
- `COCO17.yaml` and `Halpe26.yaml` of the package equal the drafts of this exporter (2026-12-25).
- `uv lock` changed only skellytracker. The tests of `tests/` pass with the new package, and the two
  tracked sidecars load.
- The new "Fit procedure" selects the same fit set as the decided script of
  [ADR-SW09](SW09-rtmw-score-map-fit.md) for each of the 6352 persons of COCO-WholeBody v1.0 val: each
  person has a labelled body point, and each part with a true flag has a labelled point.
