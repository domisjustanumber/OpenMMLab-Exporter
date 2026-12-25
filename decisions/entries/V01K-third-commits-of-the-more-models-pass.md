# V01K — skellytracker from GitHub, the third commits of the more-models pass, and the declared format version

**Status:** superseded by [01WN](01WN-fourth-commits-of-the-more-models-pass.md), 2026-12-25 (user; no PR).

This entry supersedes [ADR-5HT6](5HT6-second-commits-of-the-more-models-pass.md) in full. The commits of items 1 and 5
change. The other items are the kept rules of 5HT6.

## Decision

1. **skellytracker (changed).** The exporter environment takes skellytracker from
   `https://github.com/domisjustanumber/skellytracker` as a uv git source at one full commit SHA of
   the branch `dom/more-models`. `pyproject.toml` holds the commit. This pass uses
   `c208d0969266b300670f89045cf1acad2871d4b5`. skellytracker brings ONNX Runtime. The exporter has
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
   skellyspecs commit, for this pass `f02d7be6d41fcfb64e9e1d94dd5db006d1ab3d35`, and the sidecar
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

- Items 1 and 5: `fit` of a score map is now required, and it lists the unannotated points of the
  labelled set (skellyspecs ADR-741C). The user wants a validator that can check this. The package at
  the commit of item 1 checks the new rules.
- The other items: the reasons of 5HT6.

## Evidence

- skellytracker at the commit of item 1 pins the skellyspecs commit of item 5.
- `uv lock` changed only skellytracker. With the sidecars of
  [ADR-9KJ9](9KJ9-sidecar-writer-source-version-1-2-0-alpha-1.md), the tests of `tests/` pass with the
  new package.
