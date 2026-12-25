# D54Y — skellytracker from GitHub, the commits of the more-models pass, and the declared format version

**Status:** superseded by [5HT6](5HT6-second-commits-of-the-more-models-pass.md), 2026-12-25 (user; no PR).

This entry supersedes [ADR-GE97](GE97-skellytracker-from-github-and-the-declared-format-version.md) in full. Items 1,
5 and 6 change. Item 7 is new. The other items are the kept rules of GE97.

## Decision

1. **skellytracker (changed).** The exporter environment takes skellytracker from
   `https://github.com/domisjustanumber/skellytracker` as a uv git source at one full commit SHA of
   the branch `dom/more-models`. `pyproject.toml` holds the commit. This pass uses
   `76a96fe17732ebdcd45836c2fee7b4e7a1da25d6`. skellytracker brings ONNX Runtime. The exporter has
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
   skellyspecs commit, for this pass `3d4fa6a97fed37bb2ad4e937dc3db4700326ac21`, and the sidecar
   format version that the writer writes. `tests/test_skellyspecs.py` is an unchanged copy of the
   launcher of skellyspecs, and it checks the declaration. The table has no conformance suite,
   because the exporter has no host code.
6. **Local tools (changed).** The writer, the fields file and input B run tools and read files of the
   checkouts in `../freemocap-project/worktrees/more-models/`. These checkouts are at the commits of
   items 1 and 5. `openmmlab_exporter/sidecar/__init__.py` holds the paths.
7. **Batch-conversion check (new).** The commit of item 1 does not have
   `skellytracker/tests/repo_tools/intake_gate.py`. For this tool only, use the branch
   `dom/sidecars-pipelines-jpegs`. The evidence entry of each run gives the commit of the tool.

## Reason

- Items 1, 5 and 6: the new models land on the branches `dom/more-models` of the two repositories.
  A checkout on another branch gives the wrong commit in the fields file.
- The other items: the reasons of GE97.

## Evidence

- skellytracker at the commit of item 1 pins skellyspecs `67da0589c3296ec84f48f650d6b575bc3cdbe409`.
  `git diff --stat` from that commit to the commit of item 5 lists no file of `model-sidecars/`
  (2026-12-25).
- `uv lock` changed only skellytracker. The tests of `tests/` pass with the new package, and the two
  tracked sidecars load.
