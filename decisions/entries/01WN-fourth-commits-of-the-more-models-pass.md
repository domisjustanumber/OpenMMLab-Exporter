# 01WN — skellytracker from GitHub, the fourth commits of the more-models pass, and the declared format version

**Status:** superseded by [30H0](30H0-final-commits-of-the-more-models-pass.md), 2026-12-25 (user; no PR).

This entry supersedes [ADR-V01K](V01K-third-commits-of-the-more-models-pass.md) in full. Items 1, 5, 6 and 7
change. The other items are the kept rules of V01K.

## Decision

1. **skellytracker (changed).** The exporter environment takes skellytracker from
   `https://github.com/domisjustanumber/skellytracker` as a uv git source at one full commit SHA of
   the branch `dom/more-models`. `pyproject.toml` holds the commit. This pass uses
   `0df92efb1e527a7a25cbc35c26ff3bff08eb5cf5`. skellytracker brings ONNX Runtime. The exporter has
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
   skellyspecs commit, for this pass `15cc3498db250c0fc741f2f1a045132730b4a351`, and the sidecar
   format version that the writer writes. `tests/test_skellyspecs.py` is an unchanged copy of the
   launcher of skellyspecs, and it checks the declaration. The table has no conformance suite,
   because the exporter has no host code.
6. **Local tools (changed).** The writer, the fields file, input B and the batch-conversion check read
   and run clones at exactly the commits of items 1 and 5. The clones are `temp/pins/skellytracker`
   and `temp/pins/skellyspecs`. Git ignores them. `openmmlab_exporter/sidecar/__init__.py` holds the
   path. The paths of the fields file stay relative to the checkout that gets the bundle,
   `../freemocap-project/worktrees/more-models/skellytracker`.
7. **Batch-conversion check (changed).** The commit of item 1 has
   `skellytracker/tests/repo_tools/intake_gate.py`. Use the tool of that clone, in its own `.venv`.
   The evidence entry of each run gives the commit.

## Reason

- Items 1 and 5: the sidecar format has the new version `2.0.0-alpha.2`. The user ruled that each
  difference from the branches that become the release needs a new version number.
- Item 6: the shared checkouts move during the pass. A clone at the pinned commit does not.
- Item 7: the tool is on the branch of item 1 now.
- The other items: the reasons of V01K.

## Evidence

- `tools/skellyspecs_pin.py check --exact` of the clone of skellytracker agrees with the commit of item 5.
- `uv lock` changed only skellytracker.
