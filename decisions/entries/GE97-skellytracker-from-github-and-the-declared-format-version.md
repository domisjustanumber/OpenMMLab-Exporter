# GE97 — skellytracker from GitHub, and the declared format version

**Status:** superseded by [D54Y](D54Y-commits-of-the-more-models-pass.md), 2026-12-25 (branch dom/more-models). Was: accepted, 2026-12-23 (user).

This entry supersedes [ADR-2JE8](2JE8-skellytracker-path-source-and-folders.md) in full. Item 1
changes: skellytracker comes from GitHub. Item 5 is new. The other items are the kept rules of 2JE8.

## Decision

1. **skellytracker (changed).** The exporter environment takes skellytracker from
   `https://github.com/domisjustanumber/skellytracker` as a uv git source at one full commit SHA of
   the branch `dom/sidecars-pipelines-jpegs`. `pyproject.toml` holds the commit. skellytracker brings
   ONNX Runtime. The exporter has no `onnxruntime*` dependency. When the 2.0.0 pre-release is
   published, the exact pin of the release replaces the git source ([open work](../open-work.md)).
2. **Pins.** Python is `==3.13.18`. Each dependency has an exact pin. A package that skellytracker
   also uses takes its version in the `uv.lock` of the commit of item 1. `tests/test_pyproject.py`
   checks the Python pin, the exact pins and the ONNX Runtime rule.
3. **Package name and version.** The distribution is `openmmlab-exporter`. This name is the
   `source.name` of each sidecar. The package version is the `source.version`, and it only goes up.
4. **Folders.** `openmmlab_exporter/` is the Python package, with the sub-packages
   `families/<family>/`, `export/`, `sidecar/` and `parity/`. `tests/` has the tests. Each new
   top-level folder gets a row in the path table of `AGENTS.md`.
5. **Declared format version (new).** `[tool.skellyspecs]` of `pyproject.toml` holds the skellyspecs
   commit and the sidecar format version that the writer writes. `tests/test_skellyspecs.py` is an
   unchanged copy of the launcher of skellyspecs, and it checks the declaration. The table has no
   conformance suite, because the exporter has no host code.
6. **Local tools.** The writer, the fields file and input B still run tools and read files of the
   checkout `../freemocap-project/repos/skellyspecs`.

## Reason

- Item 1: skellyspecs ADR-7MDK. A path source works only on a machine with that folder.
- Item 5: the implementer guide of skellyspecs (ADR-GWF3) and its rules for file format versions
  (ADR-YA05).
- Item 6: the workspace moved to `freemocap-project`.
- The other items: the reasons of 2JE8.
