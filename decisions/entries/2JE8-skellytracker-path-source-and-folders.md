# 2JE8 — skellytracker as a path source, the package version and the folders

**Status:** superseded by [GE97](GE97-skellytracker-from-github-and-the-declared-format-version.md), 2026-12-23 (branch main). Was: accepted, 2026-12-02 (user).

## Decision

1. **skellytracker.** The exporter environment takes skellytracker from the local checkout
   `../freemocap/skellytracker` as a uv path source with no version and `editable = false`. The
   checkout is at commit `053ed39cae3eaf746f111abc43abfc38dc1a026c` (branch
   `dom/sidecars-pipelines-jpegs`). skellytracker brings ONNX Runtime. The exporter has no
   `onnxruntime*` dependency. When the 2.0.0 pre-release is published, the exact pin of the release
   replaces the path source ([open work](../open-work.md)).
2. **Pins.** Python is `==3.13.18`. Each dependency has an exact pin. The packages that skellytracker
   also uses take their version in `../freemocap/skellytracker/uv.lock` at the commit above:
   `numpy==2.5.5`, `onnx==1.22.0`, `pyyaml==6.0.3`, `pytest==9.2.0` and `pre-commit==4.6.2`.
   `tests/test_pyproject.py` checks the Python pin, the exact pins and the ONNX Runtime rule.
3. **Package name and version.** The distribution is `openmmlab-exporter`. This name is the
   `source.name` of each sidecar. The package version starts at `1.0.0`.
4. **Folders.** Phase 1 makes `openmmlab_exporter/` (the Python package) and `tests/`. The
   sub-packages of `openmmlab_exporter/` (`families/<family>/`, `export/`, `sidecar/`, `parity/`)
   and the folder of the Docker export environment come in phase 2, with their first code. Each new
   top-level folder gets a row in the path table of `AGENTS.md`.

## Reason

- Item 1 is the user ruling of 2026-11-23 for a rebuilt exporter, in
  `exporter-guide/sidecars/README.md` of skellyspecs, heading "Run the skellytracker tools".
- Item 3, the version: the skellytracker catalog compares `source.version` in PEP 440 order for one
  key `<model_id>@<source.name>`, and the newest version wins (`common.identity` of the sidecar
  spec, "Implementer guidance"). The earlier versions of this repo reached `0.4.0`. A rebuilt
  package at the scaffold value `0.1.0` would lose to the old sidecars in a root that holds both.
  The user chose `1.0.0`.
- Item 4: git does not track an empty folder. A folder comes with its first file.

## Evidence

- `uv sync` on 2026-12-02 installed `skellytracker==2024.9.1019` from the checkout. After the sync,
  `git -C ../freemocap/skellytracker status --porcelain` listed no file, and no ignored file of the
  checkout was newer than the sync.
- `uv run python -c "import skellytracker"` passed. ONNX Runtime reported version 1.30.0.

## Alternatives rejected

- **Version `0.1.0` of the scaffold:** see the reason of item 3.
- **Version `0.5.0`:** the user chose `1.0.0`, a clear break from the old exporter.
