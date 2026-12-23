# 4MA7 — The upload of the pre-release sidecars

**Status:** absorbed into [AGENTS.md](../../AGENTS.md#4-project-rules), 2026-12-23 (user).

## Decision

1. `domscott/freemocap` holds the two sidecars of version 1.1.1-alpha.1, with `schema_version`
   `2.0.0-alpha.1`.
2. This is an exception to the publish ban of the sidecar spec. The condition of the user was that
   skellytracker takes the new sidecars first. The ban stays for each other upload.

## Evidence

- Hugging Face commit `e24bbcd71d9b259af7b4d1cc8ef813640c0937ba`.
- The published files loaded in skellytracker at `a513a17b` (`dom/sidecars-pipelines-jpegs`) and at
  `6cbd4cea` (`dom/sidecars-pipelines`), after a refresh of the source `prod`.
- No ONNX file changed.
