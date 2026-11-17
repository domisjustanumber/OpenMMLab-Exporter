# C102 — openmmlab-exporter 0.4.0 for the rtmw sidecar with score maps

**Status:** accepted, 2026-11-16 (the new rtmw sidecar of [ADR-557Y](557Y-rtmw-score-map-writer.md)).

## Decision

1. The package version changes from `0.3.0` to `0.4.0` (`pyproject.toml`, `exporter/__init__.py`,
   `uv.lock`). Each sidecar writes it as `source.version`.
2. A sidecar whose bytes differ from a released sidecar of the same key needs a new version. New
   content changes the minor part. Only a defect fix changes the patch part.
3. The `yolox-person` sidecar writes the version at its next hand-over. Its landed v4 keeps `0.1.0`.
4. A creation record keeps the version of its run. A version change does not make artifacts again.

This entry supersedes [ADR-D8V6](D8V6-package-version-0-3-0.md) and restates its items 2 to 6.

## Reason

Two sidecars with one key and one `source.version` but other bytes make the catalog entry unavailable
(skellytracker `common/identity.md`, "Implementer guidance"). The score maps are new content.
