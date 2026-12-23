# 7Z65 — The licence of this repository

**Status:** absorbed into [AGENTS.md](../../AGENTS.md#4-project-rules), 2026-12-23 (user).

## Decision

1. The files of this repository have the licence AGPL-3.0-or-later. `LICENSE` holds the text.
2. The licence does not cover the kit text of freemocap/project. That repository has no licence file.
3. The licence does not apply to the model weights. They keep the licence of the upstream model.
4. The licence does not apply to the COCO images in old commits. They keep their own licences.

## Reason

- The repository becomes public. With no licence, no other person can use it.
- skellytracker and Roboflow-Exporter have the same licence, and the exporter imports skellytracker.
- mmdetection and mmpose have the licence Apache-2.0. A program with the licence AGPL-3.0 can use them.
- One person wrote each commit of this repository, so no other person must agree.
