# opencode — jCodeMunch & Test Instructions

## jCodeMunch Code Navigation

Use jCodeMunch MCP tools for code exploration instead of native Read/Grep/Glob.

- **Start**: `resolve_repo` → confirm indexed; if not, `index_folder`
- **Find code**: `search_symbols` (by name/kind/language)
- **Read code**: `get_file_outline` first, then `get_symbol_source` for exact implementations
- **Relationships**: `find_importers`, `find_references`, `get_blast_radius`, `get_dependency_graph`
- **After editing**: `index_file` to refresh the index (or rely on the file watcher — `watch: true` in `.jcodemunch.jsonc`)

# opencode — Test Instructions

Host-side unit tests (no GPU/Docker needed):

```sh
uv run --extra dev pytest
```

## Migration in progress

The repo is moving to the skellybench schema-3 architecture on branch `schema3-migration`.
Read `plans/architecture-migration-PLAN.md` and `CLAUDE.md` before any change. The plan's
decisions override older instructions.

Legacy (until the plan's P8): full ONNX export + COCO val2017 validation:

```sh
uv run python -m exporter.export_all --detectors --pose --batch=2 --fp16
```

This legacy command needs a local Docker image. There is none until the plan's P2a publishes the
first `df-<sha>` image.

## Playwright Screenshots

Always save Playwright screenshots to `temp/playwright/` (e.g. `temp/playwright/page-snapshot.png`). Never save them to the repo root.
