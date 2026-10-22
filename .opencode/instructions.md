# opencode — jCodeMunch & Test Instructions

## jCodeMunch Code Navigation

Use jCodeMunch MCP tools for code exploration instead of native Read/Grep/Glob.

- **Start**: `resolve_repo` → confirm indexed; if not, `index_folder`
- **Find code**: `search_symbols` (by name/kind/language)
- **Read code**: `get_file_outline` first, then `get_symbol_source` for exact implementations
- **Relationships**: `find_importers`, `find_references`, `get_blast_radius`, `get_dependency_graph`
- **After editing**: `index_file` to refresh the index (or rely on the file watcher — `watch: true` in `.jcodemunch.jsonc`)

## Project

Read `AGENTS.md` and `CLAUDE.md` before any change. `Readme.md` has the CLI and the layout.

Host-side unit tests (no GPU, Docker or network needed):

```sh
uv sync --extra dev
uv run pytest
```

Export CLI (needs Docker and, for accuracy, a CUDA GPU and COCO val2017):

```sh
uv run python export_all.py --help
uv run python export_all.py --detectors --dry-run
```

Layout: `export_all.py` (CLI), `pipeline/`, the adapters `rtmdet_person/`, `rtmw/` and `rtmo/`,
`onnx_runtime/`, `onnx_convert/`, `report_core/`, and `exporter/` (Docker bridge only).
The removed legacy `python -m exporter.export_all` exists only in commit `38ed76f` (the last legacy state).

## Migration status

P8 remainder: the full re-export with `--force`, and the removal of the pre-schema-3 reports in
`exports/`. See `CLAUDE.md`.

## Playwright Screenshots

Always save Playwright screenshots to `temp/playwright/` (e.g. `temp/playwright/page-snapshot.png`). Never save them to the repo root.
