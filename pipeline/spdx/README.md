# SPDX License List copy

This folder uses ASD-STE100 Simplified Technical English.

`spdx-ids.json` holds the license ids and the exception ids of the SPDX License List release
`v3.29.0` of [spdx/license-list-data](https://github.com/spdx/license-list-data), with the release
date 2026-09-16. It holds 708 license ids, 85 exception ids and the deprecated ids. It holds no
license text. It also holds the SHA-256 of the two input files `json/licenses.json` and
`json/exceptions.json` ([ADR-EC75](../../decisions/entries/EC75-sidecar-license-block.md)).

- `__init__.py` checks an SPDX license expression against this list (`parse_expression`). The
  sidecar check of `V-common.license-3` uses it.
- Do not edit `spdx-ids.json` by hand. To change the release, download the two files of the new tag
  into an empty folder and run `uv run python -I tools/spdx_ids.py --tag <tag> --licenses <file>
  --exceptions <file>`. Then change the release in this file and add a decision entry.
- The release `README.md` of license-list-data says that the data is generated from
  [spdx/license-list-XML](https://github.com/spdx/license-list-XML), and it refers to that repository
  for the licensing information. This copy holds only the short identifiers.
