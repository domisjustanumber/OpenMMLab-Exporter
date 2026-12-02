# Citations

This file gives the form of a citation marker and of a bibliography entry. Section 5 of
[`AGENTS.md`](AGENTS.md#5-decision-log) tells which source gets a marker, and which bibliography file
holds its entry.

## Marker

- Put the marker next to the statement that the source supports.
- A marker is the key with `@` before it, in square brackets: `[@<key>]`.
- Put a semicolon between two keys of a group: `[@<key1>; @<key2>]`.
- Put a locator after a comma: `[@<key>, p. 3]`.
- A marker group must close on its line.
- A marker is not a link. Do not put a URL in parentheses after it.
- A key starts with a letter. It contains only letters, digits and the characters `_:.+-`.

## Entry

- An entry is a BibTeX entry with braced values, for example `@misc{<key>, title = {<title>}, ...}`.
  Do not use a value in double quotes, `#` or `@string`.
- Each entry must have `title`, `author` or `editor`, `url`, `urldate`, `review` and `claim`.
- `url` is an `http` or `https` address.
- `urldate` is the date when you read the source, in the form `YYYY-MM-DD`. It is not the date of
  publication.
- `review` tells how much of the source you read: `metadata`, `abstract`, `excerpt`, `full-text` or
  `source-code`. `source-code` means that you read the code. It does not mean that you ran it.
- For `metadata`, `abstract` or `excerpt`, add a `note` that tells which part you read.
- `claim` tells which statement the source supports.
- Write only the metadata that you checked. Do not write a publication date or a DOI that you did not
  see. A `year` has four digits. A `doi` is a bare DOI, for example `10.1234/abc`.
- Two entries must not have the same `url` or the same `doi`.
- Give the licence of a source, of a model and of a dependency in different statements.

## Check

`uv run pytest tools/tests` runs `tools/tests/test_references_repo.py`. It checks the markers of the
tracked files and the two bibliography files. Its docstring gives its rules.
`python -B tools/check_references.py` checks only the `references.bib` of the repository root. It
walks the file system, so it also reads the files that git ignores.
The checks find a syntax error and a key with no entry. They cannot find a false claim or an address
that does not open.
