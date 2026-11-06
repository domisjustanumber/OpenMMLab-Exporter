"""SPDX license expressions against a pinned copy of the SPDX License List.

This module uses ASD-STE100 Simplified Technical English.

The sidecar rule ``V-common.license-3`` (skellytracker ADR-SE3Y) needs a valid SPDX license
expression. :func:`parse_expression` checks one expression against ``spdx-ids.json`` in this folder.
``README.md`` in this folder gives the release of the list (ADR-EC75).

The grammar is the SPDX license expression grammar, with these parts::

    expression := and-expression ( "OR" and-expression )*
    and-expression := with-expression ( "AND" with-expression )*
    with-expression := simple ( "WITH" exception-id )? | "(" expression ")"
    simple := license-id [ "+" ] | "LicenseRef-" idstring
    idstring := 1*( ALPHA / DIGIT / "-" / "." )

- The operators ``AND``, ``OR`` and ``WITH`` are upper case (case-sensitive match).
- A license id and an exception id match the list without regard to case, as the SPDX
  specification says. A deprecated id of the list is valid.
- ``WITH`` follows only a simple expression. Its right side is an exception id of the list.
- ``+`` follows only a license id of the list.
- ``DocumentRef-`` and ``AdditionRef-`` ids are not valid here.

The module uses only the standard library.
"""

from __future__ import annotations

import functools
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DATA_FILE = Path(__file__).resolve().parent / "spdx-ids.json"
"""The pinned ids of one release of the SPDX License List (``tools/spdx_ids.py`` writes it)."""

LICENSE_REF_PREFIX = "LicenseRef-"

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[^\s()]+))")
_IDSTRING = re.compile(r"[A-Za-z0-9.\-]+")


class SpdxExpressionError(ValueError):
    """The text is not a valid SPDX license expression."""


@dataclass(frozen=True)
class SpdxExpression:
    """The ids of a valid expression, in the order of the text."""

    text: str
    license_ids: tuple[str, ...]
    license_refs: tuple[str, ...]
    exception_ids: tuple[str, ...]


@dataclass(frozen=True)
class _LicenseList:
    release_tag: str
    release_date: str
    licenses: dict[str, str]
    exceptions: dict[str, str]


@functools.cache
def license_list() -> _LicenseList:
    """Return the pinned list. The keys of ``licenses`` and ``exceptions`` are in lower case."""
    data: dict[str, Any] = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    licenses = [*data["license_ids"], *data["deprecated_license_ids"]]
    exceptions = [*data["exception_ids"], *data["deprecated_exception_ids"]]
    return _LicenseList(
        release_tag=str(data["release_tag"]),
        release_date=str(data["release_date"]),
        licenses={str(item).lower(): str(item) for item in licenses},
        exceptions={str(item).lower(): str(item) for item in exceptions},
    )


def _tokens(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped = text.rstrip()
    while position < len(stripped):
        match = _TOKEN.match(stripped, position)
        if match is None:  # pragma: no cover - the pattern matches every non-empty rest
            raise SpdxExpressionError(f"{text!r}: no token at position {position}")
        tokens.append(match["paren"] or match["word"])
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.tokens = _tokens(text)
        self.index = 0
        self.lists = license_list()
        self.license_ids: list[str] = []
        self.license_refs: list[str] = []
        self.exception_ids: list[str] = []

    def fail(self, message: str) -> SpdxExpressionError:
        return SpdxExpressionError(f"{self.text!r} is not a valid SPDX license expression: {message}")

    def peek(self) -> str | None:
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def take(self) -> str:
        token = self.peek()
        if token is None:
            raise self.fail("the expression ends too early")
        self.index += 1
        return token

    def parse(self) -> SpdxExpression:
        if not self.tokens:
            raise self.fail("the expression is empty")
        self.expression()
        if self.peek() is not None:
            raise self.fail(f"unexpected {self.peek()!r}")
        return SpdxExpression(self.text, tuple(self.license_ids), tuple(self.license_refs),
                              tuple(self.exception_ids))

    def expression(self) -> None:
        self.and_expression()
        while self.peek() == "OR":
            self.take()
            self.and_expression()

    def and_expression(self) -> None:
        self.with_expression()
        while self.peek() == "AND":
            self.take()
            self.with_expression()

    def with_expression(self) -> None:
        token = self.take()
        if token == "(":
            self.expression()
            if self.take() != ")":
                raise self.fail("a parenthesis is not closed")
            if self.peek() == "WITH":
                raise self.fail("WITH must follow a license id, not a parenthesis")
            return
        self.simple(token)
        if self.peek() == "WITH":
            self.take()
            exception = self.take()
            known = self.lists.exceptions.get(exception.lower())
            if known is None:
                raise self.fail(f"{exception!r} is not an exception id of the SPDX License List "
                                f"{self.lists.release_tag}")
            self.exception_ids.append(known)

    def simple(self, token: str) -> None:
        if token in _OPERATORS or token in ("(", ")"):
            raise self.fail(f"unexpected {token!r}")
        if token.startswith(LICENSE_REF_PREFIX):
            if not _IDSTRING.fullmatch(token[len(LICENSE_REF_PREFIX):]):
                raise self.fail(f"{token!r} is not LicenseRef-<idstring> (letters, digits, '-' and '.')")
            self.license_refs.append(token)
            return
        name = token[:-1] if token.endswith("+") else token
        known = self.lists.licenses.get(name.lower())
        if known is None:
            if name.upper() in _OPERATORS:
                raise self.fail(f"the operator {name!r} must be upper case")
            raise self.fail(f"{token!r} is not a license id of the SPDX License List {self.lists.release_tag}")
        self.license_ids.append(known)


def parse_expression(text: str) -> SpdxExpression:
    """Return the ids of *text*. Raise :class:`SpdxExpressionError` when it is not a valid expression."""
    if not isinstance(text, str):
        raise SpdxExpressionError(f"{text!r} is not a string")
    return _Parser(text).parse()


__all__ = ["DATA_FILE", "LICENSE_REF_PREFIX", "SpdxExpression", "SpdxExpressionError", "license_list",
           "parse_expression"]
