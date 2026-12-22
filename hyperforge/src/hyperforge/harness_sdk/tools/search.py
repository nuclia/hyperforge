"""Configurable tool search backends, including a build-time SQLite FTS5 index."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
import tempfile
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .utils import HarnessTool

_STOP_WORDS = frozenset({"a", "an", "and", "for", "or", "the", "to"})
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_WORDS = re.compile(r"[^\W_]+", re.UNICODE)


def _words(text: str) -> list[str]:
    return _WORDS.findall(_CAMEL_BOUNDARY.sub(" ", text).casefold())


def _normalize(text: str) -> str:
    return " ".join(_words(text))


@dataclass(frozen=True)
class ToolSearchDocument:
    name: str
    description: str = ""
    aliases: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()


class ToolSearch(Protocol):
    async def search(
        self,
        query: str,
        limit: int = 10,
        allowed_tools: list[str] | None = None,
    ) -> list[str]: ...


_registered_tool_search: ToolSearch | None = None


def register_tool_search(tool_search: ToolSearch | None) -> None:
    """Register a global tool search backend, or pass None to restore the default."""
    global _registered_tool_search
    _registered_tool_search = tool_search


def get_tool_search() -> ToolSearch | None:
    """Return the currently registered tool search backend, if any."""
    return _registered_tool_search


def _search_terms(value: str) -> set[str]:
    return {
        term
        for term in re.findall(r"[\w]+", value.casefold().replace("_", " "))
        if term not in _STOP_WORDS
    }


def default_search_tools(
    candidates: Iterable[HarnessTool[Any, Any]],
    query: str,
    *,
    limit: int = 10,
) -> list[HarnessTool[Any, Any]]:
    """Default in-memory token-overlap search over lazy tools."""
    terms = _search_terms(query)
    scored: list[tuple[int, HarnessTool[Any, Any]]] = []
    for candidate in candidates:
        name_terms = _search_terms(candidate.name)
        searchable_terms = name_terms | _search_terms(candidate.description)
        matching_terms = terms & searchable_terms
        if terms and not matching_terms:
            continue
        score = sum(2 if term in name_terms else 1 for term in matching_terms)
        scored.append((score, candidate))
    scored.sort(key=lambda item: (-item[0], item[1].name))
    return [candidate for _, candidate in scored[:limit]]


def _to_document(
    item: HarnessTool[Any, Any] | ToolSearchDocument,
) -> ToolSearchDocument:
    if isinstance(item, ToolSearchDocument):
        return item
    return ToolSearchDocument(name=item.name, description=item.description)


class SQLiteToolSearch:
    """Build-time-indexable SQLite FTS5 tool search backend.

    Build the index at dev/build time with ``build()``, then register the instance
    with ``register_tool_search(tool_search)``. Queries open the index read-only
    and execute in ``asyncio.to_thread`` so the event loop is never blocked.
    """

    def __init__(
        self,
        path: Path | str = "./tools.sqlite",
        tools: Iterable[HarnessTool[Any, Any] | ToolSearchDocument] = (),
    ) -> None:
        self.path = Path(path)
        self._tools = tuple(tools)
        self._connection: sqlite3.Connection | None = None
        self._lock = threading.Lock()

    def build(self) -> Path:
        """Build and write the SQLite FTS5 index file to ``self.path``."""
        self.close()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.path.parent), prefix=f".{self.path.name}.", suffix=".tmp"
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            connection = sqlite3.connect(str(tmp_path))
            try:
                connection.executescript("""
                    CREATE TABLE tools (
                        name TEXT NOT NULL UNIQUE
                    );
                    CREATE VIRTUAL TABLE tools_fts USING fts5(
                        name, aliases, tags, description,
                        tokenize = 'porter unicode61', prefix = '2 3 4'
                    );
                """)
                for item in self._tools:
                    doc = _to_document(item)
                    cursor = connection.execute(
                        "INSERT INTO tools (name) VALUES (?)",
                        (doc.name,),
                    )
                    connection.execute(
                        "INSERT INTO tools_fts (rowid, name, aliases, tags, description) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (
                            cursor.lastrowid,
                            _normalize(doc.name),
                            _normalize(" ".join(doc.aliases)),
                            _normalize(" ".join(doc.tags)),
                            _normalize(doc.description),
                        ),
                    )
                connection.commit()
            finally:
                connection.close()
            tmp_path.replace(self.path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return self.path

    def _get_connection(self) -> sqlite3.Connection:
        if self._connection is None:
            uri = self.path.resolve().as_uri() + "?mode=ro"
            self._connection = sqlite3.connect(uri, uri=True, check_same_thread=False)
        return self._connection

    def _search_sync(
        self,
        query: str,
        limit: int = 10,
        allowed_tools: list[str] | None = None,
    ) -> list[str]:
        if limit <= 0 or (allowed_tools is not None and not allowed_tools):
            return []
        terms = list(
            dict.fromkeys(word for word in _words(query) if word not in _STOP_WORDS)
        )
        if query.strip() and not terms:
            return []
        params: list[Any] = []
        if terms:
            expression = " OR ".join(f'"{term}"*' for term in terms)
            sql = (
                "SELECT t.name, -bm25(tools_fts, 8.0, 4.0, 4.0, 1.0) "
                "FROM tools_fts JOIN tools t ON t.rowid = tools_fts.rowid "
                "WHERE tools_fts MATCH ?"
            )
            params.append(expression)
        else:
            sql = "SELECT t.name, 0.0 FROM tools t WHERE 1"
        if allowed_tools is not None:
            sql += " AND t.name IN (SELECT value FROM json_each(?))"
            params.append(json.dumps(list(allowed_tools)))
        sql += " ORDER BY 2 DESC, t.name LIMIT ?"
        params.append(limit)
        with self._lock:
            connection = self._get_connection()
            return [row[0] for row in connection.execute(sql, params)]

    async def search(
        self,
        query: str,
        limit: int = 10,
        allowed_tools: list[str] | None = None,
    ) -> list[str]:
        """Run weighted BM25 search in the default thread executor."""
        return await asyncio.to_thread(self._search_sync, query, limit, allowed_tools)

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def __enter__(self) -> SQLiteToolSearch:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


__all__ = [
    "SQLiteToolSearch",
    "ToolSearch",
    "ToolSearchDocument",
    "default_search_tools",
    "get_tool_search",
    "register_tool_search",
]
