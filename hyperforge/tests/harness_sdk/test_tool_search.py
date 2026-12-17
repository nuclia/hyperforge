from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import BaseModel

from hyperforge.harness_sdk import AgentHarness, HarnessTool, ModelClient
from hyperforge.harness_sdk.tools import (
    SQLiteToolSearch,
    ToolCallContext,
    ToolSearchDocument,
    get_tool_search,
    register_tool_search,
)
from hyperforge.harness_sdk.tools.core import SearchToolsInput, search_tools


class EmptyInput(BaseModel):
    pass


class EmptyOutput(BaseModel):
    ok: bool = True


async def _noop(context: ToolCallContext, value: EmptyInput) -> EmptyOutput:
    return EmptyOutput()


@pytest.fixture(autouse=True)
def _reset_tool_search() -> None:
    previous = get_tool_search()
    register_tool_search(None)
    yield
    register_tool_search(previous)


@pytest.mark.asyncio
async def test_sqlite_tool_search_build_and_ranking(tmp_path: Path) -> None:
    index_path = tmp_path / "tools.sqlite"
    tool_search = SQLiteToolSearch(
        path=index_path,
        tools=[
            ToolSearchDocument(
                name="delete_dataset",
                description="Remove a dataset from the project.",
                aliases=("erase_collection",),
                tags=("datasets",),
            ),
            ToolSearchDocument(
                name="list_datasets",
                description="List datasets in the project.",
                tags=("datasets",),
            ),
            ToolSearchDocument(
                name="getActivityFeed",
                description="Inspect project activity logs; does not delete anything.",
            ),
        ],
    )
    tool_search.build()
    assert index_path.exists()

    with tool_search:
        # Stemming + name weighting beats description mention.
        hits = await tool_search.search("deleting datasets")
        assert hits[0] == "delete_dataset"

        # Alias match.
        assert await tool_search.search("erase collection") == ["delete_dataset"]

        # camelCase identifier splitting.
        assert await tool_search.search("activity feed") == ["getActivityFeed"]

        # Punctuation / FTS5 operators do not error.
        assert set(await tool_search.search('delete: "dataset"* OR (NOT)')) == {
            "delete_dataset",
            "list_datasets",
            "getActivityFeed",
        }

        # allowed_tools filters results.
        assert await tool_search.search(
            "datasets", allowed_tools=["list_datasets"]
        ) == ["list_datasets"]

        # Empty query lists tools sorted by name.
        assert await tool_search.search("", limit=2) == [
            "delete_dataset",
            "getActivityFeed",
        ]


@pytest.mark.asyncio
async def test_sqlite_tool_search_runs_in_thread_executor(tmp_path: Path) -> None:
    index_path = tmp_path / "tools.sqlite"
    built = SQLiteToolSearch(
        path=index_path,
        tools=[
            HarnessTool(
                "delete_dataset", _noop, description="Delete a dataset", lazy_load=True
            ),
            HarnessTool(
                "list_datasets", _noop, description="List datasets", lazy_load=True
            ),
        ],
    )
    built.build()

    main_thread = threading.get_ident()
    observed_threads: list[int] = []

    with SQLiteToolSearch(path=index_path) as reader:
        original = reader._search_sync

        def tracked(*args, **kwargs):
            observed_threads.append(threading.get_ident())
            return original(*args, **kwargs)

        reader._search_sync = tracked  # type: ignore[method-assign]
        t0 = time.perf_counter()
        results = await asyncio.gather(
            reader.search("deleting"),
            reader.search("datasets"),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        assert results[0] == ["delete_dataset"]
        assert "list_datasets" in results[1]
        assert observed_threads
        assert all(tid != main_thread for tid in observed_threads)
        assert elapsed_ms < 500


@pytest.mark.asyncio
async def test_search_tools_uses_default_when_unregistered() -> None:
    harness = AgentHarness(
        model="test",
        model_client=Mock(spec=ModelClient),
        tools=[
            HarnessTool(
                "list_datasets", _noop, description="List datasets", lazy_load=True
            ),
            HarnessTool(
                "create_view", _noop, description="Create a custom view", lazy_load=True
            ),
        ],
    )
    context = ToolCallContext(harness=harness, name="search_tools")
    result = await search_tools(context, SearchToolsInput(query="datasets"))
    assert [item["name"] for item in result.items] == ["list_datasets"]


@pytest.mark.asyncio
async def test_register_tool_search_integrates_with_search_tools(
    tmp_path: Path,
) -> None:
    tools = [
        HarnessTool(
            "delete_dataset", _noop, description="Remove a dataset", lazy_load=True
        ),
        HarnessTool(
            "list_datasets", _noop, description="List datasets", lazy_load=True
        ),
        HarnessTool(
            "other_tool", _noop, description="Not registered on harness", lazy_load=True
        ),
    ]
    tool_search = SQLiteToolSearch(path=tmp_path / "tools.sqlite", tools=tools)
    tool_search.build()
    register_tool_search(tool_search)

    with tool_search:
        harness = AgentHarness(
            model="test",
            model_client=Mock(spec=ModelClient),
            tools=tools[:2],
        )
        context = ToolCallContext(harness=harness, name="search_tools")
        result = await search_tools(
            context, SearchToolsInput(query="deleting datasets")
        )
        names = [item["name"] for item in result.items]
        assert names[0] == "delete_dataset"
        assert "other_tool" not in names


@pytest.mark.asyncio
async def test_custom_tool_search_interface() -> None:
    calls: list[tuple[str, int, list[str] | None]] = []

    class CustomSearch:
        async def search(
            self,
            query: str,
            limit: int = 10,
            allowed_tools: list[str] | None = None,
        ) -> list[str]:
            calls.append((query, limit, allowed_tools))
            return ["beta"]

    register_tool_search(CustomSearch())
    harness = AgentHarness(
        model="test",
        model_client=Mock(spec=ModelClient),
        tools=[
            HarnessTool("alpha", _noop, description="First", lazy_load=True),
            HarnessTool("beta", _noop, description="Second", lazy_load=True),
        ],
    )
    context = ToolCallContext(harness=harness, name="search_tools")
    result = await search_tools(context, SearchToolsInput(query="anything", limit=5))
    assert [item["name"] for item in result.items] == ["beta"]
    assert calls == [("anything", 5, ["alpha", "beta"])]
