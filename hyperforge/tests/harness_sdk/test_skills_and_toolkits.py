from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any

import pytest
from pydantic import BaseModel

from hyperforge.codemode import RestrictedPythonTask, WorkerExecutionRequest
from hyperforge.harness_sdk import (
    AgentHarness,
    AgentSkill,
    BaseToolkit,
    CodeModeDispatch,
    HarnessEventType,
    HarnessTool,
    HarnessToolCall,
    InMemoryHarnessStorage,
    ModelDelta,
    ToolCallContext,
    ToolkitConfig,
    ToolkitRuntime,
    assemble_toolkits,
    create_codemode_tool,
    create_subagent_tool,
    load_skills_from_directory,
    namespace_skill,
    tool,
)
from hyperforge.result_payload import ResultPayloadBudget


class QueryInput(BaseModel):
    query: str


class QueryOutput(BaseModel):
    items: list[str]


class StaticModel:
    def __init__(self, deltas: Sequence[Sequence[ModelDelta]] = ()) -> None:
        self.turns = list(deltas)
        self.seen_requests: list[dict[str, Any]] = []

    async def stream(self, **kwargs: Any) -> AsyncIterator[ModelDelta]:
        self.seen_requests.append(kwargs)
        if not self.turns:
            yield ModelDelta(text="done", input_tokens=2, output_tokens=1)
            return
        for delta in self.turns.pop(0):
            yield delta


def test_namespace_skill_preserves_json_braces_and_scopes_tools() -> None:
    raw = AgentSkill(
        name="nucliadb-guide",
        description="Search {namespace} documents.",
        instructions=(
            'Call `{namespace_prefix}search` with JSON like {"filters": ["/l/topic/ai"]} '
            "on connector `{namespace}`."
        ),
        allowed_tools=("search", "external__ping"),
        resources={
            "references/examples.md": 'res = {namespace_prefix}search(query="test")',
        },
        code_examples=('res = {namespace_prefix}search(query="test")',),
    )

    scoped = namespace_skill(raw, "docs")

    assert scoped.name == "docs-nucliadb-guide"
    assert scoped.allowed_tools == ("docs__search", "external__ping")
    assert "`docs__search`" in scoped.instructions
    assert '{"filters": ["/l/topic/ai"]}' in scoped.instructions
    assert 'docs__search(query="test")' in scoped.resources["references/examples.md"]
    assert scoped.code_examples == ('res = docs__search(query="test")',)


def test_agent_skill_markdown_and_directory_loading(tmp_path: Any) -> None:
    skill_dir = tmp_path / "pdf-processing"
    (skill_dir / "references").mkdir(parents=True)
    (skill_dir / "assets").mkdir(parents=True)
    (skill_dir / "scripts").mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: pdf-processing\n"
        "description: Extract PDF text and fill forms.\n"
        "license: Apache-2.0\n"
        "compatibility: Requires Python 3.12+\n"
        "metadata:\n"
        "  author: example-org\n"
        "  version: '1.0'\n"
        "allowed-tools: extract_text fill_form\n"
        "---\n\n"
        "Use `extract_text` first, then consult `references/FORMS.md`.\n",
        encoding="utf-8",
    )
    (skill_dir / "references" / "FORMS.md").write_text(
        "# Form guide\n", encoding="utf-8"
    )
    (skill_dir / "assets" / "template.json").write_text(
        '{"ok": true}\n', encoding="utf-8"
    )
    (skill_dir / "scripts" / "ignore.py").write_text("print('hi')\n", encoding="utf-8")

    loaded = load_skills_from_directory(tmp_path)
    assert len(loaded) == 1
    skill = loaded[0]
    assert skill.name == "pdf-processing"
    assert skill.license == "Apache-2.0"
    assert skill.compatibility == "Requires Python 3.12+"
    assert skill.metadata == {"author": "example-org", "version": "1.0"}
    assert skill.allowed_tools == ("extract_text", "fill_form")
    assert sorted(skill.resources) == ["assets/template.json", "references/FORMS.md"]

    reparsed = AgentSkill.from_markdown(skill.to_markdown(), resources=skill.resources)
    assert reparsed == skill

    minimal = AgentSkill.from_markdown(
        "---\nname: skill-name\ndescription: Does a thing.\n---\n"
    )
    assert minimal.instructions == ""
    assert AgentSkill.from_markdown(minimal.to_markdown()) == minimal


def test_load_skill_tool_only_exposed_when_catalog_skills_exist() -> None:
    plain = AgentHarness(model="m", model_client=StaticModel())
    assert "load_skill" not in {item.name for item in plain.iter_tools()}

    preloaded_only = AgentHarness(
        model="m",
        model_client=StaticModel(),
        skills=[
            AgentSkill(
                name="rules",
                description="Always-on rules",
                instructions="Follow policy.",
                preload=True,
            )
        ],
    )
    assert "load_skill" not in {item.name for item in preloaded_only.iter_tools()}
    assert "## Active Skills" in preloaded_only.system_prompt

    catalog_harness = AgentHarness(
        model="m",
        model_client=StaticModel(),
        skills=[
            AgentSkill(
                name="guide",
                description="On-demand guide",
                instructions="Detailed steps.",
                preload=False,
            )
        ],
    )
    assert "load_skill" in {item.name for item in catalog_harness.iter_tools()}
    assert "<available_skills>" in catalog_harness.system_prompt


@pytest.mark.asyncio
async def test_load_skill_activates_lazy_allowed_tools_reads_resources_and_persists() -> (
    None
):
    @tool(description="Lazy search tool", lazy_load=True)
    async def docs__search(_context: ToolCallContext, value: QueryInput) -> QueryOutput:
        return QueryOutput(items=[f"hit:{value.query}"])

    skill = AgentSkill(
        name="docs-guide",
        description="Use when searching docs.",
        instructions="Always filter carefully. See references/filters.md.",
        allowed_tools=("docs__search",),
        resources={"references/filters.md": "Use exact label filters."},
        code_examples=('output(docs__search(query="hi"))',),
        preload=False,
    )
    storage = InMemoryHarnessStorage()
    model = StaticModel(
        [
            [
                ModelDelta(
                    tool_calls=[
                        HarnessToolCall(
                            id="c1",
                            name="load_skill",
                            arguments={"name": "docs-guide"},
                        )
                    ]
                )
            ],
            [
                ModelDelta(
                    tool_calls=[
                        HarnessToolCall(
                            id="c1b",
                            name="load_skill",
                            arguments={
                                "name": "docs-guide",
                                "resource_path": "references/filters.md",
                            },
                        )
                    ]
                )
            ],
            [
                ModelDelta(
                    tool_calls=[
                        HarnessToolCall(
                            id="c2",
                            name="call_tool",
                            arguments={
                                "tool_name": "docs__search",
                                "arguments": {"query": "rag"},
                            },
                        )
                    ]
                )
            ],
            [ModelDelta(text="Found hit:rag")],
        ]
    )
    inline_codemode = create_codemode_tool(remote_required=False)
    harness = AgentHarness(
        model="m",
        model_client=model,
        tools=[docs__search, inline_codemode],
        skills=[skill],
        conversation_id="conv-skill-1",
        storage=storage,
    )

    events = [event async for event in harness.run("Search rag")]

    assert events[-1].payload["text"] == "Found hit:rag"
    assert harness.is_skill_loaded("docs-guide")
    assert harness.is_tool_active("docs__search")
    assert any(event.type == HarnessEventType.SKILLS_LOADED for event in events)
    load_events = [
        event
        for event in events
        if event.type == HarnessEventType.TOOL_COMPLETED
        and event.payload.get("call_id") == "c1"
    ]
    assert load_events[0].payload["result"]["value"]["code_examples"] == [
        'output(docs__search(query="hi"))'
    ]
    resource_events = [
        event
        for event in events
        if event.type == HarnessEventType.TOOL_COMPLETED
        and event.payload.get("call_id") == "c1b"
    ]
    assert resource_events[0].payload["result"]["value"]["content"] == (
        "Use exact label filters."
    )

    resumed = AgentHarness(
        model="m",
        model_client=StaticModel(),
        tools=[docs__search, inline_codemode],
        skills=[skill],
        conversation_id="conv-skill-1",
        storage=storage,
    )
    await resumed.load(create=False)
    assert resumed.is_skill_loaded("docs-guide")
    assert resumed.is_tool_active("docs__search")


@pytest.mark.asyncio
async def test_toolkit_ingests_namespaced_tools_and_skills() -> None:
    class DemoToolkitConfig(ToolkitConfig):
        toolkit: str = "demo"
        prefix_tag: str = "tag"

    class DemoToolkit(BaseToolkit[DemoToolkitConfig]):
        toolkit_id = "demo"
        preloaded: bool = False

        async def preload(self, runtime: ToolkitRuntime) -> None:
            del runtime
            self.preloaded = True

        async def build_tools(self) -> Sequence[HarnessTool[Any, Any]]:
            tag = self.config.prefix_tag

            @tool(name="lookup", description="Look up items.")
            async def lookup(
                _context: ToolCallContext, value: QueryInput
            ) -> QueryOutput:
                return QueryOutput(items=[f"{tag}:{value.query}"])

            return [lookup]

        async def build_skills(self) -> Sequence[AgentSkill]:
            return [
                AgentSkill(
                    name="playbook",
                    description="How to query {namespace}",
                    instructions="Prefer `{namespace_prefix}lookup`.",
                    allowed_tools=("lookup",),
                )
            ]

    tk = DemoToolkit(DemoToolkitConfig(namespace="crm", lazy_load=True))
    tools, skills = await assemble_toolkits([tk], ToolkitRuntime())

    assert tk.preloaded is True
    assert [item.name for item in tools] == ["crm__lookup"]
    assert tools[0].lazy_load is True
    assert [item.name for item in skills] == ["crm-playbook"]
    assert skills[0].allowed_tools == ("crm__lookup",)
    assert "`crm__lookup`" in skills[0].instructions

    tk_no_skills = DemoToolkit(DemoToolkitConfig(namespace="erp", ingest_skills=False))
    _, skipped_skills = await assemble_toolkits([tk_no_skills])
    assert skipped_skills == []


@pytest.mark.asyncio
async def test_tool_payload_budget_rejects_oversized_output_as_recoverable_error() -> (
    None
):
    @tool(
        description="Returns large items",
        payload_budget=ResultPayloadBudget(max_bytes=64, max_item_bytes=32),
    )
    async def big_tool(_context: ToolCallContext, value: QueryInput) -> QueryOutput:
        return QueryOutput(items=[value.query * 20])

    model = StaticModel(
        [
            [
                ModelDelta(
                    tool_calls=[
                        HarnessToolCall(
                            id="b1", name="big_tool", arguments={"query": "abcdef"}
                        )
                    ]
                )
            ],
            [ModelDelta(text="Recovered with narrower query")],
        ]
    )
    harness = AgentHarness(model="m", model_client=model, tools=[big_tool])
    events = [event async for event in harness.run("Run big")]

    failed = [e for e in events if e.type == HarnessEventType.TOOL_FAILED]
    assert len(failed) == 1
    assert (
        "exceeds the configured safety budget" in failed[0].payload["result"]["error"]
    )
    assert events[-1].payload["text"] == "Recovered with narrower query"


@pytest.mark.asyncio
async def test_subagent_tool_works_inside_codemode() -> None:
    sub_model = StaticModel(
        [[ModelDelta(text="sub-agent synthesis", input_tokens=3, output_tokens=2)]]
    )
    researcher = create_subagent_tool(
        name="researcher",
        description="Delegate synthesis to a sub-agent",
        model="sub-m",
        model_client=sub_model,
    )

    class InlineRunner:
        async def run(
            self, request: WorkerExecutionRequest, dispatch: CodeModeDispatch
        ) -> Any:
            del request
            sub_res = await dispatch(
                RestrictedPythonTask(
                    function="researcher",
                    agent="harness",
                    args=(),
                    keyword_args={"prompt": "Summarize findings"},
                )
            )
            await dispatch(
                RestrictedPythonTask(
                    function="output",
                    agent="harness",
                    args=({"delegated": sub_res["text"]},),
                    keyword_args={},
                )
            )

    cm = create_codemode_tool(runner=InlineRunner(), remote_required=False)
    root_model = StaticModel(
        [
            [
                ModelDelta(
                    tool_calls=[
                        HarnessToolCall(
                            id="cm1",
                            name="codemode",
                            arguments={"code": 'r = researcher(prompt="x")\noutput(r)'},
                        )
                    ]
                )
            ],
            [ModelDelta(text="Done via codemode")],
        ]
    )
    harness = AgentHarness(
        model="root-m",
        model_client=root_model,
        tools=[researcher, cm],
    )

    events = [event async for event in harness.run("Orchestrate")]

    assert events[-1].payload["text"] == "Done via codemode"
    completed = [
        e
        for e in events
        if e.type == HarnessEventType.TOOL_COMPLETED
        and e.payload.get("tool") == "codemode"
    ]
    assert completed[0].payload["result"]["value"] == {
        "delegated": "sub-agent synthesis"
    }
    assert harness.usage.turns >= 3
