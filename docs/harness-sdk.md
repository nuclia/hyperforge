# Harness SDK

The Hyperforge Harness SDK provides an asynchronous agent loop for applications
that need streaming model responses, validated tools, conversation persistence,
live events, usage limits, feedback, memory, and sub-agent delegation.

Import the framework from `hyperforge.harness_sdk`:

```python
from hyperforge.harness_sdk import AgentHarness
```

## Agent Loop

An `AgentHarness` run:

1. Loads or creates its conversation.
2. Adds the system prompt and user prompt to message history.
3. Streams a response from the configured `ModelClient`.
4. Executes any requested tools and returns their validated results to the model.
5. Repeats until the model returns a final text response.
6. Persists messages and lifecycle events through the configured storage.

Calls to `run()` on one harness are serialized. A harness instance can therefore
be reused for multiple turns in the same conversation.

For opt-in graph-based advice before each model decision and offline graph
evolution, see [Procedural Graphs](procedural-graphs.md). Guidance does not require
a context agent or change tool permissions.

## Creating an Agent

For a standard OpenAI-compatible Chat Completions API, pass the API's `/v1`
base URL to `OpenAIModelClient`. An API key is optional for local servers such as
LM Studio:

```python
import asyncio

from hyperforge.harness_sdk import AgentHarness, HarnessEventType, OpenAIModelClient


async def main() -> None:
    model_client = OpenAIModelClient(
        base_url="http://localhost:1234/v1",
        # api_key="your-api-key",  # Required by most hosted providers.
    )
    agent = AgentHarness(
        model="google/gemma-4-26b-a4b",
        model_client=model_client,
        system_prompt="You are a concise assistant.",
    )

    try:
        async for event in agent.run("Explain what an agent harness does."):
            if event.type == HarnessEventType.TEXT_DELTA:
                print(event.payload["text"], end="", flush=True)
    finally:
        await model_client.aclose()


asyncio.run(main())
```

The endpoint must implement streaming `POST /chat/completions` responses using
OpenAI's server-sent event format. The client also translates harness tools and
tool results to OpenAI function-calling messages. Optional generation settings
such as `temperature`, `max_tokens`, and `tool_choice` can be passed to
`OpenAIModelClient`.

### Nuclia

Hyperforge includes `NucliaModelClient`, which connects the harness to Nuclia's
chat-completions endpoint through Hyperforge's existing asynchronous NUA client:

```python
from hyperforge.harness_sdk import AgentHarness, HarnessEventType, NucliaModelClient


async def build_agent() -> AgentHarness:
    model_client = await NucliaModelClient.from_api_key("your-api-key")
    return AgentHarness(
        model="your-model",
        model_client=model_client,
        reasoning_effort="high",
        system_prompt="You are a concise support assistant.",
    )


async def answer(agent: AgentHarness, prompt: str) -> str:
    result = ""
    async for event in agent.run(prompt):
        if event.type == HarnessEventType.TURN_COMPLETED:
            result = event.payload["text"]
    return result
```

Close a `NucliaModelClient` created by the application during application
shutdown:

```python
await model_client.aclose()
```

Applications can provide another model integration by implementing
`ModelClient.stream()`. It receives the model name, complete message history,
registered tools, and execution context, and yields `ModelDelta` objects:

```python
from collections.abc import AsyncIterator

from hyperforge.harness_sdk import ModelDelta


class ApplicationModelClient:
    async def stream(
        self, *, model, reasoning_effort, messages, tools, execution_context
    ) -> AsyncIterator[ModelDelta]:
        # Translate messages and tools to the provider's API here.
        yield ModelDelta(text="Hello", input_tokens=10, output_tokens=1)
```

Custom adapters must preserve multiple system messages and message order,
including request-only procedural guidance appended to solver messages.

## Using Legacy Agents

The legacy engine can use the harness as its root orchestrator. Configure an
`agents` list instead of the retrieval pipeline stages; each configured legacy
agent contributes its published functions as namespaced harness tools:

```python
config = {
    "model": "your-model",
    "reasoning_effort": "high",
    "agents": [
        {"id": "docs", "module": "basic_ask", "sources": ["nuclia-docs"]},
    ],
    "drivers": [
        {
            "name": "Nuclia docs",
            "provider": "nucliadb",
            "identifier": "nuclia-docs",
            "config": {"url": "...", "kbid": "...", "key": "..."},
        }
    ],
    "rules": {"rules": ["Be concise"]},
    "memory": {},
    "workflow": {
        "id": "default",
        "name": "Default workflow",
        "description": None,
        "parameters": {},
    },
}

memory = await hyperforge.engine.main(
    config=config,
    question="How do I use the API?",
    loaded_modules=["hyperforge_nucliadb"],
    external_nua_api_key="...",
)
```

For example, an agent with ID `docs` that publishes `ask_agent` is exposed to
the model as `docs__ask_agent`.

Token values in streaming deltas are cumulative for one model request. The
harness records the largest reported values and aggregates them across the run.

## Defining Tools

A tool uses Pydantic models for its arguments and return value. Field
descriptions are included in the JSON Schema sent to the model.

```python
from pydantic import BaseModel, Field

from hyperforge.harness_sdk import AgentHarness, tool


class WeatherInput(BaseModel):
    city: str = Field(description="City for the weather lookup")


class WeatherOutput(BaseModel):
    summary: str


@tool(description="Get the current weather for a city.")
async def weather(
    harness: AgentHarness,
    input_value: WeatherInput,
) -> WeatherOutput:
    return WeatherOutput(summary=f"Sunny in {input_value.city}")


agent = AgentHarness(
    model="your-model",
    model_client=model_client,
    tools=[weather],
)
```

The `@tool` decorator creates a `HarnessTool` and infers its input and output
models from the handler annotations. The decorated tool remains callable, so
application code can use `await weather(harness, WeatherInput(city="Boston"))`
as it would call the original function. Direct `HarnessTool(...)` construction
is available when a decorator is not appropriate.
Nested JSON Schema references are flattened before schemas are sent to the model;
the emitted schema does not contain `$ref`, `$defs`, or `definitions`.
The harness validates model-provided arguments before calling the handler and
validates the result against its annotated return model. Missing or non-Pydantic
input and return annotations fail when the tool is constructed. Tool failures are
returned to the model as failed tool results so it can recover or answer differently.
Multiple tool calls from one model response run concurrently; their result
messages retain the model's original call order.

Tools marked `lazy_load=True` are registered for execution but omitted from the
model's initial tool list. The always-available `search_tools` and
`activate_tools` tools let the model discover matching lazy tools. Activation
returns each tool's full input schema, after which the model invokes it through
`call_tool(tool_name, arguments)`. Lazy schemas never change the provider-visible
tool list, preserving its prompt-cache prefix. Activation is persisted with the
conversation and restored when the harness resumes.

```python
@tool(description="Get the current weather for a city.", lazy_load=True)
async def weather(harness: AgentHarness, input_value: WeatherInput) -> WeatherOutput:
    return WeatherOutput(summary=f"Sunny in {input_value.city}")
```

`lazy_load` can also be passed directly to `HarnessTool`. Legacy published agent
functions support the same option on `FunctionDefinition`.

For a tool without arguments, define and use an empty Pydantic input model. Tool
handlers always receive a validated model instance; they never receive `None`.

Tools can attach typed context to their result by setting `context_type` and, if
needed, registering a schema and formatter with `register_context()`.

Tools, including Code Mode, are inherited by spawned sub-agents. Code Mode
resolves tools against the harness executing it, not a captured parent tool list.

## Skills and Toolkits

Attach `AgentSkill` instances (following the open [Agent Skills `SKILL.md` specification](https://agentskills.io/specification)) to `AgentHarness(skills=...)` to supply portable domain instructions and bundled reference files:

- Load skills from `SKILL.md` directories via `AgentSkill.from_directory(path)` / `load_skills_from_directory(root)` or parse/export Markdown via `AgentSkill.from_markdown()` / `to_markdown()`.
- `preload=True` injects the skill's instructions directly into the system prompt and immediately activates any matching `lazy_load` `allowed_tools`.
- `preload=False` (the default) advertises a compact `<available_skills>` catalog (`name` + `description`) and exposes the `load_skill` core tool. Calling `load_skill(name=...)` returns the full Markdown instructions, activates matching `lazy_load` `allowed_tools`, lists bundled `references/` / `assets/` resources (plus Hyperforge-specific `code_examples` when Code Mode is registered), and persists `SKILLS_LOADED` across conversation reloads. Calling `load_skill(name=..., resource_path=...)` reads bundled resources on demand.

Connector packages extend `BaseToolkit` (`hyperforge.harness_sdk.toolkits`) to bundle `HarnessTool`s alongside connector `AgentSkill`s. `assemble_toolkits()` preloads toolkits, scopes tools and skills to `namespace`, and ingests their bundled skills automatically when `ingest_skills=True`.

## Code Mode

Use `create_codemode_tool()` to orchestrate the agent's currently active external
tools with restricted Python. Application tools are available automatically;
inactive lazy tools and core agent tools (such as memory, tool discovery, and
agent spawning) are excluded. Use core agent tools directly, outside Code Mode.
Code Mode instances are also excluded to prevent recursive execution.

The Code Mode description does not repeat tool signatures or JSON schemas; the
model already sees each tool's definition. It includes a single example call
using one active tool, built from that tool's required arguments:

```python
result = list_data_catalog(query="...")
output(result)
```

Tool results are the tools' complete JSON outputs. Newly activated lazy tools
become callable on the next invocation. Python builtins such as `len`,
`range`, and `sum` remain available.

Optional `capabilities` are additional trusted Python utility functions, not
`HarnessTool` objects. Both synchronous and asynchronous functions are supported;
generated code calls either as an ordinary function, without `await`. Any iterable
is accepted and captured when the Code Mode tool is created. Utilities are not
registered as top-level agent tools. Their Python signatures, rather than JSON
schemas or repeated tool descriptions, are included in the Code Mode description.

```python
from hyperforge.harness_sdk import (
    AgentHarness,
    CodeModeExecutionLimiter,
    CodeModeLimits,
    create_codemode_tool,
)


def double_string(input_string: str) -> str:
    return input_string * 2


def times_two(input: int) -> int:
    return input * 2


code_mode = create_codemode_tool(
    capabilities=[double_string, times_two],
    limits=CodeModeLimits(
        max_source_bytes=64 * 1024,
        max_result_bytes=256 * 1024,
        max_cumulative_result_bytes=1024 * 1024,
        max_output_bytes=256 * 1024,
        max_nested_calls=10,
    ),
    execution_limiter=CodeModeExecutionLimiter(max_concurrent_executions=4),
    remote_required=True,
)

agent = AgentHarness(
    model="your-model",
    model_client=model_client,
    tools=[*application_tools, code_mode],
)
```

No capabilities are required: `create_codemode_tool()` makes active external
tools usable. Tool calls pass through `HarnessTool.execute()`, preserving
JSON Schema and Pydantic input/output validation. Results are the tool's complete
JSON-mode output, not its formatted context. **Do not put private fields in tool
outputs** just because a context formatter hides them. Remove such fields in the
tool itself if generated code must not see them.

Utility calls use normal Python argument binding, including defaults, positional-
only, and keyword-only arguments. Type annotations document utilities; they are
not runtime validators. Utilities run on the host and must be trusted, bounded
application functions; the sandbox does not restrict their implementation.
Utility results must contain only JSON worker values. Non-serializable values,
non-finite numbers, nested Pydantic models, and the reserved `__model__` key are
rejected. Tool and utility results share the same serialization and size limits.

Capability names must be unique ASCII public, non-keyword Python identifiers and must not
conflict with worker names such as `codemode`, `output`, `call`, `parallel`,
`emit_step`, `workflow_context`, `save`, `question`, `agent_id`, `dataclass`,
`Chunk`, `Context`, `List`, `Any`, `Dict`, `re`, or `math`.
Utility names must not collide with active tool names; collisions fail rather
than silently shadowing a tool. Function arguments named `agent_id` pass through
unchanged.

### Code Mode Workflow Primitives

Code Mode includes built-in primitives for authoring deterministic or hybrid
multi-stage workflows (such as preprocess $\rightarrow$ parallel retrieval $\rightarrow$
generation $\rightarrow$ postprocess/restart loops):

- `parallel([call(tool_fn, arg=...), ...])` dispatches multiple tool or
  capability calls concurrently on the host and returns their JSON results in
  call order while enforcing `max_nested_calls` and `UsageLimits.max_tool_calls`.
- `emit_step(title, reason="", value="")` emits a bounded `WORKFLOW_STEP` event
  attributed to the outer Code Mode invocation.
- `workflow_context` provides read-only JSON session state (`question`,
  `arguments`, `history`, `rules`, `user_info`).
- `AgentHarness.run_code_workflow(code, prompt, ...)` (or
  `HarnessAgentConfig(execution_mode="code", workflow_code=...)`) executes a
  workflow script inside a normal `AgentHarness` turn without an outer solver LLM
  request, normalizing `output({...})` through `WorkflowOutput` (`answer`,
  `citations`, `contexts`, `related_questions`, `visualizations`, `is_answered`).

`CodeModeLimits` applies source, per-call projected-result, cumulative
projected-result, final-output, and nested-call limits to each invocation.
Values are measured as UTF-8 JSON bytes where applicable, and the cumulative
cap must be at least the per-call cap. `CodeModeExecutionLimiter` provides
fail-fast admission control. The default instance is process-wide; pass one
shared application-owned instance to limit a particular run or group of tools.
Projected results are also preflighted against the fixed JSON packet ceiling,
using the raw callback value for isolated execution and the complete response
envelope for remote execution, before a completion event is emitted.
Existing runtime and memory limits remain configured through `UsageLimits`:

```python
from hyperforge.harness_sdk import UsageLimits

usage_limits = UsageLimits(
    max_tool_calls=20,
    max_codemode_runtime_seconds=30,
    max_codemode_memory_bytes=512 * 1024 * 1024,
)
```

The normal `max_tool_calls` count includes the outer Code Mode call and every
nested capability call exactly once. `max_nested_calls` independently bounds one
generated program. Generated code must call `output(value)` with exactly one
value, exactly once; a missing, empty, or repeated `output` call fails the
invocation. `print()` is unavailable and must not be used to return a result.
Assign the final value to a variable and finish with `output(result)`.
Generated code can use the provided capability functions and these common
built-ins: `abs`, `bool`, `bytes`, `chr`, `complex`, `divmod`, `float`, `hash`,
`hex`, `id`, `int`, `isinstance`, `issubclass`, `len`, `oct`, `ord`, `pow`,
`range`, `repr`, `round`, `slice`, `sorted`, `str`, `sum`, `tuple`, `zip`, `min`,
`max`, `any`, `all`, `map`, `filter`, `reversed`, `iter`, and `next`.
`math`, `re`, `statistics`, `itertools`, `decimal`, `datetime`, `collections`,
`heapq`, and `bisect` are available without
imports. You can use their public functions, constants, and classes, as well as
public methods and properties on objects defined by these modules:

```python
amount = decimal.Decimal('0.1').quantize(decimal.Decimal('0.01'))
match = re.search('(x+)', 'xxx')
counts = collections.Counter(['open', 'closed', 'open'])
output({'amount': str(amount), 'matched': match.group(1), 'top': counts.most_common(1)})
```

Imports, private attributes, and attributes on unapproved objects are unavailable.
Submodules are not automatically supported. Comprehensions and
generator expressions are supported.
Public methods on `list`, `dict`, `str`, and `tuple` are available, including
`list.append()`, `dict.get()`, `dict.items()`, `dict.update()`, and `str.upper()`.
You can also construct these types and assign or delete list/dictionary items
(including `collections` containers such as `Counter`, `defaultdict`, and
`deque`). Augmented item assignment (`x[k] += 1`) is unavailable; write
`x[k] = x[k] + 1`:

```python
result = query_data(sql='SELECT status, COUNT(*) AS count FROM resources.workorder GROUP BY status')
counts = []
for row in result['data'].get('rows', []):
    counts.append(row['count'])
summary = {}
summary['total'] = sum(counts)
output(summary)
```

Attribute assignment on modules, classes, and other objects is unavailable.
`str.format()` and `str.format_map()` remain unavailable; use string
concatenation or f-strings instead. Core agent tools remain excluded from Code Mode.

Convert `decimal.Decimal` results to strings (to preserve precision) or floats,
and `datetime` values to strings (for example with `.isoformat()`), before
returning them through `output()`, which accepts JSON values only.
Authorization, nested/global call limits, projected-result limits,
and invalid or repeated `output` attempts remain terminal even if generated code
catches the immediate callback error. An output attempt rejected by worker
transport serialization also remains terminal. The optional `question` input is
exposed to generated code as the worker's `question` variable.

Pass `runner=` to inject a custom `CodeModeRunner` for deterministic tests; the
default runner uses the remote sandbox, or the isolated local process when
`remote_required=False`. An injected runner bypasses the socket and token
fail-closed checks and owns its callback lifecycle. `remote_required=False`
always selects the isolated process even if ambient sandbox socket and token
settings are present.

Each nested call emits `TOOL_REQUESTED`, followed by `TOOL_COMPLETED` or
`TOOL_FAILED`, with a stable call ID. Event payloads have `codemode=true`,
`nested=true`, and the outer call's `parent_call_id`; `HarnessEvent` also stores
`parent_call_id` as a first-class field. Arguments and projected results are
sanitized. Arbitrary dictionaries use an ordered entry-list representation whose
keys contain only type and UTF-8 length metadata, so attacker-controlled keys are
not persisted and sensitive key names still cause recursive value redaction.
Sanitization emits at most 64 value nodes, 16 items per container, and six nested
container levels. A bounded `truncated` object records the reason and omitted item
count. All strings, including JSON-looking strings, are persisted only as type and
UTF-8 byte-count metadata and are never parsed. Failure payloads contain only the
exception type, and normal event fields preserve conversation, turn, agent, and
parent-agent context. Scalar actor, tenant, and user identifiers from
`execution_context` are copied into the nested payload. Marker strings and decimal
integers are limited to 1 KiB each, all marker values share a 4 KiB aggregate
budget, and marker floats must be finite; invalid context fails before generated
execution or nested event emission. Nested wrapper and tool-authored events retain
the turn that started the Code Mode invocation,
including events from callbacks that finish during a later harness turn. A nested
event persistence or publication failure is reported to generated code only as
`Code Mode capability failed` and remains invocation-terminal.

The outer Code Mode `TOOL_REQUESTED` event follows the standard harness event
contract and persists its raw `code` and `question` arguments. Applications must
not embed secrets in either field. The nested events described above are the
sanitized audit surface for capability calls and results.

The exported `codemode` convenience tool uses the same implementation and has
no additional utilities. It retains automatic remote/local selection for
compatibility: remote when a socket is configured, otherwise isolated local
execution (equivalent to `remote_required=None`).
Use the factory's default `remote_required=True` for production fail-closed
remote execution. `CodeModeCapability`, result adapters, and
`ToolInheritancePolicy` have been removed; register tools on the agent and pass
plain Python functions as additional capabilities instead.

Remote and isolated-process Code Mode execution move values over the bounded
JSON worker protocol. Values crossing those worker boundaries must be JSON
worker values; types such as `bytes`, sets, and dataclasses are rejected before
transport. Arbitrary Pydantic models, including root models and application
models with aliases, are also rejected; only the protocol's explicit model types
are encoded. Explicitly supported marked models such as `Context`, `RemiResponse`,
`WorkerError`, and `RestrictedPythonTask` retain their markers when nested in run
request local or global variables; the run envelope itself remains unmarked.
Plain dictionaries containing `__model__` are escaped unambiguously and remain
dictionaries after decoding, including dictionaries that resemble the escape
wrapper itself. Convert binary data to base64 strings in tool results. The legacy
local pool used by the restricted agent retains its existing pickle transport for
backward compatibility. Scoped requests redact generated-code exceptions to a
fixed generic error before they leave the worker. Generic legacy requests retain
detailed syntax and runtime errors by default.

### Code Mode Security

RestrictedPython reduces the available Python language surface. It is not a
security boundary. Production generated-code execution requires a separately
isolated OS process or container with a dedicated non-root identity, no network,
a read-only or minimal filesystem, dropped capabilities, no privilege
escalation, seccomp or an equivalent syscall policy, and CPU, memory, PID,
file-descriptor, and wall-clock limits. Keep the API process outside that
boundary.

Scoped Code Mode defaults to `remote_required=True`. It fails closed when
`SANDBOX_SOCKET` or `SANDBOX_TOKEN` is absent and never silently falls back to
local execution. The generic sandbox service can run without a token for
deployments that rely solely on Unix socket ACLs, but scoped Code Mode still
requires one; the socket ACL is an additional control, not a replacement for
token authentication. `remote_required=False` enables the isolated local
process and is intended only for deterministic tests and explicitly trusted
development environments.

Sandbox deployment controls and compatibility defaults are:

- `SANDBOX_MAX_CONCURRENT_SESSIONS` bounds authenticated worker sessions and
  concurrent authentication handshakes when configured. It is unset by default.
- `SANDBOX_MAX_SESSION_RUNTIME_SECONDS` and
  `SANDBOX_MAX_SESSION_MEMORY_BYTES` impose server-owned ceilings when
  configured. Both are unset by default for compatibility. Scoped
  Code Mode supplies per-request runtime and memory limits. The remote client
  bounds connections that have a requested or server runtime plus
  `SANDBOX_TIMEOUT_SLACK_SECONDS=10`.
- `SANDBOX_SOCKET_MODE=0600` restricts the socket to its owner.
- `SANDBOX_SOCKET_GROUP` optionally changes group ownership. Use an explicitly
  provisioned shared group with `SANDBOX_SOCKET_MODE=0660` when the API and
  sandbox run as different non-root users.
- `SANDBOX_METRICS_ENABLED=true`, `SANDBOX_METRICS_HOST=0.0.0.0`, and
  `SANDBOX_METRICS_PORT=8091` preserve the existing metrics endpoint. Set
  `SANDBOX_METRICS_ENABLED=false` to avoid creating an IP listener, or bind the
  endpoint to `127.0.0.1` when it does not need to be remotely scraped.
- Local process IPC and remote length-prefixed JSON messages are bounded;
  oversized run requests, callbacks, responses, and frames are rejected.

The generic sandbox server accepts tokenless sessions unless `SANDBOX_TOKEN` or
an application `token_verifier` is configured. Server-owned runtime, memory, and
concurrency enforcement likewise requires the deployment settings above. These
compatibility defaults do not weaken the scoped client factory's fail-closed
requirement for a socket and token when `remote_required=True`.

Place the socket in a dedicated directory writable only by the sandbox identity
and, when configured, the shared group. Provision the directory and group before
startup; do not make the socket or parent directory world-writable. Rotate
`SANDBOX_TOKEN` as a secret and restart both peers together during rotation.

## Usage Limits

All limits are disabled by default. Configure only the limits needed by the
application:

```python
from hyperforge.harness_sdk import AgentHarness, UsageLimits

agent = AgentHarness(
    model="your-model",
    model_client=model_client,
    usage_limits=UsageLimits(
        max_tool_calls=20,
        max_turns=10,
        max_input_tokens=100_000,
        max_output_tokens=20_000,
        max_time=120,
    ),
)
```

`max_turns` counts model requests in one `run()` call. `max_time` is in seconds
and covers model and tool work. A parent agent and its sub-agents share usage and
the same limits. Exceeding a limit raises `UsageLimitExceeded` and records a
failed turn event.

After a run, inspect `agent.usage` for `turns`, `tool_calls`, `input_tokens`, and
`output_tokens`. The Nuclia adapter uses the provider's raw model token counts when
available and falls back to the legacy prompt/completion counts for older responses.
`nuclia_input_tokens` and `nuclia_output_tokens` contain the separate Nuclia
accounting units used to measure cost when the API reports them.

## Conversations and Storage

Pass a `conversation_id` to continue a known conversation. Agent IDs are
internal implementation details and are never supplied by application code.

```python
from hyperforge.harness_sdk import AgentHarness, InMemoryHarnessStorage

storage = InMemoryHarnessStorage()

first = AgentHarness(
    model="your-model",
    model_client=model_client,
    conversation_id="support-thread-42",
    storage=storage,
)
async for _ in first.run("My order is late"):
    pass

resumed = AgentHarness(
    model="your-model",
    model_client=model_client,
    conversation_id="support-thread-42",
    storage=storage,
)
await resumed.load(create=False)
async for _ in resumed.run("What should I do next?"):
    pass
```

`InMemoryHarnessStorage` is process-local and intended for tests and ephemeral
agents. Production applications should implement `HarnessStorageProtocol` with
durable conversation, event, and memory storage. `create_agent()` is a convenience
function that constructs and loads an agent in one call.

With procedural guidance enabled, reload restores root procedural steps only
with the same pinned graph version. Missing or different conversation graph
metadata, or a mismatched root procedural step, disables procedural runtime
(including `single_action`) for that harness instance and completes normal
conversation replay. Stored metadata and events are preserved; the procedural
trajectory is cleared. This is independent of `failure_policy`, which applies
only to guidance request failures. Matching conversations resume unchanged.
Start a new conversation to use a new graph, not to continue the existing one
unguided; see [Conversation Reload](procedural-graphs.md#conversation-reload).

Conversation metadata can be supplied under `conversation_metadata` in the
execution context:

```python
agent = AgentHarness(
    model="your-model",
    model_client=model_client,
    execution_context={
        "user_id": "user-42",
        "conversation_metadata": {"tenant": "acme"},
    },
)
```

The complete `execution_context` is also passed to the model client.

## Streaming Events

Iterate `run()` to receive text and reasoning deltas,
model and tool lifecycle events, inbox activity, feedback activity, and the final
turn event:

```python
import asyncio

from hyperforge.harness_sdk import HarnessEventType


async def run_with_events(agent: AgentHarness, prompt: str) -> str:
    result = "interrupted"
    async with agent:
        async for event in agent.run(prompt):
            if event.type == HarnessEventType.TEXT_DELTA:
                send_to_client(event.payload["text"])
            elif event.type == HarnessEventType.TURN_COMPLETED:
                result = event.payload["text"]
    return result
```

`TEXT_DELTA` and `REASONING_DELTA` events are live-only. Other events are
persisted. Use `history()` to iterate over persisted conversation events.

`run()` owns one turn-scoped event queue and supports one consumer. Event
publication never waits for the consumer. If the consumer falls behind by
`event_queue_size` events, additional `TEXT_DELTA` and `REASONING_DELTA` events
are dropped; persisted lifecycle events remain lossless. Events from child agents
may interleave, but `turn_id`, `agent_id`, and `parent_agent_id` identify their
origin. Events emitted through `ToolCallContext.emit()` carry its
`parent_call_id`; each call receives its own context, so use `context.emit()`
when an event should be attributed to the current call. Scoped Code Mode contexts
also preserve their originating turn for delayed callback events. Use
`async with agent` when a caller may stop consuming early so the active turn and
descendants are cleaned up.

At most four agents run concurrently in a conversation by default, including
the root agent. Configure `max_concurrent_agents` to change this limit. When the
limit is reached, `spawn_agent` returns `concurrency_limit_reached` and identifies
children the caller can pass to `wait_agent`; it does not start another agent.

## Steering and Interrupting

`steer()` adds a message while the run is active. The message is delivered before
the next model request:

```python
await agent.steer("Prefer a concise answer")
```

`interrupt()` stops active model work, tool calls, and descendant agents:

```python
async for event in agent.run("Perform a long task"):
    agent.interrupt()
    if event.type == HarnessEventType.TURN_INTERRUPTED:
        break
```

External task cancellation remains regular `asyncio` cancellation and is
re-raised rather than converted to an interrupted result.

## Feedback

Enable the built-in `feedback` tool when the model should be able to ask the
application for input:

```python
agent = AgentHarness(
    model="your-model",
    model_client=model_client,
    feedback_enabled=True,
)

async for event in agent.run("Prepare the report"):
    if event.type == HarnessEventType.FEEDBACK_REQUESTED:
        await agent.respond_feedback(event.payload["request_id"], "Use markdown")
```

Feedback requests time out after five minutes when invoked through the built-in
tool. `request_feedback()` is also available for application-defined tools that
need a custom schema or timeout.

## Memory and Compaction

The following core tools are available to the model by default:

- `remember`, `recall`, and `forget` manage records through the configured storage.
- `compact` replaces current history with the system prompt and a model-authored summary.
- `spawn_agent`, `send_message`, and `wait_agent` coordinate sub-agents.

Disable core tools that should not be available to an agent:

```python
agent = AgentHarness(
    model="your-model",
    model_client=model_client,
    disabled_core_tools={"remember", "forget", "spawn_agent"},
)
```

Memory scope is an application-defined string. A production storage
implementation is responsible for enforcing tenant and user isolation.

## Sub-Agents

The model can call `spawn_agent` with a self-contained prompt, then call
`wait_agent` with the returned internal ID. It can use `send_message` to steer a
running child. Children inherit the model client, model, external tools whose
inheritance policy is `INHERIT`, execution context, storage, and usage limits.
They start with isolated history unless `include_history=true` is requested.
Included history contains the current system and user messages but never an
incomplete spawn tool exchange.

Delegation is limited to depth one by default. Set `max_spawn_depth` on the
root harness to change the limit; an agent at the limit does not advertise the
`spawn_agent` tool. Children are turn-scoped and are stopped when the parent turn
completes, fails, times out, or is interrupted.

Internal child IDs are only handles for these core tools. They are not part of
the application-facing agent or storage API.

## Adapting Existing Hyperforge Agents

`AgentHarness.to_tools()` converts an existing Hyperforge agent's
`__published_functions__` into harness tools. Each published function becomes one
tool with its configured name, description, and complete parameter schema. Use a
namespace when combining agents that publish the same function name.

```python
from hyperforge.harness_sdk import AgentHarness
from hyperforge_perplexity import PerplexityAgent


perplexity = PerplexityAgent(
    config=perplexity_config,
)

agent = AgentHarness(
    model="your-model",
    model_client=model_client,
    tools=AgentHarness.to_tools(perplexity, namespace="perplexity") + [application_tool],
    system_prompt=(
        "Use `perplexity__internet_search` when the answer requires current information."
    ),
    execution_context={
        "drivers": {
            perplexity_config.source: perplexity_driver,
        }
    },
)

answer = ""
async for event in agent.run("What changed in Python this week?"):
    if event.type == HarnessEventType.TURN_COMPLETED:
        answer = event.payload["text"]
```

The conversion uses each `FunctionDefinition` in `__published_functions__` and
the corresponding instance method. Model arguments are validated from the
published JSON schema and method annotations. Framework-only `memory` and
`manager` arguments are omitted from the model-facing tool schema. Schema
constraints such as enums, nested objects, defaults, bounds, and
`additionalProperties` are preserved and references are flattened.

On every tool call, the compatibility layer:

- Creates a fresh no-op `QuestionMemory` for the harness conversation.
- Creates a compatibility `Manager` that shares the NUA client when the harness
  uses `NucliaModelClient`.
- Adds prebuilt drivers from `execution_context["drivers"]`.
- Calls the published method and returns its result as structured tool context.

For a custom `ModelClient`, pass an existing `Manager` to `to_tools()` or provide
an asynchronous NUA client as `execution_context["nua_client"]`. The harness model
loop still uses chat completions; the manager exists only for unchanged legacy
published functions that call the established manager API.

Agents that discover published functions asynchronously can use
`preload_published_agent_to_tools()` with an existing manager.

Agents whose published functions only use `manager.nua` require no extra manager
configuration. Agents such as Perplexity that use `manager.drivers` need their
initialized drivers passed through `execution_context` as shown above.

`to_tools()` raises `TypeError` when the agent has no published functions or a
published function does not map to a callable method. `HarnessAgentToTool`
remains available for exceptional agents that need custom memory construction or
result adaptation.

## Testing Applications

Use a small `ModelClient` test double that yields deterministic `ModelDelta`
objects. This exercises the real message, tool, event, and persistence loop
without making a model request:

```python
from collections.abc import AsyncIterator

from hyperforge.harness_sdk import AgentHarness, ModelDelta


class TestModel:
    async def stream(self, **kwargs) -> AsyncIterator[ModelDelta]:
        yield ModelDelta(text="test answer", input_tokens=2, output_tokens=2)


async def test_agent_answer() -> None:
    agent = AgentHarness(model="test", model_client=TestModel())
    events = [event async for event in agent.run("question")]
    assert events[-1].payload["text"] == "test answer"
```

For tool-loop tests, return a `HarnessToolCall` from the first model request and a
final text delta after the harness appends the tool result. See
`hyperforge/tests/harness_sdk/` for complete happy-path examples.
