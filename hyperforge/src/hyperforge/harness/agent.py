import json
from typing import Any, cast

from hyperforge.configure import (
    create_toolkit_instance,
    get_registered_skills,
)
from hyperforge.harness.bridge import HarnessEventBridge
from hyperforge.harness.config import HarnessAgentConfig
from hyperforge.harness.turn import InteractionChannel, TurnRequest, TurnResult
from hyperforge.harness_sdk import (
    AgentHarness,
    AgentSkill,
    BaseToolkit,
    HarnessAuditProtocol,
    HarnessMemoryProtocol,
    HarnessMessage,
    HarnessStorageProtocol,
    NucliaChatCompletionsClient,
    NucliaModelClient,
    OpenAIChatCompletionsClient,
    ToolkitRuntime,
    assemble_toolkits,
    codemode,
    create_codemode_tool,
)
from hyperforge.llm import AsyncLocalOpenAIClient, AsyncNuaClient
from hyperforge.manager import Manager
from hyperforge.prompts import prompt_config_to_skill, render_prompt_config


class HarnessAgent:
    def __init__(
        self,
        config: HarnessAgentConfig,
        toolkits: list[BaseToolkit[Any]] | None = None,
        *,
        storage: HarnessStorageProtocol | None = None,
        harness_memory: HarnessMemoryProtocol | None = None,
        audit_sink: HarnessAuditProtocol | None = None,
        account: str = "default",
    ) -> None:
        self.config = config
        self.toolkits = toolkits or []
        self.storage = storage
        self.harness_memory = harness_memory
        self.audit_sink = audit_sink
        self.account = account

    @classmethod
    async def from_config_class(
        cls,
        config: HarnessAgentConfig,
        *,
        storage: HarnessStorageProtocol | None = None,
        harness_memory: HarnessMemoryProtocol | None = None,
        audit_sink: HarnessAuditProtocol | None = None,
        account: str = "default",
    ) -> "HarnessAgent":
        toolkits = [
            await create_toolkit_instance(toolkit_config)
            for toolkit_config in config.toolkits
        ]
        return cls(
            config,
            toolkits,
            storage=storage,
            harness_memory=harness_memory,
            audit_sink=audit_sink,
            account=account,
        )

    async def __call__(
        self,
        request: TurnRequest,
        manager: Manager,
        channel: InteractionChannel | None = None,
    ) -> TurnResult:
        if isinstance(manager.nua, AsyncLocalOpenAIClient):
            model_client = NucliaModelClient(
                OpenAIChatCompletionsClient(
                    base_url=manager.nua.base_url,
                    headers=manager.nua.headers,
                    http_client=manager.nua.http_client,
                    timeout=manager.nua.timeout,
                ),
                reasoning_effort=None,
                max_tokens=None,
            )
        else:
            model_client = NucliaModelClient(
                NucliaChatCompletionsClient(cast(AsyncNuaClient, manager.nua))
            )

        effective_rules = request.rules or list(self.config.rules.rules)
        rules_list = [
            rule if isinstance(rule, str) else rule.prompt
            for rule in effective_rules
            if isinstance(rule, str) or rule.prompt
        ]
        agent_context: dict[str, Any] = {
            "question": request.question,
            "arguments": dict(request.arguments),
            "history": [],
            "rules": [rule for rule in rules_list if rule is not None],
            "user_info": dict(request.user_info),
        }
        conv_metadata: dict[str, Any] = {
            "account": request.account_id or self.account,
            "agent_id": request.agent_id,
            "config_id": request.config_id,
            "question_id": request.question_id,
        }
        if self.config.description:
            conv_metadata["task_description"] = self.config.description

        execution_context: dict[str, Any] = {
            "user_id": request.user_info.get("id", "system"),
            "conversation_metadata": conv_metadata,
            "turn": request,
            "channel": channel,
            "headers": dict(request.headers),
            "manager": manager,
            "drivers": manager.drivers,
            "nua_client": manager.nua,
            "agent_context": agent_context,
        }
        runtime = ToolkitRuntime(
            drivers=manager.drivers,
            model_client=model_client,
            nua_client=manager.nua,
            execution_context=execution_context,
        )
        tools, toolkit_skills = await assemble_toolkits(self.toolkits, runtime=runtime)

        configured_codemode = (
            create_codemode_tool(
                limits=self.config.codemode_limits,
                remote_required=None,
            )
            if self.config.codemode_limits is not None
            else codemode
        )
        if self.config.codemode_enabled or self.config.execution_mode == "code":
            tools.append(configured_codemode)

        skills = self._collect_skills(toolkit_skills, request)
        system_prompt = self._build_system_prompt(request, effective_rules)

        disabled_core_tools = list(self.config.disabled_core_tools)
        if self.harness_memory is None:
            disabled_core_tools.extend(["remember", "recall", "forget"])

        harness = AgentHarness(
            model=self.config.model or "code-workflow",
            model_client=model_client,
            reasoning_effort=self.config.reasoning_effort,
            tools=tools,
            skills=skills,
            system_prompt=system_prompt,
            conversation_id=request.session_id,
            disabled_core_tools=disabled_core_tools,
            storage=self.storage,
            memory=self.harness_memory,
            execution_context=execution_context,
            feedback_enabled=self.config.feedback_enabled,
            usage_limits=self.config.usage_limits,
            procedural_guidance=self.config.procedural_guidance,
            procedural_graph_version_id=self.config.procedural_graph_version_id,
            audit_sink=self.audit_sink,
        )
        if self.storage is not None:
            await harness.load(create=True)

        if request.chat_history is not None:
            harness.messages.clear()
            harness.add_messages(
                msg
                for qa in request.chat_history
                for msg in (
                    HarnessMessage(role="user", content=qa.question),
                    HarnessMessage(role="assistant", content=qa.answer),
                )
            )

        agent_context["history"] = [
            {"role": msg.role, "content": msg.content}
            for msg in harness.messages
            if msg.role in {"user", "assistant"} and isinstance(msg.content, str)
        ]

        bridge = HarnessEventBridge(harness, request, channel)
        async with harness:
            if self.config.execution_mode == "code":
                assert self.config.code is not None
                event_stream = harness.run_code(
                    self.config.code,
                    request.question,
                    codemode_tool=configured_codemode,
                    arguments=request.arguments,
                )
            else:
                event_stream = harness.run(request.question)
            async for event in event_stream:
                await bridge.handle_event(event)
        result = await bridge.finalize()
        if harness.last_audit_episode_id is not None:
            request.user_info["last_audit_episode_id"] = harness.last_audit_episode_id
        return result

    def _collect_skills(
        self, toolkit_skills: list[AgentSkill], request: TurnRequest
    ) -> list[AgentSkill]:
        by_name: dict[str, AgentSkill] = {}
        for registered in get_registered_skills():
            by_name[registered.name] = registered
        for toolkit_skill in toolkit_skills:
            by_name[toolkit_skill.name] = toolkit_skill
        if self.config.expose_prompts_as_skills:
            for prompt in self.config.prompts:
                if prompt.prompt_id and prompt.prompt_id == self.config.prompt_id:
                    continue
                if prompt.name == self.config.prompt_id:
                    continue
                converted = prompt_config_to_skill(
                    prompt,
                    arguments=request.arguments or None,
                    preload=False,
                )
                by_name[converted.name] = converted
        for explicit in self.config.skills:
            by_name[explicit.name] = explicit
        return list(by_name.values())

    def _build_system_prompt(
        self, request: TurnRequest, effective_rules: list[Any]
    ) -> str:
        system_prompt = self.config.system_prompt
        if self.config.prompt_id is not None:
            selected = next(
                (
                    item
                    for item in self.config.prompts
                    if item.prompt_id == self.config.prompt_id
                    or item.name == self.config.prompt_id
                ),
                None,
            )
            if selected is None:
                raise ValueError(f"Unknown prompt_id: {self.config.prompt_id}")
            rendered = render_prompt_config(selected, request.arguments)
            system_prompt = f"{system_prompt}\n\n{rendered}"

        rules = [
            rule if isinstance(rule, str) else rule.prompt
            for rule in effective_rules
            if isinstance(rule, str) or rule.prompt
        ]
        if rules:
            system_prompt += "\n\nRules:\n" + "\n".join(f"- {rule}" for rule in rules)
        if request.arguments:
            parsed_args: dict[str, Any] = {}
            for key, raw_val in request.arguments.items():
                if isinstance(raw_val, str) and raw_val[:1] in {"{", "["}:
                    try:
                        parsed_args[key] = json.loads(raw_val)
                        continue
                    except json.JSONDecodeError:
                        pass
                parsed_args[key] = raw_val
            formatted_args = json.dumps(
                parsed_args, indent=2, ensure_ascii=False, sort_keys=True
            )
            system_prompt += (
                "\n\n<CONTEXT_PARAMETERS>\n"
                "Structured context parameters provided for this invocation:\n"
                f"{formatted_args}\n"
                "</CONTEXT_PARAMETERS>"
            )
        return system_prompt
