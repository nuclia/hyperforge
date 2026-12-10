# Proposal: Flat agent configuration

Configure the harness directly on each agent. An agent has one harness configuration, so there is no separate `workflow` object or `harness:` wrapper. The agent ID selects what to run; `execution_mode` selects how it runs.

## Proposed standalone YAML

The sample in [`hyperforge/agents_config.yaml`](../hyperforge/agents_config.yaml) would become:

```yaml
default:
  title: "Research Assistant"
  description: "Standalone Hyperforge v2 agent"
  system_prompt: "You are a concise, helpful assistant."
  execution_mode: loop
  model: "chatgpt-azure-5.6-terra"
  toolkits:
    - toolkit: static
      namespace: docs
      title: "Reference Notes"
      context: "Reference notes for the research assistant."
  mcp:
    tool_name: Default
```

`default` is the agent ID. Standalone validates the agent fields and builds a `HarnessAgentConfig` from them. Settings such as toolkits, drivers, skills, rules, and usage limits live on the agent. `system_prompt` replaces the current `instructions` and `system_prompt` split. Both `loop` and `code` remain supported; `code` mode requires a `code` field, replacing `workflow_code` in the public config.

## MCP exposure

`mcp:` is an explicit opt-in to exposing the agent as one MCP tool at its existing agent-scoped endpoint. It holds the tool name, optional description and input schema, and any MCP authentication settings. If no input schema is supplied, use the existing default input schema. Omitting `mcp:` means the agent is not exported. The harness can still use its toolkit tools, including tools from upstream MCP servers, without exporting them as separately callable tools.

## Migration

1. Make the flat form canonical for new standalone configs. During the transition, continue reading existing `workflows:` configs with their current behavior. Reject configs that mix the legacy and flat forms for the same agent.
2. Convert agents with a single workflow by carrying forward the effective harness settings: resolve prompt and rules overrides, combine skills in their existing order, and preserve the MCP tool name, description, input schema, and auth settings. A conversion that would alter how an existing caller selects the workflow must retain a compatibility mapping until that caller migrates.
3. Keep multi-workflow agents on the compatibility path until their owners decide which entries become separate agents. Do not silently drop entries or change the tools available at existing MCP URLs.
4. Move the UI and API toward agent-scoped configuration and execution. Keep existing workflow routes and IDs for compatibility during the transition; retire them after callers and persisted configs have migrated. The public terminology can change without renaming database tables in the same release.
