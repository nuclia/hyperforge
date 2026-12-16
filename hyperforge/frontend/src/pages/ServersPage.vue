<template>
  <div class="servers-page">
    <!-- Top Protocol Bar -->
    <div class="top-bar">
      <div class="top-bar-left">
        <h1 class="page-title">Protocol Servers</h1>
        <div class="protocol-tabs">
          <button
            class="proto-tab"
            :class="{ 'proto-tab--active': activeTabMode === 'mcp' }"
            @click="activeTabMode = 'mcp'"
          >
            <span>MCP Servers</span>
            <span class="count-pill">{{ serversStore.mcpServers.length }}</span>
          </button>
          <button
            class="proto-tab"
            :class="{ 'proto-tab--active': activeTabMode === 'a2a' }"
            @click="activeTabMode = 'a2a'"
          >
            <span>A2A Servers</span>
            <span class="count-pill">{{ serversStore.a2aServers.length }}</span>
          </button>
        </div>
      </div>

      <div class="top-bar-right">
        <span v-if="copiedLabel" class="copied-toast">Copied {{ copiedLabel }}</span>
        <button class="btn-ghost" @click="serversStore.loadAll()">↻ Refresh</button>
        <button class="btn-primary" @click="openCreateServerModal">
          + New {{ activeTabMode === 'mcp' ? 'MCP' : 'A2A' }} Server
        </button>
      </div>
    </div>

    <div v-if="actionError || serversStore.error" class="error-banner">
      <span>⚠ {{ actionError || serversStore.error }}</span>
      <button class="banner-dismiss" @click="clearErrors">✕</button>
    </div>

    <!-- Main Split Workspace -->
    <div class="workspace">
      <!-- Left Server List Sidebar -->
      <aside class="server-list-pane">
        <template v-if="activeTabMode === 'mcp'">
          <div v-if="serversStore.mcpServers.length === 0" class="sidebar-empty">
            No MCP servers yet. Create one to expose toolkits, wrapped agents, and prompts.
          </div>
          <div
            v-for="srv in serversStore.mcpServers"
            :key="srv.server_id"
            class="server-item"
            :class="{ 'server-item--active': srv.server_id === serversStore.activeMcpServerId }"
            @click="selectMcpServer(srv.server_id)"
          >
            <div class="server-item-top">
              <span
                class="status-dot"
                :class="srv.enabled ? 'status-dot--on' : 'status-dot--off'"
              />
              <span class="server-item-name">{{ srv.name }}</span>
            </div>
            <div class="server-item-id mono">{{ srv.server_id }}</div>
            <div class="server-item-meta">
              <span>{{ srv.toolkits.length }} toolkits</span>
              <span>·</span>
              <span>{{ srv.agent_tools.length }} agent tools</span>
              <span>·</span>
              <span>{{ srv.prompts.length }} prompts</span>
            </div>
          </div>
        </template>

        <template v-else>
          <div v-if="serversStore.a2aServers.length === 0" class="sidebar-empty">
            No A2A servers yet. Create one to publish agents as A2A skills.
          </div>
          <div
            v-for="srv in serversStore.a2aServers"
            :key="srv.server_id"
            class="server-item"
            :class="{ 'server-item--active': srv.server_id === serversStore.activeA2aServerId }"
            @click="selectA2aServer(srv.server_id)"
          >
            <div class="server-item-top">
              <span
                class="status-dot"
                :class="srv.enabled ? 'status-dot--on' : 'status-dot--off'"
              />
              <span class="server-item-name">{{ srv.name }}</span>
            </div>
            <div class="server-item-id mono">{{ srv.server_id }}</div>
            <div class="server-item-meta">
              <span>
                {{ srv.skills.filter((s) => s.enabled).length }}/{{ srv.skills.length }}
                skills enabled
              </span>
            </div>
          </div>
        </template>
      </aside>

      <!-- Right Detail Pane: MCP -->
      <main v-if="activeTabMode === 'mcp'" class="detail-pane">
        <div v-if="!mcpServer" class="empty-detail">
          <div class="empty-icon">⇄</div>
          <h3>MCP Server Studio</h3>
          <p>
            Create multiple Streamable HTTP MCP servers with custom context parameters,
            filtered toolkits, wrapped agent tools, and parameterized prompts.
          </p>
          <button class="btn-primary" @click="openCreateServerModal">
            + Create First MCP Server
          </button>
        </div>

        <template v-else>
          <!-- MCP Detail Header -->
          <div class="detail-header">
            <div class="detail-header-left">
              <div class="title-row">
                <h2 class="detail-title">{{ mcpDraft.name || mcpServer.name }}</h2>
                <code class="id-badge">{{ mcpServer.server_id }}</code>
                <label class="inline-toggle">
                  <input
                    type="checkbox"
                    :checked="mcpDraft.enabled"
                    @change="onToggleMcpEnabled(($event.target as HTMLInputElement).checked)"
                  />
                  <span>{{ mcpDraft.enabled ? 'Enabled' : 'Disabled' }}</span>
                </label>
              </div>
              <div class="endpoint-bar">
                <span class="ep-label">MCP Endpoint:</span>
                <code class="ep-url">{{ mcpEndpointUrl(mcpServer.server_id) }}</code>
                <button
                  class="copy-btn"
                  @click="copyText(mcpEndpointUrl(mcpServer.server_id), 'MCP URL')"
                >
                  Copy
                </button>
              </div>
            </div>
            <div class="detail-header-actions">
              <button
                class="btn-danger-ghost"
                @click="confirmDeleteMcp(mcpServer.server_id)"
              >
                Delete
              </button>
              <button
                class="btn-primary"
                :disabled="serversStore.saving"
                @click="saveMcpOverview"
              >
                {{ serversStore.saving ? 'Saving…' : 'Save Server' }}
              </button>
            </div>
          </div>

          <!-- MCP Sub-tabs -->
          <div class="subtabs">
            <button
              v-for="tab in mcpTabs"
              :key="tab.id"
              class="subtab"
              :class="{ 'subtab--active': activeMcpSubtab === tab.id }"
              @click="switchMcpSubtab(tab.id)"
            >
              {{ tab.label }}
              <span v-if="tab.count !== undefined" class="subtab-badge">
                {{ tab.count }}
              </span>
            </button>
          </div>

          <!-- Tab 1: Overview & Server Context Parameters -->
          <div v-if="activeMcpSubtab === 'overview'" class="subtab-body">
            <div class="card-section">
              <h3 class="card-heading">Server Metadata & Instructions</h3>
              <div class="field-grid">
                <div class="form-field">
                  <label class="form-label">Server Name</label>
                  <input v-model="mcpDraft.name" class="form-input" />
                </div>
                <div class="form-field">
                  <label class="form-label">Version</label>
                  <input v-model="mcpDraft.version" class="form-input mono" />
                </div>
              </div>
              <div class="form-field" style="margin-top: 12px">
                <label class="form-label">Description</label>
                <input
                  v-model="mcpDraft.description"
                  class="form-input"
                  placeholder="Short summary of this MCP server"
                />
              </div>
              <div class="form-field" style="margin-top: 12px">
                <label class="form-label">
                  MCP Instructions
                  <span class="hint">(sent to MCP clients in InitializeResult)</span>
                </label>
                <textarea
                  v-model="mcpDraft.instructions"
                  class="form-input"
                  rows="3"
                  placeholder="Guidance for MCP clients using this server's tools and prompts…"
                />
              </div>
            </div>

            <!-- MCP Server Parameters & Context Injection -->
            <div class="card-section">
              <div class="card-heading-row">
                <div>
                  <h3 class="card-heading">MCP Server Parameters & Context Injection</h3>
                  <p class="card-sub">
                    Define server-level parameters and choose whether to inject them into the execution context
                    (<code>agent_context["arguments"]</code> &amp; <code>&lt;CONTEXT_PARAMETERS&gt;</code>) of every wrapped agent tool, toolkit tool, and prompt on this server.
                  </p>
                </div>
                <button type="button" class="btn-secondary" @click="addServerParam">
                  + Add Parameter
                </button>
              </div>

              <div v-if="mcpDraft.parameters.length === 0" class="inline-empty">
                No server-level parameters configured. Click <strong>+ Add Parameter</strong> to define context values such as environment, tenant, or scope.
              </div>

              <div v-else class="server-param-table">
                <div class="sp-header">
                  <span>Parameter Name</span>
                  <span>Value</span>
                  <span>Description</span>
                  <span>Inject in Context</span>
                  <span></span>
                </div>
                <div
                  v-for="(param, idx) in mcpDraft.parameters"
                  :key="idx"
                  class="sp-row"
                >
                  <input
                    v-model="param.name"
                    class="form-input mono"
                    placeholder="e.g. environment"
                  />
                  <input
                    v-model="param.value"
                    class="form-input mono"
                    placeholder="e.g. production"
                  />
                  <input
                    v-model="param.description"
                    class="form-input"
                    placeholder="Optional note"
                  />
                  <label class="chk-pill">
                    <input v-model="param.inject_in_context" type="checkbox" />
                    <span>{{ param.inject_in_context ? 'Injected' : 'Off' }}</span>
                  </label>
                  <button
                    type="button"
                    class="icon-del"
                    title="Remove parameter"
                    @click="mcpDraft.parameters.splice(idx, 1)"
                  >
                    ✕
                  </button>
                </div>
              </div>
            </div>
          </div>

          <!-- Tab 2: Exposed Toolkits & Drivers -->
          <div v-else-if="activeMcpSubtab === 'toolkits'" class="subtab-body">
            <div class="card-section">
              <div class="card-heading-row">
                <div>
                  <h3 class="card-heading">Exposed Toolkits & Tool Filtering</h3>
                  <p class="card-sub">
                    Attach registered Hyperforge toolkits and control which tools are enabled or hidden on this MCP server.
                  </p>
                </div>
                <button class="btn-primary" @click="openAddToolkit">
                  + Expose Toolkit
                </button>
              </div>

              <div v-if="mcpServer.toolkits.length === 0" class="inline-empty">
                No toolkits attached yet.
              </div>
              <div v-else class="entity-grid">
                <div
                  v-for="tk in mcpServer.toolkits"
                  :key="tk.id || tk.namespace || tk.toolkit"
                  class="entity-card"
                >
                  <div class="entity-card-top">
                    <div>
                      <span class="entity-title">
                        {{ tk.title || tk.namespace || tk.toolkit }}
                      </span>
                      <code class="badge-code">{{ tk.toolkit }}</code>
                      <code v-if="tk.namespace" class="badge-ns">
                        ns: {{ tk.namespace }}
                      </code>
                    </div>
                    <div class="entity-actions">
                      <button class="btn-xs" @click="openEditToolkit(tk)">Edit</button>
                      <button
                        class="btn-xs btn-xs--danger"
                        @click="onDeleteToolkit(tk)"
                      >
                        Remove
                      </button>
                    </div>
                  </div>
                  <div class="entity-chips">
                    <span v-if="tk.source_agent_id" class="meta-chip">
                      Drivers from agent: <code>{{ tk.source_agent_id }}</code>
                    </span>
                    <span
                      v-if="tk.enabled_tools === null || tk.enabled_tools === undefined"
                      class="meta-chip meta-chip--ok"
                    >
                      All tools enabled
                    </span>
                    <span
                      v-else
                      class="meta-chip meta-chip--info"
                    >
                      Allowlist: {{ tk.enabled_tools.join(', ') || 'none' }}
                    </span>
                    <span
                      v-if="tk.disabled_tools.length > 0"
                      class="meta-chip meta-chip--warn"
                    >
                      Disabled: {{ tk.disabled_tools.join(', ') }}
                    </span>
                  </div>
                </div>
              </div>
            </div>

            <div class="card-section">
              <div class="card-heading-row">
                <div>
                  <h3 class="card-heading">Server-Scoped Drivers</h3>
                  <p class="card-sub">
                    Dedicated connector credentials owned by this MCP server for direct toolkit execution.
                  </p>
                </div>
                <button class="btn-secondary" @click="showMcpDriverModal = true">
                  + Add Server Driver
                </button>
              </div>

              <div v-if="mcpServer.drivers.length === 0" class="inline-empty">
                No server-scoped drivers configured.
              </div>
              <div v-else class="entity-grid">
                <div
                  v-for="drv in mcpServer.drivers"
                  :key="drv.id || drv.identifier"
                  class="entity-card"
                >
                  <div class="entity-card-top">
                    <div>
                      <span class="entity-title">{{ drv.name || drv.identifier }}</span>
                      <code class="badge-code">{{ drv.identifier }}</code>
                      <span class="badge-ns">{{ drv.provider }}</span>
                    </div>
                    <button
                      class="btn-xs btn-xs--danger"
                      @click="onDeleteDriver(drv.id || drv.identifier)"
                    >
                      Remove
                    </button>
                  </div>
                </div>
              </div>
            </div>
          </div>

          <!-- Tab 3: Wrapped Agent Tools -->
          <div v-else-if="activeMcpSubtab === 'agents'" class="subtab-body">
            <div class="card-section">
              <div class="card-heading-row">
                <div>
                  <h3 class="card-heading">Agents Wrapped as MCP Tools</h3>
                  <p class="card-sub">
                    Expose existing Hyperforge agents as callable MCP tools with custom input parameters injected into the agent's context loop.
                  </p>
                </div>
                <button class="btn-primary" @click="openAddAgentTool">
                  + Wrap Agent as Tool
                </button>
              </div>

              <div v-if="mcpServer.agent_tools.length === 0" class="inline-empty">
                No wrapped agent tools configured yet.
              </div>
              <div v-else class="entity-grid">
                <div
                  v-for="at in mcpServer.agent_tools"
                  :key="at.id || at.tool_name"
                  class="entity-card"
                >
                  <div class="entity-card-top">
                    <div>
                      <code class="entity-tool-name">{{ at.tool_name }}</code>
                      <span class="arrow-sep">→</span>
                      <code class="badge-code">agent: {{ at.agent_id }}</code>
                    </div>
                    <div class="entity-actions">
                      <button class="btn-xs" @click="openEditAgentTool(at)">Edit</button>
                      <button
                        class="btn-xs btn-xs--danger"
                        @click="onDeleteAgentTool(at)"
                      >
                        Remove
                      </button>
                    </div>
                  </div>
                  <p class="entity-desc">{{ at.description }}</p>
                  <div class="entity-chips">
                    <span class="meta-chip meta-chip--info">
                      Context: {{
                        at.context_mapping === 'all'
                          ? 'All parameters injected'
                          : `Selected (${at.context_parameters.join(', ') || 'none'})`
                      }}
                    </span>
                    <span class="meta-chip">Session: {{ at.session_mode }}</span>
                    <span
                      v-for="p in at.parameters ?? []"
                      :key="p.name"
                      class="param-badge"
                    >
                      {{ p.name }}: {{ p.type }}{{ p.required ? '*' : '' }}
                    </span>
                  </div>
                </div>
              </div>
            </div>
          </div>

          <!-- Tab 4: Prompts -->
          <div v-else-if="activeMcpSubtab === 'prompts'" class="subtab-body">
            <div class="card-section">
              <div class="card-heading-row">
                <div>
                  <h3 class="card-heading">MCP Prompts</h3>
                  <p class="card-sub">
                    Reusable prompt templates with typed arguments exposed via <code>prompts/list</code> and <code>prompts/get</code>.
                  </p>
                </div>
                <button class="btn-primary" @click="openAddPrompt">
                  + Add Prompt
                </button>
              </div>

              <div v-if="mcpServer.prompts.length === 0" class="inline-empty">
                No prompts configured on this MCP server.
              </div>
              <div v-else class="entity-grid">
                <div
                  v-for="pr in mcpServer.prompts"
                  :key="pr.prompt_id || pr.name"
                  class="entity-card"
                >
                  <div class="entity-card-top">
                    <div>
                      <code class="entity-tool-name">{{ pr.name }}</code>
                    </div>
                    <div class="entity-actions">
                      <button class="btn-xs" @click="openEditPrompt(pr)">Edit</button>
                      <button
                        class="btn-xs btn-xs--danger"
                        @click="onDeletePrompt(pr)"
                      >
                        Remove
                      </button>
                    </div>
                  </div>
                  <p class="entity-desc">{{ pr.description }}</p>
                  <pre class="code-preview">{{ pr.prompt }}</pre>
                  <div v-if="pr.arguments?.length" class="entity-chips">
                    <span
                      v-for="arg in pr.arguments"
                      :key="arg.name"
                      class="param-badge"
                    >
                      {{ arg.name }}{{ arg.required ? '*' : '' }}
                    </span>
                  </div>
                </div>
              </div>
            </div>
          </div>

          <!-- Tab 5: Live Tool Preview -->
          <div v-else-if="activeMcpSubtab === 'preview'" class="subtab-body">
            <div class="card-section">
              <div class="card-heading-row">
                <div>
                  <h3 class="card-heading">Resolved MCP Tool Surface</h3>
                  <p class="card-sub">
                    Exact tools and JSON Schemas advertised to MCP clients after applying toolkit namespaces, filters, and wrapped agents.
                  </p>
                </div>
                <button
                  class="btn-secondary"
                  @click="serversStore.refreshMcpToolPreview(mcpServer.server_id)"
                >
                  ↻ Refresh Preview
                </button>
              </div>

              <div
                v-if="serversStore.previewErrors[`mcp:${mcpServer.server_id}`]"
                class="error-banner"
              >
                {{ serversStore.previewErrors[`mcp:${mcpServer.server_id}`] }}
              </div>

              <div v-else-if="currentToolPreviews.length === 0" class="inline-empty">
                No tools currently exposed on this MCP server.
              </div>

              <div v-else class="entity-grid">
                <div
                  v-for="toolItem in currentToolPreviews"
                  :key="toolItem.name"
                  class="entity-card"
                >
                  <div class="entity-card-top">
                    <div>
                      <code class="entity-tool-name">{{ toolItem.name }}</code>
                      <span
                        class="meta-chip"
                        :class="
                          toolItem.source_type === 'agent'
                            ? 'meta-chip--info'
                            : 'meta-chip--ok'
                        "
                      >
                        {{ toolItem.source_type }}: {{ toolItem.source_id }}
                      </span>
                    </div>
                  </div>
                  <p v-if="toolItem.description" class="entity-desc">
                    {{ toolItem.description }}
                  </p>
                  <details class="schema-details">
                    <summary>Input JSON Schema</summary>
                    <pre class="code-preview">{{
                      JSON.stringify(toolItem.input_schema, null, 2)
                    }}</pre>
                  </details>
                </div>
              </div>
            </div>
          </div>
        </template>
      </main>

      <!-- Right Detail Pane: A2A -->
      <main v-else class="detail-pane">
        <div v-if="!a2aServer" class="empty-detail">
          <div class="empty-icon">⇄</div>
          <h3>A2A Server Studio</h3>
          <p>
            Publish multiple Agent2Agent (A2A) servers and expose any combination of Hyperforge agents as enabled A2A skills.
          </p>
          <button class="btn-primary" @click="openCreateServerModal">
            + Create First A2A Server
          </button>
        </div>

        <template v-else>
          <!-- A2A Detail Header -->
          <div class="detail-header">
            <div class="detail-header-left">
              <div class="title-row">
                <h2 class="detail-title">{{ a2aDraft.name || a2aServer.name }}</h2>
                <code class="id-badge">{{ a2aServer.server_id }}</code>
                <label class="inline-toggle">
                  <input
                    type="checkbox"
                    :checked="a2aDraft.enabled"
                    @change="onToggleA2aEnabled(($event.target as HTMLInputElement).checked)"
                  />
                  <span>{{ a2aDraft.enabled ? 'Enabled' : 'Disabled' }}</span>
                </label>
              </div>
              <div class="endpoint-bar">
                <span class="ep-label">Agent Card:</span>
                <code class="ep-url">{{ a2aCardUrl(a2aServer.server_id) }}</code>
                <button
                  class="copy-btn"
                  @click="copyText(a2aCardUrl(a2aServer.server_id), 'AgentCard URL')"
                >
                  Copy
                </button>
                <span class="ep-label" style="margin-left: 8px">JSON-RPC:</span>
                <code class="ep-url">{{ a2aRpcUrl(a2aServer.server_id) }}</code>
                <button
                  class="copy-btn"
                  @click="copyText(a2aRpcUrl(a2aServer.server_id), 'JSON-RPC URL')"
                >
                  Copy
                </button>
              </div>
            </div>
            <div class="detail-header-actions">
              <button
                class="btn-danger-ghost"
                @click="confirmDeleteA2a(a2aServer.server_id)"
              >
                Delete
              </button>
              <button
                class="btn-primary"
                :disabled="serversStore.saving"
                @click="saveA2aOverview"
              >
                {{ serversStore.saving ? 'Saving…' : 'Save Server' }}
              </button>
            </div>
          </div>

          <!-- A2A Sub-tabs -->
          <div class="subtabs">
            <button
              v-for="tab in a2aTabs"
              :key="tab.id"
              class="subtab"
              :class="{ 'subtab--active': activeA2aSubtab === tab.id }"
              @click="switchA2aSubtab(tab.id)"
            >
              {{ tab.label }}
              <span v-if="tab.count !== undefined" class="subtab-badge">
                {{ tab.count }}
              </span>
            </button>
          </div>

          <!-- A2A Tab 1: Overview & Routing -->
          <div v-if="activeA2aSubtab === 'overview'" class="subtab-body">
            <div class="card-section">
              <h3 class="card-heading">AgentCard Identity & Routing</h3>
              <div class="field-grid">
                <div class="form-field">
                  <label class="form-label">Server Name</label>
                  <input v-model="a2aDraft.name" class="form-input" />
                </div>
                <div class="form-field">
                  <label class="form-label">Version</label>
                  <input v-model="a2aDraft.version" class="form-input mono" />
                </div>
              </div>

              <div class="form-field" style="margin-top: 12px">
                <label class="form-label">Description</label>
                <textarea
                  v-model="a2aDraft.description"
                  class="form-input"
                  rows="2"
                  placeholder="Advertised in the A2A AgentCard"
                />
              </div>

              <div class="field-grid" style="margin-top: 12px">
                <div class="form-field">
                  <label class="form-label">Provider Organization</label>
                  <input v-model="a2aDraft.provider_organization" class="form-input" />
                </div>
                <div class="form-field">
                  <label class="form-label">Provider URL</label>
                  <input v-model="a2aDraft.provider_url" class="form-input mono" />
                </div>
              </div>

              <div class="field-grid" style="margin-top: 12px">
                <div class="form-field">
                  <label class="form-label">
                    Default Skill Fallback
                    <span class="hint">(used when caller omits <code>metadata.skill_id</code>)</span>
                  </label>
                  <select v-model="a2aDraft.default_skill_id" class="form-input">
                    <option value="">None (auto-select only when 1 skill is enabled)</option>
                    <option
                      v-for="sk in a2aServer.skills"
                      :key="sk.id"
                      :value="sk.id"
                    >
                      {{ sk.id }} → {{ sk.agent_id }}{{ sk.enabled ? '' : ' (disabled)' }}
                    </option>
                  </select>
                </div>
                <div class="form-field">
                  <label class="form-label">Allowed Forwarded Headers</label>
                  <ArrayStringField
                    v-model="a2aDraft.allowed_forwarded_headers"
                    placeholder="e.g. x-custom-tenant"
                  />
                </div>
              </div>
            </div>
          </div>

          <!-- A2A Tab 2: Skills (Enabled Agents) -->
          <div v-else-if="activeA2aSubtab === 'skills'" class="subtab-body">
            <div class="card-section">
              <div class="card-heading-row">
                <div>
                  <h3 class="card-heading">A2A Skills (Agents Enabled on Server)</h3>
                  <p class="card-sub">
                    Map each A2A skill to an existing Hyperforge agent, toggle availability, and define default context parameters.
                  </p>
                </div>
                <button class="btn-primary" @click="openAddA2aSkill">
                  + Add Agent Skill
                </button>
              </div>

              <div v-if="a2aServer.skills.length === 0" class="inline-empty">
                No agent skills configured yet. Add at least one enabled skill to publish this A2A server's AgentCard.
              </div>
              <div v-else class="entity-grid">
                <div
                  v-for="sk in a2aServer.skills"
                  :key="sk.id"
                  class="entity-card"
                >
                  <div class="entity-card-top">
                    <div class="skill-title-group">
                      <label class="inline-toggle">
                        <input
                          type="checkbox"
                          :checked="sk.enabled"
                          @change="onToggleSkillEnabled(sk, ($event.target as HTMLInputElement).checked)"
                        />
                        <span>{{ sk.enabled ? 'On' : 'Off' }}</span>
                      </label>
                      <code class="entity-tool-name">{{ sk.id }}</code>
                      <span class="arrow-sep">→</span>
                      <code class="badge-code">agent: {{ sk.agent_id }}</code>
                      <span
                        v-if="a2aServer.default_skill_id === sk.id"
                        class="meta-chip meta-chip--ok"
                      >
                        Default
                      </span>
                    </div>
                    <div class="entity-actions">
                      <button class="btn-xs" @click="openEditA2aSkill(sk)">Edit</button>
                      <button
                        class="btn-xs btn-xs--danger"
                        @click="onDeleteA2aSkill(sk.id)"
                      >
                        Remove
                      </button>
                    </div>
                  </div>
                  <p v-if="sk.name || sk.description" class="entity-desc">
                    <strong v-if="sk.name">{{ sk.name }}: </strong>{{ sk.description }}
                  </p>
                  <div class="entity-chips">
                    <span v-for="tag in sk.tags" :key="tag" class="meta-chip">
                      #{{ tag }}
                    </span>
                    <span
                      v-for="(val, key) in sk.default_arguments"
                      :key="key"
                      class="param-badge"
                    >
                      ctx.{{ key }}={{ val }}
                    </span>
                  </div>
                </div>
              </div>
            </div>
          </div>

          <!-- A2A Tab 3: Live AgentCard -->
          <div v-else-if="activeA2aSubtab === 'card'" class="subtab-body">
            <div class="card-section">
              <div class="card-heading-row">
                <div>
                  <h3 class="card-heading">Published A2A AgentCard</h3>
                  <p class="card-sub">
                    Live JSON response served at <code>/.well-known/agent-card.json</code>.
                  </p>
                </div>
                <div style="display: flex; gap: 8px">
                  <button
                    v-if="currentAgentCard"
                    class="btn-secondary"
                    @click="copyText(JSON.stringify(currentAgentCard, null, 2), 'AgentCard JSON')"
                  >
                    Copy JSON
                  </button>
                  <button
                    class="btn-secondary"
                    @click="serversStore.refreshA2aCard(a2aServer.server_id)"
                  >
                    ↻ Refresh Card
                  </button>
                </div>
              </div>

              <div
                v-if="serversStore.previewErrors[`a2a:${a2aServer.server_id}`]"
                class="error-banner"
              >
                {{ serversStore.previewErrors[`a2a:${a2aServer.server_id}`] }}
              </div>
              <pre v-else-if="currentAgentCard" class="code-preview code-preview--lg">{{
                JSON.stringify(currentAgentCard, null, 2)
              }}</pre>
              <div v-else class="inline-empty">
                Enable the server and at least one skill to preview the published AgentCard.
              </div>
            </div>
          </div>
        </template>
      </main>
    </div>

    <!-- Create New MCP / A2A Server Modal -->
    <div
      v-if="showCreateModal"
      class="modal-backdrop"
      @click.self="showCreateModal = false"
    >
      <div class="create-modal">
        <h3 class="modal-title">
          Create {{ activeTabMode === 'mcp' ? 'MCP Server' : 'A2A Server' }}
        </h3>
        <div class="form-field">
          <label class="form-label">Name <span class="required">*</span></label>
          <input
            v-model="newServerName"
            class="form-input"
            :placeholder="activeTabMode === 'mcp' ? 'Customer Operations MCP' : 'Unified Support A2A'"
            @input="syncNewServerId"
          />
        </div>
        <div class="form-field" style="margin-top: 10px">
          <label class="form-label">Server ID (URL slug)</label>
          <input
            v-model="newServerId"
            class="form-input mono"
            placeholder="customer-ops"
            spellcheck="false"
          />
        </div>
        <div class="form-field" style="margin-top: 10px">
          <label class="form-label">Description</label>
          <input
            v-model="newServerDesc"
            class="form-input"
            placeholder="Optional summary"
          />
        </div>
        <div class="modal-actions">
          <button class="btn-ghost" @click="showCreateModal = false">Cancel</button>
          <button
            class="btn-primary"
            :disabled="!newServerName.trim() || serversStore.saving"
            @click="submitCreateServer"
          >
            Create Server
          </button>
        </div>
      </div>
    </div>

    <!-- Sub-resource Modals -->
    <McpToolkitModal
      v-if="showToolkitModal"
      :toolkit="editingToolkit"
      @close="showToolkitModal = false"
      @save="onSaveToolkit"
    />
    <McpAgentToolModal
      v-if="showAgentToolModal"
      :agent-tool="editingAgentTool"
      @close="showAgentToolModal = false"
      @save="onSaveAgentTool"
    />
    <McpPromptModal
      v-if="showPromptModal"
      :prompt="editingPrompt"
      @close="showPromptModal = false"
      @save="onSavePrompt"
    />
    <McpDriverModal
      v-if="showMcpDriverModal"
      @close="showMcpDriverModal = false"
      @save="onSaveDriver"
    />
    <A2aSkillModal
      v-if="showA2aSkillModal"
      :skill="editingA2aSkill"
      @close="showA2aSkillModal = false"
      @save="onSaveA2aSkill"
    />
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, reactive, ref, watch } from 'vue'
import { useServersStore } from '@/stores/servers'
import type {
  A2AServerSkill,
  DriverConfig,
  MCPAgentTool,
  MCPExposedToolkit,
  MCPServerParameter,
  MCPServerPrompt,
  MCPToolPreview,
} from '@/types/arag'
import ArrayStringField from '@/components/sidebar/ArrayStringField.vue'
import McpToolkitModal from '@/components/servers/McpToolkitModal.vue'
import McpAgentToolModal from '@/components/servers/McpAgentToolModal.vue'
import McpPromptModal from '@/components/servers/McpPromptModal.vue'
import McpDriverModal from '@/components/servers/McpDriverModal.vue'
import A2aSkillModal from '@/components/servers/A2aSkillModal.vue'

const serversStore = useServersStore()

const activeTabMode = ref<'mcp' | 'a2a'>('mcp')
const activeMcpSubtab = ref<'overview' | 'toolkits' | 'agents' | 'prompts' | 'preview'>('overview')
const activeA2aSubtab = ref<'overview' | 'skills' | 'card'>('skills')

const actionError = ref<string | null>(null)
const copiedLabel = ref<string | null>(null)

const mcpServer = computed(() => serversStore.activeMcpServer)
const a2aServer = computed(() => serversStore.activeA2aServer)

const mcpDraft = reactive<{
  name: string
  version: string
  description: string
  instructions: string
  enabled: boolean
  parameters: MCPServerParameter[]
}>({
  name: '',
  version: '1.0.0',
  description: '',
  instructions: '',
  enabled: true,
  parameters: [],
})

const a2aDraft = reactive<{
  name: string
  version: string
  description: string
  enabled: boolean
  provider_organization: string
  provider_url: string
  default_skill_id: string
  allowed_forwarded_headers: string[]
}>({
  name: '',
  version: '1.0.0',
  description: '',
  enabled: true,
  provider_organization: 'Nuclia',
  provider_url: 'https://nuclia.com',
  default_skill_id: '',
  allowed_forwarded_headers: [],
})

watch(
  mcpServer,
  (srv) => {
    if (!srv) return
    mcpDraft.name = srv.name
    mcpDraft.version = srv.version
    mcpDraft.description = srv.description ?? ''
    mcpDraft.instructions = srv.instructions ?? ''
    mcpDraft.enabled = srv.enabled
    mcpDraft.parameters = (srv.parameters ?? []).map((p) => ({
      name: p.name,
      value: p.value,
      description: p.description ?? '',
      inject_in_context: p.inject_in_context,
    }))
  },
  { immediate: true },
)

watch(
  a2aServer,
  (srv) => {
    if (!srv) return
    a2aDraft.name = srv.name
    a2aDraft.version = srv.version
    a2aDraft.description = srv.description ?? ''
    a2aDraft.enabled = srv.enabled
    a2aDraft.provider_organization = srv.provider_organization
    a2aDraft.provider_url = srv.provider_url
    a2aDraft.default_skill_id = srv.default_skill_id ?? ''
    a2aDraft.allowed_forwarded_headers = [...(srv.allowed_forwarded_headers ?? [])]
  },
  { immediate: true },
)

const mcpTabs = computed(() => [
  {
    id: 'overview' as const,
    label: 'Overview & Parameters',
    count: mcpDraft.parameters.length,
  },
  {
    id: 'toolkits' as const,
    label: 'Toolkits & Tools',
    count: mcpServer.value?.toolkits.length ?? 0,
  },
  {
    id: 'agents' as const,
    label: 'Wrapped Agent Tools',
    count: mcpServer.value?.agent_tools.length ?? 0,
  },
  {
    id: 'prompts' as const,
    label: 'Prompts',
    count: mcpServer.value?.prompts.length ?? 0,
  },
  {
    id: 'preview' as const,
    label: 'Live Tool Preview',
  },
])

const a2aTabs = computed(() => [
  {
    id: 'skills' as const,
    label: 'Skills (Enabled Agents)',
    count: a2aServer.value?.skills.length ?? 0,
  },
  { id: 'overview' as const, label: 'Overview & Routing' },
  { id: 'card' as const, label: 'Live Agent Card' },
])

const currentToolPreviews = computed<MCPToolPreview[]>(() =>
  mcpServer.value
    ? (serversStore.toolPreviews[mcpServer.value.server_id] ?? [])
    : [],
)

const currentAgentCard = computed<Record<string, unknown> | null>(() =>
  a2aServer.value
    ? (serversStore.agentCards[a2aServer.value.server_id] ?? null)
    : null,
)

onMounted(async () => {
  await serversStore.loadAll()
})

function clearErrors() {
  actionError.value = null
  serversStore.error = null
}

async function runAction(fn: () => Promise<unknown>) {
  actionError.value = null
  try {
    await fn()
  } catch (e: unknown) {
    actionError.value = e instanceof Error ? e.message : String(e)
  }
}

function selectMcpServer(serverId: string) {
  serversStore.activeMcpServerId = serverId
  if (activeMcpSubtab.value === 'preview') {
    serversStore.refreshMcpToolPreview(serverId)
  }
}

function selectA2aServer(serverId: string) {
  serversStore.activeA2aServerId = serverId
  if (activeA2aSubtab.value === 'card') {
    serversStore.refreshA2aCard(serverId)
  }
}

function switchMcpSubtab(id: typeof activeMcpSubtab.value) {
  activeMcpSubtab.value = id
  if (id === 'preview' && mcpServer.value) {
    serversStore.refreshMcpToolPreview(mcpServer.value.server_id)
  }
}

function switchA2aSubtab(id: typeof activeA2aSubtab.value) {
  activeA2aSubtab.value = id
  if (id === 'card' && a2aServer.value) {
    serversStore.refreshA2aCard(a2aServer.value.server_id)
  }
}

function originBase(): string {
  return typeof window !== 'undefined' ? window.location.origin : ''
}

function mcpEndpointUrl(serverId: string): string {
  return `${originBase()}/api/v2/mcp-servers/${encodeURIComponent(serverId)}/mcp`
}

function a2aCardUrl(serverId: string): string {
  return `${originBase()}/api/v2/a2a-servers/${encodeURIComponent(serverId)}/.well-known/agent-card.json`
}

function a2aRpcUrl(serverId: string): string {
  return `${originBase()}/api/v2/a2a-servers/${encodeURIComponent(serverId)}/a2a`
}

async function copyText(value: string, label: string) {
  try {
    await navigator.clipboard.writeText(value)
    copiedLabel.value = label
    setTimeout(() => {
      if (copiedLabel.value === label) copiedLabel.value = null
    }, 1800)
  } catch {
    // ignore clipboard errors
  }
}

// ── Create Server Modal ───────────────────────────────────────────────────

const showCreateModal = ref(false)
const newServerName = ref('')
const newServerId = ref('')
const newServerDesc = ref('')

function openCreateServerModal() {
  newServerName.value = ''
  newServerId.value = ''
  newServerDesc.value = ''
  showCreateModal.value = true
}

function syncNewServerId() {
  newServerId.value = newServerName.value
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, '-')
    .replace(/^-+|-+$/g, '')
}

async function submitCreateServer() {
  if (!newServerName.value.trim()) return
  await runAction(async () => {
    if (activeTabMode.value === 'mcp') {
      await serversStore.createMcpServer({
        server_id: newServerId.value.trim() || null,
        name: newServerName.value.trim(),
        description: newServerDesc.value.trim() || null,
      })
      activeMcpSubtab.value = 'overview'
    } else {
      await serversStore.createA2aServer({
        server_id: newServerId.value.trim() || null,
        name: newServerName.value.trim(),
        description: newServerDesc.value.trim(),
      })
      activeA2aSubtab.value = 'skills'
    }
    showCreateModal.value = false
  })
}

// ── MCP Overview & Parameters ─────────────────────────────────────────────

function addServerParam() {
  mcpDraft.parameters.push({
    name: '',
    value: '',
    description: '',
    inject_in_context: true,
  })
}

async function saveMcpOverview() {
  if (!mcpServer.value) return
  const cleanParams = mcpDraft.parameters
    .filter((p) => p.name.trim() !== '')
    .map((p) => ({
      name: p.name.trim(),
      value: p.value,
      description: p.description?.trim() || null,
      inject_in_context: p.inject_in_context,
    }))
  await runAction(() =>
    serversStore.updateMcpServer(mcpServer.value!.server_id, {
      name: mcpDraft.name.trim() || mcpServer.value!.name,
      version: mcpDraft.version.trim() || '1.0.0',
      description: mcpDraft.description.trim() || null,
      instructions: mcpDraft.instructions.trim() || null,
      enabled: mcpDraft.enabled,
      parameters: cleanParams,
    }),
  )
}

async function onToggleMcpEnabled(checked: boolean) {
  mcpDraft.enabled = checked
  if (!mcpServer.value) return
  await runAction(() =>
    serversStore.updateMcpServer(mcpServer.value!.server_id, { enabled: checked }),
  )
}

async function confirmDeleteMcp(serverId: string) {
  if (!window.confirm(`Delete MCP server "${serverId}"?`)) return
  await runAction(() => serversStore.deleteMcpServer(serverId))
}

// ── MCP Sub-resource Handlers ─────────────────────────────────────────────

const showToolkitModal = ref(false)
const editingToolkit = ref<MCPExposedToolkit | null>(null)
const editingToolkitKey = ref<string | undefined>(undefined)

function openAddToolkit() {
  editingToolkit.value = null
  editingToolkitKey.value = undefined
  showToolkitModal.value = true
}

function openEditToolkit(tk: MCPExposedToolkit) {
  editingToolkit.value = tk
  editingToolkitKey.value = tk.id || tk.namespace || tk.toolkit
  showToolkitModal.value = true
}

async function onSaveToolkit(tk: MCPExposedToolkit) {
  if (!mcpServer.value) return
  await runAction(async () => {
    await serversStore.saveMcpToolkit(
      mcpServer.value!.server_id,
      tk,
      editingToolkitKey.value,
    )
    showToolkitModal.value = false
  })
}

async function onDeleteToolkit(tk: MCPExposedToolkit) {
  if (!mcpServer.value) return
  const key = tk.id || tk.namespace || tk.toolkit
  await runAction(() =>
    serversStore.removeMcpToolkit(mcpServer.value!.server_id, key),
  )
}

const showAgentToolModal = ref(false)
const editingAgentTool = ref<MCPAgentTool | null>(null)
const editingAgentToolKey = ref<string | undefined>(undefined)

function openAddAgentTool() {
  editingAgentTool.value = null
  editingAgentToolKey.value = undefined
  showAgentToolModal.value = true
}

function openEditAgentTool(at: MCPAgentTool) {
  editingAgentTool.value = at
  editingAgentToolKey.value = at.id || at.tool_name
  showAgentToolModal.value = true
}

async function onSaveAgentTool(at: MCPAgentTool) {
  if (!mcpServer.value) return
  await runAction(async () => {
    await serversStore.saveMcpAgentTool(
      mcpServer.value!.server_id,
      at,
      editingAgentToolKey.value,
    )
    showAgentToolModal.value = false
  })
}

async function onDeleteAgentTool(at: MCPAgentTool) {
  if (!mcpServer.value) return
  const key = at.id || at.tool_name
  await runAction(() =>
    serversStore.removeMcpAgentTool(mcpServer.value!.server_id, key),
  )
}

const showPromptModal = ref(false)
const editingPrompt = ref<MCPServerPrompt | null>(null)
const editingPromptKey = ref<string | undefined>(undefined)

function openAddPrompt() {
  editingPrompt.value = null
  editingPromptKey.value = undefined
  showPromptModal.value = true
}

function openEditPrompt(pr: MCPServerPrompt) {
  editingPrompt.value = pr
  editingPromptKey.value = pr.prompt_id || pr.name
  showPromptModal.value = true
}

async function onSavePrompt(pr: MCPServerPrompt) {
  if (!mcpServer.value) return
  await runAction(async () => {
    await serversStore.saveMcpPrompt(
      mcpServer.value!.server_id,
      pr,
      editingPromptKey.value,
    )
    showPromptModal.value = false
  })
}

async function onDeletePrompt(pr: MCPServerPrompt) {
  if (!mcpServer.value) return
  const key = pr.prompt_id || pr.name
  await runAction(() =>
    serversStore.removeMcpPrompt(mcpServer.value!.server_id, key),
  )
}

const showMcpDriverModal = ref(false)

async function onSaveDriver(drv: DriverConfig) {
  if (!mcpServer.value) return
  await runAction(async () => {
    await serversStore.addMcpDriver(mcpServer.value!.server_id, drv)
    showMcpDriverModal.value = false
  })
}

async function onDeleteDriver(driverKey: string) {
  if (!mcpServer.value) return
  await runAction(() =>
    serversStore.removeMcpDriver(mcpServer.value!.server_id, driverKey),
  )
}

// ── A2A Handlers ──────────────────────────────────────────────────────────

async function saveA2aOverview() {
  if (!a2aServer.value) return
  const hasDefault = Boolean(a2aDraft.default_skill_id.trim())
  await runAction(() =>
    serversStore.updateA2aServer(a2aServer.value!.server_id, {
      name: a2aDraft.name.trim() || a2aServer.value!.name,
      version: a2aDraft.version.trim() || '1.0.0',
      description: a2aDraft.description,
      enabled: a2aDraft.enabled,
      provider_organization: a2aDraft.provider_organization.trim() || 'Nuclia',
      provider_url: a2aDraft.provider_url.trim() || 'https://nuclia.com',
      default_skill_id: hasDefault ? a2aDraft.default_skill_id.trim() : null,
      clear_default_skill_id: !hasDefault,
      allowed_forwarded_headers: [...a2aDraft.allowed_forwarded_headers],
    }),
  )
}

async function onToggleA2aEnabled(checked: boolean) {
  a2aDraft.enabled = checked
  if (!a2aServer.value) return
  await runAction(() =>
    serversStore.updateA2aServer(a2aServer.value!.server_id, { enabled: checked }),
  )
}

async function confirmDeleteA2a(serverId: string) {
  if (!window.confirm(`Delete A2A server "${serverId}"?`)) return
  await runAction(() => serversStore.deleteA2aServer(serverId))
}

const showA2aSkillModal = ref(false)
const editingA2aSkill = ref<A2AServerSkill | null>(null)

function openAddA2aSkill() {
  editingA2aSkill.value = null
  showA2aSkillModal.value = true
}

function openEditA2aSkill(sk: A2AServerSkill) {
  editingA2aSkill.value = sk
  showA2aSkillModal.value = true
}

async function onSaveA2aSkill(sk: A2AServerSkill) {
  if (!a2aServer.value) return
  await runAction(async () => {
    await serversStore.saveA2aSkill(a2aServer.value!.server_id, sk)
    showA2aSkillModal.value = false
  })
}

async function onToggleSkillEnabled(sk: A2AServerSkill, enabled: boolean) {
  if (!a2aServer.value) return
  await runAction(() =>
    serversStore.saveA2aSkill(a2aServer.value!.server_id, { ...sk, enabled }),
  )
}

async function onDeleteA2aSkill(skillId: string) {
  if (!a2aServer.value) return
  await runAction(() =>
    serversStore.removeA2aSkill(a2aServer.value!.server_id, skillId),
  )
}
</script>

<style scoped>
.servers-page {
  display: flex;
  flex-direction: column;
  height: 100%;
  overflow: hidden;
  background: #11111d;
}
.top-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 12px 20px;
  background: #0d0d18;
  border-bottom: 1px solid #1f1f36;
  flex-shrink: 0;
}
.top-bar-left {
  display: flex;
  align-items: center;
  gap: 18px;
}
.page-title {
  margin: 0;
  font-size: 16px;
  font-weight: 700;
  color: #f2f2fc;
}
.protocol-tabs {
  display: flex;
  background: #141426;
  border: 1px solid #262644;
  border-radius: 8px;
  padding: 3px;
  gap: 4px;
}
.proto-tab {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  background: transparent;
  border: none;
  color: #8c8cae;
  font-size: 12.5px;
  font-weight: 600;
  padding: 5px 12px;
  border-radius: 6px;
  cursor: pointer;
}
.proto-tab--active {
  background: #251f47;
  color: #cfc0ff;
}
.count-pill {
  background: #1b1b30;
  color: #9e9ec0;
  font-size: 11px;
  padding: 1px 6px;
  border-radius: 99px;
}
.top-bar-right {
  display: flex;
  align-items: center;
  gap: 10px;
}
.copied-toast {
  font-size: 11.5px;
  color: #5eead4;
  background: #122b2a;
  border: 1px solid #1f4d4a;
  padding: 4px 10px;
  border-radius: 99px;
}
.error-banner {
  display: flex;
  align-items: center;
  justify-content: space-between;
  background: #2d161e;
  border-bottom: 1px solid #5c2434;
  color: #ff9aa8;
  padding: 8px 18px;
  font-size: 12.5px;
}
.banner-dismiss {
  background: none;
  border: none;
  color: #ff9aa8;
  cursor: pointer;
}
.workspace {
  flex: 1;
  display: flex;
  overflow: hidden;
}
.server-list-pane {
  width: 260px;
  flex-shrink: 0;
  background: #0c0c16;
  border-right: 1px solid #1e1e34;
  overflow-y: auto;
  padding: 10px;
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.sidebar-empty {
  padding: 18px 10px;
  font-size: 12px;
  color: #6e6e90;
  line-height: 1.5;
  text-align: center;
}
.server-item {
  padding: 10px 12px;
  border-radius: 8px;
  border: 1px solid transparent;
  cursor: pointer;
  transition: background 0.15s, border-color 0.15s;
}
.server-item:hover { background: #151526; }
.server-item--active {
  background: #1a1733;
  border-color: #3c3178;
}
.server-item-top {
  display: flex;
  align-items: center;
  gap: 7px;
}
.status-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  flex-shrink: 0;
}
.status-dot--on { background: #34d399; }
.status-dot--off { background: #5a5a78; }
.server-item-name {
  font-size: 13px;
  font-weight: 600;
  color: #ededfa;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.server-item-id {
  font-size: 11px;
  color: #7c7ca0;
  margin-top: 2px;
}
.server-item-meta {
  display: flex;
  gap: 5px;
  font-size: 11px;
  color: #6e6e90;
  margin-top: 5px;
}
.detail-pane {
  flex: 1;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}
.empty-detail {
  margin: auto;
  max-width: 440px;
  text-align: center;
  color: #8e8eb0;
  padding: 24px;
}
.empty-icon { font-size: 32px; color: #7c5cfc; margin-bottom: 8px; }
.detail-header {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 16px;
  padding: 16px 22px 12px;
  border-bottom: 1px solid #1f1f36;
  background: #10101c;
}
.title-row {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.detail-title { margin: 0; font-size: 17px; font-weight: 700; color: #f4f4fc; }
.id-badge {
  background: #1b1b32;
  color: #a89eff;
  padding: 2px 8px;
  border-radius: 5px;
  font-size: 11.5px;
}
.inline-toggle {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 12px;
  color: #b8b8d6;
  cursor: pointer;
}
.endpoint-bar {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 8px;
}
.ep-label { font-size: 11px; color: #78789a; font-weight: 600; }
.ep-url {
  background: #0b0b14;
  border: 1px solid #23233d;
  color: #8ec8ff;
  padding: 2px 7px;
  border-radius: 4px;
  font-size: 11px;
}
.copy-btn {
  background: #1c1c32;
  border: 1px solid #2f2f52;
  color: #cfcfe8;
  font-size: 10.5px;
  padding: 2px 7px;
  border-radius: 4px;
  cursor: pointer;
}
.copy-btn:hover { border-color: #7c5cfc; color: #fff; }
.detail-header-actions { display: flex; gap: 8px; flex-shrink: 0; }
.subtabs {
  display: flex;
  gap: 4px;
  padding: 0 22px;
  background: #10101c;
  border-bottom: 1px solid #1f1f36;
}
.subtab {
  background: none;
  border: none;
  border-bottom: 2px solid transparent;
  color: #8585a8;
  padding: 10px 12px;
  font-size: 12.5px;
  font-weight: 600;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.subtab:hover { color: #d4d4ee; }
.subtab--active {
  color: #c2b0ff;
  border-bottom-color: #7c5cfc;
}
.subtab-badge {
  background: #1d1d34;
  color: #a6a6c8;
  font-size: 10.5px;
  padding: 1px 6px;
  border-radius: 99px;
}
.subtab-body {
  flex: 1;
  overflow-y: auto;
  padding: 20px 22px;
  display: flex;
  flex-direction: column;
  gap: 18px;
}
.card-section {
  background: #151526;
  border: 1px solid #23233e;
  border-radius: 10px;
  padding: 16px 18px;
}
.card-heading-row {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 14px;
  margin-bottom: 14px;
}
.card-heading {
  margin: 0 0 4px;
  font-size: 14px;
  font-weight: 700;
  color: #ededfa;
}
.card-sub {
  margin: 0;
  font-size: 12px;
  color: #8484a6;
  line-height: 1.45;
}
.field-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
}
.form-field { display: flex; flex-direction: column; gap: 5px; }
.form-label { font-size: 12px; font-weight: 600; color: #c6c6e0; }
.hint { font-weight: 400; color: #78789a; font-size: 11px; }
.required { color: #ff6b6b; }
.form-input {
  background: #0d0d18;
  border: 1px solid #2a2a46;
  border-radius: 6px;
  padding: 7px 10px;
  color: #e6e6f4;
  font-size: 12.5px;
  outline: none;
  width: 100%;
}
.form-input:focus { border-color: #7c5cfc; }
.mono { font-family: 'SF Mono', Menlo, Consolas, monospace; font-size: 12px; }
.inline-empty {
  padding: 18px;
  border: 1px dashed #2b2b48;
  border-radius: 8px;
  color: #7c7ca0;
  font-size: 12.5px;
  text-align: center;
}
.server-param-table {
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.sp-header {
  display: grid;
  grid-template-columns: 1.1fr 1.2fr 1.4fr 120px 26px;
  gap: 8px;
  font-size: 11px;
  font-weight: 600;
  color: #8585a8;
  padding: 0 4px;
}
.sp-row {
  display: grid;
  grid-template-columns: 1.1fr 1.2fr 1.4fr 120px 26px;
  gap: 8px;
  align-items: center;
}
.chk-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 11.5px;
  color: #a6d4ff;
  cursor: pointer;
}
.icon-del { background: none; border: none; color: #6e6e8e; cursor: pointer; }
.icon-del:hover { color: #ff6b6b; }
.entity-grid { display: flex; flex-direction: column; gap: 10px; }
.entity-card {
  background: #0f0f1d;
  border: 1px solid #242440;
  border-radius: 8px;
  padding: 12px 14px;
}
.entity-card-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}
.skill-title-group { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.entity-title { font-size: 13.5px; font-weight: 600; color: #f0f0fa; margin-right: 8px; }
.entity-tool-name {
  font-size: 13px;
  font-weight: 700;
  color: #c2b0ff;
}
.arrow-sep { color: #68688a; margin: 0 6px; }
.badge-code {
  background: #1b1b32;
  color: #9ecbff;
  padding: 2px 7px;
  border-radius: 4px;
  font-size: 11px;
  margin-right: 6px;
}
.badge-ns {
  background: #1f1a38;
  color: #bfaaff;
  padding: 2px 7px;
  border-radius: 4px;
  font-size: 11px;
}
.entity-desc { margin: 6px 0; font-size: 12px; color: #9c9cbe; }
.entity-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
.meta-chip {
  background: #19192e;
  color: #a4a4c6;
  padding: 2px 8px;
  border-radius: 99px;
  font-size: 11px;
}
.meta-chip--ok { background: #122b24; color: #6ee7b7; }
.meta-chip--info { background: #16243b; color: #93c5fd; }
.meta-chip--warn { background: #332214; color: #fdba74; }
.param-badge {
  background: #1b1833;
  border: 1px solid #302a58;
  color: #cfc2ff;
  padding: 2px 7px;
  border-radius: 4px;
  font-size: 11px;
  font-family: 'SF Mono', Menlo, monospace;
}
.entity-actions { display: flex; gap: 6px; }
.btn-xs {
  background: #1c1c32;
  border: 1px solid #2f2f52;
  color: #d2d2ec;
  border-radius: 5px;
  padding: 3px 9px;
  font-size: 11.5px;
  cursor: pointer;
}
.btn-xs:hover { border-color: #7c5cfc; }
.btn-xs--danger:hover { border-color: #ff5c6c; color: #ff8a96; }
.code-preview {
  background: #0a0a14;
  border: 1px solid #202038;
  border-radius: 6px;
  padding: 8px 10px;
  font-size: 11.5px;
  color: #d2d2ee;
  font-family: 'SF Mono', Menlo, monospace;
  overflow-x: auto;
  margin: 6px 0 0;
  white-space: pre-wrap;
}
.code-preview--lg { max-height: 460px; overflow-y: auto; }
.schema-details { margin-top: 8px; font-size: 11.5px; color: #9494b8; cursor: pointer; }
.btn-primary {
  background: #7c5cfc;
  border: none;
  color: #fff;
  border-radius: 6px;
  padding: 7px 14px;
  font-size: 12.5px;
  font-weight: 600;
  cursor: pointer;
}
.btn-primary:disabled { opacity: 0.45; cursor: not-allowed; }
.btn-secondary {
  background: #1d1d34;
  border: 1px solid #323258;
  color: #d8d8f2;
  border-radius: 6px;
  padding: 6px 12px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}
.btn-secondary:hover { border-color: #7c5cfc; }
.btn-ghost {
  background: transparent;
  border: 1px solid #2e2e4d;
  color: #c2c2dc;
  border-radius: 6px;
  padding: 6px 12px;
  font-size: 12px;
  cursor: pointer;
}
.btn-danger-ghost {
  background: transparent;
  border: 1px solid #522632;
  color: #ff8a98;
  border-radius: 6px;
  padding: 7px 12px;
  font-size: 12px;
  cursor: pointer;
}
.modal-backdrop {
  position: fixed;
  inset: 0;
  background: rgba(5, 5, 12, 0.72);
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 320;
}
.create-modal {
  width: 440px;
  max-width: 92vw;
  background: #151526;
  border: 1px solid #2b2b4a;
  border-radius: 10px;
  padding: 20px;
}
.modal-title { margin: 0 0 14px; font-size: 15px; color: #f2f2fc; }
.modal-actions {
  display: flex;
  justify-content: flex-end;
  gap: 8px;
  margin-top: 18px;
}
</style>
