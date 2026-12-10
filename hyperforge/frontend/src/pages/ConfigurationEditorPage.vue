<template>
  <div class="studio-page">
    <!-- Left Sidebar: Agents & Configurations -->
    <aside class="studio-sidebar">
      <div class="sidebar-section">
        <div class="section-header">
          <span class="section-label">Agent</span>
          <button
            v-if="configurationStore.resolvedMode === 'standalone'"
            class="mini-btn"
            title="Create new agent"
            @click="showNewAgentModal = true"
          >
            + Agent
          </button>
        </div>

        <div v-if="configurationStore.resolvedMode === 'standalone'" class="agent-select-row">
          <select
            class="sidebar-select"
            :value="configurationStore.activeAgentId"
            @change="configurationStore.setActiveAgent(($event.target as HTMLSelectElement).value)"
          >
            <option v-for="id in configurationStore.agentIds" :key="id" :value="id">
              {{ configurationStore.config[id]?.title || id }} ({{ id }})
            </option>
          </select>
        </div>
        <div v-else class="agent-input-row">
          <input
            v-model="agentIdInput"
            class="sidebar-input"
            placeholder="Agent ID…"
            @keydown.enter="switchRestAgent"
          />
          <button class="mini-btn" @click="switchRestAgent">Load</button>
        </div>

        <button
          v-if="configurationStore.activeAgent"
          class="agent-meta-btn"
          :class="{ active: activeTab === 'agent' }"
          @click="activeTab = 'agent'"
        >
          <span>⚙ Agent Profile & Global Rules</span>
        </button>
      </div>

      <div class="sidebar-section configurations-section">
        <button
          v-if="configurationStore.activeAgent?.flatConfig"
          class="agent-meta-btn"
          :class="{ active: activeTab !== 'agent' }"
          @click="selectConfiguration('default')"
        >
          Harness Settings
        </button>
        <template v-else>
        <div class="section-header">
          <span class="section-label">Configurations</span>
          <button class="mini-btn" @click="showNewConfigurationModal = true">+ Configuration</button>
        </div>

        <div class="configuration-list">
          <div
            v-for="wfId in configurationStore.configurationIds"
            :key="wfId"
            class="configuration-item"
            :class="{ active: wfId === configurationStore.activeConfigurationId && activeTab !== 'agent' }"
            @click="selectConfiguration(wfId)"
          >
            <div class="wf-item-top">
              <span class="wf-name">{{ configurationStore.activeAgent?.configurations[wfId]?.name || wfId }}</span>
              <span
                class="mode-pill"
                :class="configurationStore.activeAgent?.configurations[wfId]?.execution_mode === 'code' ? 'mode-code' : 'mode-loop'"
              >
                {{ configurationStore.activeAgent?.configurations[wfId]?.execution_mode || 'loop' }}
              </span>
            </div>
            <div class="wf-item-sub">
              <code>{{ wfId }}</code>
              <span>{{ (configurationStore.activeAgent?.configurations[wfId]?.toolkits ?? []).length }} toolkits</span>
              <button
                v-if="wfId !== 'default'"
                class="wf-del-btn"
                title="Delete configuration"
                @click.stop="onDeleteConfiguration(wfId)"
              >
                ✕
              </button>
            </div>
          </div>
        </div>
        </template>
      </div>
    </aside>

    <!-- Main Workspace -->
    <main class="studio-main">
      <!-- Top Action Bar -->
      <header class="studio-topbar">
        <div class="topbar-left">
          <template v-if="activeTab === 'agent'">
            <h2 class="topbar-title">
              Agent: {{ configurationStore.activeAgent?.title || configurationStore.activeAgentId }}
            </h2>
            <code class="id-badge">{{ configurationStore.activeAgentId }}</code>
          </template>
          <template v-else-if="wf">
            <h2 class="topbar-title">{{ configurationStore.activeAgent?.flatConfig ? 'Harness Settings' : wf.name || configurationStore.activeConfigurationId }}</h2>
            <code class="id-badge">{{ configurationStore.activeAgent?.flatConfig ? configurationStore.activeAgentId : configurationStore.activeConfigurationId }}</code>
            <span
              class="mode-pill"
              :class="wf.execution_mode === 'code' ? 'mode-code' : 'mode-loop'"
            >
              {{ wf.execution_mode === 'code' ? 'Code Mode' : 'Agentic Loop' }}
            </span>
          </template>
        </div>

        <div class="topbar-right">
          <span v-if="configurationStore.lastSavedAt && !configurationStore.dirty" class="saved-badge">
            ✓ Saved {{ configurationStore.lastSavedAt }}
          </span>
          <span v-else-if="configurationStore.dirty" class="unsaved-badge">● Unsaved changes</span>

          <RouterLink to="/procedural" class="btn-secondary">Procedural Graph</RouterLink>
          <RouterLink to="/chat" class="btn-secondary">▶ Test in Playground</RouterLink>
          <button
            class="btn-primary"
            :disabled="configurationStore.saving || configurationStore.resolvedMode === 'interaction_only'"
            @click="onSave"
          >
            {{ configurationStore.saving ? 'Saving…' : configurationStore.activeAgent?.flatConfig ? 'Save Agent' : 'Save Configuration' }}
          </button>
        </div>
      </header>

      <!-- Error / Mode Banner -->
      <div v-if="statusBanner" class="status-banner" :class="statusBanner.kind">
        <span>{{ statusBanner.text }}</span>
        <button class="banner-close" @click="statusBanner = null">✕</button>
      </div>

      <!-- Sub-navigation Tabs -->
      <nav v-if="wf && activeTab !== 'agent'" class="sub-tabs">
        <button
          v-for="tab in WORKFLOW_TABS"
          :key="tab.id"
          class="sub-tab"
          :class="{ active: activeTab === tab.id }"
          @click="activeTab = tab.id"
        >
          {{ tab.label }}
          <span v-if="tab.count !== undefined" class="tab-count">{{ tab.count }}</span>
        </button>
      </nav>

      <!-- Content Scroll Area -->
      <div class="studio-body">
        <!-- AGENT PROFILE TAB -->
        <div v-if="activeTab === 'agent' && configurationStore.activeAgent" class="card-stack">
          <section class="studio-card">
            <h3 class="card-title">Agent Identity & Instructions</h3>
            <div class="grid-2">
              <div class="field">
                <label class="label">Title</label>
                <input
                  class="input"
                  :value="configurationStore.activeAgent.title ?? ''"
                  placeholder="Customer Support Agent"
                  @input="configurationStore.updateAgentMeta(configurationStore.activeAgentId, { title: ($event.target as HTMLInputElement).value })"
                />
              </div>
              <div class="field">
                <label class="label">Description</label>
                <input
                  class="input"
                  :value="configurationStore.activeAgent.description ?? ''"
                  placeholder="High-level summary exposed in AgentCard / MCP"
                  @input="configurationStore.updateAgentMeta(configurationStore.activeAgentId, { description: ($event.target as HTMLInputElement).value })"
                />
              </div>
            </div>

            <div v-if="!configurationStore.activeAgent.flatConfig" class="field">
              <label class="label">Default System Instructions</label>
              <span class="desc">Fallback system prompt inherited by configurations without an explicit system_prompt.</span>
              <textarea
                class="input textarea"
                rows="5"
                :value="configurationStore.activeAgent.instructions ?? ''"
                placeholder="You are a domain specialist assistant…"
                @input="configurationStore.updateAgentMeta(configurationStore.activeAgentId, { instructions: ($event.target as HTMLTextAreaElement).value })"
              />
            </div>
          </section>

          <section class="studio-card">
            <h3 class="card-title">Agent-Wide Rules</h3>
            <span v-if="!configurationStore.activeAgent.flatConfig" class="desc">Applied across configurations when configuration-specific rules are empty.</span>
            <ArrayStringField
              :model-value="normalizeRuleStrings(configurationStore.activeAgent.rules?.rules ?? [])"
              @update:model-value="(vals) => configurationStore.updateAgentMeta(configurationStore.activeAgentId, { rules: vals.map((prompt) => ({ prompt })) })"
            />
          </section>
          <section v-if="configurationStore.activeAgent.flatConfig" class="studio-card">
            <h3 class="card-title">MCP Export</h3>
            <label class="inline-check">
              <input
                type="checkbox"
                :checked="configurationStore.activeAgent.mcpExportEnabled"
                @change="configurationStore.setMcpExportEnabled(($event.target as HTMLInputElement).checked)"
              />
              Expose this agent as an MCP tool
            </label>
            <label v-if="configurationStore.activeAgent.mcpExportEnabled && configurationStore.activeAgent.flatConfig.mcp" class="field">
              <span class="label">Tool Name</span>
              <input
                class="input"
                :value="configurationStore.activeAgent.flatConfig.mcp.tool_name"
                @input="configurationStore.updateMcpToolName(($event.target as HTMLInputElement).value)"
              />
            </label>
          </section>
        </div>

        <!-- TAB 1: HARNESS & WORKFLOW CODE -->
        <div v-else-if="activeTab === 'overview' && wf" class="card-stack">
          <section class="studio-card">
            <div class="card-header-row">
              <div>
                <h3 class="card-title">Execution Mode & Harness Runtime</h3>
                <span class="desc">
                  <code>AgentHarness</code> runs either an LLM tool loop or a RestrictedPython script.
                </span>
              </div>
              <div class="mode-segmented">
                <button
                  class="seg-btn"
                  :class="{ active: wf.execution_mode === 'loop' }"
                  @click="setExecutionMode('loop')"
                >
                  ↻ Loop Mode
                </button>
                <button
                  class="seg-btn"
                  :class="{ active: wf.execution_mode === 'code' }"
                  @click="setExecutionMode('code')"
                >
                  ⟨/⟩ Code Mode
                </button>
              </div>
            </div>

            <div class="grid-3">
              <div v-if="!configurationStore.activeAgent?.flatConfig" class="field">
                <label class="label">Configuration Name</label>
                <input
                  class="input"
                  :value="wf.name"
                  @input="configurationStore.updateActiveConfiguration({ name: ($event.target as HTMLInputElement).value })"
                />
              </div>
              <div v-if="!configurationStore.activeAgent?.flatConfig" class="field">
                <label class="label">Description (MCP / A2A Skill)</label>
                <input
                  class="input"
                  :value="wf.description ?? ''"
                  placeholder="Describe when callers should invoke this configuration"
                  @input="configurationStore.updateActiveConfiguration({ description: ($event.target as HTMLInputElement).value })"
                />
              </div>
              <div class="field">
                <label class="label">
                  Primary LLM Model
                  <span v-if="wf.execution_mode === 'loop'" class="req">*</span>
                </label>
                <input
                  class="input"
                  list="studio-models-datalist"
                  :value="wf.model ?? ''"
                  placeholder="chatgpt-azure-5.6-terra"
                  @input="configurationStore.updateActiveConfiguration({ model: ($event.target as HTMLInputElement).value })"
                />
                <datalist id="studio-models-datalist">
                  <option v-for="m in schemaStore.models" :key="m" :value="m" />
                </datalist>
              </div>
            </div>

            <div v-if="wf.execution_mode === 'loop' || configurationStore.activeAgent?.flatConfig" class="field">
              <label class="label">System Prompt</label>
              <textarea
                class="input textarea"
                rows="4"
                :value="wf.system_prompt ?? ''"
                placeholder="Instructions guiding the AgentHarness loop…"
                @input="configurationStore.updateActiveConfiguration({ system_prompt: ($event.target as HTMLTextAreaElement).value })"
              />
            </div>

            <div class="toggles-strip">
              <label class="inline-check">
                <input
                  type="checkbox"
                  :checked="Boolean(wf.feedback_enabled)"
                  @change="configurationStore.updateActiveConfiguration({ feedback_enabled: ($event.target as HTMLInputElement).checked })"
                />
                <span>Interactive User Feedback (<code>request_feedback</code>)</span>
              </label>

              <label v-if="wf.execution_mode === 'loop'" class="inline-check">
                <input
                  type="checkbox"
                  :checked="Boolean(wf.codemode_enabled)"
                  @change="configurationStore.updateActiveConfiguration({ codemode_enabled: ($event.target as HTMLInputElement).checked })"
                />
                <span>Expose Sandbox Code Tool to Loop Agent</span>
              </label>
            </div>

            <!-- Usage Limits -->
            <details class="limits-details">
              <summary>Usage & Safety Guardrails (<code>UsageLimits</code>)</summary>
              <div class="grid-5 limits-grid">
                <div class="field">
                  <label class="label">Max Turns</label>
                  <input
                    type="number"
                    class="input"
                    :value="wf.usage_limits?.max_turns ?? ''"
                    placeholder="25"
                    @input="updateLimit('max_turns', ($event.target as HTMLInputElement).value)"
                  />
                </div>
                <div class="field">
                  <label class="label">Max Tool Calls</label>
                  <input
                    type="number"
                    class="input"
                    :value="wf.usage_limits?.max_tool_calls ?? ''"
                    placeholder="50"
                    @input="updateLimit('max_tool_calls', ($event.target as HTMLInputElement).value)"
                  />
                </div>
                <div class="field">
                  <label class="label">Max Input Tokens</label>
                  <input
                    type="number"
                    class="input"
                    :value="wf.usage_limits?.max_input_tokens ?? ''"
                    placeholder="unlimited"
                    @input="updateLimit('max_input_tokens', ($event.target as HTMLInputElement).value)"
                  />
                </div>
                <div class="field">
                  <label class="label">Max Output Tokens</label>
                  <input
                    type="number"
                    class="input"
                    :value="wf.usage_limits?.max_output_tokens ?? ''"
                    placeholder="unlimited"
                    @input="updateLimit('max_output_tokens', ($event.target as HTMLInputElement).value)"
                  />
                </div>
                <div class="field">
                  <label class="label">Wall Time (s)</label>
                  <input
                    type="number"
                    class="input"
                    :value="wf.usage_limits?.max_wall_time_seconds ?? ''"
                    placeholder="300"
                    @input="updateLimit('max_wall_time_seconds', ($event.target as HTMLInputElement).value)"
                  />
                </div>
              </div>
            </details>
          </section>

          <!-- WORKFLOW CODE IDE -->
          <section class="studio-card code-card">
            <div class="card-header-row">
              <div>
                <h3 class="card-title">
                  Python Code (RestrictedPython Sandbox)
                  <span v-if="wf.execution_mode === 'code'" class="req">*</span>
                </h3>
                <span class="desc">
                  Pre-bound globals include <code>question</code>, <code>agent_context</code> (including input arguments), <code>parallel([...])</code>, <code>call(fn, **kw)</code>, <code>emit_step(title, reason, value)</code>, and <code>output({...})</code>, plus attached toolkit tools.
                </span>
              </div>
              <div class="code-toolbar">
                <select class="template-select" value="" @change="applyCodeTemplate(($event.target as HTMLSelectElement).value); ($event.target as HTMLSelectElement).value = ''">
                  <option value="" disabled>Insert template…</option>
                  <option value="parallel_rag">Parallel RAG + Synthesis</option>
                  <option value="validated_fallback">Validated Contexts + Fallback</option>
                  <option value="iterative_eval">Iterative Gap Check + REMi Eval</option>
                </select>
                <button class="btn-secondary" :disabled="validatingCode" @click="runCodeValidation">
                  {{ validatingCode ? 'Checking…' : '✓ Validate AST' }}
                </button>
              </div>
            </div>

            <!-- Attached Toolkit Namespace Quick-Insert -->
            <div v-if="toolkitSnippets.length > 0" class="snippet-bar">
              <span class="snippet-label">Insert call:</span>
              <button
                v-for="snip in toolkitSnippets"
                :key="snip.label"
                class="snippet-chip"
                :title="snip.code"
                @click="insertSnippet(snip.code)"
              >
                + {{ snip.label }}
              </button>
            </div>

            <!-- Line-numbered code editor -->
            <div class="code-editor-wrap">
              <div class="line-numbers" aria-hidden="true">
                <span v-for="n in codeLineCount" :key="n">{{ n }}</span>
              </div>
              <textarea
                ref="codeEditorEl"
                class="code-textarea"
                spellcheck="false"
                :value="wf.code ?? ''"
                placeholder="# Example for Code Mode:
res = kb__ask(question=question)
contexts = res.get('contexts', [])
synth = synth__synthesize_answer(question=question, contexts=contexts, citations=True)
output({
    'answer': synth['answer'],
    'citations': synth['citations'],
    'contexts': contexts,
    'is_answered': synth['is_answered'],
})"
                @input="onCodeInput(($event.target as HTMLTextAreaElement).value)"
                @keydown.tab.prevent="insertTab"
              />
            </div>

            <!-- AST / RestrictedPython Validation Result -->
            <div v-if="codeValidation" class="validation-bar" :class="codeValidation.valid ? 'val-ok' : 'val-err'">
              <div class="val-main">
                <strong>{{ codeValidation.valid ? '✓ Valid RestrictedPython' : '✕ Validation Error' }}</strong>
                <span v-if="codeValidation.error">{{ codeValidation.error }}</span>
              </div>
              <div v-if="codeValidation.valid" class="val-badges">
                <span class="val-pill" :class="{ active: codeValidation.uses_output }">
                  output(): {{ codeValidation.uses_output ? 'yes' : 'missing!' }}
                </span>
                <span class="val-pill" :class="{ active: codeValidation.uses_parallel }">
                  parallel(): {{ codeValidation.uses_parallel ? 'yes' : 'no' }}
                </span>
                <span class="val-pill" :class="{ active: codeValidation.uses_emit_step }">
                  emit_step(): {{ codeValidation.uses_emit_step ? 'yes' : 'no' }}
                </span>
                <span v-for="fn in codeValidation.calls" :key="fn" class="call-chip">
                  {{ fn }}()
                </span>
              </div>
            </div>
          </section>
        </div>

        <!-- TAB 2: TOOLKITS -->
        <div v-else-if="activeTab === 'toolkits' && wf" class="card-stack">
          <div class="section-bar">
            <div>
              <h3 class="card-title">Attached Toolkits</h3>
              <span class="desc">
                Each toolkit exposes domain tools (prefixed by <code>namespace__</code>) and contextual skills to the Harness.
              </span>
            </div>
            <button class="btn-primary" @click="openAddToolkit">+ Attach Toolkit</button>
          </div>

          <div v-if="wf.toolkits.length === 0" class="empty-box">
            <p>No toolkits attached yet.</p>
            <p class="desc">Attach NucliaDB, MCP, A2A, Google Search, Perplexity, HTTP, Synthesis, Context Ops, or Evaluation toolkits.</p>
            <button class="btn-primary" @click="openAddToolkit">+ Attach First Toolkit</button>
          </div>

          <div v-else class="toolkit-grid">
            <div
              v-for="(tk, idx) in wf.toolkits"
              :key="tk.id || `${tk.toolkit}-${idx}`"
              class="toolkit-card"
            >
              <div class="tk-card-top">
                <div class="tk-badges">
                  <span class="tk-type-badge">{{ tk.toolkit }}</span>
                  <code v-if="tk.namespace" class="tk-ns-badge">{{ tk.namespace }}__*</code>
                  <span v-if="tk.lazy_load" class="tk-lazy-badge">lazy</span>
                </div>
                <div class="tk-actions">
                  <button class="icon-btn" title="Configure" @click="openEditToolkit(idx)">✎</button>
                  <button class="icon-btn danger" title="Remove" @click="onRemoveToolkit(idx)">✕</button>
                </div>
              </div>

              <div class="tk-title">
                {{ tk.title || schemaStore.getToolkitSchema(tk.toolkit)?.title || tk.toolkit }}
              </div>
              <div class="tk-desc">
                {{ schemaStore.getToolkitSchema(tk.toolkit)?.description || 'Configured toolkit' }}
              </div>

              <div class="tk-meta">
                <span v-if="tk.source" class="meta-kv">source: <code>{{ tk.source }}</code></span>
                <span v-if="Array.isArray(tk.sources) && tk.sources.length" class="meta-kv">
                  sources: <code>{{ tk.sources.join(', ') }}</code>
                </span>
                <span v-if="tk.url" class="meta-kv">url: <code>{{ tk.url }}</code></span>
              </div>
            </div>
          </div>
        </div>

        <!-- TAB 3: SKILLS & PROMPTS -->
        <div v-else-if="activeTab === 'skills' && configurationStore.activeAgent" class="card-stack">
          <section class="studio-card">
            <div class="card-header-row">
              <div>
                <h3 class="card-title">Agent Custom Skills (<code>HarnessSkill</code>)</h3>
                <span class="desc">Reusable domain playbooks injected when preloaded or loaded via <code>load_skill</code>.</span>
              </div>
              <button class="btn-primary" @click="openSkillEditor(null)">+ New Skill</button>
            </div>

            <div v-if="configurationStore.activeAgent.skills.length === 0" class="empty-inline">
              No custom skills configured on this agent.
            </div>
            <div v-else class="list-cards">
              <div
                v-for="(sk, idx) in configurationStore.activeAgent.skills"
                :key="sk.name"
                class="item-card"
              >
                <div class="item-card-main">
                  <div class="item-title-row">
                    <code>{{ sk.name }}</code>
                    <span v-if="sk.preload" class="tk-lazy-badge">preloaded</span>
                    <span v-if="sk.allowed_tools?.length" class="meta-kv">
                      tools: {{ sk.allowed_tools.join(', ') }}
                    </span>
                  </div>
                  <div class="desc">{{ sk.description }}</div>
                  <pre class="item-preview">{{ sk.instructions }}</pre>
                </div>
                <div class="tk-actions">
                  <button class="icon-btn" @click="openSkillEditor(idx)">✎</button>
                  <button class="icon-btn danger" @click="configurationStore.removeAgentSkill(idx)">✕</button>
                </div>
              </div>
            </div>
          </section>

          <!-- Prompt Templates -->
          <section class="studio-card">
            <div class="card-header-row">
              <div>
                <h3 class="card-title">Prompt Templates (<code>PromptConfig</code> / MCP Prompts)</h3>
                <span class="desc">Jinja2 prompt templates exposed over MCP and available as Harness skills.</span>
              </div>
              <button class="btn-primary" @click="openPromptEditor(null)">+ New Prompt</button>
            </div>

            <div v-if="configurationStore.activeAgent.prompts.length === 0" class="empty-inline">
              No prompt templates configured.
            </div>
            <div v-else class="list-cards">
              <div
                v-for="(pr, idx) in configurationStore.activeAgent.prompts"
                :key="pr.prompt_id || pr.name"
                class="item-card"
              >
                <div class="item-card-main">
                  <div class="item-title-row">
                    <strong>{{ pr.name }}</strong>
                    <code v-if="pr.prompt_id">{{ pr.prompt_id }}</code>
                    <span v-if="pr.arguments?.length" class="meta-kv">
                      args: {{ pr.arguments.map((a) => a.name).join(', ') }}
                    </span>
                  </div>
                  <div class="desc">{{ pr.description }}</div>
                  <pre class="item-preview">{{ pr.prompt }}</pre>
                </div>
                <div class="tk-actions">
                  <button class="icon-btn" @click="openPromptEditor(idx)">✎</button>
                  <button class="icon-btn danger" @click="configurationStore.removeAgentPrompt(idx)">✕</button>
                </div>
              </div>
            </div>
          </section>

          <!-- Registered Global Skills Catalog -->
          <section v-if="schemaStore.registeredSkills.length > 0" class="studio-card">
            <h3 class="card-title">Registered Global Skills</h3>
            <div class="list-cards">
              <div v-for="gsk in schemaStore.registeredSkills" :key="gsk.name" class="item-card">
                <div class="item-card-main">
                  <div class="item-title-row">
                    <code>{{ gsk.name }}</code>
                  </div>
                  <div class="desc">{{ gsk.description }}</div>
                </div>
                <button class="mini-btn" @click="cloneGlobalSkill(gsk)">+ Copy to Agent</button>
              </div>
            </div>
          </section>
        </div>

        <!-- TAB 4: RULES & MCP SCHEMA -->
        <div v-else-if="activeTab === 'rules' && wf" class="card-stack">
          <section class="studio-card">
            <h3 class="card-title">Configuration Generation Rules</h3>
            <span class="desc">Injected into synthesis and Harness execution context for this configuration.</span>
            <ArrayStringField
              :model-value="normalizeRuleStrings(wf.rules?.rules ?? [])"
              @update:model-value="(vals) => configurationStore.updateActiveConfiguration({ rules: { rules: vals.map((prompt) => ({ prompt })) } })"
            />
          </section>

          <section class="studio-card">
            <h3 class="card-title">Configuration Input Parameters (MCP Tool Schema)</h3>
            <span class="desc">
              JSON Schema properties exposed when this configuration is called as an MCP tool or parameterized request.
            </span>
            <div class="field">
              <label class="label">Parameters Object (JSON)</label>
              <textarea
                class="input textarea mono"
                rows="8"
                :value="JSON.stringify(wf.parameters ?? { query: { type: 'string', description: 'User question' } }, null, 2)"
                @blur="onParametersBlur(($event.target as HTMLTextAreaElement).value)"
              />
            </div>
            <div class="field">
              <label class="label">Required Parameter Names</label>
              <ArrayStringField
                :model-value="wf.required ?? []"
                @update:model-value="(vals) => configurationStore.updateActiveConfiguration({ required: vals })"
              />
            </div>
          </section>
        </div>

        <!-- TAB 5: RAW JSON -->
        <div v-else-if="activeTab === 'json' && wf" class="card-stack">
          <section class="studio-card">
            <div class="card-header-row">
              <div>
                <h3 class="card-title">Raw Configuration Configuration JSON</h3>
                <span class="desc">Inspect or paste a complete v2 <code>ConfigurationConfig</code> JSON object.</span>
              </div>
              <button class="btn-secondary" @click="applyRawConfigurationJson">Apply JSON</button>
            </div>
            <textarea
              v-model="rawJsonDraft"
              class="input textarea mono"
              rows="22"
              spellcheck="false"
            />
          </section>
        </div>
      </div>
    </main>

    <!-- Toolkit Drawer -->
    <ToolkitEditPanel
      v-if="toolkitDrawerOpen"
      :toolkit="editingToolkitIndex !== null && wf ? wf.toolkits[editingToolkitIndex] : null"
      @save="onSaveToolkit"
      @close="toolkitDrawerOpen = false"
    />

    <!-- New Agent Modal -->
    <div v-if="showNewAgentModal" class="modal-backdrop" @click.self="showNewAgentModal = false">
      <div class="modal-card">
        <h3 class="modal-title">Create New Agent</h3>
        <div class="field">
          <label class="label">Agent ID</label>
          <input v-model="newAgentId" class="input" placeholder="research-assistant" />
        </div>
        <div class="field">
          <label class="label">Title</label>
          <input v-model="newAgentTitle" class="input" placeholder="Research Assistant" />
        </div>
        <div class="modal-actions">
          <button class="btn-secondary" @click="showNewAgentModal = false">Cancel</button>
          <button class="btn-primary" :disabled="!newAgentId.trim()" @click="onCreateAgent">Create</button>
        </div>
      </div>
    </div>

    <!-- New Configuration Modal -->
    <div v-if="showNewConfigurationModal" class="modal-backdrop" @click.self="showNewConfigurationModal = false">
      <div class="modal-card">
        <h3 class="modal-title">Create Configuration</h3>
        <div class="field">
          <label class="label">Configuration ID</label>
          <input v-model="newWfId" class="input" placeholder="deep_research" />
        </div>
        <div class="field">
          <label class="label">Display Name</label>
          <input v-model="newWfName" class="input" placeholder="Deep Research" />
        </div>
        <div class="field">
          <label class="label">Execution Mode</label>
          <select v-model="newWfMode" class="input">
            <option value="loop">Agentic Tool Loop (loop)</option>
            <option value="code">Deterministic Python Code Mode (code)</option>
          </select>
        </div>
        <div class="modal-actions">
          <button class="btn-secondary" @click="showNewConfigurationModal = false">Cancel</button>
          <button class="btn-primary" :disabled="!newWfId.trim()" @click="onCreateConfiguration">Create</button>
        </div>
      </div>
    </div>

    <!-- Skill Editor Modal -->
    <div v-if="skillModalOpen" class="modal-backdrop" @click.self="skillModalOpen = false">
      <div class="modal-card modal-wide">
        <h3 class="modal-title">{{ editingSkillIndex === null ? 'Add Agent Skill (SKILL.md)' : 'Edit Agent Skill' }}</h3>
        <div class="field">
          <label class="label">Skill Name (lowercase hyphenated slug, e.g. <code>triage-playbook</code>)</label>
          <input v-model="skillForm.name" class="input mono" placeholder="triage-playbook" :disabled="editingSkillIndex !== null" />
        </div>
        <div class="field">
          <label class="label">Description</label>
          <input v-model="skillForm.description" class="input" placeholder="When the agent should load this skill" />
        </div>
        <div class="field">
          <label class="label">Instructions (Markdown)</label>
          <textarea v-model="skillForm.instructions" class="input textarea" rows="6" />
        </div>
        <label class="inline-check">
          <input type="checkbox" v-model="skillForm.preload" />
          <span>Preload into initial system prompt</span>
        </label>
        <div class="modal-actions">
          <button class="btn-secondary" @click="skillModalOpen = false">Cancel</button>
          <button class="btn-primary" :disabled="!skillForm.name.trim() || !skillForm.description.trim()" @click="saveSkillModal">
            Save Skill
          </button>
        </div>
      </div>
    </div>

    <!-- Prompt Editor Modal -->
    <div v-if="promptModalOpen" class="modal-backdrop" @click.self="promptModalOpen = false">
      <div class="modal-card modal-wide">
        <h3 class="modal-title">{{ editingPromptIndex === null ? 'Add Prompt Template' : 'Edit Prompt Template' }}</h3>
        <div class="grid-2">
          <div class="field">
            <label class="label">Name</label>
            <input v-model="promptForm.name" class="input" placeholder="summarize_report" />
          </div>
          <div class="field">
            <label class="label">Description</label>
            <input v-model="promptForm.description" class="input" placeholder="Summarize quarterly report" />
          </div>
        </div>
        <div class="field">
          <label class="label">Jinja2 Prompt Body (<code>&#123;&#123; arg &#125;&#125;</code>)</label>
          <textarea v-model="promptForm.prompt" class="input textarea mono" rows="6" />
        </div>
        <div class="modal-actions">
          <button class="btn-secondary" @click="promptModalOpen = false">Cancel</button>
          <button class="btn-primary" :disabled="!promptForm.name.trim()" @click="savePromptModal">
            Save Prompt
          </button>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, reactive, ref, watch } from 'vue'
import { RouterLink } from 'vue-router'
import { validateConfigurationCode } from '@/api/v2'
import { useSchemaStore } from '@/stores/schema'
import { useConfigurationStore } from '@/stores/configuration'
import type {
  ExecutionMode,
  HarnessSkill,
  PromptConfig,
  Rule,
  ToolkitConfig,
  UsageLimits,
  ValidateCodeResult,
} from '@/types/arag'
import ArrayStringField from '@/components/sidebar/ArrayStringField.vue'
import ToolkitEditPanel from '@/components/toolkits/ToolkitEditPanel.vue'

type StudioTab = 'overview' | 'toolkits' | 'skills' | 'rules' | 'json' | 'agent'

const configurationStore = useConfigurationStore()
const schemaStore = useSchemaStore()

const activeTab = ref<StudioTab>('overview')
const agentIdInput = ref(configurationStore.activeAgentId || 'default')
const statusBanner = ref<{ kind: 'ok' | 'err'; text: string } | null>(null)

const wf = computed(() => configurationStore.activeConfiguration)

watch(
  () => configurationStore.activeAgentId,
  (id) => {
    if (id) agentIdInput.value = id
    if (configurationStore.activeAgent?.flatConfig && ['rules', 'json'].includes(activeTab.value)) {
      activeTab.value = 'overview'
    }
  },
  { immediate: true },
)

const WORKFLOW_TABS = computed(() => [
  { id: 'overview' as const, label: 'Harness & Code' },
  { id: 'toolkits' as const, label: 'Toolkits', count: wf.value?.toolkits.length ?? 0 },
  {
    id: 'skills' as const,
    label: 'Skills & Prompts',
    count:
      (configurationStore.activeAgent?.skills.length ?? 0) +
      (configurationStore.activeAgent?.prompts.length ?? 0),
  },
  ...(configurationStore.activeAgent?.flatConfig ? [] : [
    { id: 'rules' as const, label: 'Rules & MCP Schema' },
    { id: 'json' as const, label: 'Raw JSON' },
  ]),
])

function selectConfiguration(wfId: string) {
  configurationStore.setActiveConfiguration(wfId)
  if (activeTab.value === 'agent') activeTab.value = 'overview'
}

async function switchRestAgent() {
  const id = agentIdInput.value.trim()
  if (!id) return
  configurationStore.setActiveAgent(id)
  await schemaStore.load(id)
}

async function onSave() {
  statusBanner.value = null
  try {
    await configurationStore.save()
    statusBanner.value = { kind: 'ok', text: 'Configuration saved.' }
  } catch (e: unknown) {
    statusBanner.value = {
      kind: 'err',
      text: e instanceof Error ? e.message : String(e),
    }
  }
}

function setExecutionMode(mode: ExecutionMode) {
  if (!wf.value) return
  const updates: Record<string, unknown> = { execution_mode: mode }
  if (mode === 'code' && (!wf.value.code || !wf.value.code.trim())) {
    updates.code = CODE_TEMPLATES.parallel_rag
  }
  configurationStore.updateActiveConfiguration(updates)
}

function updateLimit(key: keyof UsageLimits, raw: string) {
  if (!wf.value) return
  const next: UsageLimits = { ...(wf.value.usage_limits ?? {}) }
  next[key] = raw === '' ? null : Number(raw)
  configurationStore.updateActiveConfiguration({ usage_limits: next })
}

function normalizeRuleStrings(rules: Array<Rule | string>): string[] {
  return rules.map((r) => (typeof r === 'string' ? r : r.prompt))
}

function onParametersBlur(raw: string) {
  try {
    const parsed = JSON.parse(raw)
    configurationStore.updateActiveConfiguration({ parameters: parsed })
  } catch {
    statusBanner.value = { kind: 'err', text: 'Invalid JSON in Parameters schema.' }
  }
}

// ── Raw JSON sync ─────────────────────────────────────────────────────────

const rawJsonDraft = ref('')
watch(
  [wf, activeTab],
  () => {
    if (activeTab.value === 'json' && wf.value) {
      rawJsonDraft.value = JSON.stringify(wf.value, null, 2)
    }
  },
  { immediate: true },
)

function applyRawConfigurationJson() {
  try {
    const parsed = JSON.parse(rawJsonDraft.value)
    configurationStore.updateActiveConfiguration(parsed)
    statusBanner.value = { kind: 'ok', text: 'Applied raw JSON to active configuration (click Save Configuration to persist).' }
  } catch (e: unknown) {
    statusBanner.value = {
      kind: 'err',
      text: `Invalid JSON: ${e instanceof Error ? e.message : String(e)}`,
    }
  }
}

// ── Code Mode Editor & Validation ─────────────────────────────────────────

const codeEditorEl = ref<HTMLTextAreaElement | null>(null)
const validatingCode = ref(false)
const codeValidation = ref<ValidateCodeResult | null>(null)
let validateTimer: ReturnType<typeof setTimeout> | null = null

const codeLineCount = computed(() => {
  const code = wf.value?.code ?? ''
  return Math.max(12, code.split('\n').length)
})

const CODE_TEMPLATES: Record<string, string> = {
  parallel_rag: `# Parallel retrieval + grounded synthesis with citations
batches = parallel([
    call(kb__ask, question=question),
])
contexts = [ctx for batch in batches for ctx in batch.get('contexts', [])]
emit_step('Retrieval complete', value=str(len(contexts)) + ' context(s) gathered')

synth = synth__synthesize_answer(
    question=question,
    contexts=contexts,
    citations=True,
)
output({
    'answer': synth['answer'],
    'citations': synth['citations'],
    'contexts': contexts,
    'is_answered': synth['is_answered'],
})
`,
  validated_fallback: `# Retrieve, validate & prune chunks, and trigger fallback on missing info
primary = kb__ask(question=question)
checked = ctxops__validate_contexts(
    question=question,
    contexts=primary.get('contexts', []),
    prune=True,
)
contexts = list(checked.get('contexts', []))

if checked.get('missing_query'):
    extra = web__internet_search(question=checked['missing_query'])
    contexts.extend(extra.get('contexts', []))

synth = synth__synthesize_answer(question=question, contexts=contexts, citations=True)
output({
    'answer': synth['answer'],
    'citations': synth['citations'],
    'contexts': contexts,
    'is_answered': synth['is_answered'],
})
`,
  iterative_eval: `# Iterative gap-check loop + REMi groundedness evaluation
queries = [question]
contexts = []

for attempt in range(2):
    batches = parallel([call(kb__ask, question=q) for q in queries])
    for b in batches:
        contexts.extend(b.get('contexts', []))
    gap = eval__detect_missing_info(question=question, contexts=contexts)
    if gap['answered'] or not gap['questions']:
        break
    queries = gap['questions']

synth = synth__synthesize_answer(question=question, contexts=contexts, citations=True)
remi = eval__evaluate_remi(
    question=question,
    answer=synth['answer'],
    contexts=contexts,
    is_answered=synth['is_answered'],
)
contexts.extend(remi.get('contexts', []))

output({
    'answer': synth['answer'],
    'citations': synth['citations'],
    'contexts': contexts,
    'is_answered': synth['is_answered'],
})
`,
}

const DEFAULT_TOOL_NAMES: Record<string, string> = {
  nucliadb: 'ask(question=question)',
  nucliadb_sync: 'ask(question=question)',
  google: 'internet_search(question=question)',
  perplexity: 'perplexity_answer(question=question)',
  http: 'http_fetch(question=question)',
  external: 'webhook_send(payload={})',
  static: 'get_static_context()',
  context_ops: 'validate_contexts(question=question, contexts=contexts)',
  synthesis: 'synthesize_answer(question=question, contexts=contexts, citations=True)',
  evaluation: 'evaluate_remi(question=question, answer=answer, contexts=contexts)',
  decision: 'check_condition(text=question, condition_prompt="Is technical?")',
  rephrase: 'rephrase_question(question=question)',
}

const toolkitSnippets = computed(() => {
  const list: Array<{ label: string; code: string }> = []
  for (const tk of wf.value?.toolkits ?? []) {
    const prefix = tk.namespace ? `${tk.namespace}__` : ''
    const sample = DEFAULT_TOOL_NAMES[tk.toolkit] ?? 'call_tool(question=question)'
    const callExpr = `${prefix}${sample}`
    list.push({
      label: callExpr.split('(')[0],
      code: `res = ${callExpr}\n`,
    })
  }
  list.push({
    label: 'output({...})',
    code: "output({'answer': answer, 'contexts': contexts, 'is_answered': True})\n",
  })
  return list
})

function onCodeInput(code: string) {
  configurationStore.updateActiveConfiguration({ code: code })
  if (validateTimer) clearTimeout(validateTimer)
  if (!code.trim()) {
    codeValidation.value = null
    return
  }
  validateTimer = setTimeout(() => {
    void runCodeValidation()
  }, 600)
}

async function runCodeValidation() {
  const code = wf.value?.code ?? ''
  if (!code.trim()) return
  validatingCode.value = true
  try {
    codeValidation.value = await validateConfigurationCode(code)
  } catch (e: unknown) {
    codeValidation.value = {
      valid: false,
      error: e instanceof Error ? e.message : String(e),
      calls: [],
      uses_parallel: false,
      uses_output: false,
      uses_emit_step: false,
    }
  } finally {
    validatingCode.value = false
  }
}

function applyCodeTemplate(key: string) {
  const tpl = CODE_TEMPLATES[key]
  if (!tpl) return
  configurationStore.updateActiveConfiguration({ code: tpl })
  void runCodeValidation()
}

function insertSnippet(snippet: string) {
  const el = codeEditorEl.value
  const current = wf.value?.code ?? ''
  if (!el) {
    onCodeInput(current + (current.endsWith('\n') || !current ? '' : '\n') + snippet)
    return
  }
  const start = el.selectionStart ?? current.length
  const end = el.selectionEnd ?? current.length
  const updated = current.slice(0, start) + snippet + current.slice(end)
  onCodeInput(updated)
}

function insertTab(e: KeyboardEvent) {
  const el = e.target as HTMLTextAreaElement
  const current = wf.value?.code ?? ''
  const start = el.selectionStart
  const end = el.selectionEnd
  const updated = current.slice(0, start) + '    ' + current.slice(end)
  onCodeInput(updated)
  requestAnimationFrame(() => {
    el.selectionStart = el.selectionEnd = start + 4
  })
}

// ── Toolkit Drawer ────────────────────────────────────────────────────────

const toolkitDrawerOpen = ref(false)
const editingToolkitIndex = ref<number | null>(null)

function openAddToolkit() {
  editingToolkitIndex.value = null
  toolkitDrawerOpen.value = true
}

function openEditToolkit(idx: number) {
  editingToolkitIndex.value = idx
  toolkitDrawerOpen.value = true
}

async function onSaveToolkit(tk: ToolkitConfig) {
  try {
    if (editingToolkitIndex.value === null) {
      await configurationStore.addToolkit(tk)
    } else {
      await configurationStore.updateToolkit(editingToolkitIndex.value, tk)
    }
    toolkitDrawerOpen.value = false
  } catch (e: unknown) {
    statusBanner.value = { kind: 'err', text: e instanceof Error ? e.message : String(e) }
  }
}

async function onRemoveToolkit(idx: number) {
  try {
    await configurationStore.removeToolkit(idx)
  } catch (e: unknown) {
    statusBanner.value = { kind: 'err', text: e instanceof Error ? e.message : String(e) }
  }
}

// ── Agent / Configuration Modals ───────────────────────────────────────────────

const showNewAgentModal = ref(false)
const newAgentId = ref('')
const newAgentTitle = ref('')

function onCreateAgent() {
  configurationStore.createAgent(newAgentId.value, newAgentTitle.value)
  newAgentId.value = ''
  newAgentTitle.value = ''
  showNewAgentModal.value = false
}

const showNewConfigurationModal = ref(false)
const newWfId = ref('')
const newWfName = ref('')
const newWfMode = ref<ExecutionMode>('loop')

async function onCreateConfiguration() {
  try {
    await configurationStore.addConfiguration(newWfId.value, newWfName.value, newWfMode.value)
    newWfId.value = ''
    newWfName.value = ''
    showNewConfigurationModal.value = false
  } catch (e: unknown) {
    statusBanner.value = { kind: 'err', text: e instanceof Error ? e.message : String(e) }
  }
}

async function onDeleteConfiguration(wfId: string) {
  try {
    await configurationStore.removeConfiguration(wfId)
  } catch (e: unknown) {
    statusBanner.value = { kind: 'err', text: e instanceof Error ? e.message : String(e) }
  }
}

// ── Skill & Prompt Modals ─────────────────────────────────────────────────

const skillModalOpen = ref(false)
const editingSkillIndex = ref<number | null>(null)
const skillForm = reactive<HarnessSkill>({
  name: '',
  description: '',
  instructions: '',
  preload: false,
})

function openSkillEditor(idx: number | null) {
  editingSkillIndex.value = idx
  if (idx !== null && configurationStore.activeAgent?.skills[idx]) {
    const existing = configurationStore.activeAgent.skills[idx]
    Object.assign(skillForm, JSON.parse(JSON.stringify(existing)))
  } else {
    Object.assign(skillForm, {
      name: '',
      description: '',
      instructions: '',
      preload: false,
    })
  }
  skillModalOpen.value = true
}

async function saveSkillModal() {
  try {
    const slug = skillForm.name
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '')
    const payload: HarnessSkill = {
      name: slug || 'skill',
      description: skillForm.description.trim(),
      instructions: skillForm.instructions,
      preload: Boolean(skillForm.preload),
    }
    if (editingSkillIndex.value === null) {
      await configurationStore.addAgentSkill(payload)
    } else {
      await configurationStore.updateAgentSkill(editingSkillIndex.value, payload)
    }
    skillModalOpen.value = false
  } catch (e: unknown) {
    statusBanner.value = { kind: 'err', text: e instanceof Error ? e.message : String(e) }
  }
}

async function cloneGlobalSkill(gsk: HarnessSkill) {
  await configurationStore.addAgentSkill({
    ...gsk,
    name: `${gsk.name}-custom`,
  })
}

const promptModalOpen = ref(false)
const editingPromptIndex = ref<number | null>(null)
const promptForm = reactive<PromptConfig>({
  name: '',
  description: '',
  prompt: '',
})

function openPromptEditor(idx: number | null) {
  editingPromptIndex.value = idx
  if (idx !== null && configurationStore.activeAgent?.prompts[idx]) {
    const existing = configurationStore.activeAgent.prompts[idx]
    Object.assign(promptForm, JSON.parse(JSON.stringify(existing)))
  } else {
    Object.assign(promptForm, { name: '', description: '', prompt: '' })
  }
  promptModalOpen.value = true
}

async function savePromptModal() {
  try {
    const payload: PromptConfig = {
      name: promptForm.name.trim(),
      description: promptForm.description.trim(),
      prompt: promptForm.prompt,
      prompt_id: promptForm.prompt_id ?? undefined,
    }
    if (editingPromptIndex.value === null) {
      await configurationStore.addAgentPrompt(payload)
    } else {
      await configurationStore.updateAgentPrompt(editingPromptIndex.value, payload)
    }
    promptModalOpen.value = false
  } catch (e: unknown) {
    statusBanner.value = { kind: 'err', text: e instanceof Error ? e.message : String(e) }
  }
}
</script>

<style scoped>
.studio-page {
  display: flex; height: 100%; overflow: hidden; background: #11111d;
}

/* Sidebar */
.studio-sidebar {
  width: 260px; flex-shrink: 0; background: #0c0c16;
  border-right: 1px solid #1f1f34; display: flex; flex-direction: column;
  padding: 14px; gap: 18px; overflow-y: auto;
}
.sidebar-section { display: flex; flex-direction: column; gap: 8px; }
.configurations-section { flex: 1; min-height: 0; }
.section-header { display: flex; align-items: center; justify-content: space-between; }
.section-label {
  font-size: 11px; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.06em; color: #757592;
}
.mini-btn {
  background: #1a1a2e; border: 1px solid #2d2d48; color: #cfcfe6;
  font-size: 11px; font-weight: 600; padding: 3px 8px; border-radius: 5px; cursor: pointer;
}
.mini-btn:hover { border-color: #7c5cfc; color: #fff; }

.sidebar-select, .sidebar-input {
  width: 100%; background: #151526; border: 1px solid #2a2a44; color: #e4e4f2;
  padding: 7px 9px; border-radius: 6px; font-size: 12px; outline: none;
}
.agent-input-row { display: flex; gap: 6px; }
.agent-meta-btn {
  background: #141424; border: 1px solid #24243c; color: #b4b4ce;
  padding: 7px 10px; border-radius: 6px; font-size: 12px; text-align: left; cursor: pointer;
}
.agent-meta-btn.active, .agent-meta-btn:hover {
  border-color: #7c5cfc; color: #fff; background: #1b1833;
}

.configuration-list { display: flex; flex-direction: column; gap: 6px; overflow-y: auto; }
.configuration-item {
  padding: 9px 10px; border-radius: 8px; background: #131322;
  border: 1px solid #202036; cursor: pointer; display: flex; flex-direction: column; gap: 5px;
}
.configuration-item:hover { border-color: #36365a; }
.configuration-item.active { background: #1b1836; border-color: #7c5cfc; }
.wf-item-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
.wf-name { font-size: 13px; font-weight: 600; color: #ededf8; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.wf-item-sub {
  display: flex; align-items: center; gap: 8px; font-size: 11px; color: #787896;
}
.wf-item-sub code { font-family: 'SF Mono', Menlo, monospace; color: #9c9cb8; }
.wf-del-btn {
  margin-left: auto; background: none; border: none; color: #666; cursor: pointer; font-size: 11px;
}
.wf-del-btn:hover { color: #ff6666; }

.mode-pill {
  font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
  padding: 2px 7px; border-radius: 99px; flex-shrink: 0;
}
.mode-loop { background: rgba(33, 150, 243, 0.16); color: #64b5f6; }
.mode-code { background: rgba(124, 92, 252, 0.2); color: #b79eff; }

/* Main workspace */
.studio-main { flex: 1; display: flex; flex-direction: column; min-width: 0; overflow: hidden; }
.studio-topbar {
  display: flex; align-items: center; justify-content: space-between;
  padding: 12px 24px; background: #0e0e1a; border-bottom: 1px solid #1f1f34; gap: 12px;
}
.topbar-left, .topbar-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.topbar-title { margin: 0; font-size: 17px; font-weight: 700; color: #f0f0fa; }
.id-badge {
  font-family: 'SF Mono', Menlo, monospace; font-size: 11px;
  background: #1b1b30; color: #a5a5c4; padding: 2px 7px; border-radius: 5px;
}
.saved-badge { font-size: 12px; color: #4caf50; }
.unsaved-badge { font-size: 12px; color: #f5a623; font-weight: 600; }

.status-banner {
  display: flex; align-items: center; justify-content: space-between;
  padding: 8px 24px; font-size: 12px;
}
.status-banner.ok { background: rgba(76, 175, 80, 0.14); color: #81c784; border-bottom: 1px solid rgba(76, 175, 80, 0.3); }
.status-banner.err { background: rgba(255, 85, 85, 0.14); color: #ff8a80; border-bottom: 1px solid rgba(255, 85, 85, 0.3); }
.banner-close { background: none; border: none; color: inherit; cursor: pointer; }

.sub-tabs {
  display: flex; gap: 4px; padding: 0 24px; background: #0e0e1a;
  border-bottom: 1px solid #1f1f34; flex-shrink: 0;
}
.sub-tab {
  background: none; border: none; border-bottom: 2px solid transparent;
  color: #8888a4; padding: 10px 14px; font-size: 13px; font-weight: 600;
  cursor: pointer; display: flex; align-items: center; gap: 6px;
}
.sub-tab:hover { color: #dcdcf0; }
.sub-tab.active { color: #fff; border-bottom-color: #7c5cfc; }
.tab-count {
  font-size: 10px; background: #22223a; color: #b4b4d0;
  padding: 1px 6px; border-radius: 99px;
}

.studio-body { flex: 1; overflow-y: auto; padding: 22px 24px; }
.card-stack { display: flex; flex-direction: column; gap: 18px; max-width: 1180px; }
.studio-card {
  background: #161626; border: 1px solid #24243c; border-radius: 10px;
  padding: 18px 20px; display: flex; flex-direction: column; gap: 14px;
}
.card-header-row {
  display: flex; align-items: flex-start; justify-content: space-between; gap: 16px;
}
.card-title { margin: 0; font-size: 15px; font-weight: 700; color: #ededf8; }
.desc { font-size: 12px; color: #7e7e9a; line-height: 1.45; }
.req { color: #ff5555; }

.mode-segmented {
  display: flex; background: #0e0e1a; border: 1px solid #2a2a44; border-radius: 8px; padding: 2px; flex-shrink: 0;
}
.seg-btn {
  background: none; border: none; color: #8c8ca8; padding: 6px 12px;
  border-radius: 6px; font-size: 12px; font-weight: 600; cursor: pointer;
}
.seg-btn.active { background: #7c5cfc; color: #fff; }

.grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.grid-3 { display: grid; grid-template-columns: 1fr 1.4fr 1fr; gap: 12px; }
.grid-5 { display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; }
.field { display: flex; flex-direction: column; gap: 4px; }
.label { font-size: 12px; font-weight: 600; color: #c4c4d8; }
.input {
  background: #10101c; border: 1px solid #2b2b46; border-radius: 6px;
  padding: 7px 10px; color: #ededf8; font-size: 13px; outline: none; width: 100%;
}
.input:focus { border-color: #7c5cfc; }
.textarea { resize: vertical; font-family: inherit; line-height: 1.5; }
.mono { font-family: 'SF Mono', Menlo, Consolas, monospace; font-size: 12px; }

.toggles-strip { display: flex; flex-wrap: wrap; gap: 20px; padding-top: 4px; }
.inline-check {
  display: inline-flex; align-items: center; gap: 8px; font-size: 12px; color: #cfcfe2; cursor: pointer;
}
.limits-details {
  border-top: 1px solid #222238; padding-top: 10px; font-size: 12px; color: #9c9cb8;
}
.limits-details summary { cursor: pointer; font-weight: 600; }
.limits-grid { margin-top: 10px; }

/* Code Mode IDE */
.code-toolbar { display: flex; gap: 8px; align-items: center; flex-shrink: 0; }
.template-select {
  background: #10101c; border: 1px solid #2d2d48; color: #cfcfe6;
  border-radius: 6px; padding: 6px 10px; font-size: 12px;
}
.snippet-bar {
  display: flex; align-items: center; flex-wrap: wrap; gap: 6px;
}
.snippet-label { font-size: 11px; color: #787896; }
.snippet-chip {
  background: #1d1a36; border: 1px solid #352f66; color: #c4b5fd;
  font-family: 'SF Mono', Menlo, monospace; font-size: 11px;
  padding: 3px 8px; border-radius: 5px; cursor: pointer;
}
.snippet-chip:hover { background: #2b2552; color: #fff; }

.code-editor-wrap {
  display: flex; border: 1px solid #2b2b46; border-radius: 8px;
  background: #0b0b14; overflow: hidden; min-height: 280px;
}
.line-numbers {
  padding: 12px 10px; background: #0e0e1a; border-right: 1px solid #1e1e32;
  color: #4f4f6a; font-family: 'SF Mono', Menlo, Consolas, monospace;
  font-size: 12px; line-height: 1.6; text-align: right; user-select: none;
  display: flex; flex-direction: column;
}
.code-textarea {
  flex: 1; background: transparent; border: none; color: #e8e8f8;
  padding: 12px 14px; font-family: 'SF Mono', Menlo, Consolas, monospace;
  font-size: 12.5px; line-height: 1.6; resize: vertical; outline: none; min-height: 280px;
}

.validation-bar {
  display: flex; flex-direction: column; gap: 8px; padding: 10px 12px;
  border-radius: 7px; font-size: 12px;
}
.val-ok { background: rgba(76, 175, 80, 0.1); border: 1px solid rgba(76, 175, 80, 0.3); color: #81c784; }
.val-err { background: rgba(255, 85, 85, 0.12); border: 1px solid rgba(255, 85, 85, 0.35); color: #ff8a80; }
.val-main { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
.val-badges { display: flex; gap: 6px; flex-wrap: wrap; }
.val-pill {
  font-size: 11px; padding: 2px 8px; border-radius: 99px;
  background: #1b1b2e; color: #9090ab;
}
.val-pill.active { background: rgba(76, 175, 80, 0.2); color: #a5d6a7; }
.call-chip {
  font-family: 'SF Mono', Menlo, monospace; font-size: 11px;
  background: rgba(124, 92, 252, 0.18); color: #c4b5fd; padding: 2px 7px; border-radius: 4px;
}

/* Toolkits Grid */
.section-bar { display: flex; align-items: center; justify-content: space-between; gap: 16px; }
.empty-box {
  background: #151525; border: 1px dashed #2d2d4a; border-radius: 10px;
  padding: 36px; text-align: center; display: flex; flex-direction: column; align-items: center; gap: 10px;
}
.empty-inline { font-size: 12px; color: #6c6c88; font-style: italic; }
.toolkit-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(310px, 1fr)); gap: 14px; }
.toolkit-card {
  background: #161626; border: 1px solid #252540; border-radius: 10px;
  padding: 15px 16px; display: flex; flex-direction: column; gap: 8px;
}
.toolkit-card:hover { border-color: #3f3f68; }
.tk-card-top { display: flex; align-items: center; justify-content: space-between; }
.tk-badges { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.tk-type-badge {
  background: #231f42; color: #b39ddb; font-size: 11px; font-weight: 700;
  padding: 2px 8px; border-radius: 99px;
}
.tk-ns-badge {
  font-family: 'SF Mono', Menlo, monospace; font-size: 11px;
  background: #142638; color: #64b5f6; padding: 2px 6px; border-radius: 4px;
}
.tk-lazy-badge {
  font-size: 10px; background: rgba(245, 166, 35, 0.16); color: #f5a623;
  padding: 2px 6px; border-radius: 99px; font-weight: 600;
}
.tk-title { font-size: 14px; font-weight: 700; color: #ededf8; }
.tk-desc { font-size: 12px; color: #7e7e9a; line-height: 1.4; }
.tk-meta { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 4px; }
.meta-kv { font-size: 11px; color: #9494b2; }
.meta-kv code { font-family: 'SF Mono', Menlo, monospace; color: #cfcfe8; }
.tk-actions { display: flex; gap: 4px; }
.icon-btn {
  background: none; border: none; color: #8484a2; cursor: pointer;
  padding: 4px 7px; border-radius: 5px; font-size: 13px;
}
.icon-btn:hover { background: #24243e; color: #fff; }
.icon-btn.danger:hover { background: rgba(255, 85, 85, 0.16); color: #ff6666; }

/* Skills & Prompts list */
.list-cards { display: flex; flex-direction: column; gap: 10px; }
.item-card {
  display: flex; align-items: flex-start; justify-content: space-between; gap: 12px;
  background: #11111e; border: 1px solid #222238; border-radius: 8px; padding: 12px 14px;
}
.item-card-main { display: flex; flex-direction: column; gap: 4px; min-width: 0; flex: 1; }
.item-title-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; font-size: 13px; color: #ededf8; }
.item-title-row code { font-size: 11px; background: #1d1d32; padding: 1px 6px; border-radius: 4px; color: #a8a8c8; }
.item-preview {
  margin: 4px 0 0; font-family: 'SF Mono', Menlo, monospace; font-size: 11px;
  color: #9e9eba; white-space: pre-wrap; max-height: 90px; overflow-y: auto;
  background: #0c0c16; padding: 6px 8px; border-radius: 5px;
}

/* Buttons & Modals */
.btn-primary {
  background: #7c5cfc; color: #fff; border: none; border-radius: 7px;
  padding: 7px 15px; font-size: 12.5px; font-weight: 600; cursor: pointer; text-decoration: none;
}
.btn-primary:hover:not(:disabled) { background: #6b4ae8; }
.btn-primary:disabled { opacity: 0.45; cursor: not-allowed; }
.btn-secondary {
  background: #19192c; color: #cfcfe6; border: 1px solid #2e2e4a;
  border-radius: 7px; padding: 7px 13px; font-size: 12.5px; font-weight: 600;
  cursor: pointer; text-decoration: none;
}
.btn-secondary:hover { border-color: #7c5cfc; color: #fff; }

.modal-backdrop {
  position: fixed; inset: 0; background: rgba(0, 0, 0, 0.62);
  display: flex; align-items: center; justify-content: center; z-index: 250;
}
.modal-card {
  width: 420px; max-width: 94vw; background: #17172a;
  border: 1px solid #2d2d4a; border-radius: 12px; padding: 20px 22px;
  display: flex; flex-direction: column; gap: 12px;
}
.modal-wide { width: 580px; }
.modal-title { margin: 0; font-size: 16px; font-weight: 700; color: #ededf8; }
.modal-actions { display: flex; justify-content: flex-end; gap: 8px; margin-top: 6px; }
</style>
