<template>
  <div class="panel-backdrop" @click.self="emit('close')">
    <div class="edit-panel">
      <div class="panel-header">
        <h2 class="panel-title">
          {{ isNew ? 'Wrap Agent as MCP Tool' : 'Edit Wrapped Agent Tool' }}
        </h2>
        <button class="close-btn" @click="emit('close')">✕</button>
      </div>

      <div class="panel-body">
        <div class="field-grid">
          <div class="form-field">
            <label class="form-label">MCP Tool Name <span class="required">*</span></label>
            <input
              v-model="toolName"
              class="form-input mono"
              placeholder="e.g. billing_lookup"
              spellcheck="false"
            />
          </div>
          <div class="form-field">
            <label class="form-label">Target Agent <span class="required">*</span></label>
            <input
              v-model="agentId"
              list="mcp-wrap-agent-ids"
              class="form-input mono"
              placeholder="Select or enter agent_id…"
            />
            <datalist id="mcp-wrap-agent-ids">
              <option v-for="id in configurationStore.agentIds" :key="id" :value="id" />
            </datalist>
          </div>
        </div>

        <div class="form-field">
          <label class="form-label">Tool Description <span class="required">*</span></label>
          <textarea
            v-model="description"
            class="form-input"
            rows="2"
            placeholder="Describe when MCP clients should invoke this agent tool…"
          />
        </div>

        <!-- Parameters & Context Loop Injection -->
        <div class="config-section">
          <div class="section-header-row">
            <h4 class="section-title">Tool Parameters & Context Loop Injection</h4>
            <div class="seg-toggle">
              <button
                type="button"
                class="seg-btn"
                :class="{ 'seg-btn--active': schemaMode === 'builder' }"
                @click="schemaMode = 'builder'"
              >
                Parameter Builder
              </button>
              <button
                type="button"
                class="seg-btn"
                :class="{ 'seg-btn--active': schemaMode === 'json' }"
                @click="schemaMode = 'json'"
              >
                Raw JSON Schema
              </button>
            </div>
          </div>

          <div class="context-mode-bar">
            <label class="form-label">Context Injection Policy:</label>
            <select v-model="contextMapping" class="form-input form-input--compact">
              <option value="all">Inject all parameters into Agent Context Loop</option>
              <option value="selected">Inject only checked parameters into Agent Context Loop</option>
            </select>
          </div>
          <p class="form-desc">
            Injected parameters are passed to the agent's context loop in
            <code>agent_context["arguments"]</code> and rendered inside
            <code>&lt;CONTEXT_PARAMETERS&gt;</code> on the system prompt.
          </p>

          <div v-if="schemaMode === 'builder'" class="params-list">
            <div
              v-for="(param, idx) in paramsList"
              :key="idx"
              class="param-card"
            >
              <div class="param-row-top">
                <input
                  v-model="param.name"
                  class="form-input mono"
                  placeholder="parameter_name"
                />
                <select v-model="param.type" class="form-input param-type">
                  <option value="string">string</option>
                  <option value="number">number</option>
                  <option value="integer">integer</option>
                  <option value="boolean">boolean</option>
                  <option value="array">array</option>
                  <option value="object">object</option>
                </select>
                <label class="chk-label" title="Mark parameter as required in MCP inputSchema">
                  <input v-model="param.required" type="checkbox" />
                  <span>Required</span>
                </label>
                <label
                  class="chk-label chk-label--accent"
                  title="Send this parameter into the agent's context loop"
                >
                  <input
                    type="checkbox"
                    :checked="contextMapping === 'all' || param.injectContext"
                    :disabled="contextMapping === 'all'"
                    @change="param.injectContext = ($event.target as HTMLInputElement).checked"
                  />
                  <span>In Context</span>
                </label>
                <button
                  type="button"
                  class="icon-del"
                  title="Remove parameter"
                  @click="paramsList.splice(idx, 1)"
                >
                  ✕
                </button>
              </div>
              <div class="param-row-bottom">
                <input
                  v-model="param.description"
                  class="form-input"
                  placeholder="Description shown to MCP caller"
                />
                <input
                  v-model="param.defaultVal"
                  class="form-input"
                  placeholder="Default value (optional)"
                />
                <input
                  v-model="param.enumCsv"
                  class="form-input"
                  placeholder="Enum CSV (e.g. low,medium,high)"
                />
              </div>
            </div>

            <button type="button" class="btn-dashed" @click="addParamRow">
              + Add Tool Parameter
            </button>
          </div>

          <div v-else class="form-field">
            <label class="form-label">Input JSON Schema (<code>type: "object"</code>)</label>
            <textarea
              v-model="rawSchemaText"
              class="form-input mono"
              rows="8"
              spellcheck="false"
            />
            <span v-if="rawSchemaError" class="error-text">{{ rawSchemaError }}</span>
            <div v-if="contextMapping === 'selected'" class="form-field" style="margin-top: 8px">
              <label class="form-label">Context Parameters Allowlist</label>
              <ArrayStringField
                v-model="manualContextParams"
                placeholder="Parameter name to inject into context…"
              />
            </div>
          </div>
        </div>

        <!-- Question Template -->
        <div class="config-section">
          <h4 class="section-title">Question / Prompt Template</h4>
          <p class="form-desc">
            Optional Jinja2 or <code>{var}</code> template forming the user question sent to the agent.
            Leave empty to use the <code>question</code> / <code>query</code> parameter automatically.
          </p>
          <div v-if="availableParamNames.length > 0" class="chip-bar">
            <span class="chip-hint">Insert:</span>
            <button
              v-for="pName in availableParamNames"
              :key="pName"
              type="button"
              class="param-chip"
              @click="insertPlaceholder(pName)"
            >
              + &#123;&#123; {{ pName }} &#125;&#125;
            </button>
          </div>
          <textarea
            v-model="questionTemplate"
            class="form-input mono"
            rows="3"
            placeholder="e.g. Investigate {{ issue }} for customer in {{ region }}"
          />
        </div>

        <!-- Session Routing -->
        <div class="config-section">
          <h4 class="section-title">Session Continuity</h4>
          <div class="field-grid">
            <div class="form-field">
              <label class="form-label">Session Mode</label>
              <select v-model="sessionMode" class="form-input">
                <option value="mcp_session">Bind to MCP Session ID</option>
                <option value="ephemeral">Stateless / Ephemeral per call</option>
                <option value="fixed">Fixed Conversation Session ID</option>
              </select>
            </div>
            <div v-if="sessionMode === 'fixed'" class="form-field">
              <label class="form-label">Fixed Session ID <span class="required">*</span></label>
              <input
                v-model="fixedSessionId"
                class="form-input mono"
                placeholder="shared-ops-session"
              />
            </div>
          </div>
        </div>
      </div>

      <div class="panel-footer">
        <button class="btn-ghost" @click="emit('close')">Cancel</button>
        <button class="btn-primary" :disabled="!canSave" @click="onSave">
          {{ isNew ? 'Add Agent Tool' : 'Save Agent Tool' }}
        </button>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, ref } from 'vue'
import { useConfigurationStore } from '@/stores/configuration'
import type {
  JsonSchema,
  MCPAgentTool,
  MCPAgentToolParameter,
  MCPContextMapping,
  MCPParameterType,
  MCPSessionMode,
} from '@/types/arag'
import ArrayStringField from '@/components/sidebar/ArrayStringField.vue'

interface EditableParam {
  name: string
  type: MCPParameterType
  description: string
  required: boolean
  defaultVal: string
  enumCsv: string
  injectContext: boolean
}

const props = defineProps<{
  agentTool: MCPAgentTool | null
}>()

const emit = defineEmits<{
  (e: 'save', value: MCPAgentTool): void
  (e: 'close'): void
}>()

const configurationStore = useConfigurationStore()
const isNew = computed(() => props.agentTool === null)

const toolName = ref(props.agentTool?.tool_name ?? '')
const agentId = ref(
  props.agentTool?.agent_id ?? configurationStore.activeAgentId ?? '',
)
const description = ref(props.agentTool?.description ?? '')
const contextMapping = ref<MCPContextMapping>(
  props.agentTool?.context_mapping ?? 'all',
)
const questionTemplate = ref(props.agentTool?.question_template ?? '')
const sessionMode = ref<MCPSessionMode>(
  props.agentTool?.session_mode ?? 'mcp_session',
)
const fixedSessionId = ref(props.agentTool?.fixed_session_id ?? '')

const hasExplicitRawSchema = Boolean(
  props.agentTool?.input_schema && !props.agentTool?.parameters,
)
const schemaMode = ref<'builder' | 'json'>(
  hasExplicitRawSchema ? 'json' : 'builder',
)

const existingSelected = new Set(props.agentTool?.context_parameters ?? [])
const paramsList = ref<EditableParam[]>(
  props.agentTool?.parameters?.length
    ? props.agentTool.parameters.map((p) => ({
        name: p.name,
        type: p.type,
        description: p.description ?? '',
        required: p.required,
        defaultVal:
          p.default !== undefined && p.default !== null
            ? typeof p.default === 'string'
              ? p.default
              : JSON.stringify(p.default)
            : '',
        enumCsv: Array.isArray(p.enum) ? p.enum.join(', ') : '',
        injectContext:
          (props.agentTool?.context_mapping ?? 'all') === 'all' ||
          existingSelected.has(p.name),
      }))
    : [
        {
          name: 'query',
          type: 'string',
          description: 'Question or task for the agent',
          required: true,
          defaultVal: '',
          enumCsv: '',
          injectContext: true,
        },
      ],
)

const rawSchemaText = ref(
  JSON.stringify(
    props.agentTool?.input_schema ?? {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Question for the agent' },
      },
      required: ['query'],
    },
    null,
    2,
  ),
)
const manualContextParams = ref<string[]>([
  ...(props.agentTool?.context_parameters ?? []),
])

const rawSchemaError = computed<string | null>(() => {
  if (schemaMode.value !== 'json') return null
  try {
    const parsed = JSON.parse(rawSchemaText.value)
    if (!parsed || parsed.type !== 'object') {
      return 'JSON Schema root must have "type": "object"'
    }
    return null
  } catch (e: unknown) {
    return e instanceof Error ? e.message : 'Invalid JSON'
  }
})

const availableParamNames = computed<string[]>(() => {
  if (schemaMode.value === 'builder') {
    return paramsList.value.map((p) => p.name.trim()).filter(Boolean)
  }
  try {
    const parsed = JSON.parse(rawSchemaText.value)
    return Object.keys(parsed?.properties ?? {})
  } catch {
    return []
  }
})

const canSave = computed(() => {
  if (!toolName.value.trim() || !agentId.value.trim()) return false
  if (sessionMode.value === 'fixed' && !fixedSessionId.value.trim()) return false
  if (schemaMode.value === 'json' && rawSchemaError.value) return false
  return true
})

function addParamRow() {
  paramsList.value.push({
    name: '',
    type: 'string',
    description: '',
    required: true,
    defaultVal: '',
    enumCsv: '',
    injectContext: true,
  })
}

function insertPlaceholder(name: string) {
  const token = `{{ ${name} }}`
  questionTemplate.value = questionTemplate.value
    ? `${questionTemplate.value} ${token}`
    : token
}

function parseTypedDefault(raw: string, type: MCPParameterType): unknown {
  const trimmed = raw.trim()
  if (!trimmed) return undefined
  if (type === 'number' || type === 'integer') {
    const n = Number(trimmed)
    return Number.isNaN(n) ? trimmed : n
  }
  if (type === 'boolean') {
    if (trimmed === 'true') return true
    if (trimmed === 'false') return false
  }
  if (type === 'array' || type === 'object') {
    try {
      return JSON.parse(trimmed)
    } catch {
      return trimmed
    }
  }
  return trimmed
}

function onSave() {
  if (!canSave.value) return

  let compiledParams: MCPAgentToolParameter[] | null = null
  let explicitSchema: JsonSchema | null = null
  let selectedNames: string[] = []

  if (schemaMode.value === 'builder') {
    const cleanRows = paramsList.value.filter((p) => p.name.trim() !== '')
    compiledParams = cleanRows.map((p) => {
      const defVal = parseTypedDefault(p.defaultVal, p.type)
      const enums = p.enumCsv
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean)
      return {
        name: p.name.trim(),
        type: p.type,
        description: p.description.trim() || null,
        required: p.required,
        ...(defVal !== undefined ? { default: defVal } : {}),
        enum: enums.length > 0 ? enums : null,
      }
    })
    if (contextMapping.value === 'selected') {
      selectedNames = cleanRows
        .filter((p) => p.injectContext)
        .map((p) => p.name.trim())
    }
  } else {
    explicitSchema = JSON.parse(rawSchemaText.value) as JsonSchema
    if (contextMapping.value === 'selected') {
      selectedNames = [...manualContextParams.value]
    }
  }

  emit('save', {
    ...(props.agentTool?.id ? { id: props.agentTool.id } : {}),
    tool_name: toolName.value.trim(),
    description: description.value.trim() || toolName.value.trim(),
    agent_id: agentId.value.trim(),
    parameters: compiledParams,
    input_schema: explicitSchema,
    question_template: questionTemplate.value.trim() || null,
    context_mapping: contextMapping.value,
    context_parameters: selectedNames,
    session_mode: sessionMode.value,
    fixed_session_id:
      sessionMode.value === 'fixed' ? fixedSessionId.value.trim() : null,
  })
}
</script>

<style scoped>
.panel-backdrop {
  position: fixed;
  inset: 0;
  background: rgba(5, 5, 12, 0.72);
  display: flex;
  justify-content: flex-end;
  z-index: 300;
}
.edit-panel {
  width: 680px;
  max-width: 96vw;
  height: 100%;
  background: #131322;
  border-left: 1px solid #262640;
  display: flex;
  flex-direction: column;
}
.panel-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 16px 20px;
  border-bottom: 1px solid #22223a;
}
.panel-title {
  margin: 0;
  font-size: 15px;
  font-weight: 700;
  color: #f0f0fa;
}
.close-btn {
  background: none;
  border: none;
  color: #8888a8;
  cursor: pointer;
  font-size: 16px;
}
.panel-body {
  flex: 1;
  overflow-y: auto;
  padding: 18px 20px;
  display: flex;
  flex-direction: column;
  gap: 14px;
}
.field-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
}
.form-field {
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.form-label {
  font-size: 12px;
  font-weight: 600;
  color: #c6c6e0;
}
.required { color: #ff6b6b; }
.form-desc {
  margin: 0 0 8px;
  font-size: 11.5px;
  color: #7e7e9f;
  line-height: 1.45;
}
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
.form-input--compact { width: auto; flex: 1; }
.mono { font-family: 'SF Mono', Menlo, Consolas, monospace; font-size: 12px; }
.config-section {
  border-top: 1px solid #22223a;
  padding-top: 14px;
}
.section-header-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 10px;
}
.section-title {
  margin: 0;
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #9e9ec0;
}
.seg-toggle {
  display: flex;
  background: #0b0b15;
  border: 1px solid #282844;
  border-radius: 6px;
  overflow: hidden;
}
.seg-btn {
  background: none;
  border: none;
  color: #8484a8;
  padding: 4px 10px;
  font-size: 11px;
  font-weight: 600;
  cursor: pointer;
}
.seg-btn--active {
  background: #26204a;
  color: #c6b4ff;
}
.context-mode-bar {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 6px;
}
.params-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.param-card {
  background: #0e0e1b;
  border: 1px solid #252542;
  border-radius: 7px;
  padding: 9px;
  display: flex;
  flex-direction: column;
  gap: 7px;
}
.param-row-top {
  display: grid;
  grid-template-columns: 1.3fr 110px auto auto 24px;
  gap: 8px;
  align-items: center;
}
.param-row-bottom {
  display: grid;
  grid-template-columns: 1.5fr 1fr 1fr;
  gap: 8px;
}
.param-type { padding: 6px 8px; }
.chk-label {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 11.5px;
  color: #b4b4d0;
  white-space: nowrap;
  cursor: pointer;
}
.chk-label--accent { color: #9ecbff; }
.icon-del {
  background: none;
  border: none;
  color: #6e6e8e;
  cursor: pointer;
  font-size: 13px;
}
.icon-del:hover { color: #ff6b6b; }
.btn-dashed {
  background: none;
  border: 1px dashed #363659;
  border-radius: 6px;
  color: #9e9ec4;
  padding: 6px 12px;
  font-size: 12px;
  cursor: pointer;
  align-self: flex-start;
}
.btn-dashed:hover { border-color: #7c5cfc; color: #c5b3ff; }
.chip-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  margin-bottom: 6px;
}
.chip-hint { font-size: 11px; color: #78789a; }
.param-chip {
  background: #1c1936;
  border: 1px solid #352f66;
  color: #bfaaff;
  border-radius: 99px;
  padding: 2px 9px;
  font-size: 11px;
  font-family: 'SF Mono', Menlo, monospace;
  cursor: pointer;
}
.param-chip:hover { background: #292452; }
.error-text { color: #ff6b6b; font-size: 11.5px; }
.panel-footer {
  padding: 14px 20px;
  border-top: 1px solid #22223a;
  display: flex;
  justify-content: flex-end;
  gap: 10px;
}
.btn-ghost {
  background: transparent;
  border: 1px solid #323252;
  color: #c2c2dc;
  border-radius: 6px;
  padding: 7px 14px;
  font-size: 12.5px;
  cursor: pointer;
}
.btn-primary {
  background: #7c5cfc;
  border: none;
  color: #fff;
  border-radius: 6px;
  padding: 7px 16px;
  font-size: 12.5px;
  font-weight: 600;
  cursor: pointer;
}
.btn-primary:disabled { opacity: 0.45; cursor: not-allowed; }
</style>
