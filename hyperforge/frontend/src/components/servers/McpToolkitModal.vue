<template>
  <div class="panel-backdrop" @click.self="emit('close')">
    <div class="edit-panel">
      <div class="panel-header">
        <h2 class="panel-title">
          {{ isNew ? 'Expose Toolkit on MCP Server' : 'Configure Exposed Toolkit' }}
        </h2>
        <button class="close-btn" @click="emit('close')">✕</button>
      </div>

      <div class="panel-body">
        <div class="form-field">
          <label class="form-label">Toolkit Provider <span class="required">*</span></label>
          <select v-model="localToolkit" class="form-input" :disabled="!isNew">
            <option value="">Select a toolkit…</option>
            <option
              v-for="(schema, id) in schemaStore.toolkits"
              :key="id"
              :value="id"
            >
              {{ schema.title || id }} ({{ id }})
            </option>
          </select>
          <span v-if="selectedSchema" class="form-desc">
            {{ selectedSchema.description }}
          </span>
        </div>

        <div class="field-grid">
          <div class="form-field">
            <label class="form-label">
              Namespace
              <span class="hint">(prefixes tools as <code>ns__tool</code>)</span>
            </label>
            <input
              v-model="localNamespace"
              class="form-input"
              placeholder="e.g. kb, search, docs"
              spellcheck="false"
            />
          </div>
          <div class="form-field">
            <label class="form-label">Display Title</label>
            <input
              v-model="localTitle"
              class="form-input"
              :placeholder="selectedSchema?.title || 'Optional label'"
            />
          </div>
        </div>

        <div class="form-field">
          <label class="form-label">
            Inherit Drivers from Agent
            <span class="hint">(optional)</span>
          </label>
          <input
            v-model="localSourceAgentId"
            list="mcp-tk-agent-ids"
            class="form-input"
            placeholder="Leave empty to use server-scoped drivers only"
          />
          <datalist id="mcp-tk-agent-ids">
            <option v-for="id in configurationStore.agentIds" :key="id" :value="id" />
          </datalist>
          <span class="form-desc">
            When set, drivers configured on that agent are available to this toolkit (server drivers take precedence).
          </span>
        </div>

        <div v-if="selectedSchema && configSchema" class="config-section">
          <h4 class="section-title">Toolkit Configuration</h4>
          <SchemaForm
            :schema="configSchema"
            :value="localConfig"
            :defs="combinedDefs"
            :skip-keys="['toolkit', 'namespace', 'title', 'lazy_load', 'ingest_skills', 'id']"
            @update="(updates) => (localConfig = { ...localConfig, ...updates })"
          />
        </div>

        <div class="config-section">
          <h4 class="section-title">Exposed Tools Filter</h4>
          <div class="toggle-row">
            <label class="toggle">
              <input v-model="restrictAllowlist" type="checkbox" />
              <span class="toggle-slider" />
            </label>
            <div>
              <div class="toggle-title">Restrict to explicit allowlist</div>
              <div class="form-desc">
                When off, all tools produced by this toolkit are exposed unless listed in Disabled Tools.
              </div>
            </div>
          </div>

          <div v-if="restrictAllowlist" class="form-field" style="margin-top: 10px">
            <label class="form-label">Enabled Tools Allowlist</label>
            <ArrayStringField
              v-model="localEnabledTools"
              placeholder="Tool name (e.g. ask or kb__ask) and press Enter…"
            />
          </div>

          <div class="form-field" style="margin-top: 10px">
            <label class="form-label">Disabled Tools Denylist</label>
            <ArrayStringField
              v-model="localDisabledTools"
              placeholder="Tool name to hide and press Enter…"
            />
          </div>
        </div>
      </div>

      <div class="panel-footer">
        <button class="btn-ghost" @click="emit('close')">Cancel</button>
        <button class="btn-primary" :disabled="!localToolkit" @click="onSave">
          {{ isNew ? 'Expose Toolkit' : 'Save Toolkit' }}
        </button>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { useSchemaStore } from '@/stores/schema'
import { useConfigurationStore } from '@/stores/configuration'
import type { JsonSchema, MCPExposedToolkit } from '@/types/arag'
import SchemaForm from '@/components/sidebar/SchemaForm.vue'
import ArrayStringField from '@/components/sidebar/ArrayStringField.vue'

const props = defineProps<{
  toolkit: MCPExposedToolkit | null
}>()

const emit = defineEmits<{
  (e: 'save', value: MCPExposedToolkit): void
  (e: 'close'): void
}>()

const schemaStore = useSchemaStore()
const configurationStore = useConfigurationStore()
const isNew = computed(() => props.toolkit === null)

const localToolkit = ref(props.toolkit?.toolkit ?? '')
const localNamespace = ref(props.toolkit?.namespace ?? '')
const localTitle = ref(props.toolkit?.title ?? '')
const localSourceAgentId = ref(props.toolkit?.source_agent_id ?? '')
const localConfig = ref<Record<string, unknown>>({ ...(props.toolkit?.config ?? {}) })
const restrictAllowlist = ref(
  props.toolkit?.enabled_tools !== null && props.toolkit?.enabled_tools !== undefined,
)
const localEnabledTools = ref<string[]>([...(props.toolkit?.enabled_tools ?? [])])
const localDisabledTools = ref<string[]>([...(props.toolkit?.disabled_tools ?? [])])

const selectedSchema = computed(() =>
  localToolkit.value ? schemaStore.getToolkitSchema(localToolkit.value) : undefined,
)
const configSchema = computed<JsonSchema | undefined>(
  () => selectedSchema.value?.config_schema,
)
const combinedDefs = computed<Record<string, JsonSchema>>(() => ({
  ...schemaStore.defs,
  ...(configSchema.value?.$defs ?? {}),
}))

watch(localToolkit, (next, prev) => {
  if (prev && next !== prev) {
    localConfig.value = {}
  }
})

function onSave() {
  if (!localToolkit.value) return
  emit('save', {
    ...(props.toolkit?.id ? { id: props.toolkit.id } : {}),
    toolkit: localToolkit.value,
    namespace: localNamespace.value.trim() || null,
    title: localTitle.value.trim() || null,
    source_agent_id: localSourceAgentId.value.trim() || null,
    config: { ...localConfig.value },
    enabled_tools: restrictAllowlist.value ? [...localEnabledTools.value] : null,
    disabled_tools: [...localDisabledTools.value],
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
  width: 540px;
  max-width: 94vw;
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
.hint { font-weight: 400; color: #78789a; font-size: 11px; }
.form-desc { font-size: 11.5px; color: #7e7e9f; line-height: 1.4; }
.form-input {
  background: #0d0d18;
  border: 1px solid #2a2a46;
  border-radius: 6px;
  padding: 7px 10px;
  color: #e6e6f4;
  font-size: 12.5px;
  outline: none;
}
.form-input:focus { border-color: #7c5cfc; }
.config-section {
  border-top: 1px solid #22223a;
  padding-top: 14px;
}
.section-title {
  margin: 0 0 10px;
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #9e9ec0;
}
.toggle-row {
  display: flex;
  align-items: flex-start;
  gap: 10px;
}
.toggle-title { font-size: 12.5px; font-weight: 600; color: #dedef0; }
.toggle {
  position: relative;
  display: inline-block;
  width: 36px;
  height: 20px;
  flex-shrink: 0;
  margin-top: 2px;
}
.toggle input { opacity: 0; width: 0; height: 0; }
.toggle-slider {
  position: absolute;
  inset: 0;
  cursor: pointer;
  background: #282844;
  border-radius: 20px;
  transition: 0.2s;
}
.toggle-slider::before {
  content: '';
  position: absolute;
  height: 14px;
  width: 14px;
  left: 3px;
  bottom: 3px;
  background: #fff;
  border-radius: 50%;
  transition: 0.2s;
}
.toggle input:checked + .toggle-slider { background: #7c5cfc; }
.toggle input:checked + .toggle-slider::before { transform: translateX(16px); }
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
