<template>
  <div class="panel-backdrop" @click.self="emit('close')">
    <div class="edit-panel">
      <div class="panel-header">
        <h2 class="panel-title">{{ isNew ? 'Attach Toolkit' : 'Configure Toolkit' }}</h2>
        <button class="close-btn" @click="emit('close')">✕</button>
      </div>

      <div class="panel-body">
        <!-- Toolkit Type Picker -->
        <div class="form-field">
          <label class="form-label">Toolkit <span class="required">*</span></label>
          <select v-model="localToolkitId" class="form-input" :disabled="!isNew">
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

        <!-- Namespace & Title -->
        <div class="field-grid">
          <div class="form-field">
            <label class="form-label">
              Namespace
              <span class="hint">(prefixes tools as <code>ns__tool</code>)</span>
            </label>
            <input
              v-model="localNamespace"
              class="form-input"
              placeholder="e.g. kb, search, synth"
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

        <!-- Lazy Load toggle -->
        <div class="toggle-row">
          <label class="toggle">
            <input type="checkbox" v-model="localLazyLoad" />
            <span class="toggle-slider" />
          </label>
          <div>
            <div class="toggle-title">Lazy-load tools on demand</div>
            <div class="form-desc">
              Defer loading tool definitions into the LLM context until requested via <code>load_tools</code>.
            </div>
          </div>
        </div>

        <!-- Dynamic Schema Fields -->
        <div v-if="selectedSchema && configSchema" class="config-section">
          <h4 class="section-title">Toolkit Parameters</h4>
          <SchemaForm
            :schema="configSchema"
            :value="localFields"
            :defs="combinedDefs"
            :skip-keys="['toolkit', 'namespace', 'title', 'lazy_load', 'id']"
            @update="(updates) => (localFields = { ...localFields, ...updates })"
          />
        </div>

        <!-- Raw JSON fallback when custom / unknown toolkit -->
        <div v-else-if="localToolkitId" class="config-section">
          <h4 class="section-title">Raw Configuration (JSON)</h4>
          <textarea
            class="form-input form-textarea"
            rows="8"
            :value="JSON.stringify(localFields, null, 2)"
            @blur="(e) => {
              try { localFields = JSON.parse((e.target as HTMLTextAreaElement).value) } catch { /* ignore */ }
            }"
          />
        </div>
      </div>

      <div class="panel-footer">
        <button class="btn-ghost" @click="emit('close')">Cancel</button>
        <button class="btn-primary" :disabled="!localToolkitId" @click="onSave">
          {{ isNew ? 'Attach Toolkit' : 'Apply Changes' }}
        </button>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { useSchemaStore } from '@/stores/schema'
import type { JsonSchema, ToolkitConfig } from '@/types/arag'
import SchemaForm from '@/components/sidebar/SchemaForm.vue'

const props = defineProps<{
  toolkit: ToolkitConfig | null
}>()

const emit = defineEmits<{
  (e: 'save', value: ToolkitConfig): void
  (e: 'close'): void
}>()

const schemaStore = useSchemaStore()
const isNew = computed(() => props.toolkit === null)

const localToolkitId = ref(props.toolkit?.toolkit ?? '')
const localNamespace = ref(String(props.toolkit?.namespace ?? ''))
const localTitle = ref(String(props.toolkit?.title ?? ''))
const localLazyLoad = ref(Boolean(props.toolkit?.lazy_load))

function extractExtraFields(tk: ToolkitConfig | null): Record<string, unknown> {
  if (!tk) return {}
  const {
    toolkit: _t,
    namespace: _n,
    title: _ti,
    lazy_load: _l,
    id: _id,
    ...rest
  } = tk
  return JSON.parse(JSON.stringify(rest))
}

const localFields = ref<Record<string, unknown>>(extractExtraFields(props.toolkit))

const selectedSchema = computed(() =>
  localToolkitId.value ? schemaStore.getToolkitSchema(localToolkitId.value) : undefined,
)

const configSchema = computed<JsonSchema | null>(() => {
  const cs = selectedSchema.value?.config_schema
  if (!cs) return null
  if (cs.$ref) {
    const key = cs.$ref.replace('#/$defs/', '')
    return cs.$defs?.[key] ?? null
  }
  return cs
})

const combinedDefs = computed<Record<string, JsonSchema>>(() => ({
  ...(selectedSchema.value?.config_schema?.$defs ?? {}),
  ...schemaStore.defs,
}))

watch(localToolkitId, (tkId) => {
  if (!isNew.value) return
  if (!localNamespace.value) {
    localNamespace.value = tkId.replace(/[^a-zA-Z0-9_]/g, '_')
  }
  const cs = configSchema.value
  const seeded: Record<string, unknown> = {}
  for (const [k, prop] of Object.entries(cs?.properties ?? {})) {
    if (['toolkit', 'namespace', 'title', 'lazy_load', 'id'].includes(k)) continue
    if (prop?.default !== undefined) {
      seeded[k] = JSON.parse(JSON.stringify(prop.default))
    }
  }
  localFields.value = seeded
})

function onSave() {
  if (!localToolkitId.value) return
  const payload: ToolkitConfig = {
    ...(props.toolkit?.id ? { id: props.toolkit.id } : {}),
    toolkit: localToolkitId.value,
    namespace: localNamespace.value.trim() || null,
    title: localTitle.value.trim() || null,
    lazy_load: localLazyLoad.value,
    ...localFields.value,
  }
  emit('save', payload)
}
</script>

<style scoped>
.panel-backdrop {
  position: fixed; inset: 0; background: rgba(0, 0, 0, 0.58);
  z-index: 200; display: flex; justify-content: flex-end;
}
.edit-panel {
  width: 500px; max-width: 95vw; background: #161626;
  border-left: 1px solid #2b2b44; display: flex; flex-direction: column;
  height: 100%; overflow: hidden;
}
.panel-header {
  display: flex; align-items: center; justify-content: space-between;
  padding: 16px 20px; border-bottom: 1px solid #25253c;
}
.panel-title { margin: 0; font-size: 16px; font-weight: 700; color: #ececf6; }
.close-btn {
  background: none; border: none; color: #777; cursor: pointer; font-size: 16px;
}
.close-btn:hover { color: #fff; }

.panel-body {
  flex: 1; overflow-y: auto; padding: 20px;
  display: flex; flex-direction: column; gap: 16px;
}
.field-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.form-field { display: flex; flex-direction: column; gap: 4px; }
.form-label { font-size: 12px; font-weight: 600; color: #c4c4d4; }
.hint { font-weight: 400; font-size: 11px; color: #70708a; }
.required { color: #ff5555; }
.form-desc { font-size: 11px; color: #70708a; line-height: 1.4; }
.form-input {
  background: #10101c; border: 1px solid #2b2b44; border-radius: 6px;
  padding: 7px 10px; color: #e4e4f0; font-size: 13px; outline: none; width: 100%;
}
.form-input:focus { border-color: #7c5cfc; }
.form-textarea { font-family: 'SF Mono', Menlo, monospace; font-size: 12px; }

.toggle-row {
  display: flex; align-items: flex-start; gap: 10px;
  padding: 10px 12px; background: #10101c; border: 1px solid #24243a; border-radius: 8px;
}
.toggle-title { font-size: 12px; font-weight: 600; color: #ddd; }
.toggle { position: relative; display: inline-block; width: 38px; height: 20px; flex-shrink: 0; margin-top: 2px; }
.toggle input { opacity: 0; width: 0; height: 0; position: absolute; }
.toggle-slider {
  position: absolute; inset: 0; background: #2c2c42; border-radius: 20px; cursor: pointer; transition: 0.2s;
}
.toggle-slider::before {
  content: ''; position: absolute; width: 14px; height: 14px; border-radius: 50%;
  background: #fff; top: 3px; left: 3px; transition: 0.2s;
}
.toggle input:checked + .toggle-slider { background: #7c5cfc; }
.toggle input:checked + .toggle-slider::before { transform: translateX(18px); }

.config-section {
  display: flex; flex-direction: column; gap: 12px;
  padding-top: 12px; border-top: 1px solid #24243a;
}
.section-title {
  margin: 0; font-size: 11px; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.06em; color: #8c8ca6;
}
.panel-footer {
  display: flex; justify-content: flex-end; gap: 8px;
  padding: 14px 20px; border-top: 1px solid #25253c;
}
.btn-primary {
  background: #7c5cfc; color: #fff; border: none; border-radius: 7px;
  padding: 8px 16px; font-size: 13px; font-weight: 600; cursor: pointer;
}
.btn-primary:disabled { opacity: 0.4; cursor: not-allowed; }
.btn-ghost {
  background: transparent; color: #b4b4c8; border: 1px solid #32324c;
  border-radius: 7px; padding: 8px 14px; font-size: 13px; cursor: pointer;
}
</style>
