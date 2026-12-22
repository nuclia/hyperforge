<template>
  <div class="panel-backdrop" @click.self="emit('close')">
    <div class="edit-panel">
      <div class="panel-header">
        <h2 class="panel-title">Add Server-Scoped Driver</h2>
        <button class="close-btn" @click="emit('close')">✕</button>
      </div>

      <div class="panel-body">
        <div class="form-field">
          <label class="form-label">Provider <span class="required">*</span></label>
          <select v-model="provider" class="form-input">
            <option value="">Select provider…</option>
            <option v-for="(ds, id) in schemaStore.drivers" :key="id" :value="id">
              {{ ds.title || id }} ({{ id }})
            </option>
          </select>
        </div>

        <div class="field-grid">
          <div class="form-field">
            <label class="form-label">Name <span class="required">*</span></label>
            <input
              v-model="name"
              class="form-input"
              placeholder="Docs Knowledge Box"
              @input="syncId"
            />
          </div>
          <div class="form-field">
            <label class="form-label">Identifier <span class="required">*</span></label>
            <input
              v-model="identifier"
              class="form-input mono"
              placeholder="docs-kb"
              spellcheck="false"
            />
          </div>
        </div>

        <div v-if="innerSchema" class="config-section">
          <h4 class="section-title">Driver Connection</h4>
          <SchemaForm
            :schema="innerSchema"
            :value="configVal"
            :defs="combinedDefs"
            @update="(updates) => (configVal = { ...configVal, ...updates })"
          />
        </div>
      </div>

      <div class="panel-footer">
        <button class="btn-ghost" @click="emit('close')">Cancel</button>
        <button class="btn-primary" :disabled="!canSave" @click="onSave">
          Add Driver
        </button>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { useSchemaStore } from '@/stores/schema'
import type { DriverConfig, JsonSchema } from '@/types/arag'
import SchemaForm from '@/components/sidebar/SchemaForm.vue'

const emit = defineEmits<{
  (e: 'save', value: DriverConfig): void
  (e: 'close'): void
}>()

const schemaStore = useSchemaStore()
const provider = ref('')
const name = ref('')
const identifier = ref('')
const configVal = ref<Record<string, unknown>>({})

const driverSchema = computed(() =>
  provider.value ? schemaStore.getDriverSchema(provider.value) : undefined,
)

const combinedDefs = computed<Record<string, JsonSchema>>(() => ({
  ...schemaStore.defs,
  ...(driverSchema.value?.config_schema?.$defs ?? {}),
}))

const innerSchema = computed<JsonSchema | undefined>(() => {
  const top = driverSchema.value?.config_schema
  if (!top) return undefined
  const cfgProp = top.properties?.config
  if (!cfgProp) return top
  if (cfgProp.$ref) {
    const refName = cfgProp.$ref.replace('#/$defs/', '')
    return combinedDefs.value[refName] ?? cfgProp
  }
  return cfgProp
})

watch(provider, () => {
  configVal.value = {}
})

function syncId() {
  if (!identifier.value) {
    identifier.value = name.value
      .toLowerCase()
      .replace(/[^a-z0-9_-]+/g, '-')
      .replace(/^-+|-+$/g, '')
  }
}

const canSave = computed(
  () =>
    Boolean(provider.value) &&
    Boolean(name.value.trim()) &&
    Boolean(identifier.value.trim()),
)

function onSave() {
  if (!canSave.value) return
  emit('save', {
    provider: provider.value,
    name: name.value.trim(),
    identifier: identifier.value.trim(),
    config: { ...configVal.value },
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
  width: 520px;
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
.panel-title { margin: 0; font-size: 15px; font-weight: 700; color: #f0f0fa; }
.close-btn { background: none; border: none; color: #8888a8; cursor: pointer; font-size: 16px; }
.panel-body {
  flex: 1;
  overflow-y: auto;
  padding: 18px 20px;
  display: flex;
  flex-direction: column;
  gap: 14px;
}
.field-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.form-field { display: flex; flex-direction: column; gap: 5px; }
.form-label { font-size: 12px; font-weight: 600; color: #c6c6e0; }
.required { color: #ff6b6b; }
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
.mono { font-family: 'SF Mono', Menlo, monospace; font-size: 12px; }
.config-section { border-top: 1px solid #22223a; padding-top: 14px; }
.section-title {
  margin: 0 0 10px;
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #9e9ec0;
}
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
