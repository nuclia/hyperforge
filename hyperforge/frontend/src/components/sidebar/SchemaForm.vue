<template>
  <div class="schema-form">
    <template v-for="(resolved, key) in visibleProperties" :key="key">
      <div class="form-field">
        <label class="form-label">
          {{ resolved.title || key }}
          <span v-if="isRequired(key)" class="required">*</span>
        </label>
        <span v-if="resolved.description" class="form-desc">{{ resolved.description }}</span>

        <!-- driver_select widget or source/sources field names -->
        <DriverSelect
          v-if="resolved.widget === 'driver_select' || isDriverSelectField(key)"
          :model-value="(fieldValue(key) as string | string[]) ?? (isArrayDriverField(key) ? [] : '')"
          :multiple="isArrayDriverField(key)"
          @update:model-value="(val) => emit('update', { [key]: val })"
        />

        <!-- Password / secret heuristics -->
        <input
          v-else-if="!resolved.widget && resolvedType(resolved) === 'string' && isSecret(key)"
          type="password"
          autocomplete="new-password"
          class="form-input"
          :value="String(fieldValue(key) ?? resolved.default ?? '')"
          :placeholder="resolved.description ?? ''"
          @input="emit('update', { [key]: ($event.target as HTMLInputElement).value })"
        />

        <!-- URL heuristic -->
        <input
          v-else-if="!resolved.widget && resolvedType(resolved) === 'string' && isUrl(key)"
          type="url"
          class="form-input"
          :value="String(fieldValue(key) ?? resolved.default ?? '')"
          :placeholder="String(resolved.default ?? 'https://…')"
          @input="emit('update', { [key]: ($event.target as HTMLInputElement).value })"
        />

        <!-- Boolean toggle -->
        <div v-else-if="resolvedType(resolved) === 'boolean'" class="toggle-wrap">
          <label class="toggle">
            <input
              type="checkbox"
              :checked="Boolean(fieldValue(key) ?? resolved.default)"
              @change="emit('update', { [key]: ($event.target as HTMLInputElement).checked })"
            />
            <span class="toggle-slider" />
          </label>
          <span class="toggle-label">{{ Boolean(fieldValue(key) ?? resolved.default) ? 'Enabled' : 'Disabled' }}</span>
        </div>

        <!-- Enum select -->
        <select
          v-else-if="resolved.enum"
          class="form-input"
          :value="String(fieldValue(key) ?? resolved.default ?? '')"
          @change="emit('update', { [key]: ($event.target as HTMLSelectElement).value || null })"
        >
          <option v-if="!isRequired(key)" value="">(default)</option>
          <option v-for="opt in resolved.enum" :key="String(opt)" :value="String(opt)">
            {{ String(opt) }}
          </option>
        </select>

        <!-- model_select widget -->
        <div v-else-if="resolved.widget === 'model_select'" class="model-field">
          <input
            type="text"
            class="form-input"
            list="hyperforge-model-datalist"
            :value="String(fieldValue(key) ?? resolved.default ?? '')"
            :placeholder="String(resolved.default ?? 'Select or type model ID…')"
            @input="emit('update', { [key]: ($event.target as HTMLInputElement).value })"
          />
          <datalist id="hyperforge-model-datalist">
            <option v-for="m in schemaStore.models" :key="m" :value="m" />
          </datalist>
        </div>

        <!-- expandable_textarea widget -->
        <textarea
          v-else-if="resolved.widget === 'expandable_textarea'"
          class="form-input form-textarea form-textarea--expand"
          :value="String(fieldValue(key) ?? resolved.default ?? '')"
          :placeholder="resolved.description ?? ''"
          rows="3"
          @input="emit('update', { [key]: ($event.target as HTMLTextAreaElement).value })"
        />

        <!-- Number / integer -->
        <input
          v-else-if="resolvedType(resolved) === 'integer' || resolvedType(resolved) === 'number'"
          type="number"
          class="form-input"
          :value="fieldValue(key) ?? resolved.default ?? ''"
          :placeholder="String(resolved.default ?? '')"
          @input="(e) => {
            const raw = (e.target as HTMLInputElement).value
            emit('update', { [key]: raw === '' ? null : Number(raw) })
          }"
        />

        <!-- Array of strings → ArrayStringField -->
        <ArrayStringField
          v-else-if="resolvedType(resolved) === 'array' && resolvedType(resolve(resolved.items ?? {})) === 'string'"
          :model-value="(fieldValue(key) as string[]) ?? []"
          @update:model-value="(val) => emit('update', { [key]: val })"
        />

        <!-- Object with properties (including LLMConfig) → recursive SchemaForm -->
        <div
          v-else-if="resolvedType(resolved) === 'object' && resolved.properties"
          class="nested-form"
        >
          <SchemaForm
            :schema="resolved"
            :value="coerceNestedObject(resolved, fieldValue(key))"
            :defs="defs"
            @update="(updates) => emit('update', { [key]: { ...coerceNestedObject(resolved, fieldValue(key)), ...updates } })"
          />
        </div>

        <!-- Object with additionalProperties: string → KeyValueField -->
        <KeyValueField
          v-else-if="isStringMapSchema(resolved)"
          :model-value="(fieldValue(key) as Record<string, string>) ?? {}"
          @update:model-value="(val) => emit('update', { [key]: val })"
        />

        <!-- Arbitrary JSON object or array -->
        <textarea
          v-else-if="resolvedType(resolved) === 'object' || resolvedType(resolved) === 'array'"
          class="form-input form-textarea"
          :value="JSON.stringify(fieldValue(key) ?? resolved.default ?? (resolvedType(resolved) === 'array' ? [] : {}), null, 2)"
          rows="4"
          @blur="(e) => {
            try { emit('update', { [key]: JSON.parse((e.target as HTMLTextAreaElement).value) }) }
            catch { /* keep previous valid JSON */ }
          }"
        />

        <!-- Default: string -->
        <input
          v-else
          type="text"
          class="form-input"
          :value="String(fieldValue(key) ?? resolved.default ?? '')"
          :placeholder="String(resolved.default ?? '')"
          @input="emit('update', { [key]: ($event.target as HTMLInputElement).value })"
        />
      </div>
    </template>
  </div>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import type { JsonSchema } from '@/types/arag'
import { useSchemaStore } from '@/stores/schema'
import ArrayStringField from './ArrayStringField.vue'
import KeyValueField from './KeyValueField.vue'
import DriverSelect from '@/components/drivers/DriverSelect.vue'

const props = defineProps<{
  schema: JsonSchema
  value: Record<string, unknown>
  defs?: Record<string, JsonSchema>
  skipKeys?: string[]
}>()

const emit = defineEmits<{
  (e: 'update', updates: Record<string, unknown>): void
}>()

const schemaStore = useSchemaStore()

const BASE_SKIP_KEYS = new Set<string>(['toolkit', 'module', 'id', '_type'])

function resolve(schema: JsonSchema): JsonSchema {
  if (schema.$ref) {
    const refKey = schema.$ref.replace('#/$defs/', '')
    const local = props.schema.$defs?.[refKey]
    const external = props.defs?.[refKey]
    const resolved = local ?? external
    if (resolved) {
      return {
        ...resolve(resolved),
        title: schema.title ?? resolved.title,
        description: schema.description ?? resolved.description,
        default: schema.default ?? resolved.default,
        widget: schema.widget ?? resolved.widget,
      }
    }
  }
  const union = schema.anyOf ?? schema.oneOf
  if (union) {
    const nonNull = union.find((s) => s.type !== 'null' && !s.$ref?.includes('null'))
    if (nonNull) {
      const inner = resolve(nonNull)
      return {
        ...inner,
        title: schema.title ?? inner.title,
        description: schema.description ?? inner.description,
        default: schema.default ?? inner.default,
        widget: schema.widget ?? inner.widget,
      }
    }
  }
  return schema
}

const DRIVER_SELECT_KEYS = new Set(['source', 'sources', 'kb'])

function isDriverSelectField(key: string): boolean {
  return DRIVER_SELECT_KEYS.has(key)
}

function isArrayDriverField(key: string): boolean {
  return key === 'sources'
}

const SECRET_PATTERN = /password|secret|api[_-]?key|token|credential|private/i
const URL_PATTERN = /url|endpoint|uri|base_url|host/i

function isSecret(key: string): boolean {
  return SECRET_PATTERN.test(key)
}

function isUrl(key: string): boolean {
  return URL_PATTERN.test(key) && !SECRET_PATTERN.test(key)
}

function isStringMapSchema(schema: JsonSchema): boolean {
  if (resolvedType(schema) !== 'object' || !schema.additionalProperties) return false
  if (typeof schema.additionalProperties === 'object') {
    const apType = resolvedType(resolve(schema.additionalProperties))
    return apType === 'string' || apType === null
  }
  return false
}

function coerceNestedObject(
  resolved: JsonSchema,
  rawVal: unknown,
): Record<string, unknown> {
  if (typeof rawVal === 'string' && resolved.properties?.model_id) {
    return { _type: 'llm_config', model_id: rawVal }
  }
  if (rawVal && typeof rawVal === 'object' && !Array.isArray(rawVal)) {
    return rawVal as Record<string, unknown>
  }
  if (resolved.default && typeof resolved.default === 'object') {
    return { ...(resolved.default as Record<string, unknown>) }
  }
  return {}
}

const visibleProperties = computed((): Record<string, JsonSchema> => {
  const raw = props.schema.properties ?? {}
  const extraSkips = new Set(props.skipKeys ?? [])
  const out: Record<string, JsonSchema> = {}
  for (const [k, v] of Object.entries(raw)) {
    if (BASE_SKIP_KEYS.has(k) || extraSkips.has(k)) continue
    const r = resolve(v)
    if (r.widget === 'not_show') continue
    if (r.const !== undefined) continue
    out[k] = r
  }
  return out
})

function resolvedType(schema: JsonSchema): string | null {
  if (Array.isArray(schema.type)) {
    return (schema.type as string[]).find((t) => t !== 'null') ?? null
  }
  return (schema.type as string | undefined) ?? null
}

function isRequired(key: string): boolean {
  return (props.schema.required ?? []).includes(key)
}

function fieldValue(key: string): unknown {
  return props.value[key]
}
</script>

<style scoped>
.schema-form { display: flex; flex-direction: column; gap: 14px; }
.form-field { display: flex; flex-direction: column; gap: 4px; }
.form-label { font-size: 12px; font-weight: 600; color: #c4c4d4; }
.required { color: #ff5555; margin-left: 2px; }
.form-desc { font-size: 11px; color: #70708a; line-height: 1.4; }

.form-input {
  background: #12121e; border: 1px solid #2b2b42; border-radius: 6px;
  padding: 7px 10px; color: #e4e4f0; font-size: 13px; outline: none;
  transition: border-color 0.15s; width: 100%; box-sizing: border-box;
}
.form-input:focus { border-color: #7c5cfc; }

.form-textarea { resize: vertical; font-family: 'SF Mono', Menlo, Consolas, monospace; font-size: 12px; line-height: 1.5; }
.form-textarea--expand { resize: vertical; min-height: 80px; max-height: 400px; }

select.form-input { cursor: pointer; }
.model-field { position: relative; }

.nested-form {
  border-left: 2px solid #2a2a44;
  padding-left: 12px;
  margin-top: 4px;
}

.toggle-wrap { display: flex; align-items: center; gap: 10px; }
.toggle { position: relative; display: inline-block; width: 38px; height: 20px; flex-shrink: 0; }
.toggle input { opacity: 0; width: 0; height: 0; position: absolute; }
.toggle-slider {
  position: absolute; inset: 0; background: #2c2c42;
  border-radius: 20px; transition: background 0.2s; cursor: pointer;
}
.toggle-slider::before {
  content: ''; position: absolute;
  width: 14px; height: 14px; border-radius: 50%; background: #fff;
  top: 3px; left: 3px; transition: transform 0.2s;
}
.toggle input:checked + .toggle-slider { background: #7c5cfc; }
.toggle input:checked + .toggle-slider::before { transform: translateX(18px); }
.toggle-label { font-size: 12px; color: #8c8ca6; }
</style>
