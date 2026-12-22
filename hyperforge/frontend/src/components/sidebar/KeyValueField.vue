<template>
  <div class="kv-field">
    <div v-if="rows.length > 0" class="kv-rows">
      <div v-for="(pair, i) in rows" :key="i" class="kv-row">
        <input
          class="kv-input kv-key"
          :value="pair.k"
          placeholder="key"
          @input="updateKey(i, ($event.target as HTMLInputElement).value)"
        />
        <span class="kv-sep">:</span>
        <input
          class="kv-input kv-val"
          :value="pair.v"
          placeholder="value"
          @input="updateVal(i, ($event.target as HTMLInputElement).value)"
        />
        <button class="kv-remove" type="button" @click="remove(i)">×</button>
      </div>
    </div>
    <button class="kv-add" type="button" @click="add">+ Add entry</button>
  </div>
</template>

<script setup lang="ts">
import { ref, watch } from 'vue'

const props = defineProps<{
  modelValue: Record<string, string>
}>()

const emit = defineEmits<{
  (e: 'update:modelValue', val: Record<string, string>): void
}>()

interface Pair {
  k: string
  v: string
}

const rows = ref<Pair[]>(
  Object.entries(props.modelValue ?? {}).map(([k, v]) => ({ k, v: String(v) })),
)

watch(
  () => props.modelValue,
  (next) => {
    const incoming = Object.entries(next ?? {}).map(([k, v]) => ({ k, v: String(v) }))
    const currentNonEmpty = rows.value.filter((r) => r.k.trim() !== '')
    if (JSON.stringify(incoming) !== JSON.stringify(currentNonEmpty)) {
      rows.value = incoming
    }
  },
  { deep: true },
)

function flush() {
  const out: Record<string, string> = {}
  for (const { k, v } of rows.value) {
    const cleanKey = k.trim()
    if (cleanKey) out[cleanKey] = v
  }
  emit('update:modelValue', out)
}

function add() {
  rows.value.push({ k: '', v: '' })
}

function remove(idx: number) {
  rows.value.splice(idx, 1)
  flush()
}

function updateKey(idx: number, k: string) {
  rows.value[idx].k = k
  flush()
}

function updateVal(idx: number, v: string) {
  rows.value[idx].v = v
  flush()
}
</script>

<style scoped>
.kv-field { display: flex; flex-direction: column; gap: 6px; }
.kv-rows { display: flex; flex-direction: column; gap: 4px; }
.kv-row { display: flex; align-items: center; gap: 4px; }

.kv-input {
  background: #10101c; border: 1px solid #2b2b46; border-radius: 5px;
  padding: 5px 8px; color: #e4e4f2; font-size: 12px; outline: none;
  transition: border-color 0.15s; box-sizing: border-box; flex: 1;
}
.kv-input:focus { border-color: #7c5cfc; }
.kv-key { flex: 0 0 38%; font-family: 'SF Mono', Menlo, monospace; }

.kv-sep { color: #555; font-size: 13px; flex-shrink: 0; }

.kv-remove {
  background: none; border: none; cursor: pointer;
  color: #666; font-size: 16px; line-height: 1; padding: 2px 4px;
  transition: color 0.1s; flex-shrink: 0;
}
.kv-remove:hover { color: #ff5555; }

.kv-add {
  background: none; border: 1px dashed #333352; border-radius: 5px;
  color: #8484a4; font-size: 11.5px; padding: 4px 10px; cursor: pointer;
  transition: border-color 0.15s, color 0.15s; align-self: flex-start;
}
.kv-add:hover { border-color: #7c5cfc; color: #b79eff; }
</style>
