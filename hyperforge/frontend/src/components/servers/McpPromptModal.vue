<template>
  <div class="panel-backdrop" @click.self="emit('close')">
    <div class="edit-panel">
      <div class="panel-header">
        <h2 class="panel-title">
          {{ isNew ? 'Add MCP Prompt' : 'Edit MCP Prompt' }}
        </h2>
        <button class="close-btn" @click="emit('close')">✕</button>
      </div>

      <div class="panel-body">
        <div class="form-field">
          <label class="form-label">Prompt Name <span class="required">*</span></label>
          <input
            v-model="name"
            class="form-input mono"
            placeholder="e.g. code_review_checklist"
            spellcheck="false"
          />
        </div>

        <div class="form-field">
          <label class="form-label">Description <span class="required">*</span></label>
          <input
            v-model="description"
            class="form-input"
            placeholder="Human-readable summary advertised in prompts/list"
          />
        </div>

        <div class="config-section">
          <h4 class="section-title">Prompt Arguments</h4>
          <div class="args-list">
            <div v-for="(arg, idx) in argsList" :key="idx" class="arg-row">
              <input
                v-model="arg.name"
                class="form-input mono"
                placeholder="arg_name"
              />
              <input
                v-model="arg.description"
                class="form-input"
                placeholder="Description (optional)"
              />
              <label class="chk-label">
                <input v-model="arg.required" type="checkbox" />
                <span>Required</span>
              </label>
              <button
                type="button"
                class="icon-del"
                @click="argsList.splice(idx, 1)"
              >
                ✕
              </button>
            </div>
            <button type="button" class="btn-dashed" @click="addArg">
              + Add Argument
            </button>
          </div>
        </div>

        <div class="config-section">
          <h4 class="section-title">Prompt Template <span class="required">*</span></h4>
          <p class="form-desc">
            Supports Jinja2 (<code>&#123;&#123; arg &#125;&#125;</code>) and Python <code>&#123;arg&#125;</code> placeholders, plus any MCP Server Context Parameters.
          </p>
          <div v-if="validArgNames.length > 0" class="chip-bar">
            <button
              v-for="aName in validArgNames"
              :key="aName"
              type="button"
              class="param-chip"
              @click="insertVar(aName)"
            >
              + &#123;&#123; {{ aName }} &#125;&#125;
            </button>
          </div>
          <textarea
            v-model="promptText"
            class="form-input mono"
            rows="6"
            placeholder="Review {{ repo }} focusing on {{ focus_area }}…"
          />
        </div>
      </div>

      <div class="panel-footer">
        <button class="btn-ghost" @click="emit('close')">Cancel</button>
        <button class="btn-primary" :disabled="!canSave" @click="onSave">
          {{ isNew ? 'Add Prompt' : 'Save Prompt' }}
        </button>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, ref } from 'vue'
import type { MCPServerPrompt, PromptArgument } from '@/types/arag'

const props = defineProps<{
  prompt: MCPServerPrompt | null
}>()

const emit = defineEmits<{
  (e: 'save', value: MCPServerPrompt): void
  (e: 'close'): void
}>()

const isNew = computed(() => props.prompt === null)

const name = ref(props.prompt?.name ?? '')
const description = ref(props.prompt?.description ?? '')
const promptText = ref(props.prompt?.prompt ?? '')
const argsList = ref<Array<{ name: string; description: string; required: boolean }>>(
  (props.prompt?.arguments ?? []).map((a) => ({
    name: a.name,
    description: a.description ?? '',
    required: Boolean(a.required),
  })),
)

const validArgNames = computed(() =>
  argsList.value.map((a) => a.name.trim()).filter(Boolean),
)

const canSave = computed(
  () =>
    Boolean(name.value.trim()) &&
    Boolean(description.value.trim()) &&
    Boolean(promptText.value.trim()),
)

function addArg() {
  argsList.value.push({ name: '', description: '', required: true })
}

function insertVar(argName: string) {
  const token = `{{ ${argName} }}`
  promptText.value = promptText.value
    ? `${promptText.value} ${token}`
    : token
}

function onSave() {
  if (!canSave.value) return
  const compiledArgs: PromptArgument[] = argsList.value
    .filter((a) => a.name.trim() !== '')
    .map((a) => ({
      name: a.name.trim(),
      description: a.description.trim() || null,
      required: a.required,
    }))
  emit('save', {
    ...(props.prompt?.prompt_id ? { prompt_id: props.prompt.prompt_id } : {}),
    name: name.value.trim(),
    description: description.value.trim(),
    prompt: promptText.value,
    arguments: compiledArgs.length > 0 ? compiledArgs : null,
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
  width: 560px;
  max-width: 95vw;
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
.form-field { display: flex; flex-direction: column; gap: 5px; }
.form-label { font-size: 12px; font-weight: 600; color: #c6c6e0; }
.required { color: #ff6b6b; }
.form-desc { margin: 0 0 8px; font-size: 11.5px; color: #7e7e9f; }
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
.mono { font-family: 'SF Mono', Menlo, monospace; font-size: 12px; }
.config-section { border-top: 1px solid #22223a; padding-top: 14px; }
.section-title {
  margin: 0 0 10px;
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #9e9ec0;
}
.args-list { display: flex; flex-direction: column; gap: 7px; }
.arg-row {
  display: grid;
  grid-template-columns: 1fr 1.4fr auto 24px;
  gap: 8px;
  align-items: center;
}
.chk-label {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 11.5px;
  color: #b4b4d0;
  white-space: nowrap;
}
.icon-del { background: none; border: none; color: #6e6e8e; cursor: pointer; }
.icon-del:hover { color: #ff6b6b; }
.btn-dashed {
  background: none;
  border: 1px dashed #363659;
  border-radius: 6px;
  color: #9e9ec4;
  padding: 5px 12px;
  font-size: 12px;
  cursor: pointer;
  align-self: flex-start;
}
.btn-dashed:hover { border-color: #7c5cfc; color: #c5b3ff; }
.chip-bar { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 6px; }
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
