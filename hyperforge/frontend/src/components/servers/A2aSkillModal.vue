<template>
  <div class="panel-backdrop" @click.self="emit('close')">
    <div class="edit-panel">
      <div class="panel-header">
        <h2 class="panel-title">
          {{ isNew ? 'Add Agent Skill to A2A Server' : 'Edit A2A Agent Skill' }}
        </h2>
        <button class="close-btn" @click="emit('close')">✕</button>
      </div>

      <div class="panel-body">
        <div class="field-grid">
          <div class="form-field">
            <label class="form-label">Skill ID <span class="required">*</span></label>
            <input
              v-model="skillId"
              class="form-input mono"
              :disabled="!isNew"
              placeholder="e.g. billing_support"
              spellcheck="false"
            />
            <span class="form-desc">
              Advertised in AgentCard and matched via <code>metadata.skill_id</code>.
            </span>
          </div>
          <div class="form-field">
            <label class="form-label">Backing Agent <span class="required">*</span></label>
            <input
              v-model="agentId"
              list="a2a-skill-agent-ids"
              class="form-input mono"
              placeholder="Select or enter agent_id…"
            />
            <datalist id="a2a-skill-agent-ids">
              <option v-for="id in configurationStore.agentIds" :key="id" :value="id" />
            </datalist>
          </div>
        </div>

        <div class="toggle-row">
          <label class="toggle">
            <input v-model="enabled" type="checkbox" />
            <span class="toggle-slider" />
          </label>
          <div>
            <div class="toggle-title">Skill Enabled on Server</div>
            <div class="form-desc">
              Disabled skills are omitted from the published AgentCard and rejected at runtime.
            </div>
          </div>
        </div>

        <div class="field-grid">
          <div class="form-field">
            <label class="form-label">Display Name Override</label>
            <input
              v-model="name"
              class="form-input"
              placeholder="Defaults to backing agent title"
            />
          </div>
          <div class="form-field">
            <label class="form-label">Tags</label>
            <ArrayStringField v-model="tags" placeholder="Add tag…" />
          </div>
        </div>

        <div class="form-field">
          <label class="form-label">Description Override</label>
          <textarea
            v-model="description"
            class="form-input"
            rows="2"
            placeholder="Defaults to backing agent description"
          />
        </div>

        <div class="form-field">
          <label class="form-label">Example Prompts</label>
          <ArrayStringField
            v-model="examples"
            placeholder="Add example prompt and press Enter…"
          />
        </div>

        <div class="config-section">
          <h4 class="section-title">Default Context Parameters</h4>
          <p class="form-desc">
            Key-value parameters automatically injected into the agent's context loop whenever this skill is invoked (caller <code>metadata.arguments</code> override matching keys).
          </p>
          <KeyValueField v-model="defaultArguments" />
        </div>
      </div>

      <div class="panel-footer">
        <button class="btn-ghost" @click="emit('close')">Cancel</button>
        <button class="btn-primary" :disabled="!canSave" @click="onSave">
          {{ isNew ? 'Add Skill' : 'Save Skill' }}
        </button>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, ref } from 'vue'
import { useConfigurationStore } from '@/stores/configuration'
import type { A2AServerSkill } from '@/types/arag'
import ArrayStringField from '@/components/sidebar/ArrayStringField.vue'
import KeyValueField from '@/components/sidebar/KeyValueField.vue'

const props = defineProps<{
  skill: A2AServerSkill | null
}>()

const emit = defineEmits<{
  (e: 'save', value: A2AServerSkill): void
  (e: 'close'): void
}>()

const configurationStore = useConfigurationStore()
const isNew = computed(() => props.skill === null)

const skillId = ref(props.skill?.id ?? '')
const agentId = ref(
  props.skill?.agent_id ?? configurationStore.activeAgentId ?? '',
)
const enabled = ref(props.skill?.enabled ?? true)
const name = ref(props.skill?.name ?? '')
const description = ref(props.skill?.description ?? '')
const tags = ref<string[]>([...(props.skill?.tags ?? [])])
const examples = ref<string[]>([...(props.skill?.examples ?? [])])
const defaultArguments = ref<Record<string, string>>({
  ...(props.skill?.default_arguments ?? {}),
})

const canSave = computed(
  () => Boolean(skillId.value.trim()) && Boolean(agentId.value.trim()),
)

function onSave() {
  if (!canSave.value) return
  emit('save', {
    id: skillId.value.trim(),
    agent_id: agentId.value.trim(),
    enabled: enabled.value,
    name: name.value.trim() || null,
    description: description.value.trim() || null,
    tags: [...tags.value],
    examples: [...examples.value],
    input_modes: props.skill?.input_modes ?? ['text/plain'],
    output_modes: props.skill?.output_modes ?? ['text/plain'],
    default_arguments: { ...defaultArguments.value },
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
.field-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.form-field { display: flex; flex-direction: column; gap: 5px; }
.form-label { font-size: 12px; font-weight: 600; color: #c6c6e0; }
.required { color: #ff6b6b; }
.form-desc { font-size: 11.5px; color: #7e7e9f; line-height: 1.4; }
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
  margin: 0 0 6px;
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #9e9ec0;
}
.toggle-row { display: flex; align-items: flex-start; gap: 10px; }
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
