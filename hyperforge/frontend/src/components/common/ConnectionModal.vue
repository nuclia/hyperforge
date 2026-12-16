<template>
  <div class="modal-backdrop" @click.self="emit('close')">
    <div class="modal-card">
      <div class="modal-header">
        <h3 class="modal-title">API v2 Connection & Auth</h3>
        <button class="close-btn" @click="emit('close')">✕</button>
      </div>

      <div class="modal-body">
        <div class="field">
          <label class="label">Backend API Mode</label>
          <select v-model="connectionSettings.mode" class="input">
            <option value="auto">Auto-detect (/api/v2/ui → /api/v2/agent)</option>
            <option value="standalone">Standalone Config (/api/v2/ui/*)</option>
            <option value="rest_v2">Multi-Tenant REST v2 (/api/v2/agent/{id}/*)</option>
          </select>
          <span class="desc">
            Active mode: <strong>{{ configurationStore.resolvedMode }}</strong>
          </span>
        </div>

        <div class="grid-2">
          <div class="field">
            <label class="label">Default Agent ID</label>
            <input v-model="connectionSettings.defaultAgentId" class="input" placeholder="default" />
          </div>
          <div class="field">
            <label class="label">Account (<code>X-STF-ACCOUNT</code>)</label>
            <input v-model="connectionSettings.accountId" class="input" placeholder="local" />
          </div>
        </div>

        <div class="grid-2">
          <div class="field">
            <label class="label">User (<code>X-STF-USER</code>)</label>
            <input v-model="connectionSettings.userId" class="input" placeholder="studio" />
          </div>
          <div class="field">
            <label class="label">Account Type</label>
            <input v-model="connectionSettings.accountType" class="input" placeholder="v3starter" />
          </div>
        </div>

        <div class="field">
          <label class="label">Authorization</label>
          <select v-model="connectionSettings.authType" class="input">
            <option value="none">None / Browser Session</option>
            <option value="basic">HTTP Basic (Standalone UI_ADMIN_PASSWORD)</option>
            <option value="bearer">Bearer Token (NUA / JWT)</option>
          </select>
        </div>

        <div v-if="connectionSettings.authType === 'basic'" class="grid-2">
          <div class="field">
            <label class="label">Username</label>
            <input v-model="connectionSettings.basicUsername" class="input" placeholder="admin" />
          </div>
          <div class="field">
            <label class="label">Password</label>
            <input
              v-model="connectionSettings.basicPassword"
              type="password"
              class="input"
              placeholder="UI_ADMIN_PASSWORD"
            />
          </div>
        </div>

        <div v-else-if="connectionSettings.authType === 'bearer'" class="field">
          <label class="label">Bearer Token</label>
          <input
            v-model="connectionSettings.bearerToken"
            type="password"
            class="input"
            placeholder="eyJ..."
          />
        </div>
      </div>

      <div class="modal-footer">
        <button class="btn-ghost" @click="emit('close')">Close</button>
        <button class="btn-primary" @click="reconnect">Reconnect & Reload</button>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { connectionSettings } from '@/api/client'
import { useSchemaStore } from '@/stores/schema'
import { useConfigurationStore } from '@/stores/configuration'

const emit = defineEmits<{ (e: 'close'): void }>()

const configurationStore = useConfigurationStore()
const schemaStore = useSchemaStore()

async function reconnect() {
  await Promise.all([
    configurationStore.load(connectionSettings.defaultAgentId),
    schemaStore.load(connectionSettings.defaultAgentId),
  ])
  emit('close')
}
</script>

<style scoped>
.modal-backdrop {
  position: fixed; inset: 0; background: rgba(0, 0, 0, 0.65);
  z-index: 300; display: flex; align-items: center; justify-content: center;
}
.modal-card {
  width: 480px; max-width: 94vw; background: #161628;
  border: 1px solid #2c2c48; border-radius: 12px; overflow: hidden;
  display: flex; flex-direction: column;
}
.modal-header {
  display: flex; align-items: center; justify-content: space-between;
  padding: 16px 20px; border-bottom: 1px solid #24243c;
}
.modal-title { margin: 0; font-size: 15px; font-weight: 700; color: #ededf8; }
.close-btn { background: none; border: none; color: #777; cursor: pointer; font-size: 16px; }
.modal-body { padding: 18px 20px; display: flex; flex-direction: column; gap: 14px; }
.grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.field { display: flex; flex-direction: column; gap: 4px; }
.label { font-size: 12px; font-weight: 600; color: #bdbdd2; }
.desc { font-size: 11px; color: #777792; }
.input {
  background: #10101c; border: 1px solid #2c2c46; border-radius: 6px;
  padding: 7px 10px; color: #e4e4f2; font-size: 13px; outline: none;
}
.input:focus { border-color: #7c5cfc; }
.modal-footer {
  display: flex; justify-content: flex-end; gap: 8px;
  padding: 14px 20px; border-top: 1px solid #24243c;
}
.btn-primary {
  background: #7c5cfc; color: #fff; border: none; border-radius: 7px;
  padding: 8px 16px; font-size: 13px; font-weight: 600; cursor: pointer;
}
.btn-ghost {
  background: none; border: 1px solid #32324e; color: #b4b4c8;
  border-radius: 7px; padding: 8px 14px; font-size: 13px; cursor: pointer;
}
</style>
