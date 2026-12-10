<template>
  <div class="drivers-page">
    <div class="page-header">
      <div class="page-header-left">
        <h1 class="page-title">Drivers & Data Connectors</h1>
        <span class="page-subtitle">
          Configured external backends (NucliaDB, Sync OAuth, MCP HTTP/Stdio, A2A, Google, Perplexity) referenced by configuration toolkits
        </span>
      </div>
      <div class="header-actions">
        <button class="btn-primary" @click="openAdd">+ Add Driver</button>
      </div>
    </div>

    <div v-if="actionError" class="error-banner">
      <span>⚠ {{ actionError }}</span>
      <button class="banner-dismiss" @click="actionError = null">✕</button>
    </div>

    <!-- Empty state -->
    <div v-if="configurationStore.allDrivers.length === 0" class="empty-state">
      <div class="empty-icon">⛁</div>
      <p>No drivers configured yet.</p>
      <p class="empty-hint">
        Add a Knowledge Box, MCP server, A2A endpoint, or web search provider, then bind its identifier in a configuration Toolkit.
      </p>
      <button class="btn-primary" @click="openAdd">+ Add First Driver</button>
    </div>

    <!-- Drivers table -->
    <div v-else class="table-wrap">
      <table class="drivers-table">
        <thead>
          <tr>
            <th>Name</th>
            <th>Identifier</th>
            <th>Provider</th>
            <th>Agent</th>
            <th>Used By Toolkits</th>
            <th class="th-actions"></th>
          </tr>
        </thead>
        <tbody>
          <tr
            v-for="d in configurationStore.allDrivers"
            :key="`${d.agentId}:${d.identifier}`"
            class="driver-row"
            @click="openEdit(d)"
          >
            <td class="td-name">{{ d.name || d.identifier }}</td>
            <td class="td-identifier"><code>{{ d.identifier }}</code></td>
            <td class="td-provider">
              <span class="provider-badge">{{ d.provider }}</span>
            </td>
            <td class="td-agent"><code>{{ d.agentId }}</code></td>
            <td class="td-usages">
              <span
                v-for="usage in usagesForDriver(d.agentId, d.identifier)"
                :key="usage"
                class="usage-chip"
              >
                {{ usage }}
              </span>
              <span
                v-if="usagesForDriver(d.agentId, d.identifier).length === 0"
                class="unused-hint"
              >
                unbound
              </span>
            </td>
            <td class="td-actions" @click.stop>
              <button class="btn-edit" title="Edit" @click="openEdit(d)">✎</button>
              <button class="btn-delete" title="Delete" @click="confirmDelete(d)">✕</button>
            </td>
          </tr>
        </tbody>
      </table>
    </div>

    <!-- Edit / Add panel -->
    <DriverEditPanel
      v-if="panelOpen"
      :driver="editingDriver"
      :agent-id="editingAgentId"
      @save="onSave"
      @close="panelOpen = false"
    />

    <!-- Delete confirmation -->
    <div v-if="deleteTarget" class="modal-overlay" @click.self="deleteTarget = null">
      <div class="modal">
        <h3 class="modal-title">Remove driver?</h3>
        <p class="modal-body">
          Remove <strong>{{ deleteTarget.name || deleteTarget.identifier }}</strong>
          (<code>{{ deleteTarget.identifier }}</code>) from agent
          <code>{{ deleteTarget.agentId }}</code>?
        </p>
        <p class="modal-warn">
          Any configuration toolkit referencing <code>{{ deleteTarget.identifier }}</code> will fail until rebound.
        </p>
        <div class="modal-actions">
          <button class="btn-ghost" @click="deleteTarget = null">Cancel</button>
          <button class="btn-danger" @click="doDelete">Remove</button>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref } from 'vue'
import { useConfigurationStore } from '@/stores/configuration'
import type { DriverConfig } from '@/types/arag'
import DriverEditPanel from '@/components/drivers/DriverEditPanel.vue'

const configurationStore = useConfigurationStore()

const panelOpen = ref(false)
const editingDriver = ref<DriverConfig | null>(null)
const editingAgentId = ref<string>('')
const actionError = ref<string | null>(null)

function openAdd() {
  editingDriver.value = null
  editingAgentId.value = configurationStore.activeAgentId || configurationStore.agentIds[0] || 'default'
  panelOpen.value = true
}

function openEdit(d: DriverConfig & { agentId: string }) {
  editingDriver.value = JSON.parse(JSON.stringify(d))
  editingAgentId.value = d.agentId
  panelOpen.value = true
}

async function onSave(payload: { agentId: string; driver: DriverConfig; isNew: boolean }) {
  actionError.value = null
  try {
    if (payload.isNew) {
      await configurationStore.addDriver(payload.agentId, payload.driver)
    } else {
      await configurationStore.updateDriver(
        payload.agentId,
        payload.driver.identifier,
        payload.driver,
      )
    }
    if (configurationStore.resolvedMode === 'standalone') {
      await configurationStore.save()
    }
    panelOpen.value = false
  } catch (e: unknown) {
    actionError.value = e instanceof Error ? e.message : String(e)
  }
}

function usagesForDriver(agentId: string, identifier: string): string[] {
  const agent = configurationStore.config[agentId]
  if (!agent) return []
  const refs: string[] = []
  const toolkitsByRun = agent.flatConfig
    ? [[agentId, agent.flatConfig.toolkits] as const]
    : Object.entries(agent.configurations).map(([id, config]) => [id, config.toolkits] as const)
  for (const [id, toolkits] of toolkitsByRun) {
    for (const tk of toolkits) {
      const src = tk.source
      const srcs = Array.isArray(tk.sources) ? tk.sources : []
      if (src === identifier || srcs.includes(identifier)) {
        refs.push(`${id}/${tk.namespace || tk.toolkit}`)
      }
    }
  }
  return refs
}

const deleteTarget = ref<(DriverConfig & { agentId: string }) | null>(null)

function confirmDelete(d: DriverConfig & { agentId: string }) {
  deleteTarget.value = d
}

async function doDelete() {
  if (!deleteTarget.value) return
  actionError.value = null
  try {
    await configurationStore.removeDriver(
      deleteTarget.value.agentId,
      deleteTarget.value.identifier,
    )
    if (configurationStore.resolvedMode === 'standalone') {
      await configurationStore.save()
    }
    deleteTarget.value = null
  } catch (e: unknown) {
    actionError.value = e instanceof Error ? e.message : String(e)
  }
}
</script>

<style scoped>
.drivers-page {
  display: flex; flex-direction: column; height: 100%;
  overflow: hidden; padding: 24px 28px; gap: 20px; background: #11111d;
}
.page-header {
  display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-shrink: 0;
}
.page-header-left { display: flex; flex-direction: column; gap: 3px; }
.page-title { margin: 0; font-size: 20px; font-weight: 700; color: #ededf8; }
.page-subtitle { font-size: 12px; color: #787896; }
.header-actions { display: flex; gap: 8px; }

.error-banner {
  display: flex; align-items: center; justify-content: space-between;
  padding: 10px 14px; background: rgba(255, 85, 85, 0.12);
  border: 1px solid rgba(255, 85, 85, 0.35); border-radius: 8px;
  color: #ff8e8e; font-size: 12px;
}
.banner-dismiss { background: none; border: none; color: #ff8e8e; cursor: pointer; }

.btn-primary {
  background: #7c5cfc; border: none; color: #fff; padding: 8px 16px;
  border-radius: 8px; font-size: 13px; font-weight: 600; cursor: pointer;
}
.btn-primary:hover { background: #6a4de8; }

.empty-state {
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  flex: 1; gap: 12px; color: #666680;
}
.empty-icon { font-size: 48px; opacity: 0.4; }
.empty-state p { margin: 0; font-size: 14px; text-align: center; }
.empty-hint { color: #52526b; font-size: 12px !important; max-width: 420px; }

.table-wrap {
  flex: 1; overflow-y: auto; border: 1px solid #222238; border-radius: 10px;
}
.drivers-table { width: 100%; border-collapse: collapse; font-size: 13px; }
.drivers-table th {
  text-align: left; padding: 10px 14px; font-size: 11px; font-weight: 700;
  text-transform: uppercase; letter-spacing: 0.05em; color: #787896;
  background: #0d0d18; border-bottom: 1px solid #222238; position: sticky; top: 0;
}
.th-actions { width: 80px; }
.driver-row {
  cursor: pointer; border-bottom: 1px solid #1a1a2c; transition: background 0.1s;
}
.driver-row:hover { background: #18182a; }
.drivers-table td { padding: 10px 14px; color: #cfcfe2; vertical-align: middle; }
.td-name { font-weight: 600; color: #ededf8; }
.td-identifier code, .td-agent code {
  font-family: 'SF Mono', Menlo, monospace; font-size: 12px;
  background: #1d1d32; padding: 2px 6px; border-radius: 4px; color: #b4b4d0;
}
.provider-badge {
  display: inline-block; padding: 2px 9px; border-radius: 99px;
  background: #1b283c; color: #6cb0f5; font-size: 11px; font-weight: 600;
}
.td-usages { display: flex; flex-wrap: wrap; gap: 4px; }
.usage-chip {
  font-family: 'SF Mono', Menlo, monospace; font-size: 11px;
  background: rgba(124, 92, 252, 0.14); color: #b29eff;
  padding: 2px 7px; border-radius: 99px;
}
.unused-hint { font-size: 11px; color: #52526b; font-style: italic; }

.td-actions { display: flex; gap: 4px; justify-content: flex-end; }
.btn-edit, .btn-delete {
  background: none; border: none; cursor: pointer; padding: 4px 7px;
  border-radius: 4px; font-size: 14px; color: #787896;
}
.btn-edit:hover { background: #252540; color: #fff; }
.btn-delete:hover { background: rgba(255, 85, 85, 0.15); color: #ff6666; }

.modal-overlay {
  position: fixed; inset: 0; background: rgba(0, 0, 0, 0.62);
  display: flex; align-items: center; justify-content: center; z-index: 200;
}
.modal {
  background: #18182c; border: 1px solid #2b2b46; border-radius: 12px;
  padding: 24px; width: 420px; display: flex; flex-direction: column; gap: 12px;
}
.modal-title { margin: 0; font-size: 16px; font-weight: 700; color: #ededf8; }
.modal-body { margin: 0; font-size: 13px; color: #b4b4cc; line-height: 1.5; }
.modal-warn { margin: 0; font-size: 12px; color: #f5a623; }
.modal-actions { display: flex; gap: 8px; justify-content: flex-end; margin-top: 6px; }
.btn-ghost {
  background: none; border: 1px solid #32324e; color: #b4b4cc;
  padding: 7px 14px; border-radius: 6px; font-size: 13px; cursor: pointer;
}
.btn-danger {
  background: transparent; border: 1px solid #ff5555; color: #ff5555;
  padding: 7px 14px; border-radius: 6px; font-size: 13px; cursor: pointer;
}
</style>
