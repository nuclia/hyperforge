import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import {
  addMcpServerAgentToolV2,
  addMcpServerDriverV2,
  addMcpServerPromptV2,
  addMcpServerToolkitV2,
  createA2aServerV2,
  createMcpServerV2,
  deleteA2aServerSkillV2,
  deleteA2aServerV2,
  deleteMcpServerAgentToolV2,
  deleteMcpServerDriverV2,
  deleteMcpServerPromptV2,
  deleteMcpServerToolkitV2,
  deleteMcpServerV2,
  fetchA2aAgentCardV2,
  listA2aServersV2,
  listMcpServersV2,
  previewMcpServerToolsV2,
  updateA2aServerV2,
  updateMcpServerAgentToolV2,
  updateMcpServerPromptV2,
  updateMcpServerToolkitV2,
  updateMcpServerV2,
  upsertA2aServerSkillV2,
} from '@/api/v2'
import type {
  A2AServerCreate,
  A2AServerRecord,
  A2AServerSkill,
  A2AServerUpdate,
  DriverConfig,
  MCPAgentTool,
  MCPExposedToolkit,
  MCPServerCreate,
  MCPServerPrompt,
  MCPServerRecord,
  MCPServerUpdate,
  MCPToolPreview,
} from '@/types/arag'

export const useServersStore = defineStore('servers', () => {
  const mcpServers = ref<MCPServerRecord[]>([])
  const a2aServers = ref<A2AServerRecord[]>([])
  const activeMcpServerId = ref<string>('')
  const activeA2aServerId = ref<string>('')

  const toolPreviews = ref<Record<string, MCPToolPreview[]>>({})
  const agentCards = ref<Record<string, Record<string, unknown>>>({})
  const previewErrors = ref<Record<string, string>>({})

  const loading = ref(false)
  const saving = ref(false)
  const error = ref<string | null>(null)

  const activeMcpServer = computed<MCPServerRecord | null>(
    () =>
      mcpServers.value.find((s) => s.server_id === activeMcpServerId.value) ??
      null,
  )

  const activeA2aServer = computed<A2AServerRecord | null>(
    () =>
      a2aServers.value.find((s) => s.server_id === activeA2aServerId.value) ??
      null,
  )

  function replaceMcpRecord(updated: MCPServerRecord) {
    const idx = mcpServers.value.findIndex(
      (s) => s.server_id === updated.server_id,
    )
    if (idx >= 0) mcpServers.value[idx] = updated
    else mcpServers.value.push(updated)
  }

  function replaceA2aRecord(updated: A2AServerRecord) {
    const idx = a2aServers.value.findIndex(
      (s) => s.server_id === updated.server_id,
    )
    if (idx >= 0) a2aServers.value[idx] = updated
    else a2aServers.value.push(updated)
  }

  async function loadAll() {
    loading.value = true
    error.value = null
    try {
      const [mcp, a2a] = await Promise.all([
        listMcpServersV2(),
        listA2aServersV2(),
      ])
      mcpServers.value = mcp
      a2aServers.value = a2a
      if (
        !activeMcpServerId.value ||
        !mcp.some((s) => s.server_id === activeMcpServerId.value)
      ) {
        activeMcpServerId.value = mcp[0]?.server_id ?? ''
      }
      if (
        !activeA2aServerId.value ||
        !a2a.some((s) => s.server_id === activeA2aServerId.value)
      ) {
        activeA2aServerId.value = a2a[0]?.server_id ?? ''
      }
    } catch (e: unknown) {
      error.value = e instanceof Error ? e.message : String(e)
    } finally {
      loading.value = false
    }
  }

  // ── MCP Actions ─────────────────────────────────────────────────────────

  async function refreshMcpToolPreview(serverId: string) {
    delete previewErrors.value[`mcp:${serverId}`]
    try {
      toolPreviews.value[serverId] = await previewMcpServerToolsV2(serverId)
    } catch (e: unknown) {
      previewErrors.value[`mcp:${serverId}`] =
        e instanceof Error ? e.message : String(e)
    }
  }

  async function createMcpServer(payload: MCPServerCreate) {
    saving.value = true
    error.value = null
    try {
      const created = await createMcpServerV2(payload)
      replaceMcpRecord(created)
      activeMcpServerId.value = created.server_id
      await refreshMcpToolPreview(created.server_id)
      return created
    } finally {
      saving.value = false
    }
  }

  async function updateMcpServer(serverId: string, payload: MCPServerUpdate) {
    saving.value = true
    error.value = null
    try {
      const updated = await updateMcpServerV2(serverId, payload)
      replaceMcpRecord(updated)
      await refreshMcpToolPreview(serverId)
      return updated
    } finally {
      saving.value = false
    }
  }

  async function deleteMcpServer(serverId: string) {
    saving.value = true
    error.value = null
    try {
      await deleteMcpServerV2(serverId)
      mcpServers.value = mcpServers.value.filter(
        (s) => s.server_id !== serverId,
      )
      delete toolPreviews.value[serverId]
      if (activeMcpServerId.value === serverId) {
        activeMcpServerId.value = mcpServers.value[0]?.server_id ?? ''
      }
    } finally {
      saving.value = false
    }
  }

  async function saveMcpToolkit(
    serverId: string,
    toolkit: MCPExposedToolkit,
    existingIdOrNs?: string,
  ) {
    const updated = existingIdOrNs
      ? await updateMcpServerToolkitV2(serverId, existingIdOrNs, toolkit)
      : await addMcpServerToolkitV2(serverId, toolkit)
    replaceMcpRecord(updated)
    await refreshMcpToolPreview(serverId)
  }

  async function removeMcpToolkit(serverId: string, toolkitIdOrNs: string) {
    const updated = await deleteMcpServerToolkitV2(serverId, toolkitIdOrNs)
    replaceMcpRecord(updated)
    await refreshMcpToolPreview(serverId)
  }

  async function saveMcpAgentTool(
    serverId: string,
    agentTool: MCPAgentTool,
    existingIdOrName?: string,
  ) {
    const updated = existingIdOrName
      ? await updateMcpServerAgentToolV2(serverId, existingIdOrName, agentTool)
      : await addMcpServerAgentToolV2(serverId, agentTool)
    replaceMcpRecord(updated)
    await refreshMcpToolPreview(serverId)
  }

  async function removeMcpAgentTool(serverId: string, toolIdOrName: string) {
    const updated = await deleteMcpServerAgentToolV2(serverId, toolIdOrName)
    replaceMcpRecord(updated)
    await refreshMcpToolPreview(serverId)
  }

  async function saveMcpPrompt(
    serverId: string,
    prompt: MCPServerPrompt,
    existingIdOrName?: string,
  ) {
    const updated = existingIdOrName
      ? await updateMcpServerPromptV2(serverId, existingIdOrName, prompt)
      : await addMcpServerPromptV2(serverId, prompt)
    replaceMcpRecord(updated)
  }

  async function removeMcpPrompt(serverId: string, promptIdOrName: string) {
    const updated = await deleteMcpServerPromptV2(serverId, promptIdOrName)
    replaceMcpRecord(updated)
  }

  async function addMcpDriver(serverId: string, driver: DriverConfig) {
    const updated = await addMcpServerDriverV2(serverId, driver)
    replaceMcpRecord(updated)
  }

  async function removeMcpDriver(
    serverId: string,
    driverIdOrIdentifier: string,
  ) {
    const updated = await deleteMcpServerDriverV2(serverId, driverIdOrIdentifier)
    replaceMcpRecord(updated)
  }

  // ── A2A Actions ─────────────────────────────────────────────────────────

  async function refreshA2aCard(serverId: string) {
    delete previewErrors.value[`a2a:${serverId}`]
    try {
      agentCards.value[serverId] = await fetchA2aAgentCardV2(serverId)
    } catch (e: unknown) {
      delete agentCards.value[serverId]
      previewErrors.value[`a2a:${serverId}`] =
        e instanceof Error ? e.message : String(e)
    }
  }

  async function createA2aServer(payload: A2AServerCreate) {
    saving.value = true
    error.value = null
    try {
      const created = await createA2aServerV2(payload)
      replaceA2aRecord(created)
      activeA2aServerId.value = created.server_id
      if (created.enabled && created.skills.some((s) => s.enabled)) {
        await refreshA2aCard(created.server_id)
      }
      return created
    } finally {
      saving.value = false
    }
  }

  async function updateA2aServer(serverId: string, payload: A2AServerUpdate) {
    saving.value = true
    error.value = null
    try {
      const updated = await updateA2aServerV2(serverId, payload)
      replaceA2aRecord(updated)
      await refreshA2aCard(serverId)
      return updated
    } finally {
      saving.value = false
    }
  }

  async function deleteA2aServer(serverId: string) {
    saving.value = true
    error.value = null
    try {
      await deleteA2aServerV2(serverId)
      a2aServers.value = a2aServers.value.filter(
        (s) => s.server_id !== serverId,
      )
      delete agentCards.value[serverId]
      if (activeA2aServerId.value === serverId) {
        activeA2aServerId.value = a2aServers.value[0]?.server_id ?? ''
      }
    } finally {
      saving.value = false
    }
  }

  async function saveA2aSkill(serverId: string, skill: A2AServerSkill) {
    const updated = await upsertA2aServerSkillV2(serverId, skill)
    replaceA2aRecord(updated)
    await refreshA2aCard(serverId)
  }

  async function removeA2aSkill(serverId: string, skillId: string) {
    const updated = await deleteA2aServerSkillV2(serverId, skillId)
    replaceA2aRecord(updated)
    await refreshA2aCard(serverId)
  }

  return {
    mcpServers,
    a2aServers,
    activeMcpServerId,
    activeA2aServerId,
    activeMcpServer,
    activeA2aServer,
    toolPreviews,
    agentCards,
    previewErrors,
    loading,
    saving,
    error,
    loadAll,
    refreshMcpToolPreview,
    createMcpServer,
    updateMcpServer,
    deleteMcpServer,
    saveMcpToolkit,
    removeMcpToolkit,
    saveMcpAgentTool,
    removeMcpAgentTool,
    saveMcpPrompt,
    removeMcpPrompt,
    addMcpDriver,
    removeMcpDriver,
    refreshA2aCard,
    createA2aServer,
    updateA2aServer,
    deleteA2aServer,
    saveA2aSkill,
    removeA2aSkill,
  }
})
