import { apiFetch, buildAuthHeaders } from './client'
import type {
  A2AServerCreate,
  A2AServerRecord,
  A2AServerSkill,
  A2AServerUpdate,
  AragAnswer,
  AuditTrajectory,
  DriverConfig,
  EdgeEmpiricalMetrics,
  EvolutionSettings,
  GraphVersionDiff,
  GuidanceRuntimeSettings,
  HarnessConversation,
  HarnessEvent,
  HarnessEventPage,
  HarnessMemory,
  HarnessSkill,
  JsonSchema,
  MCPAgentTool,
  MCPExposedToolkit,
  MCPServerCreate,
  MCPServerPrompt,
  MCPServerRecord,
  MCPServerUpdate,
  MCPToolPreview,
  MemoryBackendStatus,
  MemoryConfigPayload,
  NodeGuidancePolicy,
  ProceduralEvolutionRun,
  ProceduralGraph,
  ProceduralGraphBinding,
  ProceduralGraphVersion,
  PromptConfig,
  Rules,
  RuntimeSessionSnapshot,
  RuntimeSessionSummary,
  SchemaRegistry,
  StandaloneConfigFile,
  ToolkitConfig,
  ValidateCodeResult,
  AgentExecutionConfig,
} from '@/types/arag'
import { KNOWN_MODELS } from '@/types/arag'

// ── Schema & Models ───────────────────────────────────────────────────────

function mergeDefs(registry: SchemaRegistry): SchemaRegistry {
  const defs: Record<string, JsonSchema> = { ...(registry.$defs ?? {}) }
  for (const ds of Object.values(registry.drivers ?? {})) {
    for (const [k, v] of Object.entries(ds.config_schema?.$defs ?? {})) {
      if (!defs[k]) defs[k] = v
    }
  }
  for (const ts of Object.values(registry.toolkits ?? {})) {
    for (const [k, v] of Object.entries(ts.config_schema?.$defs ?? {})) {
      if (!defs[k]) defs[k] = v
    }
  }
  return { ...registry, $defs: defs }
}

export async function fetchStandaloneSchema(): Promise<SchemaRegistry> {
  const res = await apiFetch<SchemaRegistry>('/api/v2/ui/schema')
  return mergeDefs(res)
}

export async function fetchAgentSchema(agentId: string): Promise<SchemaRegistry> {
  const res = await apiFetch<SchemaRegistry>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/schema`,
  )
  return mergeDefs(res)
}

export async function fetchAvailableModels(): Promise<string[]> {
  try {
    const models = await apiFetch<string[]>('/api/v2/ui/models')
    if (Array.isArray(models) && models.length > 0) return models
  } catch {
    // Fallback to static KNOWN_MODELS when /api/v2/ui/models is unavailable
  }
  return KNOWN_MODELS
}

// ── Standalone Config (/api/v2/ui/config) ─────────────────────────────────

export async function fetchStandaloneConfig(): Promise<StandaloneConfigFile> {
  return apiFetch<StandaloneConfigFile>('/api/v2/ui/config')
}

export async function saveStandaloneConfig(config: StandaloneConfigFile): Promise<void> {
  await apiFetch('/api/v2/ui/config', {
    method: 'PUT',
    body: JSON.stringify(config),
  })
}

// ── Granular v2 Agent / Configuration / Toolkit / Driver / Skill / Prompt API ─

export async function getConfigurationV2(agentId: string): Promise<AgentExecutionConfig> {
  return apiFetch(`/api/v2/agent/${encodeURIComponent(agentId)}/config`)
}

export async function updateConfigurationV2(agentId: string, payload: AgentExecutionConfig): Promise<void> {
  await apiFetch(`/api/v2/agent/${encodeURIComponent(agentId)}/config`, {
    method: 'PUT', body: JSON.stringify(payload),
  })
}

export async function listConfigurationToolkitsV2(
  agentId: string,
): Promise<ToolkitConfig[]> {
  return apiFetch<ToolkitConfig[]>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/toolkits`,
  )
}

export async function addConfigurationToolkitV2(
  agentId: string,
  toolkit: ToolkitConfig,
): Promise<{ id: string }> {
  return apiFetch<{ id: string }>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/toolkits`,
    { method: 'POST', body: JSON.stringify(toolkit) },
  )
}

export async function patchConfigurationToolkitV2(
  agentId: string,
  toolkitId: string,
  toolkit: ToolkitConfig,
): Promise<void> {
  await apiFetch(
    `/api/v2/agent/${encodeURIComponent(agentId)}/toolkits/${encodeURIComponent(toolkitId)}`,
    { method: 'PATCH', body: JSON.stringify(toolkit) },
  )
}

export async function deleteConfigurationToolkitV2(
  agentId: string,
  toolkitId: string,
): Promise<void> {
  await apiFetch(
    `/api/v2/agent/${encodeURIComponent(agentId)}/toolkits/${encodeURIComponent(toolkitId)}`,
    { method: 'DELETE' },
  )
}

export async function listDriversV2(agentId: string): Promise<DriverConfig[]> {
  return apiFetch<DriverConfig[]>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/drivers`,
  )
}

export async function addDriverV2(
  agentId: string,
  driver: DriverConfig,
): Promise<{ id: string }> {
  return apiFetch<{ id: string }>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/drivers`,
    { method: 'POST', body: JSON.stringify(driver) },
  )
}

export async function patchDriverV2(
  agentId: string,
  driverIdentifier: string,
  driver: DriverConfig,
): Promise<void> {
  await apiFetch(
    `/api/v2/agent/${encodeURIComponent(agentId)}/driver/${encodeURIComponent(driverIdentifier)}`,
    { method: 'PATCH', body: JSON.stringify(driver) },
  )
}

export async function deleteDriverV2(
  agentId: string,
  driverIdentifier: string,
): Promise<void> {
  await apiFetch(
    `/api/v2/agent/${encodeURIComponent(agentId)}/driver/${encodeURIComponent(driverIdentifier)}`,
    { method: 'DELETE' },
  )
}

export async function listSkillsV2(agentId: string): Promise<HarnessSkill[]> {
  return apiFetch<HarnessSkill[]>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/skills`,
  )
}

export async function addSkillV2(
  agentId: string,
  skill: HarnessSkill,
): Promise<{ id: string }> {
  return apiFetch<{ id: string }>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/skills`,
    { method: 'POST', body: JSON.stringify(skill) },
  )
}

export async function patchSkillV2(
  agentId: string,
  skillId: string,
  skill: HarnessSkill,
): Promise<void> {
  await apiFetch(
    `/api/v2/agent/${encodeURIComponent(agentId)}/skills/${encodeURIComponent(skillId)}`,
    { method: 'PATCH', body: JSON.stringify(skill) },
  )
}

export async function deleteSkillV2(
  agentId: string,
  skillId: string,
): Promise<void> {
  await apiFetch(
    `/api/v2/agent/${encodeURIComponent(agentId)}/skills/${encodeURIComponent(skillId)}`,
    { method: 'DELETE' },
  )
}

export async function listPromptsV2(agentId: string): Promise<PromptConfig[]> {
  return apiFetch<PromptConfig[]>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/prompts`,
  )
}

export async function addPromptV2(
  agentId: string,
  prompt: PromptConfig,
): Promise<{ id: string }> {
  return apiFetch<{ id: string }>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/prompts`,
    { method: 'POST', body: JSON.stringify(prompt) },
  )
}

export async function patchPromptV2(
  agentId: string,
  promptId: string,
  prompt: PromptConfig,
): Promise<void> {
  await apiFetch(
    `/api/v2/agent/${encodeURIComponent(agentId)}/prompt/${encodeURIComponent(promptId)}`,
    { method: 'PATCH', body: JSON.stringify(prompt) },
  )
}

export async function deletePromptV2(
  agentId: string,
  promptId: string,
): Promise<void> {
  await apiFetch(
    `/api/v2/agent/${encodeURIComponent(agentId)}/prompt/${encodeURIComponent(promptId)}`,
    { method: 'DELETE' },
  )
}

export async function getAgentRulesV2(agentId: string): Promise<Rules> {
  return apiFetch<Rules>(`/api/v2/agent/${encodeURIComponent(agentId)}/rules`)
}

export async function setAgentRulesV2(agentId: string, rules: Rules): Promise<void> {
  await apiFetch(`/api/v2/agent/${encodeURIComponent(agentId)}/rules`, {
    method: 'POST',
    body: JSON.stringify(rules),
  })
}

// ── Code Mode Validation ──────────────────────────────────────────────────

export async function validateConfigurationCode(code: string): Promise<ValidateCodeResult> {
  return apiFetch<ValidateCodeResult>('/api/v2/agents/validate-code', {
    method: 'POST',
    body: JSON.stringify({ code }),
  })
}

// ── Procedural Graphs (/api/v2/agent/.../procedural-graph) ───────────────

export async function getProceduralBinding(
  agentId: string,
): Promise<ProceduralGraphBinding | null> {
  return apiFetch<ProceduralGraphBinding | null>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/procedural-graph`,
  )
}

export async function putProceduralGraph(
  agentId: string,
  payload: {
    graph?: ProceduralGraph | null
    skeleton?: boolean
    guidance_settings?: GuidanceRuntimeSettings | null
    evolution_settings?: EvolutionSettings | null
    parent_version_id?: string | null
    comment?: string | null
    promote?: boolean
  },
): Promise<ProceduralGraphVersion> {
  return apiFetch<ProceduralGraphVersion>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/procedural-graph`,
    { method: 'PUT', body: JSON.stringify(payload) },
  )
}

export async function patchProceduralSettings(
  agentId: string,
  payload: {
    guidance_settings?: GuidanceRuntimeSettings | null
    evolution_settings?: EvolutionSettings | null
  },
): Promise<ProceduralGraphBinding> {
  return apiFetch<ProceduralGraphBinding>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/procedural-graph/settings`,
    { method: 'PATCH', body: JSON.stringify(payload) },
  )
}

export async function listProceduralVersions(
  agentId: string,
  limit = 50,
): Promise<ProceduralGraphVersion[]> {
  return apiFetch<ProceduralGraphVersion[]>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/procedural-graph/versions?limit=${limit}`,
  )
}

export async function diffProceduralVersion(
  agentId: string,
  versionId: string,
  fromVersionId?: string,
): Promise<GraphVersionDiff> {
  const qs = fromVersionId ? `?from_version_id=${encodeURIComponent(fromVersionId)}` : ''
  return apiFetch<GraphVersionDiff>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/procedural-graph/versions/${encodeURIComponent(versionId)}/diff${qs}`,
  )
}

export async function promoteProceduralVersion(
  agentId: string,
  versionId: string,
): Promise<ProceduralGraphVersion> {
  return apiFetch<ProceduralGraphVersion>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/procedural-graph/versions/${encodeURIComponent(versionId)}/promote`,
    { method: 'POST' },
  )
}

export async function rollbackProceduralVersion(
  agentId: string,
  versionId: string,
  comment?: string,
): Promise<ProceduralGraphVersion> {
  return apiFetch<ProceduralGraphVersion>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/procedural-graph/versions/${encodeURIComponent(versionId)}/rollback`,
    {
      method: 'POST',
      body: JSON.stringify({ comment: comment || null }),
    },
  )
}

export async function listEvolutionRuns(
  agentId: string,
): Promise<ProceduralEvolutionRun[]> {
  return apiFetch<ProceduralEvolutionRun[]>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/procedural-graph/evolution-runs`,
  )
}

export async function getRejectionMemory(
  agentId: string,
): Promise<Array<Record<string, unknown>>> {
  return apiFetch<Array<Record<string, unknown>>>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/procedural-graph/rejection-memory`,
  )
}

// ── Audit & RL Analytics (/api/v2/agent/.../audit) ────────────────────────

export async function listAuditEpisodes(
  agentId: string,
  params: { outcome_status?: string; limit?: number } = {},
): Promise<AuditTrajectory[]> {
  const search = new URLSearchParams()
  if (params.outcome_status) search.set('outcome_status', params.outcome_status)
  if (params.limit) search.set('limit', String(params.limit))
  const qs = search.toString() ? `?${search.toString()}` : ''
  return apiFetch<AuditTrajectory[]>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/audit/episodes${qs}`,
  )
}

export async function attachEpisodeReward(
  agentId: string,
  episodeId: string,
  reward: number,
  source = 'studio',
): Promise<AuditTrajectory> {
  return apiFetch<AuditTrajectory>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/audit/episodes/${encodeURIComponent(episodeId)}/reward`,
    {
      method: 'POST',
      body: JSON.stringify({ reward, source, breakdown: {} }),
    },
  )
}

export async function getEdgeMetrics(
  agentId: string,
): Promise<EdgeEmpiricalMetrics[]> {
  return apiFetch<EdgeEmpiricalMetrics[]>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/audit/edge-metrics`,
  )
}

export async function getGuidancePolicy(
  agentId: string,
): Promise<NodeGuidancePolicy[]> {
  return apiFetch<NodeGuidancePolicy[]>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/audit/guidance-policy`,
  )
}

export async function exportRlTransitionsJsonl(
  agentId: string,
): Promise<string> {
  return apiFetch<string>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/audit/export`,
  )
}

// ── Harness Storage & Runtime Sessions (/api/v2/agent/.../harness) ───────

export async function listHarnessConversations(
  agentId: string,
  limit = 50,
): Promise<HarnessConversation[]> {
  return apiFetch<HarnessConversation[]>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/harness/conversations?limit=${limit}`,
  )
}

export async function listHarnessConversationEvents(
  agentId: string,
  conversationId: string,
  params: { limit?: number; pointer?: string | null } = {},
): Promise<HarnessEventPage> {
  const search = new URLSearchParams()
  if (params.limit) search.set('limit', String(params.limit))
  if (params.pointer) search.set('pointer', params.pointer)
  const qs = search.toString() ? `?${search.toString()}` : ''
  return apiFetch<HarnessEventPage>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/harness/conversations/${encodeURIComponent(conversationId)}/events${qs}`,
  )
}

export async function listHarnessMemories(
  agentId: string,
  params: { scope?: string; query?: string; limit?: number } = {},
): Promise<HarnessMemory[]> {
  const search = new URLSearchParams()
  if (params.scope) search.set('scope', params.scope)
  if (params.query) search.set('query', params.query)
  if (params.limit) search.set('limit', String(params.limit))
  const qs = search.toString() ? `?${search.toString()}` : ''
  return apiFetch<HarnessMemory[]>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/harness/memories${qs}`,
  )
}

export async function createHarnessMemory(
  agentId: string,
  payload: { scope: string; text: string; metadata?: Record<string, unknown> },
): Promise<HarnessMemory> {
  return apiFetch<HarnessMemory>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/harness/memories`,
    { method: 'POST', body: JSON.stringify(payload) },
  )
}

export async function deleteHarnessMemory(
  agentId: string,
  memoryId: string,
  scope: string,
): Promise<void> {
  const qs = new URLSearchParams({ scope }).toString()
  await apiFetch(
    `/api/v2/agent/${encodeURIComponent(agentId)}/harness/memories/${encodeURIComponent(memoryId)}?${qs}`,
    { method: 'DELETE' },
  )
}

export async function getAgentMemoryStatus(
  agentId: string,
): Promise<MemoryBackendStatus> {
  return apiFetch<MemoryBackendStatus>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/memory`,
  )
}

export async function putAgentMemoryConfig(
  agentId: string,
  payload: MemoryConfigPayload,
): Promise<MemoryBackendStatus> {
  return apiFetch<MemoryBackendStatus>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/memory`,
    { method: 'PUT', body: JSON.stringify(payload) },
  )
}

export async function listRuntimeSessions(
  agentId: string,
): Promise<RuntimeSessionSummary[]> {
  return apiFetch<RuntimeSessionSummary[]>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/runtime/sessions`,
  )
}

export async function getRuntimeSession(
  agentId: string,
  sessionId: string,
): Promise<RuntimeSessionSnapshot> {
  return apiFetch<RuntimeSessionSnapshot>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/runtime/sessions/${encodeURIComponent(sessionId)}`,
  )
}

// ── HTTP NDJSON Streaming Interaction (/api/v2/agent/.../session/...) ────

export async function* streamChatNdjson(
  agentId: string,
  sessionId: string,
  question: string,
  options: {
    arguments?: Record<string, string>
    headers?: Record<string, string>
  } = {},
): AsyncGenerator<AragAnswer> {
  const url =
    `/api/v2/agent/${encodeURIComponent(agentId)}` +
    `/session/${encodeURIComponent(sessionId)}`

  const res = await fetch(url, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...buildAuthHeaders(),
    },
    body: JSON.stringify({
      question,
      arguments: options.arguments ?? {},
      headers: options.headers ?? {},
    }),
  })

  if (!res.ok || !res.body) {
    const errText = await res.text().catch(() => res.statusText)
    throw new Error(`Stream request failed (${res.status}): ${errText}`)
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const lines = buffer.split('\n')
    buffer = lines.pop() ?? ''
    for (const line of lines) {
      const trimmed = line.trim()
      if (!trimmed) continue
      try {
        yield JSON.parse(trimmed) as AragAnswer
      } catch {
        // ignore keepalives
      }
    }
  }
  if (buffer.trim()) {
    try {
      yield JSON.parse(buffer.trim()) as AragAnswer
    } catch {
      // ignore
    }
  }
}

// ── MCP Servers (/api/v2/mcp-servers) ─────────────────────────────────────

export async function listMcpServersV2(): Promise<MCPServerRecord[]> {
  return apiFetch<MCPServerRecord[]>('/api/v2/mcp-servers')
}

export async function createMcpServerV2(
  payload: MCPServerCreate,
): Promise<MCPServerRecord> {
  return apiFetch<MCPServerRecord>('/api/v2/mcp-servers', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function getMcpServerV2(serverId: string): Promise<MCPServerRecord> {
  return apiFetch<MCPServerRecord>(
    `/api/v2/mcp-servers/${encodeURIComponent(serverId)}`,
  )
}

export async function updateMcpServerV2(
  serverId: string,
  payload: MCPServerUpdate,
): Promise<MCPServerRecord> {
  return apiFetch<MCPServerRecord>(
    `/api/v2/mcp-servers/${encodeURIComponent(serverId)}`,
    { method: 'PATCH', body: JSON.stringify(payload) },
  )
}

export async function deleteMcpServerV2(serverId: string): Promise<void> {
  await apiFetch(`/api/v2/mcp-servers/${encodeURIComponent(serverId)}`, {
    method: 'DELETE',
  })
}

export async function previewMcpServerToolsV2(
  serverId: string,
): Promise<MCPToolPreview[]> {
  return apiFetch<MCPToolPreview[]>(
    `/api/v2/mcp-servers/${encodeURIComponent(serverId)}/tools`,
  )
}

export async function addMcpServerPromptV2(
  serverId: string,
  prompt: MCPServerPrompt,
): Promise<MCPServerRecord> {
  return apiFetch<MCPServerRecord>(
    `/api/v2/mcp-servers/${encodeURIComponent(serverId)}/prompts`,
    { method: 'POST', body: JSON.stringify(prompt) },
  )
}

export async function updateMcpServerPromptV2(
  serverId: string,
  promptIdOrName: string,
  prompt: MCPServerPrompt,
): Promise<MCPServerRecord> {
  return apiFetch<MCPServerRecord>(
    `/api/v2/mcp-servers/${encodeURIComponent(serverId)}/prompts/${encodeURIComponent(promptIdOrName)}`,
    { method: 'PATCH', body: JSON.stringify(prompt) },
  )
}

export async function deleteMcpServerPromptV2(
  serverId: string,
  promptIdOrName: string,
): Promise<MCPServerRecord> {
  return apiFetch<MCPServerRecord>(
    `/api/v2/mcp-servers/${encodeURIComponent(serverId)}/prompts/${encodeURIComponent(promptIdOrName)}`,
    { method: 'DELETE' },
  )
}

export async function addMcpServerToolkitV2(
  serverId: string,
  toolkit: MCPExposedToolkit,
): Promise<MCPServerRecord> {
  return apiFetch<MCPServerRecord>(
    `/api/v2/mcp-servers/${encodeURIComponent(serverId)}/toolkits`,
    { method: 'POST', body: JSON.stringify(toolkit) },
  )
}

export async function updateMcpServerToolkitV2(
  serverId: string,
  toolkitIdOrNs: string,
  toolkit: MCPExposedToolkit,
): Promise<MCPServerRecord> {
  return apiFetch<MCPServerRecord>(
    `/api/v2/mcp-servers/${encodeURIComponent(serverId)}/toolkits/${encodeURIComponent(toolkitIdOrNs)}`,
    { method: 'PATCH', body: JSON.stringify(toolkit) },
  )
}

export async function deleteMcpServerToolkitV2(
  serverId: string,
  toolkitIdOrNs: string,
): Promise<MCPServerRecord> {
  return apiFetch<MCPServerRecord>(
    `/api/v2/mcp-servers/${encodeURIComponent(serverId)}/toolkits/${encodeURIComponent(toolkitIdOrNs)}`,
    { method: 'DELETE' },
  )
}

export async function addMcpServerAgentToolV2(
  serverId: string,
  agentTool: MCPAgentTool,
): Promise<MCPServerRecord> {
  return apiFetch<MCPServerRecord>(
    `/api/v2/mcp-servers/${encodeURIComponent(serverId)}/agent-tools`,
    { method: 'POST', body: JSON.stringify(agentTool) },
  )
}

export async function updateMcpServerAgentToolV2(
  serverId: string,
  toolIdOrName: string,
  agentTool: MCPAgentTool,
): Promise<MCPServerRecord> {
  return apiFetch<MCPServerRecord>(
    `/api/v2/mcp-servers/${encodeURIComponent(serverId)}/agent-tools/${encodeURIComponent(toolIdOrName)}`,
    { method: 'PATCH', body: JSON.stringify(agentTool) },
  )
}

export async function deleteMcpServerAgentToolV2(
  serverId: string,
  toolIdOrName: string,
): Promise<MCPServerRecord> {
  return apiFetch<MCPServerRecord>(
    `/api/v2/mcp-servers/${encodeURIComponent(serverId)}/agent-tools/${encodeURIComponent(toolIdOrName)}`,
    { method: 'DELETE' },
  )
}

export async function addMcpServerDriverV2(
  serverId: string,
  driver: DriverConfig,
): Promise<MCPServerRecord> {
  return apiFetch<MCPServerRecord>(
    `/api/v2/mcp-servers/${encodeURIComponent(serverId)}/drivers`,
    { method: 'POST', body: JSON.stringify(driver) },
  )
}

export async function deleteMcpServerDriverV2(
  serverId: string,
  driverIdOrIdentifier: string,
): Promise<MCPServerRecord> {
  return apiFetch<MCPServerRecord>(
    `/api/v2/mcp-servers/${encodeURIComponent(serverId)}/drivers/${encodeURIComponent(driverIdOrIdentifier)}`,
    { method: 'DELETE' },
  )
}

// ── A2A Servers (/api/v2/a2a-servers) ─────────────────────────────────────

export async function listA2aServersV2(): Promise<A2AServerRecord[]> {
  return apiFetch<A2AServerRecord[]>('/api/v2/a2a-servers')
}

export async function createA2aServerV2(
  payload: A2AServerCreate,
): Promise<A2AServerRecord> {
  return apiFetch<A2AServerRecord>('/api/v2/a2a-servers', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function getA2aServerV2(serverId: string): Promise<A2AServerRecord> {
  return apiFetch<A2AServerRecord>(
    `/api/v2/a2a-servers/${encodeURIComponent(serverId)}`,
  )
}

export async function updateA2aServerV2(
  serverId: string,
  payload: A2AServerUpdate,
): Promise<A2AServerRecord> {
  return apiFetch<A2AServerRecord>(
    `/api/v2/a2a-servers/${encodeURIComponent(serverId)}`,
    { method: 'PATCH', body: JSON.stringify(payload) },
  )
}

export async function deleteA2aServerV2(serverId: string): Promise<void> {
  await apiFetch(`/api/v2/a2a-servers/${encodeURIComponent(serverId)}`, {
    method: 'DELETE',
  })
}

export async function upsertA2aServerSkillV2(
  serverId: string,
  skill: A2AServerSkill,
): Promise<A2AServerRecord> {
  return apiFetch<A2AServerRecord>(
    `/api/v2/a2a-servers/${encodeURIComponent(serverId)}/skills`,
    { method: 'POST', body: JSON.stringify(skill) },
  )
}

export async function deleteA2aServerSkillV2(
  serverId: string,
  skillId: string,
): Promise<A2AServerRecord> {
  return apiFetch<A2AServerRecord>(
    `/api/v2/a2a-servers/${encodeURIComponent(serverId)}/skills/${encodeURIComponent(skillId)}`,
    { method: 'DELETE' },
  )
}

export async function fetchA2aAgentCardV2(
  serverId: string,
): Promise<Record<string, unknown>> {
  return apiFetch<Record<string, unknown>>(
    `/api/v2/a2a-servers/${encodeURIComponent(serverId)}/.well-known/agent-card.json`,
  )
}
