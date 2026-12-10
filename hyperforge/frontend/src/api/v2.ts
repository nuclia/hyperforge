import { apiFetch, buildAuthHeaders } from './client'
import type {
  AragAnswer,
  AuditTrajectory,
  DriverConfig,
  EdgeEmpiricalMetrics,
  EvolutionSettings,
  GraphVersionDiff,
  GuidanceRuntimeSettings,
  HarnessConversation,
  HarnessEvent,
  HarnessMemory,
  HarnessSkill,
  JsonSchema,
  NodeGuidancePolicy,
  ProceduralEvolutionRun,
  ProceduralGraph,
  ProceduralGraphBinding,
  ProceduralGraphVersion,
  PromptConfig,
  Rules,
  RuntimeSessionSnapshot,
  SchemaRegistry,
  StandaloneConfigFile,
  ToolkitConfig,
  ValidateCodeResult,
  WorkflowData,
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

// ── Granular v2 Agent / Workflow / Toolkit / Driver / Skill / Prompt API ─

export async function listWorkflowsV2(agentId: string): Promise<WorkflowData[]> {
  return apiFetch<WorkflowData[]>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/workflows`,
  )
}

export async function getWorkflowV2(
  agentId: string,
  workflowId: string,
): Promise<WorkflowData> {
  return apiFetch<WorkflowData>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/workflow/${encodeURIComponent(workflowId)}`,
  )
}

export async function createWorkflowV2(
  agentId: string,
  payload: {
    id: string
    name: string
    description?: string | null
    parameters?: Record<string, unknown> | null
    required?: string[]
    rules?: Rules
    execution_mode: 'loop' | 'code'
    harness_config?: Record<string, unknown>
    workflow_code?: string | null
  },
): Promise<void> {
  await apiFetch(`/api/v2/agent/${encodeURIComponent(agentId)}/workflows`, {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function updateWorkflowV2(
  agentId: string,
  workflowId: string,
  payload: {
    name: string
    description: string
    parameters: Record<string, unknown>
    required: string[]
    rules?: Rules
    execution_mode?: 'loop' | 'code'
    harness_config?: Record<string, unknown>
    workflow_code?: string | null
  },
): Promise<void> {
  await apiFetch(
    `/api/v2/agent/${encodeURIComponent(agentId)}/workflow/${encodeURIComponent(workflowId)}`,
    {
      method: 'PATCH',
      body: JSON.stringify(payload),
    },
  )
}

export async function deleteWorkflowV2(
  agentId: string,
  workflowId: string,
): Promise<void> {
  await apiFetch(
    `/api/v2/agent/${encodeURIComponent(agentId)}/workflow/${encodeURIComponent(workflowId)}`,
    { method: 'DELETE' },
  )
}

export async function getWorkflowHarnessV2(
  agentId: string,
  workflowId: string,
): Promise<{
  execution_mode: 'loop' | 'code'
  harness_config: Record<string, unknown>
  workflow_code?: string | null
}> {
  return apiFetch(
    `/api/v2/agent/${encodeURIComponent(agentId)}/workflow/${encodeURIComponent(workflowId)}/harness`,
  )
}

export async function patchWorkflowHarnessV2(
  agentId: string,
  workflowId: string,
  payload: {
    execution_mode: 'loop' | 'code'
    harness_config: Record<string, unknown>
    workflow_code?: string | null
  },
): Promise<void> {
  await apiFetch(
    `/api/v2/agent/${encodeURIComponent(agentId)}/workflow/${encodeURIComponent(workflowId)}/harness`,
    {
      method: 'PATCH',
      body: JSON.stringify(payload),
    },
  )
}

export async function listWorkflowToolkitsV2(
  agentId: string,
  workflowId: string,
): Promise<ToolkitConfig[]> {
  return apiFetch<ToolkitConfig[]>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/workflow/${encodeURIComponent(workflowId)}/toolkits`,
  )
}

export async function addWorkflowToolkitV2(
  agentId: string,
  workflowId: string,
  toolkit: ToolkitConfig,
): Promise<{ id: string }> {
  return apiFetch<{ id: string }>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/workflow/${encodeURIComponent(workflowId)}/toolkits`,
    { method: 'POST', body: JSON.stringify(toolkit) },
  )
}

export async function patchWorkflowToolkitV2(
  agentId: string,
  workflowId: string,
  toolkitId: string,
  toolkit: ToolkitConfig,
): Promise<void> {
  await apiFetch(
    `/api/v2/agent/${encodeURIComponent(agentId)}/workflow/${encodeURIComponent(workflowId)}/toolkits/${encodeURIComponent(toolkitId)}`,
    { method: 'PATCH', body: JSON.stringify(toolkit) },
  )
}

export async function deleteWorkflowToolkitV2(
  agentId: string,
  workflowId: string,
  toolkitId: string,
): Promise<void> {
  await apiFetch(
    `/api/v2/agent/${encodeURIComponent(agentId)}/workflow/${encodeURIComponent(workflowId)}/toolkits/${encodeURIComponent(toolkitId)}`,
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

export async function validateWorkflowCode(code: string): Promise<ValidateCodeResult> {
  return apiFetch<ValidateCodeResult>('/api/v2/workflows/validate-code', {
    method: 'POST',
    body: JSON.stringify({ code }),
  })
}

// ── Procedural Graphs (/api/v2/agent/.../procedural-graph) ───────────────

export async function getProceduralBinding(
  agentId: string,
  workflowId: string,
): Promise<ProceduralGraphBinding | null> {
  return apiFetch<ProceduralGraphBinding | null>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/workflow/${encodeURIComponent(workflowId)}/procedural-graph`,
  )
}

export async function putProceduralGraph(
  agentId: string,
  workflowId: string,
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
    `/api/v2/agent/${encodeURIComponent(agentId)}/workflow/${encodeURIComponent(workflowId)}/procedural-graph`,
    { method: 'PUT', body: JSON.stringify(payload) },
  )
}

export async function patchProceduralSettings(
  agentId: string,
  workflowId: string,
  payload: {
    guidance_settings?: GuidanceRuntimeSettings | null
    evolution_settings?: EvolutionSettings | null
  },
): Promise<ProceduralGraphBinding> {
  return apiFetch<ProceduralGraphBinding>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/workflow/${encodeURIComponent(workflowId)}/procedural-graph/settings`,
    { method: 'PATCH', body: JSON.stringify(payload) },
  )
}

export async function listProceduralVersions(
  agentId: string,
  workflowId: string,
  limit = 50,
): Promise<ProceduralGraphVersion[]> {
  return apiFetch<ProceduralGraphVersion[]>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/workflow/${encodeURIComponent(workflowId)}/procedural-graph/versions?limit=${limit}`,
  )
}

export async function diffProceduralVersion(
  agentId: string,
  workflowId: string,
  versionId: string,
  fromVersionId?: string,
): Promise<GraphVersionDiff> {
  const qs = fromVersionId ? `?from_version_id=${encodeURIComponent(fromVersionId)}` : ''
  return apiFetch<GraphVersionDiff>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/workflow/${encodeURIComponent(workflowId)}/procedural-graph/versions/${encodeURIComponent(versionId)}/diff${qs}`,
  )
}

export async function promoteProceduralVersion(
  agentId: string,
  workflowId: string,
  versionId: string,
): Promise<ProceduralGraphVersion> {
  return apiFetch<ProceduralGraphVersion>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/workflow/${encodeURIComponent(workflowId)}/procedural-graph/versions/${encodeURIComponent(versionId)}/promote`,
    { method: 'POST' },
  )
}

export async function rollbackProceduralVersion(
  agentId: string,
  workflowId: string,
  versionId: string,
  comment?: string,
): Promise<ProceduralGraphVersion> {
  return apiFetch<ProceduralGraphVersion>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/workflow/${encodeURIComponent(workflowId)}/procedural-graph/versions/${encodeURIComponent(versionId)}/rollback`,
    {
      method: 'POST',
      body: JSON.stringify({ comment: comment || null }),
    },
  )
}

export async function listEvolutionRuns(
  agentId: string,
  workflowId: string,
): Promise<ProceduralEvolutionRun[]> {
  return apiFetch<ProceduralEvolutionRun[]>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/workflow/${encodeURIComponent(workflowId)}/procedural-graph/evolution-runs`,
  )
}

export async function getRejectionMemory(
  agentId: string,
  workflowId: string,
): Promise<Array<Record<string, unknown>>> {
  return apiFetch<Array<Record<string, unknown>>>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/workflow/${encodeURIComponent(workflowId)}/procedural-graph/rejection-memory`,
  )
}

// ── Audit & RL Analytics (/api/v2/agent/.../audit) ────────────────────────

export async function listAuditEpisodes(
  agentId: string,
  workflowId: string,
  params: { outcome_status?: string; limit?: number } = {},
): Promise<AuditTrajectory[]> {
  const search = new URLSearchParams()
  if (params.outcome_status) search.set('outcome_status', params.outcome_status)
  if (params.limit) search.set('limit', String(params.limit))
  const qs = search.toString() ? `?${search.toString()}` : ''
  return apiFetch<AuditTrajectory[]>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/workflow/${encodeURIComponent(workflowId)}/audit/episodes${qs}`,
  )
}

export async function attachEpisodeReward(
  agentId: string,
  workflowId: string,
  episodeId: string,
  reward: number,
  source = 'studio',
): Promise<AuditTrajectory> {
  return apiFetch<AuditTrajectory>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/workflow/${encodeURIComponent(workflowId)}/audit/episodes/${encodeURIComponent(episodeId)}/reward`,
    {
      method: 'POST',
      body: JSON.stringify({ reward, source, breakdown: {} }),
    },
  )
}

export async function getEdgeMetrics(
  agentId: string,
  workflowId: string,
): Promise<EdgeEmpiricalMetrics[]> {
  return apiFetch<EdgeEmpiricalMetrics[]>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/workflow/${encodeURIComponent(workflowId)}/audit/edge-metrics`,
  )
}

export async function getGuidancePolicy(
  agentId: string,
  workflowId: string,
): Promise<NodeGuidancePolicy[]> {
  return apiFetch<NodeGuidancePolicy[]>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/workflow/${encodeURIComponent(workflowId)}/audit/guidance-policy`,
  )
}

export async function exportRlTransitionsJsonl(
  agentId: string,
  workflowId: string,
): Promise<string> {
  return apiFetch<string>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/workflow/${encodeURIComponent(workflowId)}/audit/export`,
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
): Promise<HarnessEvent[]> {
  return apiFetch<HarnessEvent[]>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/harness/conversations/${encodeURIComponent(conversationId)}/events`,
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

export async function listRuntimeSessions(
  agentId: string,
): Promise<RuntimeSessionSnapshot[]> {
  return apiFetch<RuntimeSessionSnapshot[]>(
    `/api/v2/agent/${encodeURIComponent(agentId)}/runtime/sessions`,
  )
}

// ── HTTP NDJSON Streaming Interaction (/api/v2/agent/.../session/...) ────

export async function* streamChatNdjson(
  agentId: string,
  workflowId: string,
  sessionId: string,
  question: string,
  options: {
    arguments?: Record<string, string>
    headers?: Record<string, string>
  } = {},
): AsyncGenerator<AragAnswer> {
  const url =
    `/api/v2/agent/${encodeURIComponent(agentId)}` +
    (workflowId === 'default' ? '' : `/workflow/${encodeURIComponent(workflowId)}`) +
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
