import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import { ApiHttpError, connectionSettings } from '@/api/client'
import {
  addDriverV2,
  addPromptV2,
  addSkillV2,
  addWorkflowToolkitV2,
  createWorkflowV2,
  deleteDriverV2,
  deletePromptV2,
  deleteSkillV2,
  deleteWorkflowToolkitV2,
  deleteWorkflowV2,
  fetchStandaloneConfig,
  getAgentRulesV2,
  getWorkflowHarnessV2,
  listDriversV2,
  listPromptsV2,
  listSkillsV2,
  listWorkflowToolkitsV2,
  listWorkflowsV2,
  patchDriverV2,
  patchPromptV2,
  patchSkillV2,
  patchWorkflowToolkitV2,
  saveStandaloneConfig,
  setAgentRulesV2,
  updateWorkflowV2,
} from '@/api/v2'
import type {
  AgentConfig,
  DriverConfig,
  ExecutionMode,
  HarnessSkill,
  PromptConfig,
  Rule,
  StandaloneConfig,
  StandaloneConfigFile,
  ToolkitConfig,
  UsageLimits,
  WorkflowConfig,
} from '@/types/arag'

export type ResolvedBackendMode = 'standalone' | 'rest_v2' | 'interaction_only'

function createDefaultWorkflow(name = 'Default'): WorkflowConfig {
  return {
    name,
    description: '',
    parameters: { query: { type: 'string', description: 'User question' } },
    required: [],
    rules: { rules: [] },
    execution_mode: 'loop',
    model: 'chatgpt-azure-5.6-terra',
    system_prompt: '',
    toolkits: [],
    skills: [],
    workflow_code: null,
    feedback_enabled: false,
    codemode_enabled: false,
    usage_limits: {},
  }
}

function createDefaultAgent(title = 'Default Agent'): AgentConfig {
  return {
    title,
    description: '',
    instructions: '',
    drivers: [],
    rules: { rules: [] },
    workflows: {
      default: createDefaultWorkflow('Default'),
    },
    prompts: [],
    skills: [],
  }
}

export const useWorkflowStore = defineStore('workflow', () => {
  const config = ref<StandaloneConfig>({})
  const resolvedMode = ref<ResolvedBackendMode>('standalone')
  const loading = ref(false)
  const saving = ref(false)
  const dirty = ref(false)
  const error = ref<string | null>(null)
  const authRequired = ref(false)
  const lastSavedAt = ref<string | null>(null)

  const activeAgentId = ref<string>('')
  const activeWorkflowId = ref<string>('default')

  const agentIds = computed(() => Object.keys(config.value))

  const activeAgent = computed<AgentConfig | null>(() => {
    if (!activeAgentId.value) return null
    return config.value[activeAgentId.value] ?? null
  })

  const workflowIds = computed<string[]>(() => {
    if (!activeAgent.value) return []
    return Object.keys(activeAgent.value.workflows ?? {})
  })

  const activeWorkflow = computed<WorkflowConfig | null>(() => {
    if (!activeAgent.value) return null
    return activeAgent.value.workflows[activeWorkflowId.value] ?? null
  })

  const allDrivers = computed<Array<DriverConfig & { agentId: string }>>(() => {
    const out: Array<DriverConfig & { agentId: string }> = []
    for (const [agentId, agent] of Object.entries(config.value)) {
      for (const d of agent.drivers ?? []) {
        out.push({ ...d, agentId })
      }
    }
    return out
  })

  /** Load agent configuration from Standalone UI API or REST v2 API. */
  async function load(explicitAgentId?: string) {
    loading.value = true
    error.value = null
    authRequired.value = false

    const targetAgent =
      explicitAgentId ||
      activeAgentId.value ||
      connectionSettings.defaultAgentId ||
      'default'

    try {
      if (connectionSettings.mode !== 'rest_v2') {
        try {
          const standalone = await fetchStandaloneConfig()
          config.value = normalizeStandaloneConfig(standalone)
          resolvedMode.value = 'standalone'
          const ids = Object.keys(config.value)
          if (ids.length > 0) {
            if (!activeAgentId.value || !config.value[activeAgentId.value]) {
              activeAgentId.value = ids[0]
            }
            const wfIds = Object.keys(config.value[activeAgentId.value].workflows)
            if (wfIds.length > 0 && !wfIds.includes(activeWorkflowId.value)) {
              activeWorkflowId.value = wfIds[0]
            }
          }
          dirty.value = false
          return
        } catch (err) {
          if (err instanceof ApiHttpError && err.status === 401) {
            authRequired.value = true
            throw new Error(
              'Administrator credentials required for /api/v2/ui/config. Configure Basic Auth in Connection Settings.',
            )
          }
          if (connectionSettings.mode === 'standalone') {
            throw err
          }
          // Auto mode: fall through to REST v2 API
        }
      }

      // Try loading via granular REST v2 endpoints (/api/v2/agent/{id}/...)
      await loadAgentViaRestV2(targetAgent)
    } catch (e: unknown) {
      // If management endpoints are not mounted (e.g. standalone without UI password),
      // bootstrap an interaction-only local shell so Chat, Procedural, and Memory still work!
      const msg = e instanceof Error ? e.message : String(e)
      if (!authRequired.value && Object.keys(config.value).length === 0) {
        resolvedMode.value = 'interaction_only'
        config.value = {
          [targetAgent]: createDefaultAgent(targetAgent),
        }
        activeAgentId.value = targetAgent
        activeWorkflowId.value = 'default'
      }
      error.value = msg
    } finally {
      loading.value = false
    }
  }

  async function loadAgentViaRestV2(agentId: string) {
    const [workflows, drivers, skills, prompts, rules] = await Promise.all([
      listWorkflowsV2(agentId),
      listDriversV2(agentId).catch(() => [] as DriverConfig[]),
      listSkillsV2(agentId).catch(() => [] as HarnessSkill[]),
      listPromptsV2(agentId).catch(() => [] as PromptConfig[]),
      getAgentRulesV2(agentId).catch(() => ({ rules: [] })),
    ])

    const wfMap: Record<string, WorkflowConfig> = {}
    for (const wf of workflows) {
      const [toolkits, harness] = await Promise.all([
        listWorkflowToolkitsV2(agentId, wf.id).catch(() => [] as ToolkitConfig[]),
        getWorkflowHarnessV2(agentId, wf.id).catch(() => ({
          execution_mode: wf.execution_mode,
          harness_config: wf.harness_config ?? {},
          workflow_code: wf.workflow_code ?? null,
        })),
      ])
      const hc = harness.harness_config ?? {}
      wfMap[wf.id] = {
        name: wf.name,
        description: wf.description ?? '',
        parameters: wf.parameters ?? {
          query: { type: 'string', description: 'User question' },
        },
        required: wf.required ?? [],
        rules: wf.rules ?? { rules: [] },
        execution_mode: harness.execution_mode ?? wf.execution_mode ?? 'loop',
        model: (hc.model as string | undefined) ?? '',
        system_prompt: (hc.system_prompt as string | undefined) ?? '',
        toolkits,
        skills: (hc.skills as HarnessSkill[] | undefined) ?? [],
        workflow_code: harness.workflow_code ?? wf.workflow_code ?? null,
        feedback_enabled: Boolean(hc.feedback_enabled),
        codemode_enabled: Boolean(hc.codemode_enabled),
        usage_limits: (hc.usage_limits as UsageLimits | undefined) ?? {},
      }
    }

    if (Object.keys(wfMap).length === 0) {
      wfMap.default = createDefaultWorkflow('Default')
    }

    config.value = {
      ...config.value,
      [agentId]: {
        title: agentId,
        description: '',
        instructions: '',
        drivers,
        rules,
        workflows: wfMap,
        prompts,
        skills,
      },
    }
    resolvedMode.value = 'rest_v2'
    activeAgentId.value = agentId
    const wfIds = Object.keys(wfMap)
    if (!wfIds.includes(activeWorkflowId.value)) {
      activeWorkflowId.value = wfIds[0] ?? 'default'
    }
    dirty.value = false
  }

  /** Save active workflow / full config depending on backend mode. */
  async function save() {
    saving.value = true
    error.value = null
    try {
      if (resolvedMode.value === 'standalone') {
        await saveStandaloneConfig(cleanConfigForSave(config.value))
      } else if (resolvedMode.value === 'rest_v2' && activeAgentId.value && activeWorkflow.value) {
        const agentId = activeAgentId.value
        const wfId = activeWorkflowId.value
        const wf = activeWorkflow.value
        const agent = activeAgent.value!

        await setAgentRulesV2(agentId, agent.rules)
        const harnessConfig: Record<string, unknown> = {
          feedback_enabled: Boolean(wf.feedback_enabled),
          codemode_enabled: Boolean(wf.codemode_enabled),
          usage_limits: wf.usage_limits ?? {},
          skills: wf.skills ?? [],
        }
        if (wf.model && wf.model.trim()) {
          harnessConfig.model = wf.model.trim()
        }
        if (wf.system_prompt && wf.system_prompt.trim()) {
          harnessConfig.system_prompt = wf.system_prompt
        }

        await updateWorkflowV2(agentId, wfId, {
          name: wf.name || wfId,
          description: wf.description ?? '',
          parameters: wf.parameters ?? {
            query: { type: 'string', description: 'User question' },
          },
          required: wf.required ?? [],
          rules: wf.rules,
          execution_mode: wf.execution_mode,
          harness_config: harnessConfig,
          workflow_code: wf.execution_mode === 'code' ? wf.workflow_code : (wf.workflow_code || null),
        })
      } else {
        throw new Error(
          'Management API is read-only in interaction-only mode (set UI_ADMIN_PASSWORD in standalone or connect to REST v2).',
        )
      }
      dirty.value = false
      lastSavedAt.value = new Date().toLocaleTimeString()
    } catch (e: unknown) {
      error.value = e instanceof Error ? e.message : String(e)
      throw e
    } finally {
      saving.value = false
    }
  }

  function setActiveAgent(agentId: string) {
    if (!config.value[agentId] && resolvedMode.value !== 'standalone') {
      config.value[agentId] = createDefaultAgent(agentId)
      if (resolvedMode.value === 'rest_v2') {
        void loadAgentViaRestV2(agentId).catch((e) => {
          error.value = e instanceof Error ? e.message : String(e)
        })
      }
    }
    activeAgentId.value = agentId
    connectionSettings.defaultAgentId = agentId
    const wfIds = Object.keys(config.value[agentId]?.workflows ?? {})
    activeWorkflowId.value = wfIds[0] ?? 'default'
  }

  function setActiveWorkflow(workflowId: string) {
    activeWorkflowId.value = workflowId
  }

  // ── Agent Management ────────────────────────────────────────────────────

  function createAgent(agentId: string, title?: string) {
    const cleanId = agentId.trim()
    if (!cleanId || config.value[cleanId]) return
    config.value[cleanId] = createDefaultAgent(title || cleanId)
    if (resolvedMode.value === 'standalone') {
      const { workflows, instructions, ...agent } = config.value[cleanId]
      config.value[cleanId].flatConfig = {
        ...agent,
        execution_mode: workflows.default.execution_mode,
        toolkits: [],
      }
    }
    activeAgentId.value = cleanId
    activeWorkflowId.value = 'default'
    dirty.value = true
  }

  function deleteAgent(agentId: string) {
    if (!config.value[agentId] || Object.keys(config.value).length <= 1) return
    delete config.value[agentId]
    activeAgentId.value = Object.keys(config.value)[0] ?? ''
    activeWorkflowId.value =
      Object.keys(config.value[activeAgentId.value]?.workflows ?? {})[0] ?? 'default'
    dirty.value = true
  }

  function updateAgentMeta(
    agentId: string,
    updates: {
      title?: string
      description?: string
      instructions?: string
      rules?: Array<Rule | string>
    },
  ) {
    const agent = config.value[agentId]
    if (!agent) return
    if (updates.title !== undefined) agent.title = updates.title
    if (updates.description !== undefined) agent.description = updates.description
    if (updates.instructions !== undefined) agent.instructions = updates.instructions
    if (updates.rules !== undefined) agent.rules = { rules: updates.rules }
    dirty.value = true
  }

  // ── Workflow Management ─────────────────────────────────────────────────

  async function addWorkflow(workflowId: string, name: string, mode: ExecutionMode = 'loop') {
    if (!activeAgent.value || activeAgent.value.flatConfig) return
    const cleanId = workflowId.trim()
    if (!cleanId || activeAgent.value.workflows[cleanId]) return
    const wf = createDefaultWorkflow(name || cleanId)
    wf.execution_mode = mode
    if (mode === 'code') {
      wf.workflow_code =
        "# Retrieve context and synthesize a grounded answer\noutput({'answer': 'Ready: ' + question, 'is_answered': True})\n"
    }
    if (resolvedMode.value === 'rest_v2' && activeAgentId.value) {
      await createWorkflowV2(activeAgentId.value, {
        id: cleanId,
        name: wf.name,
        description: wf.description,
        parameters: wf.parameters,
        required: wf.required,
        rules: wf.rules,
        execution_mode: wf.execution_mode,
        harness_config: wf.model ? { model: wf.model } : {},
        workflow_code: wf.workflow_code,
      })
    }
    activeAgent.value.workflows[cleanId] = wf
    activeWorkflowId.value = cleanId
    if (resolvedMode.value === 'standalone') dirty.value = true
  }

  async function removeWorkflow(workflowId: string) {
    if (!activeAgent.value || workflowId === 'default') return
    if (resolvedMode.value === 'rest_v2' && activeAgentId.value) {
      await deleteWorkflowV2(activeAgentId.value, workflowId)
    }
    delete activeAgent.value.workflows[workflowId]
    if (activeWorkflowId.value === workflowId) {
      activeWorkflowId.value = Object.keys(activeAgent.value.workflows)[0] ?? 'default'
    }
    if (resolvedMode.value === 'standalone') dirty.value = true
  }

  function updateActiveWorkflow(updates: Partial<WorkflowConfig>) {
    if (!activeWorkflow.value) return
    Object.assign(activeWorkflow.value, updates)
    dirty.value = true
  }

  function setMcpExportEnabled(enabled: boolean) {
    const agent = activeAgent.value
    if (!agent?.flatConfig) return
    agent.mcpExportEnabled = enabled
    if (enabled && !agent.flatConfig.mcp) agent.flatConfig.mcp = { tool_name: 'run' }
    dirty.value = true
  }

  function updateMcpToolName(toolName: string) {
    const config = activeAgent.value?.flatConfig
    if (!config?.mcp) return
    config.mcp.tool_name = toolName
    dirty.value = true
  }

  // ── Toolkit CRUD ────────────────────────────────────────────────────────

  async function addToolkit(toolkit: ToolkitConfig) {
    if (!activeWorkflow.value || !activeAgentId.value) return
    const copy: ToolkitConfig = JSON.parse(JSON.stringify(toolkit))
    if (resolvedMode.value === 'rest_v2') {
      const created = await addWorkflowToolkitV2(
        activeAgentId.value,
        activeWorkflowId.value,
        copy,
      )
      copy.id = created.id
      activeWorkflow.value.toolkits.push(copy)
      return
    }
    activeWorkflow.value.toolkits.push(copy)
    dirty.value = true
  }

  async function updateToolkit(index: number, toolkit: ToolkitConfig) {
    if (!activeWorkflow.value || !activeAgentId.value) return
    const copy: ToolkitConfig = JSON.parse(JSON.stringify(toolkit))
    if (resolvedMode.value === 'rest_v2' && copy.id) {
      await patchWorkflowToolkitV2(
        activeAgentId.value,
        activeWorkflowId.value,
        copy.id,
        copy,
      )
      activeWorkflow.value.toolkits[index] = copy
      return
    }
    activeWorkflow.value.toolkits[index] = copy
    dirty.value = true
  }

  async function removeToolkit(index: number) {
    if (!activeWorkflow.value || !activeAgentId.value) return
    const target = activeWorkflow.value.toolkits[index]
    if (!target) return
    if (resolvedMode.value === 'rest_v2' && target.id) {
      await deleteWorkflowToolkitV2(
        activeAgentId.value,
        activeWorkflowId.value,
        target.id,
      )
      activeWorkflow.value.toolkits.splice(index, 1)
      return
    }
    activeWorkflow.value.toolkits.splice(index, 1)
    dirty.value = true
  }

  // ── Driver CRUD ─────────────────────────────────────────────────────────

  async function addDriver(agentId: string, driver: DriverConfig) {
    const agent = config.value[agentId]
    if (!agent) return
    if (resolvedMode.value === 'rest_v2') {
      const created = await addDriverV2(agentId, driver)
      agent.drivers.push({ ...driver, id: created.id })
      return
    }
    agent.drivers.push({ ...driver })
    dirty.value = true
  }

  async function updateDriver(
    agentId: string,
    identifier: string,
    driver: DriverConfig,
  ) {
    const agent = config.value[agentId]
    if (!agent) return
    const idx = agent.drivers.findIndex((d) => d.identifier === identifier)
    if (idx === -1) return
    if (resolvedMode.value === 'rest_v2') {
      await patchDriverV2(agentId, identifier, driver)
      agent.drivers[idx] = { ...agent.drivers[idx], ...driver }
      return
    }
    agent.drivers[idx] = { ...agent.drivers[idx], ...driver }
    dirty.value = true
  }

  async function removeDriver(agentId: string, identifier: string) {
    const agent = config.value[agentId]
    if (!agent) return
    if (resolvedMode.value === 'rest_v2') {
      await deleteDriverV2(agentId, identifier)
      agent.drivers = agent.drivers.filter((d) => d.identifier !== identifier)
      return
    }
    agent.drivers = agent.drivers.filter((d) => d.identifier !== identifier)
    dirty.value = true
  }

  // ── Skills & Prompts CRUD ───────────────────────────────────────────────

  async function addAgentSkill(skill: HarnessSkill) {
    if (!activeAgent.value || !activeAgentId.value) return
    if (resolvedMode.value === 'rest_v2') {
      await addSkillV2(activeAgentId.value, skill)
      activeAgent.value.skills.push({ ...skill })
      return
    }
    activeAgent.value.skills.push({ ...skill })
    dirty.value = true
  }

  async function updateAgentSkill(index: number, skill: HarnessSkill) {
    if (!activeAgent.value || !activeAgentId.value) return
    const prev = activeAgent.value.skills[index]
    if (!prev) return
    if (resolvedMode.value === 'rest_v2') {
      await patchSkillV2(activeAgentId.value, prev.name, skill)
      activeAgent.value.skills[index] = { ...skill }
      return
    }
    activeAgent.value.skills[index] = { ...skill }
    dirty.value = true
  }

  async function removeAgentSkill(index: number) {
    if (!activeAgent.value || !activeAgentId.value) return
    const prev = activeAgent.value.skills[index]
    if (!prev) return
    if (resolvedMode.value === 'rest_v2') {
      await deleteSkillV2(activeAgentId.value, prev.name)
      activeAgent.value.skills.splice(index, 1)
      return
    }
    activeAgent.value.skills.splice(index, 1)
    dirty.value = true
  }

  async function addAgentPrompt(prompt: PromptConfig) {
    if (!activeAgent.value || !activeAgentId.value) return
    if (resolvedMode.value === 'rest_v2') {
      const created = await addPromptV2(activeAgentId.value, prompt)
      activeAgent.value.prompts.push({ ...prompt, prompt_id: created.id })
      return
    }
    activeAgent.value.prompts.push({
      ...prompt,
      prompt_id: prompt.prompt_id || `prompt-${Date.now()}`,
    })
    dirty.value = true
  }

  async function updateAgentPrompt(index: number, prompt: PromptConfig) {
    if (!activeAgent.value || !activeAgentId.value) return
    const prev = activeAgent.value.prompts[index]
    if (!prev) return
    if (resolvedMode.value === 'rest_v2' && prev.prompt_id) {
      await patchPromptV2(activeAgentId.value, prev.prompt_id, prompt)
      activeAgent.value.prompts[index] = { ...prompt, prompt_id: prev.prompt_id }
      return
    }
    activeAgent.value.prompts[index] = { ...prompt }
    dirty.value = true
  }

  async function removeAgentPrompt(index: number) {
    if (!activeAgent.value || !activeAgentId.value) return
    const prev = activeAgent.value.prompts[index]
    if (!prev) return
    if (resolvedMode.value === 'rest_v2' && prev.prompt_id) {
      await deletePromptV2(activeAgentId.value, prev.prompt_id)
      activeAgent.value.prompts.splice(index, 1)
      return
    }
    activeAgent.value.prompts.splice(index, 1)
    dirty.value = true
  }

  return {
    config,
    resolvedMode,
    loading,
    saving,
    dirty,
    error,
    authRequired,
    lastSavedAt,
    activeAgentId,
    activeWorkflowId,
    agentIds,
    activeAgent,
    workflowIds,
    activeWorkflow,
    allDrivers,
    load,
    loadAgentViaRestV2,
    save,
    setActiveAgent,
    setActiveWorkflow,
    createAgent,
    deleteAgent,
    updateAgentMeta,
    addWorkflow,
    removeWorkflow,
    updateActiveWorkflow,
    setMcpExportEnabled,
    updateMcpToolName,
    addToolkit,
    updateToolkit,
    removeToolkit,
    addDriver,
    updateDriver,
    removeDriver,
    addAgentSkill,
    updateAgentSkill,
    removeAgentSkill,
    addAgentPrompt,
    updateAgentPrompt,
    removeAgentPrompt,
  }
})

function normalizeStandaloneConfig(raw: StandaloneConfigFile): StandaloneConfig {
  const out: StandaloneConfig = {}
  for (const [agentId, agent] of Object.entries(raw)) {
    if (!('workflows' in agent)) {
      out[agentId] = {
        title: agent.title,
        description: agent.description,
        drivers: agent.drivers ?? [],
        rules: agent.rules ?? { rules: [] },
        prompts: agent.prompts ?? [],
        skills: agent.skills ?? [],
        flatConfig: agent,
        mcpExportEnabled: Boolean(agent.mcp),
        workflows: {
          default: {
            ...createDefaultWorkflow(agent.title || agentId),
            execution_mode: agent.execution_mode,
            model: agent.model,
            system_prompt: agent.system_prompt,
            toolkits: agent.toolkits,
            workflow_code: agent.code,
            feedback_enabled: agent.feedback_enabled,
            codemode_enabled: agent.codemode_enabled,
            usage_limits: agent.usage_limits,
            procedural_guidance: agent.procedural_guidance,
          },
        },
      }
      continue
    }
    const workflows: Record<string, WorkflowConfig> = {}
    for (const [wfId, wf] of Object.entries(agent.workflows ?? {})) {
      workflows[wfId] = {
        name: wf.name ?? wfId,
        description: wf.description ?? '',
        parameters: wf.parameters ?? {
          query: { type: 'string', description: 'User question' },
        },
        required: wf.required ?? [],
        rules: wf.rules ?? { rules: [] },
        execution_mode: wf.execution_mode ?? 'loop',
        model: wf.model ?? '',
        system_prompt: wf.system_prompt ?? '',
        toolkits: wf.toolkits ?? [],
        skills: wf.skills ?? [],
        workflow_code: wf.workflow_code ?? null,
        feedback_enabled: Boolean(wf.feedback_enabled),
        codemode_enabled: Boolean(wf.codemode_enabled),
        usage_limits: wf.usage_limits ?? {},
        procedural_guidance: wf.procedural_guidance ?? null,
      }
    }
    out[agentId] = {
      title: agent.title ?? agentId,
      description: agent.description ?? '',
      instructions: agent.instructions ?? '',
      drivers: agent.drivers ?? [],
      rules: agent.rules ?? { rules: [] },
      workflows,
      prompts: agent.prompts ?? [],
      skills: agent.skills ?? [],
      mcp_auth: agent.mcp_auth,
    }
  }
  return out
}

function cleanConfigForSave(raw: StandaloneConfig): StandaloneConfigFile {
  const result: StandaloneConfigFile = {}
  const clone: StandaloneConfig = JSON.parse(JSON.stringify(raw))
  for (const [agentId, agent] of Object.entries(clone)) {
    const { flatConfig, mcpExportEnabled, ...legacy } = agent
    if (flatConfig) {
      const config = agent.workflows.default
      result[agentId] = {
        ...flatConfig,
        title: agent.title,
        description: agent.description,
        drivers: agent.drivers,
        rules: agent.rules,
        prompts: agent.prompts,
        skills: agent.skills,
        execution_mode: config.execution_mode,
        model: config.model?.trim() || undefined,
        system_prompt: config.system_prompt?.trim() ? config.system_prompt : undefined,
        toolkits: config.toolkits,
        code: config.workflow_code?.trim() ? config.workflow_code : null,
        feedback_enabled: config.feedback_enabled,
        codemode_enabled: config.codemode_enabled,
        usage_limits: config.usage_limits,
        procedural_guidance: config.procedural_guidance,
        mcp: mcpExportEnabled ? flatConfig.mcp : null,
      }
      continue
    }
    for (const wf of Object.values(agent.workflows)) {
      if (!wf.model || !wf.model.trim()) wf.model = null
      if (!wf.system_prompt || !wf.system_prompt.trim()) wf.system_prompt = null
      if (!wf.workflow_code || !wf.workflow_code.trim()) wf.workflow_code = null
    }
    result[agentId] = legacy
  }
  return result
}
