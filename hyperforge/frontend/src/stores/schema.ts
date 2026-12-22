import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import { connectionSettings } from '@/api/client'
import {
  fetchAgentSchema,
  fetchAvailableModels,
  fetchStandaloneSchema,
} from '@/api/v2'
import type {
  DriverSchema,
  HarnessSkill,
  JsonSchema,
  SchemaRegistry,
  ToolkitSchema,
} from '@/types/arag'
import { KNOWN_MODELS } from '@/types/arag'

export const useSchemaStore = defineStore('schema', () => {
  const registry = ref<SchemaRegistry | null>(null)
  const models = ref<string[]>(KNOWN_MODELS)
  const loading = ref(false)
  const error = ref<string | null>(null)

  async function load(agentId?: string) {
    loading.value = true
    error.value = null
    const targetAgent = agentId || connectionSettings.defaultAgentId || 'default'
    try {
      const [loadedModels, loadedRegistry] = await Promise.all([
        fetchAvailableModels(),
        (async (): Promise<SchemaRegistry> => {
          if (connectionSettings.mode === 'rest_v2') {
            return fetchAgentSchema(targetAgent)
          }
          try {
            return await fetchStandaloneSchema()
          } catch {
            return await fetchAgentSchema(targetAgent)
          }
        })(),
      ])
      models.value = loadedModels
      registry.value = loadedRegistry
    } catch (e: unknown) {
      error.value = e instanceof Error ? e.message : String(e)
    } finally {
      loading.value = false
    }
  }

  const defs = computed<Record<string, JsonSchema>>(() => registry.value?.$defs ?? {})
  const drivers = computed<Record<string, DriverSchema>>(
    () => registry.value?.drivers ?? {},
  )
  const toolkits = computed<Record<string, ToolkitSchema>>(
    () => registry.value?.toolkits ?? {},
  )
  const registeredSkills = computed<HarnessSkill[]>(
    () => registry.value?.skills ?? [],
  )

  function getToolkitSchema(toolkitId: string): ToolkitSchema | undefined {
    return toolkits.value[toolkitId]
  }

  function getDriverSchema(driverId: string): DriverSchema | undefined {
    return drivers.value[driverId]
  }

  return {
    registry,
    models,
    loading,
    error,
    defs,
    drivers,
    toolkits,
    registeredSkills,
    load,
    getToolkitSchema,
    getDriverSchema,
  }
})
