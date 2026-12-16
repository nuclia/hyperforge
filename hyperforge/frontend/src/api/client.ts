import { reactive, watch } from 'vue'

export type BackendMode = 'auto' | 'standalone' | 'rest_v2'

export interface ConnectionSettings {
  mode: BackendMode
  accountId: string
  userId: string
  accountType: string
  defaultAgentId: string
  authType: 'none' | 'basic' | 'bearer'
  basicUsername: string
  basicPassword: string
  bearerToken: string
}

const STORAGE_KEY = 'hyperforge.v2.connection'

function loadSettings(): ConnectionSettings {
  const defaults: ConnectionSettings = {
    mode: 'auto',
    accountId: 'local',
    userId: 'studio',
    accountType: 'v3starter',
    defaultAgentId: 'default',
    authType: 'none',
    basicUsername: 'admin',
    basicPassword: '',
    bearerToken: '',
  }
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return defaults
    return { ...defaults, ...JSON.parse(raw) }
  } catch {
    return defaults
  }
}

export const connectionSettings = reactive<ConnectionSettings>(loadSettings())

watch(
  connectionSettings,
  (val) => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(val))
    } catch {
      // ignore storage quota errors
    }
  },
  { deep: true },
)

export function buildAuthHeaders(): Record<string, string> {
  const headers: Record<string, string> = {
    'X-STF-ACCOUNT': connectionSettings.accountId || 'local',
    'X-STF-USER': connectionSettings.userId || 'studio',
    'X-STF-ACCOUNT-TYPE': connectionSettings.accountType || 'v3starter',
  }
  if (connectionSettings.authType === 'basic' && connectionSettings.basicPassword) {
    const encoded = btoa(`${connectionSettings.basicUsername}:${connectionSettings.basicPassword}`)
    headers['Authorization'] = `Basic ${encoded}`
  } else if (connectionSettings.authType === 'bearer' && connectionSettings.bearerToken) {
    headers['Authorization'] = `Bearer ${connectionSettings.bearerToken}`
  }
  return headers
}

export class ApiHttpError extends Error {
  status: number
  detail: string

  constructor(status: number, detail: string) {
    super(`HTTP ${status}: ${detail}`)
    this.status = status
    this.detail = detail
  }
}

export async function apiFetch<T>(
  path: string,
  init: RequestInit = {},
): Promise<T> {
  const headers: Record<string, string> = {
    ...buildAuthHeaders(),
    ...(init.headers as Record<string, string> | undefined),
  }
  if (init.body !== undefined && !headers['Content-Type']) {
    headers['Content-Type'] = 'application/json'
  }
  const res = await fetch(path, { ...init, headers })
  if (!res.ok) {
    let detail = res.statusText
    try {
      const json = await res.json()
      detail = typeof json?.detail === 'string' ? json.detail : JSON.stringify(json)
    } catch {
      try {
        detail = (await res.text()) || detail
      } catch {
        // ignore
      }
    }
    throw new ApiHttpError(res.status, detail)
  }
  const contentType = res.headers.get('content-type') || ''
  if (res.status === 204 || !contentType.includes('application/json')) {
    const text = await res.text()
    if (!text) return undefined as T
    try {
      return JSON.parse(text) as T
    } catch {
      return text as unknown as T
    }
  }
  return (await res.json()) as T
}
