<template>
  <div class="mem-page">
    <header class="mem-header">
      <div class="header-left">
        <h1 class="page-title">Memory, Conversations & Audit Explorer</h1>
        <select
          class="select-sm"
          :value="configurationStore.activeAgentId"
          @change="configurationStore.setActiveAgent(($event.target as HTMLSelectElement).value)"
        >
          <option v-for="id in configurationStore.agentIds" :key="id" :value="id">{{ id }}</option>
        </select>
        <span
          v-if="memoryStatus"
          class="pill"
          :class="memoryStatus.active_backend === 'none' ? '' : 'ok'"
          title="Active Harness storage & memory backend"
        >
          Backend: {{ formatBackendLabel(memoryStatus.active_backend) }}
          <template v-if="memoryStatus.backend === 'auto'"> (auto)</template>
        </span>
      </div>
      <div class="header-right">
        <button class="btn-secondary" :disabled="loading" @click="refreshAll">
          {{ loading ? 'Refreshing…' : '↻ Refresh All' }}
        </button>
      </div>
    </header>

    <div v-if="banner" class="banner" :class="banner.kind">
      <span>{{ banner.text }}</span>
      <button class="banner-close" @click="banner = null">✕</button>
    </div>

    <nav class="mem-tabs">
      <button class="mem-tab" :class="{ active: tab === 'sessions' }" @click="tab = 'sessions'">
        Runtime Session Memory ({{ runtimeSessions.length }})
      </button>
      <button class="mem-tab" :class="{ active: tab === 'conversations' }" @click="tab = 'conversations'">
        Harness Conversations & Events ({{ conversations.length }})
      </button>
      <button class="mem-tab" :class="{ active: tab === 'memories' }" @click="tab = 'memories'">
        Long-Term Memories ({{ memories.length }})
      </button>
      <button class="mem-tab" :class="{ active: tab === 'audit' }" @click="tab = 'audit'">
        Decision Audit & RL ({{ auditEpisodes.length }})
      </button>
      <button class="mem-tab" :class="{ active: tab === 'backend' }" @click="tab = 'backend'">
        Backend Settings
      </button>
    </nav>

    <!-- TAB 1: RUNTIME SESSION MEMORY -->
    <div v-if="tab === 'sessions'" class="split-view">
      <aside class="master-list">
        <div v-if="runtimeSessions.length === 0" class="empty-inline">
          No active non-ephemeral sessions yet. Send a message in Playground using a named session (e.g. <code>sess-...</code>).
        </div>
        <div
          v-for="sess in runtimeSessions"
          :key="sess.session_id"
          class="list-item"
          :class="{ active: selectedSessionId === sess.session_id }"
          @click="selectRuntimeSession(sess.session_id)"
        >
          <div class="row-between">
            <strong>{{ sess.title || sess.session_id }}</strong>
          </div>
          <div class="sub-line"><code>{{ sess.session_id }}</code> · {{ formatTs(sess.updated_datetime) }}</div>
        </div>
      </aside>

      <section class="detail-pane">
        <div v-if="!activeRuntimeSession" class="empty-inline">
          Select a session to inspect Q&A history, contexts, steps, and usage.
        </div>
        <template v-else>
          <div class="card">
            <h3>Session <code>{{ activeRuntimeSession.session_id }}</code> — Q&A History</h3>
            <div v-if="activeRuntimeSession.qa_history.length === 0" class="empty-inline">No saved Q&A pairs.</div>
            <div v-for="(qa, i) in activeRuntimeSession.qa_history" :key="i" class="qa-item">
              <div><strong>Q:</strong> {{ qa.question }}</div>
              <div><strong>A:</strong> {{ qa.answer }}</div>
            </div>
          </div>

          <div
            v-for="inter in activeRuntimeSession.interactions"
            :key="inter.question_uuid"
            class="card"
          >
            <div class="row-between">
              <strong>{{ inter.question }}</strong>
              <span class="pill" :class="inter.is_answered ? 'ok' : ''">{{ inter.is_answered ? 'answered' : 'unanswered' }}</span>
            </div>
            <pre v-if="inter.final_answer" class="code-box">{{ inter.final_answer }}</pre>
            <div class="sub-line">
              {{ inter.steps.length }} step(s) · {{ inter.contexts.length }} context(s) · {{ formatTs(inter.started_at) }}
            </div>
            <details v-if="inter.usage">
              <summary>Usage Breakdown</summary>
              <pre class="code-box">{{ JSON.stringify(inter.usage, null, 2) }}</pre>
            </details>
            <details v-if="inter.contexts.length > 0">
              <summary>Contexts ({{ inter.contexts.length }})</summary>
              <pre class="code-box">{{ JSON.stringify(inter.contexts, null, 2) }}</pre>
            </details>
          </div>
        </template>
      </section>
    </div>

    <!-- TAB 2: HARNESS CONVERSATIONS & EVENT TIMELINE -->
    <div v-else-if="tab === 'conversations'" class="split-view">
      <aside class="master-list">
        <div v-if="conversations.length === 0" class="empty-inline">
          No persisted Harness conversations found for this agent.
        </div>
        <div
          v-for="conv in conversations"
          :key="conv.id"
          class="list-item"
          :class="{ active: selectedConvId === conv.id }"
          @click="selectConversation(conv.id)"
        >
          <div class="row-between">
            <strong>{{ conv.title || conv.id }}</strong>
          </div>
          <div class="sub-line"><code>{{ conv.id }}</code> · {{ formatTs(conv.updated_datetime) }}</div>
        </div>
      </aside>

      <section class="detail-pane">
        <div v-if="!selectedConvId" class="empty-inline">
          Select a Harness conversation to inspect its full ordered event stream.
        </div>
        <div v-else-if="conversationEvents.length === 0" class="empty-inline">
          No events recorded in this conversation.
        </div>
        <div v-else class="event-list">
          <div v-for="ev in conversationEvents" :key="ev.id" class="card">
            <div class="row-between">
              <code class="ev-type">{{ ev.type }}</code>
              <span class="sub-line">turn: {{ ev.turn_id?.slice(0, 8) || '—' }} · {{ formatTs(ev.created_datetime) }}</span>
            </div>
            <pre class="code-box">{{ JSON.stringify(ev.payload, null, 2) }}</pre>
          </div>
          <div v-if="eventsHasMore" class="mem-form-row">
            <button class="btn-secondary" :disabled="eventsLoadingMore" @click="loadMoreConversationEvents">
              {{ eventsLoadingMore ? 'Loading…' : 'Load More Events' }}
            </button>
          </div>
        </div>
      </section>
    </div>

    <!-- TAB 3: LONG-TERM HARNESS MEMORIES -->
    <div v-else-if="tab === 'memories'" class="scroll-pane">
      <section class="card">
        <h3>Store New Long-Term Memory (<code>HarnessStorage.remember</code>)</h3>
        <div class="mem-form-row">
          <input v-model="newMemScope" class="input scope-input" placeholder="Scope (e.g. global, user:alice)" />
          <input v-model="newMemText" class="input flex-1" placeholder="Fact, preference, or domain note to remember…" />
          <button class="btn-primary" :disabled="!newMemText.trim()" @click="onAddMemory">
            + Remember
          </button>
        </div>
      </section>

      <section class="card">
        <div class="row-between">
          <h3>Stored Memories</h3>
          <div class="filter-row">
            <input v-model="memScopeFilter" class="input input-sm" placeholder="Filter scope…" @keydown.enter="loadMemories" />
            <input v-model="memQueryFilter" class="input input-sm" placeholder="Search text…" @keydown.enter="loadMemories" />
            <button class="btn-secondary" @click="loadMemories">Filter</button>
          </div>
        </div>

        <div v-if="memories.length === 0" class="empty-inline">No long-term memories stored.</div>
        <div v-for="m in memories" :key="m.id" class="mem-row">
          <div class="mem-row-main">
            <div class="row-between">
              <span class="pill">{{ m.scope }}</span>
              <span class="sub-line">{{ formatTs(m.created_datetime) }}</span>
            </div>
            <div class="mem-text">{{ m.text }}</div>
          </div>
          <button class="del-btn" title="Forget memory" @click="onDeleteMemory(m.id, m.scope)">✕</button>
        </div>
      </section>
    </div>

    <!-- TAB 4: DECISION AUDIT & RL -->
    <div v-else-if="tab === 'audit'" class="split-view">
      <aside class="master-list">
        <div class="audit-toolbar">
          <select v-model="auditOutcomeFilter" class="select-sm" @change="loadAudit">
            <option value="">All outcomes</option>
            <option value="completed">completed</option>
            <option value="failed">failed</option>
            <option value="running">running</option>
          </select>
          <button class="btn-secondary" @click="downloadRlJsonl">⬇ JSONL</button>
        </div>

        <div v-if="auditEpisodes.length === 0" class="empty-inline">
          No audited episodes for this configuration yet.
        </div>
        <div
          v-for="traj in auditEpisodes"
          :key="traj.episode.id"
          class="list-item"
          :class="{ active: selectedEpisodeId === traj.episode.id }"
          @click="selectedEpisodeId = traj.episode.id"
        >
          <div class="row-between">
            <span class="pill" :class="traj.episode.outcome_status === 'completed' ? 'ok' : ''">
              {{ traj.episode.outcome_status }}
            </span>
            <span v-if="traj.episode.reward !== null && traj.episode.reward !== undefined" class="reward-tag">
              R={{ traj.episode.reward.toFixed(2) }}
            </span>
          </div>
          <div class="ep-query">{{ traj.episode.query || '(empty query)' }}</div>
          <div class="sub-line">
            {{ traj.episode.execution_mode }} · {{ traj.decisions.length }} decisions · {{ traj.episode.latency_ms.toFixed(0) }} ms
          </div>
        </div>
      </aside>

      <section class="detail-pane">
        <div v-if="!activeTrajectory" class="empty-inline">
          Select an audited episode to inspect step-by-step decisions and attach RL rewards.
        </div>
        <template v-else>
          <div class="card">
            <div class="row-between">
              <h3>Episode <code>{{ activeTrajectory.episode.id.slice(0, 10) }}</code></h3>
              <div class="reward-controls">
                <input
                  v-model.number="rewardInput"
                  type="number"
                  step="0.1"
                  min="-1"
                  max="1"
                  class="input reward-input"
                />
                <button class="btn-primary" @click="onAttachReward(activeTrajectory.episode.id)">
                  Attach Reward
                </button>
              </div>
            </div>
            <div><strong>Query:</strong> {{ activeTrajectory.episode.query }}</div>
            <div class="sub-line">
              model: <code>{{ activeTrajectory.episode.model }}</code> ·
              tokens: {{ activeTrajectory.episode.input_tokens.toFixed(0) }} in / {{ activeTrajectory.episode.output_tokens.toFixed(0) }} out ·
              graph: <code>{{ activeTrajectory.episode.graph_fingerprint?.slice(0, 8) || 'none' }}</code>
            </div>
            <pre v-if="activeTrajectory.episode.final_output" class="code-box">{{ activeTrajectory.episode.final_output }}</pre>
          </div>

          <div
            v-for="dec in activeTrajectory.decisions"
            :key="dec.id"
            class="card"
          >
            <div class="row-between">
              <span>
                <strong>Step {{ dec.step_index }}</strong> · <code>{{ dec.decision_type }}</code>
                <template v-if="dec.action_name"> → <code>{{ dec.action_name }}</code></template>
              </span>
              <span class="sub-line">{{ dec.latency_ms.toFixed(0) }} ms · {{ dec.action_status }}</span>
            </div>
            <div v-if="dec.active_node || dec.traversed_edge" class="sub-line">
              active_node: <code>{{ dec.active_node || '—' }}</code>
              <template v-if="dec.traversed_edge">
                · edge: <code>{{ dec.traversed_edge.source }} → {{ dec.traversed_edge.target }} ({{ dec.traversed_edge.relation }})</code>
              </template>
            </div>
            <div v-if="dec.guidance_text" class="guidance-quote">{{ dec.guidance_text }}</div>
            <pre v-if="dec.action_arguments && Object.keys(dec.action_arguments).length" class="code-box">{{ JSON.stringify(dec.action_arguments, null, 2) }}</pre>
            <pre v-if="dec.observation_summary" class="code-box">{{ dec.observation_summary }}</pre>
            <div v-if="dec.error" class="err-line">Error: {{ dec.error }}</div>
          </div>
        </template>
      </section>
    </div>

    <!-- TAB 5: BACKEND SETTINGS -->
    <div v-else-if="tab === 'backend'" class="scroll-pane">
      <section class="card">
        <h3>Harness Storage &amp; Long-Term Memory Backend</h3>
        <div class="sub-line">
          Configure where non-ephemeral conversations, ordered event streams, and long-term memories are persisted for this agent.
          PostgreSQL (<code>PostgresHarnessStorage</code> / <code>PostgresHarnessMemory</code>) is the default in hosted deployments.
        </div>

        <div class="mem-form-row">
          <label class="sub-line">Backend Mode:</label>
          <select v-model="backendChoice" class="select-sm">
            <option value="auto">Auto (PostgreSQL when available, else NucliaDB / In-Memory)</option>
            <option value="postgres">PostgreSQL (PostgresHarnessStorage + PostgresHarnessMemory)</option>
            <option value="nucliadb">NucliaDB (NucliaDBHarnessStorage + NucliaDBHarnessMemory)</option>
            <option value="in_memory">In-Memory (process-local)</option>
            <option value="none">Disabled (ephemeral only)</option>
          </select>
        </div>

        <div v-if="backendChoice === 'postgres'" class="card">
          <div class="sub-line">
            Leave DSN blank to use the server's configured PostgreSQL database{{ memoryStatus?.postgres_available ? ' (available)' : '' }}, or specify a custom PostgreSQL DSN.
          </div>
          <input
            v-model="pgDsnInput"
            type="password"
            class="input"
            :placeholder="memoryStatus?.postgres?.has_custom_dsn ? '•••••••• (custom DSN configured — leave blank to keep)' : 'Optional custom DSN: postgresql+asyncpg://user:pass@host:5432/dbname'"
          />
        </div>

        <div v-if="backendChoice === 'nucliadb'" class="card">
          <div class="mem-form-row">
            <input v-model="ndbUrlInput" class="input flex-1" placeholder="NucliaDB URL (e.g. https://europe-1.nuclia.cloud/api)" />
            <input v-model="ndbKbidInput" class="input flex-1" placeholder="Knowledge Box UUID" />
          </div>
          <div class="mem-form-row">
            <input
              v-model="ndbKeyInput"
              type="password"
              class="input flex-1"
              :placeholder="memoryStatus?.nucliadb?.has_key ? '•••••••• (API key configured — leave blank to keep)' : 'NucliaDB API Key (optional for internal cluster)'"
            />
            <label class="sub-line">
              <input v-model="ndbInternalInput" type="checkbox" /> Internal cluster URL
            </label>
          </div>
        </div>

        <div class="mem-form-row">
          <button class="btn-primary" @click="onSaveBackend">Save Backend Settings</button>
        </div>
      </section>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import {
  attachEpisodeReward,
  createHarnessMemory,
  deleteHarnessMemory,
  exportRlTransitionsJsonl,
  getAgentMemoryStatus,
  getRuntimeSession,
  listAuditEpisodes,
  listHarnessConversationEvents,
  listHarnessConversations,
  listHarnessMemories,
  listRuntimeSessions,
  putAgentMemoryConfig,
} from '@/api/v2'
import { useConfigurationStore } from '@/stores/configuration'
import type {
  ActiveMemoryBackend,
  AuditTrajectory,
  HarnessConversation,
  HarnessEvent,
  HarnessMemory,
  MemoryBackendChoice,
  MemoryBackendStatus,
  RuntimeSessionSnapshot,
  RuntimeSessionSummary,
} from '@/types/arag'

const configurationStore = useConfigurationStore()

const tab = ref<'sessions' | 'conversations' | 'memories' | 'audit' | 'backend'>('sessions')
const loading = ref(false)
const banner = ref<{ kind: 'ok' | 'err'; text: string } | null>(null)

const memoryStatus = ref<MemoryBackendStatus | null>(null)
const backendChoice = ref<MemoryBackendChoice>('auto')
const pgDsnInput = ref('')
const ndbUrlInput = ref('')
const ndbKbidInput = ref('')
const ndbKeyInput = ref('')
const ndbInternalInput = ref(false)

const runtimeSessions = ref<RuntimeSessionSummary[]>([])
const selectedSessionId = ref<string | null>(null)
const activeRuntimeSession = ref<RuntimeSessionSnapshot | null>(null)

const conversations = ref<HarnessConversation[]>([])
const selectedConvId = ref<string | null>(null)
const conversationEvents = ref<HarnessEvent[]>([])
const eventsNextPointer = ref<string | null>(null)
const eventsHasMore = ref(false)
const eventsLoadingMore = ref(false)

const memories = ref<HarnessMemory[]>([])
const newMemScope = ref('global')
const newMemText = ref('')
const memScopeFilter = ref('')
const memQueryFilter = ref('')

const auditEpisodes = ref<AuditTrajectory[]>([])
const auditOutcomeFilter = ref('')
const selectedEpisodeId = ref<string | null>(null)
const rewardInput = ref<number>(1.0)

const activeTrajectory = computed(
  () =>
    auditEpisodes.value.find((t) => t.episode.id === selectedEpisodeId.value) ??
    auditEpisodes.value[0] ??
    null,
)

async function refreshAll() {
  const agentId = configurationStore.activeAgentId
  if (!agentId) return
  loading.value = true
  banner.value = null
  try {
    const [memStat, sess, convs, mems, audits] = await Promise.all([
      getAgentMemoryStatus(agentId).catch(() => null),
      listRuntimeSessions(agentId).catch(() => []),
      listHarnessConversations(agentId).catch(() => []),
      listHarnessMemories(agentId, {
        scope: memScopeFilter.value.trim() || undefined,
        query: memQueryFilter.value.trim() || undefined,
      }).catch(() => []),
      listAuditEpisodes(agentId, {
        outcome_status: auditOutcomeFilter.value || undefined,
      }).catch(() => []),
    ])
    if (memStat) {
      applyMemoryStatus(memStat)
    }
    runtimeSessions.value = sess
    conversations.value = convs
    memories.value = mems
    auditEpisodes.value = audits

    if (sess.length > 0 && !selectedSessionId.value) {
      await selectRuntimeSession(sess[0].session_id)
    } else if (selectedSessionId.value) {
      await selectRuntimeSession(selectedSessionId.value)
    } else {
      activeRuntimeSession.value = null
    }
    if (convs.length > 0 && !selectedConvId.value) {
      await selectConversation(convs[0].id)
    } else if (selectedConvId.value) {
      await selectConversation(selectedConvId.value)
    }
    if (audits.length > 0 && !selectedEpisodeId.value) {
      selectedEpisodeId.value = audits[0].episode.id
    }
  } catch (e: unknown) {
    banner.value = { kind: 'err', text: e instanceof Error ? e.message : String(e) }
  } finally {
    loading.value = false
  }
}

async function selectRuntimeSession(sessionId: string) {
  selectedSessionId.value = sessionId
  if (!configurationStore.activeAgentId) return
  activeRuntimeSession.value = await getRuntimeSession(
    configurationStore.activeAgentId,
    sessionId,
  ).catch(() => null)
}

async function selectConversation(convId: string) {
  selectedConvId.value = convId
  eventsNextPointer.value = null
  eventsHasMore.value = false
  if (!configurationStore.activeAgentId) return
  const page = await listHarnessConversationEvents(
    configurationStore.activeAgentId,
    convId,
    { limit: 50 },
  ).catch(() => ({ items: [], next_pointer: null, has_more: false }))
  conversationEvents.value = page.items
  eventsNextPointer.value = page.next_pointer ?? null
  eventsHasMore.value = page.has_more
}

async function loadMoreConversationEvents() {
  if (
    !configurationStore.activeAgentId ||
    !selectedConvId.value ||
    !eventsNextPointer.value ||
    eventsLoadingMore.value
  ) {
    return
  }
  eventsLoadingMore.value = true
  try {
    const page = await listHarnessConversationEvents(
      configurationStore.activeAgentId,
      selectedConvId.value,
      { limit: 50, pointer: eventsNextPointer.value },
    )
    conversationEvents.value.push(...page.items)
    eventsNextPointer.value = page.next_pointer ?? null
    eventsHasMore.value = page.has_more
  } finally {
    eventsLoadingMore.value = false
  }
}

async function loadMemories() {
  if (!configurationStore.activeAgentId) return
  memories.value = await listHarnessMemories(configurationStore.activeAgentId, {
    scope: memScopeFilter.value.trim() || undefined,
    query: memQueryFilter.value.trim() || undefined,
  })
}

async function onAddMemory() {
  if (!configurationStore.activeAgentId || !newMemText.value.trim()) return
  try {
    await createHarnessMemory(configurationStore.activeAgentId, {
      scope: newMemScope.value.trim() || 'global',
      text: newMemText.value.trim(),
    })
    newMemText.value = ''
    await loadMemories()
    banner.value = { kind: 'ok', text: 'Memory saved.' }
  } catch (e: unknown) {
    banner.value = { kind: 'err', text: e instanceof Error ? e.message : String(e) }
  }
}

async function onDeleteMemory(memoryId: string, scope: string) {
  if (!configurationStore.activeAgentId) return
  try {
    await deleteHarnessMemory(configurationStore.activeAgentId, memoryId, scope)
    await loadMemories()
  } catch (e: unknown) {
    banner.value = { kind: 'err', text: e instanceof Error ? e.message : String(e) }
  }
}

async function loadAudit() {
  if (!configurationStore.activeAgentId) return
  auditEpisodes.value = await listAuditEpisodes(
    configurationStore.activeAgentId,
    { outcome_status: auditOutcomeFilter.value || undefined },
  )
}

async function onAttachReward(episodeId: string) {
  if (!configurationStore.activeAgentId) return
  try {
    const updated = await attachEpisodeReward(
      configurationStore.activeAgentId,
      episodeId,
      rewardInput.value,
    )
    const idx = auditEpisodes.value.findIndex((e) => e.episode.id === episodeId)
    if (idx !== -1) auditEpisodes.value[idx] = updated
    banner.value = { kind: 'ok', text: `Attached reward ${rewardInput.value} to episode.` }
  } catch (e: unknown) {
    banner.value = { kind: 'err', text: e instanceof Error ? e.message : String(e) }
  }
}

async function downloadRlJsonl() {
  if (!configurationStore.activeAgentId) return
  try {
    const jsonl = await exportRlTransitionsJsonl(
      configurationStore.activeAgentId,
    )
    const blob = new Blob([jsonl], { type: 'application/x-ndjson' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `rl-transitions-${configurationStore.activeAgentId}.jsonl`
    a.click()
    URL.revokeObjectURL(url)
  } catch (e: unknown) {
    banner.value = { kind: 'err', text: e instanceof Error ? e.message : String(e) }
  }
}

onMounted(() => {
  void refreshAll()
})

watch(
  () => [configurationStore.activeAgentId],
  () => {
    selectedSessionId.value = null
    selectedConvId.value = null
    selectedEpisodeId.value = null
    void refreshAll()
  },
)

function applyMemoryStatus(stat: MemoryBackendStatus) {
  memoryStatus.value = stat
  backendChoice.value = stat.backend
  pgDsnInput.value = ''
  ndbKeyInput.value = ''
  if (stat.nucliadb) {
    ndbUrlInput.value = stat.nucliadb.url
    ndbKbidInput.value = stat.nucliadb.kbid
    ndbInternalInput.value = stat.nucliadb.internal
  }
}

function formatBackendLabel(b: ActiveMemoryBackend): string {
  if (b === 'postgres') return 'PostgreSQL'
  if (b === 'nucliadb') return 'NucliaDB'
  if (b === 'in_memory') return 'In-Memory'
  return 'Disabled'
}

async function onSaveBackend() {
  const agentId = configurationStore.activeAgentId
  if (!agentId) return
  try {
    const payload = {
      backend: backendChoice.value,
      postgres:
        backendChoice.value === 'postgres' &&
        (pgDsnInput.value.trim() || memoryStatus.value?.postgres?.has_custom_dsn)
          ? { dsn: pgDsnInput.value.trim() || null }
          : null,
      nucliadb:
        backendChoice.value === 'nucliadb'
          ? {
              url: ndbUrlInput.value.trim(),
              kbid: ndbKbidInput.value.trim(),
              internal: ndbInternalInput.value,
              key: ndbKeyInput.value.trim() || null,
            }
          : memoryStatus.value?.nucliadb
            ? {
                url: memoryStatus.value.nucliadb.url,
                kbid: memoryStatus.value.nucliadb.kbid,
                internal: memoryStatus.value.nucliadb.internal,
                key: null,
              }
            : null,
    }
    const updated = await putAgentMemoryConfig(agentId, payload)
    applyMemoryStatus(updated)
    await refreshAll()
    banner.value = {
      kind: 'ok',
      text: `Saved memory backend (${formatBackendLabel(updated.active_backend)}).`,
    }
  } catch (e: unknown) {
    banner.value = { kind: 'err', text: e instanceof Error ? e.message : String(e) }
  }
}

function formatTs(iso: string): string {
  try {
    return new Date(iso).toLocaleString()
  } catch {
    return iso
  }
}
</script>

<style scoped>
.mem-page { display: flex; flex-direction: column; height: 100%; overflow: hidden; background: #11111d; }
.mem-header {
  display: flex; align-items: center; justify-content: space-between;
  padding: 12px 24px; background: #0e0e1a; border-bottom: 1px solid #1f1f34; gap: 12px;
}
.header-left, .header-right { display: flex; align-items: center; gap: 10px; }
.page-title { margin: 0; font-size: 17px; font-weight: 700; color: #ededf8; }
.select-sm {
  background: #17172a; border: 1px solid #2c2c48; color: #e4e4f4;
  border-radius: 6px; padding: 5px 9px; font-size: 12px;
}

.banner { display: flex; justify-content: space-between; padding: 8px 24px; font-size: 12px; }
.banner.ok { background: rgba(76, 175, 80, 0.14); color: #81c784; }
.banner.err { background: rgba(255, 85, 85, 0.14); color: #ff8a80; }
.banner-close { background: none; border: none; color: inherit; cursor: pointer; }

.mem-tabs {
  display: flex; gap: 4px; padding: 0 24px; background: #0e0e1a; border-bottom: 1px solid #1f1f34;
}
.mem-tab {
  background: none; border: none; border-bottom: 2px solid transparent;
  color: #8888a4; padding: 10px 14px; font-size: 13px; font-weight: 600; cursor: pointer;
}
.mem-tab.active { color: #fff; border-bottom-color: #7c5cfc; }

.split-view { flex: 1; display: flex; min-height: 0; overflow: hidden; }
.master-list {
  width: 330px; flex-shrink: 0; background: #0d0d18; border-right: 1px solid #202036;
  overflow-y: auto; padding: 12px; display: flex; flex-direction: column; gap: 8px;
}
.detail-pane {
  flex: 1; overflow-y: auto; padding: 18px 22px; display: flex; flex-direction: column; gap: 14px;
}
.scroll-pane { flex: 1; overflow-y: auto; padding: 20px 24px; display: flex; flex-direction: column; gap: 16px; }

.list-item {
  background: #141424; border: 1px solid #23233c; border-radius: 8px;
  padding: 10px 12px; cursor: pointer; display: flex; flex-direction: column; gap: 4px;
}
.list-item.active { border-color: #7c5cfc; background: #1b1836; }
.row-between { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.sub-line { font-size: 11px; color: #7e7e9c; }
.pill {
  font-size: 10.5px; font-weight: 700; padding: 2px 7px; border-radius: 99px;
  background: #22223a; color: #b8b8d4;
}
.pill.ok { background: rgba(76, 175, 80, 0.18); color: #81c784; }
.reward-tag { font-family: monospace; font-size: 11px; color: #f5a623; font-weight: 700; }
.ep-query { font-size: 12.5px; color: #e4e4f4; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

.card {
  background: #161626; border: 1px solid #24243e; border-radius: 9px;
  padding: 14px 16px; display: flex; flex-direction: column; gap: 8px; font-size: 13px;
}
.card h3 { margin: 0; font-size: 14.5px; color: #ededf8; }
.qa-item { border-top: 1px solid #22223a; padding-top: 8px; display: flex; flex-direction: column; gap: 4px; font-size: 12.5px; }
.code-box {
  margin: 0; padding: 8px 10px; background: #0c0c16; border-radius: 6px;
  font-family: 'SF Mono', Menlo, monospace; font-size: 11.5px; color: #c4c4e0;
  white-space: pre-wrap; word-break: break-word; max-height: 260px; overflow-y: auto;
}
.ev-type { color: #64b5f6; font-weight: 700; }
.event-list { display: flex; flex-direction: column; gap: 10px; }

.mem-form-row, .filter-row, .audit-toolbar, .reward-controls {
  display: flex; gap: 8px; align-items: center;
}
.scope-input { width: 190px; }
.flex-1 { flex: 1; }
.reward-input { width: 90px; }
.input {
  background: #10101c; border: 1px solid #2b2b46; border-radius: 6px;
  padding: 7px 10px; color: #ededf8; font-size: 12.5px; outline: none;
}
.input-sm { padding: 5px 8px; font-size: 12px; }
.mem-row {
  display: flex; align-items: flex-start; justify-content: space-between; gap: 10px;
  border-top: 1px solid #22223a; padding-top: 10px;
}
.mem-row-main { display: flex; flex-direction: column; gap: 4px; flex: 1; }
.mem-text { font-size: 13px; color: #e4e4f4; white-space: pre-wrap; }
.del-btn { background: none; border: none; color: #777; cursor: pointer; font-size: 14px; }
.del-btn:hover { color: #ff6666; }

.guidance-quote {
  border-left: 2px solid #f5a623; padding-left: 8px; font-size: 12px; color: #e0c99a;
}
.err-line { color: #ff8a80; font-size: 12px; }
.empty-inline { font-size: 12.5px; color: #70708e; font-style: italic; padding: 12px 0; }

.btn-primary {
  background: #7c5cfc; color: #fff; border: none; border-radius: 7px;
  padding: 7px 14px; font-size: 12.5px; font-weight: 600; cursor: pointer; white-space: nowrap;
}
.btn-primary:disabled { opacity: 0.45; cursor: not-allowed; }
.btn-secondary {
  background: #19192c; color: #cfcfe6; border: 1px solid #2e2e4a;
  border-radius: 7px; padding: 6px 12px; font-size: 12px; font-weight: 600; cursor: pointer; white-space: nowrap;
}
</style>
