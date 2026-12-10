<template>
  <div class="proc-page">
    <!-- Header -->
    <header class="proc-header">
      <div class="header-left">
        <h1 class="page-title">Procedural Graph & RL Studio</h1>
        <select
          class="select-sm"
          :value="configurationStore.activeAgentId"
          @change="onAgentChange(($event.target as HTMLSelectElement).value)"
        >
          <option v-for="id in configurationStore.agentIds" :key="id" :value="id">{{ id }}</option>
        </select>
        <select
          class="select-sm"
          v-if="!configurationStore.activeAgent?.flatConfig"
          :value="configurationStore.activeConfigurationId"
          @change="onConfigurationChange(($event.target as HTMLSelectElement).value)"
        >
          <option v-for="id in configurationStore.configurationIds" :key="id" :value="id">{{ id }}</option>
        </select>
        <span v-if="binding?.active_version" class="ver-badge">
          Active v{{ binding.active_version.version_number }} · {{ binding.active_version.fingerprint.slice(0, 8) }}
        </span>
        <span v-else class="ver-badge muted">No active graph</span>
      </div>

      <div class="header-right">
        <button class="btn-secondary" :disabled="loading" @click="reloadAll">↻ Refresh</button>
        <button class="btn-secondary" :disabled="saving" @click="initSkeleton">
          Initialize Skeleton
        </button>
        <button class="btn-primary" :disabled="saving || draftGraph.nodes.length === 0" @click="saveGraphVersion(true)">
          {{ saving ? 'Saving…' : 'Save & Promote Version' }}
        </button>
      </div>
    </header>

    <div v-if="banner" class="banner" :class="banner.kind">
      <span>{{ banner.text }}</span>
      <button class="banner-close" @click="banner = null">✕</button>
    </div>

    <!-- Workspace Tabs -->
    <nav class="proc-tabs">
      <button class="proc-tab" :class="{ active: tab === 'editor' }" @click="tab = 'editor'">
        Graph Canvas & Editor ({{ draftGraph.nodes.length }} nodes, {{ draftGraph.edges.length }} edges)
      </button>
      <button class="proc-tab" :class="{ active: tab === 'versions' }" @click="tab = 'versions'">
        Version Lineage & Diff ({{ versions.length }})
      </button>
      <button class="proc-tab" :class="{ active: tab === 'settings' }" @click="tab = 'settings'">
        Guidance & Evolution Settings
      </button>
      <button class="proc-tab" :class="{ active: tab === 'analytics' }" @click="tab = 'analytics'">
        Bandit Policy & Edge Metrics
      </button>
    </nav>

    <!-- TAB 1: GRAPH CANVAS & EDITOR -->
    <div v-if="tab === 'editor'" class="editor-split">
      <!-- Vue Flow Canvas -->
      <div class="flow-container">
        <div v-if="draftGraph.nodes.length === 0" class="empty-canvas">
          <p>No procedural graph configured for <code>{{ configurationStore.activeAgent?.flatConfig ? configurationStore.activeAgentId : configurationStore.activeConfigurationId }}</code>.</p>
          <p class="desc">Initialize a skeleton graph (`Start` → `Answer`) or add nodes manually.</p>
          <button class="btn-primary" @click="initSkeleton">Initialize Skeleton Graph</button>
        </div>

        <VueFlow
          v-else
          :nodes="flowNodes"
          :edges="flowEdges"
          fit-view-on-init
          class="proc-flow"
          @node-click="onFlowNodeClick"
          @edge-click="onFlowEdgeClick"
        >
          <Background pattern-color="#23233a" :gap="20" />
          <Controls />
          <MiniMap />
        </VueFlow>
      </div>

      <!-- Right Inspector: Nodes, Edges & Raw JSON -->
      <aside class="graph-inspector">
        <div class="insp-toolbar">
          <button class="mini-btn" @click="addNode">+ Node</button>
          <button class="mini-btn" :disabled="draftGraph.nodes.length < 2" @click="addEdge">+ Edge</button>
          <select v-model="draftGraph.cycle_policy" class="select-xs">
            <option value="allow">Cycles: allow</option>
            <option value="reject">Cycles: reject (DAG)</option>
          </select>
          <button class="mini-btn" @click="saveGraphVersion(false)">Save Draft</button>
        </div>

        <div class="field comment-row">
          <input
            v-model="versionComment"
            class="input"
            placeholder="Version comment (optional)…"
          />
        </div>

        <div class="insp-scroll">
          <h4 class="insp-heading">Nodes ({{ draftGraph.nodes.length }})</h4>
          <div
            v-for="(node, nIdx) in draftGraph.nodes"
            :key="nIdx"
            class="insp-card"
            :class="{ selected: selectedNodeIdx === nIdx }"
            @click="selectedNodeIdx = nIdx"
          >
            <div class="row-between">
              <input
                v-model="node.id"
                class="input input-sm"
                :disabled="node.id === 'Start'"
                placeholder="Node ID"
              />
              <select v-model="node.type" class="select-xs" :disabled="node.id === 'Start'">
                <option value="STATUS">STATUS</option>
                <option value="ACTION">ACTION</option>
                <option value="REASONING">REASONING</option>
              </select>
              <button
                v-if="node.id !== 'Start'"
                class="del-btn"
                title="Remove node"
                @click.stop="removeNode(nIdx)"
              >
                ✕
              </button>
            </div>
            <div v-if="node.type === 'ACTION'" class="field">
              <input
                v-model="node.procedure_name"
                class="input input-sm mono"
                placeholder="Tool name (e.g. kb__ask)"
              />
            </div>
            <input
              v-model="node.description"
              class="input input-sm"
              placeholder="Node description…"
            />
          </div>

          <h4 class="insp-heading">Edges ({{ draftGraph.edges.length }})</h4>
          <div
            v-for="(edge, eIdx) in draftGraph.edges"
            :key="eIdx"
            class="insp-card"
            :class="{ selected: selectedEdgeIdx === eIdx }"
            @click="selectedEdgeIdx = eIdx"
          >
            <div class="edge-endpoints">
              <select v-model="edge.source" class="select-xs">
                <option v-for="n in draftGraph.nodes" :key="n.id" :value="n.id">{{ n.id }}</option>
              </select>
              <span>→</span>
              <select v-model="edge.target" class="select-xs">
                <option v-for="n in draftGraph.nodes" :key="n.id" :value="n.id">{{ n.id }}</option>
              </select>
              <select v-model="edge.relation" class="select-xs">
                <option value="LEADS_TO">LEADS_TO</option>
                <option value="TRIGGERS">TRIGGERS</option>
                <option value="PROVIDES_INPUT_FOR">PROVIDES_INPUT_FOR</option>
                <option value="CONVERGES_TO">CONVERGES_TO</option>
              </select>
              <button class="del-btn" @click.stop="removeEdge(eIdx)">✕</button>
            </div>
            <input
              v-model="edge.condition"
              class="input input-sm"
              placeholder="Condition (when to traverse)…"
            />
            <textarea
              v-model="edge.guidance"
              class="input input-sm"
              rows="2"
              placeholder="Guidance injected into LLM (required)…"
            />
            <input
              v-model="edge.pitfalls"
              class="input input-sm"
              placeholder="Pitfalls to avoid (optional)…"
            />
          </div>
        </div>
      </aside>
    </div>

    <!-- TAB 2: VERSION LINEAGE & DIFF -->
    <div v-else-if="tab === 'versions'" class="scroll-pane">
      <div v-if="versions.length === 0" class="empty-inline">
        No procedural graph versions recorded yet.
      </div>
      <table v-else class="data-table">
        <thead>
          <tr>
            <th>Ver</th>
            <th>Status</th>
            <th>Source</th>
            <th>Fingerprint</th>
            <th>Nodes / Edges</th>
            <th>Comment</th>
            <th>Created</th>
            <th>Actions</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="ver in versions" :key="ver.id">
            <td><strong>v{{ ver.version_number }}</strong></td>
            <td><span class="status-pill" :class="`st-${ver.status}`">{{ ver.status }}</span></td>
            <td><code>{{ ver.source }}</code></td>
            <td><code>{{ ver.fingerprint.slice(0, 10) }}</code></td>
            <td>{{ ver.graph.nodes.length }} / {{ ver.graph.edges.length }}</td>
            <td>{{ ver.comment || '—' }}</td>
            <td>{{ formatTs(ver.created_at) }}</td>
            <td class="actions-cell">
              <button class="mini-btn" @click="loadVersionIntoEditor(ver)">Load</button>
              <button
                v-if="ver.parent_version_id"
                class="mini-btn"
                @click="showVersionDiff(ver)"
              >
                Diff
              </button>
              <button
                v-if="ver.status !== 'active'"
                class="mini-btn"
                @click="onPromote(ver.id)"
              >
                Promote
              </button>
              <button
                v-if="ver.status !== 'active'"
                class="mini-btn"
                @click="onRollback(ver.id)"
              >
                Rollback
              </button>
            </td>
          </tr>
        </tbody>
      </table>

      <div v-if="activeDiff" class="diff-box">
        <div class="row-between">
          <h4>Diff ({{ activeDiff.from_fingerprint.slice(0, 8) }} → {{ activeDiff.to_fingerprint.slice(0, 8) }})</h4>
          <button class="mini-btn" @click="activeDiff = null">Close Diff</button>
        </div>
        <div class="diff-grid">
          <div><strong>Added Nodes:</strong> {{ activeDiff.added_nodes.map((n) => n.id).join(', ') || 'none' }}</div>
          <div><strong>Removed Nodes:</strong> {{ activeDiff.removed_nodes.map((n) => n.id).join(', ') || 'none' }}</div>
          <div><strong>Updated Nodes:</strong> {{ activeDiff.updated_nodes.map((n) => n.id).join(', ') || 'none' }}</div>
          <div><strong>Added Edges:</strong> {{ activeDiff.added_edges.length }}</div>
          <div><strong>Removed Edges:</strong> {{ activeDiff.removed_edges.length }}</div>
          <div><strong>Updated Edges:</strong> {{ activeDiff.updated_edges.length }}</div>
        </div>
      </div>
    </div>

    <!-- TAB 3: GUIDANCE & EVOLUTION SETTINGS -->
    <div v-else-if="tab === 'settings'" class="scroll-pane">
      <div class="settings-grid">
        <section class="card">
          <h3>Runtime Guidance Settings</h3>
          <div class="grid-2">
            <div class="field">
              <label class="label">Neighborhood Hops</label>
              <input v-model.number="guidanceSettings.hops" type="number" min="0" max="10" class="input" />
            </div>
            <div class="field">
              <label class="label">Recent Trajectory Window</label>
              <input v-model.number="guidanceSettings.window" type="number" min="1" max="100" class="input" />
            </div>
            <div class="field">
              <label class="label">Guidance Model Override</label>
              <input v-model="guidanceSettings.model" class="input" placeholder="(use agent model)" />
            </div>
            <div class="field">
              <label class="label">Timeout (seconds)</label>
              <input v-model.number="guidanceSettings.timeout_seconds" type="number" step="1" class="input" />
            </div>
            <div class="field">
              <label class="label">Failure Policy</label>
              <select v-model="guidanceSettings.failure_policy" class="input">
                <option value="unguided">unguided (continue safely)</option>
                <option value="raise">raise (fail turn)</option>
              </select>
            </div>
            <div class="field check-align">
              <label class="inline-check">
                <input v-model="guidanceSettings.single_action" type="checkbox" />
                <span>Enforce single tool action per guided step</span>
              </label>
            </div>
          </div>
        </section>

        <section class="card">
          <h3>Offline Self-Evolution & RL Settings</h3>
          <div class="grid-2">
            <div class="field">
              <label class="label">Evolution Rounds</label>
              <input v-model.number="evolutionSettings.rounds" type="number" class="input" />
            </div>
            <div class="field">
              <label class="label">Batch Size</label>
              <input v-model.number="evolutionSettings.batch_size" type="number" class="input" />
            </div>
            <div class="field">
              <label class="label">Validation Split Ratio</label>
              <input v-model.number="evolutionSettings.validation_split_ratio" type="number" step="0.05" class="input" />
            </div>
            <div class="field check-align">
              <label class="inline-check">
                <input v-model="evolutionSettings.auto_promote" type="checkbox" />
                <span>Auto-promote winning evolved candidate</span>
              </label>
            </div>
          </div>
        </section>
      </div>
      <div>
        <button class="btn-primary" @click="saveSettings">Save Runtime & Evolution Settings</button>
      </div>
    </div>

    <!-- TAB 4: BANDIT POLICY & EMPIRICAL EDGE METRICS -->
    <div v-else-if="tab === 'analytics'" class="scroll-pane">
      <section class="card">
        <h3>Empirical Edge Metrics (from Audited Trajectories)</h3>
        <div v-if="edgeMetrics.length === 0" class="empty-inline">
          No edge traversals recorded yet. Run queries in the Playground with an active Procedural Graph.
        </div>
        <table v-else class="data-table">
          <thead>
            <tr>
              <th>Edge</th>
              <th>Relation</th>
              <th>Traversals</th>
              <th>Mean Step Reward</th>
              <th>Return-to-Go</th>
              <th>Failure Rate</th>
              <th>Mean Tokens</th>
              <th>Mean Latency</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(m, i) in edgeMetrics" :key="i">
              <td><code>{{ m.source }} → {{ m.target }}</code></td>
              <td>{{ m.relation }}</td>
              <td>{{ m.traversals }}</td>
              <td>{{ m.mean_step_reward.toFixed(3) }}</td>
              <td>{{ m.mean_return_to_go.toFixed(3) }}</td>
              <td>{{ (m.failure_rate * 100).toFixed(1) }}%</td>
              <td>{{ m.mean_tokens.toFixed(0) }}</td>
              <td>{{ m.mean_latency_ms.toFixed(0) }} ms</td>
            </tr>
          </tbody>
        </table>
      </section>

      <section class="card">
        <h3>Selective Guidance Contextual Bandit Policy per Node</h3>
        <div v-if="guidancePolicies.length === 0" class="empty-inline">
          Not enough guided vs unguided episode samples yet to estimate bandit utility gains.
        </div>
        <table v-else class="data-table">
          <thead>
            <tr>
              <th>Node</th>
              <th>Recommendation</th>
              <th>Guided Samples</th>
              <th>Unguided Samples</th>
              <th>Guided Utility</th>
              <th>Unguided Utility</th>
              <th>Utility Gain</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="p in guidancePolicies" :key="p.node_id">
              <td><code>{{ p.node_id }}</code></td>
              <td>
                <span class="status-pill" :class="p.recommended_guided ? 'st-active' : 'st-draft'">
                  {{ p.recommended_guided ? 'Guide LLM' : 'Skip Guidance' }}
                </span>
              </td>
              <td>{{ p.guided_samples }}</td>
              <td>{{ p.unguided_samples }}</td>
              <td>{{ p.guided_mean_utility.toFixed(3) }}</td>
              <td>{{ p.unguided_mean_utility.toFixed(3) }}</td>
              <td>{{ p.utility_gain >= 0 ? '+' : '' }}{{ p.utility_gain.toFixed(3) }}</td>
            </tr>
          </tbody>
        </table>
      </section>

      <section v-if="evolutionRuns.length > 0" class="card">
        <h3>Evolution Runs</h3>
        <table class="data-table">
          <thead>
            <tr>
              <th>Mode</th>
              <th>Status</th>
              <th>Rounds</th>
              <th>Accepted / Rejected</th>
              <th>Baseline → Final</th>
              <th>Started</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="r in evolutionRuns" :key="r.id">
              <td><code>{{ r.mode }}</code></td>
              <td>{{ r.status }}</td>
              <td>{{ r.rounds_completed }}</td>
              <td>{{ r.accepted_count }} / {{ r.rejected_count }}</td>
              <td>{{ r.baseline_score ?? '—' }} → {{ r.final_score ?? '—' }}</td>
              <td>{{ formatTs(r.started_at) }}</td>
            </tr>
          </tbody>
        </table>
      </section>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, reactive, ref, watch } from 'vue'
import { VueFlow } from '@vue-flow/core'
import { Background } from '@vue-flow/background'
import { Controls } from '@vue-flow/controls'
import { MiniMap } from '@vue-flow/minimap'
import type { Edge as FlowEdge, Node as FlowNode } from '@vue-flow/core'
import '@vue-flow/core/dist/style.css'
import '@vue-flow/core/dist/theme-default.css'
import '@vue-flow/controls/dist/style.css'
import '@vue-flow/minimap/dist/style.css'

import {
  diffProceduralVersion,
  getEdgeMetrics,
  getGuidancePolicy,
  getProceduralBinding,
  listEvolutionRuns,
  listProceduralVersions,
  patchProceduralSettings,
  promoteProceduralVersion,
  putProceduralGraph,
  rollbackProceduralVersion,
} from '@/api/v2'
import { useConfigurationStore } from '@/stores/configuration'
import type {
  EdgeEmpiricalMetrics,
  EvolutionSettings,
  GraphVersionDiff,
  GuidanceRuntimeSettings,
  NodeGuidancePolicy,
  ProceduralEvolutionRun,
  ProceduralGraph,
  ProceduralGraphBinding,
  ProceduralGraphVersion,
} from '@/types/arag'

const configurationStore = useConfigurationStore()

const tab = ref<'editor' | 'versions' | 'settings' | 'analytics'>('editor')
const loading = ref(false)
const saving = ref(false)
const banner = ref<{ kind: 'ok' | 'err'; text: string } | null>(null)

const binding = ref<ProceduralGraphBinding | null>(null)
const versions = ref<ProceduralGraphVersion[]>([])
const activeDiff = ref<GraphVersionDiff | null>(null)
const edgeMetrics = ref<EdgeEmpiricalMetrics[]>([])
const guidancePolicies = ref<NodeGuidancePolicy[]>([])
const evolutionRuns = ref<ProceduralEvolutionRun[]>([])

const selectedNodeIdx = ref<number | null>(null)
const selectedEdgeIdx = ref<number | null>(null)
const versionComment = ref('')

const draftGraph = reactive<ProceduralGraph>({
  schema_version: 1,
  nodes: [],
  edges: [],
  cycle_policy: 'allow',
})

const guidanceSettings = reactive<GuidanceRuntimeSettings>({
  hops: 2,
  window: 3,
  model: null,
  timeout_seconds: 30,
  failure_policy: 'unguided',
  single_action: false,
  max_guidance_chars: 8000,
  max_observation_chars: 8000,
  max_graph_chars: 100000,
})

const evolutionSettings = reactive<EvolutionSettings>({
  rounds: 5,
  batch_size: 4,
  max_context_chars: 16000,
  rejection_memory_limit: 10,
  max_rejection_chars: 16000,
  auto_promote: false,
  validation_split_ratio: 0.25,
})

function applyGraphToDraft(g: ProceduralGraph) {
  draftGraph.cycle_policy = g.cycle_policy
  draftGraph.nodes = JSON.parse(JSON.stringify(g.nodes))
  draftGraph.edges = JSON.parse(JSON.stringify(g.edges))
}

async function reloadAll() {
  const agentId = configurationStore.activeAgentId
  const wfId = configurationStore.activeConfigurationId
  if (!agentId || !wfId) return
  loading.value = true
  banner.value = null
  try {
    const [b, vers, em, gp, runs] = await Promise.all([
      getProceduralBinding(agentId, wfId).catch(() => null),
      listProceduralVersions(agentId, wfId).catch(() => []),
      getEdgeMetrics(agentId, wfId).catch(() => []),
      getGuidancePolicy(agentId, wfId).catch(() => []),
      listEvolutionRuns(agentId, wfId).catch(() => []),
    ])
    binding.value = b
    versions.value = vers
    edgeMetrics.value = em
    guidancePolicies.value = gp
    evolutionRuns.value = runs

    if (b?.guidance_settings) Object.assign(guidanceSettings, b.guidance_settings)
    if (b?.evolution_settings) Object.assign(evolutionSettings, b.evolution_settings)
    if (b?.active_version?.graph) {
      applyGraphToDraft(b.active_version.graph)
    } else if (vers.length > 0) {
      applyGraphToDraft(vers[0].graph)
    } else {
      draftGraph.nodes = []
      draftGraph.edges = []
    }
  } catch (e: unknown) {
    banner.value = { kind: 'err', text: e instanceof Error ? e.message : String(e) }
  } finally {
    loading.value = false
  }
}

onMounted(() => {
  void reloadAll()
})

watch(
  () => [configurationStore.activeAgentId, configurationStore.activeConfigurationId],
  () => {
    void reloadAll()
  },
)

function onAgentChange(id: string) {
  configurationStore.setActiveAgent(id)
}

function onConfigurationChange(id: string) {
  configurationStore.setActiveConfiguration(id)
}

// ── Automatic Layered Layout for VueFlow ──────────────────────────────────

const NODE_COLORS: Record<string, { bg: string; border: string }> = {
  STATUS: { bg: '#0f2922', border: '#26a69a' },
  ACTION: { bg: '#1a1838', border: '#7c5cfc' },
  REASONING: { bg: '#2b2112', border: '#f5a623' },
}

const flowNodes = computed<FlowNode[]>(() => {
  const depth = new Map<string, number>()
  depth.set('Start', 0)
  for (let pass = 0; pass < draftGraph.nodes.length; pass++) {
    for (const e of draftGraph.edges) {
      const d = depth.get(e.source)
      if (d !== undefined && !depth.has(e.target)) {
        depth.set(e.target, d + 1)
      }
    }
  }
  const byLayer = new Map<number, string[]>()
  draftGraph.nodes.forEach((n) => {
    const d = depth.get(n.id) ?? 1
    const arr = byLayer.get(d) ?? []
    arr.push(n.id)
    byLayer.set(d, arr)
  })

  return draftGraph.nodes.map((node) => {
    const d = depth.get(node.id) ?? 1
    const layer = byLayer.get(d) ?? [node.id]
    const row = layer.indexOf(node.id)
    const palette = NODE_COLORS[node.type] ?? NODE_COLORS.ACTION
    const bindingLabel =
      node.type === 'ACTION' && node.procedure_name ? `\n[${node.procedure_name}]` : ''
    return {
      id: node.id,
      position: { x: 80 + d * 260, y: 80 + row * 120 },
      label: `${node.id} (${node.type})${bindingLabel}`,
      style: {
        background: palette.bg,
        border: `2px solid ${palette.border}`,
        color: '#f0f0fa',
        borderRadius: '10px',
        padding: '10px 14px',
        fontSize: '12px',
        fontWeight: 600,
        whiteSpace: 'pre-line',
        width: '200px',
      },
    }
  })
})

const flowEdges = computed<FlowEdge[]>(() => {
  const metricByKey = new Map<string, EdgeEmpiricalMetrics>()
  for (const m of edgeMetrics.value) {
    metricByKey.set(`${m.source}::${m.target}::${m.relation}`, m)
  }
  return draftGraph.edges.map((edge, idx) => {
    const m = metricByKey.get(`${edge.source}::${edge.target}::${edge.relation}`)
    const statSuffix = m ? ` · n=${m.traversals} r=${m.mean_step_reward.toFixed(2)}` : ''
    return {
      id: `e-${idx}-${edge.source}-${edge.target}`,
      source: edge.source,
      target: edge.target,
      label: `${edge.relation}${edge.condition ? `: ${edge.condition}` : ''}${statSuffix}`,
      animated: edge.relation === 'TRIGGERS',
      style: { stroke: m && m.failure_rate > 0.3 ? '#ff5555' : '#6e6ea8', strokeWidth: 2 },
      labelStyle: { fill: '#bdbdd8', fontSize: 10 },
      labelBgStyle: { fill: '#121222', fillOpacity: 0.85 },
    }
  })
})

function onFlowNodeClick(ev: { node: FlowNode }) {
  const idx = draftGraph.nodes.findIndex((n) => n.id === ev.node.id)
  if (idx !== -1) selectedNodeIdx.value = idx
}

function onFlowEdgeClick(ev: { edge: FlowEdge }) {
  const idx = draftGraph.edges.findIndex(
    (e, i) => `e-${i}-${e.source}-${e.target}` === ev.edge.id,
  )
  if (idx !== -1) selectedEdgeIdx.value = idx
}

// ── Graph Mutations ───────────────────────────────────────────────────────

function addNode() {
  const nextIdx = draftGraph.nodes.length + 1
  draftGraph.nodes.push({
    id: `Step_${nextIdx}`,
    type: 'ACTION',
    description: '',
    procedure_name: null,
  })
}

function removeNode(idx: number) {
  const removed = draftGraph.nodes[idx]
  if (!removed || removed.id === 'Start') return
  draftGraph.nodes.splice(idx, 1)
  draftGraph.edges = draftGraph.edges.filter(
    (e) => e.source !== removed.id && e.target !== removed.id,
  )
}

function addEdge() {
  if (draftGraph.nodes.length < 2) return
  draftGraph.edges.push({
    source: draftGraph.nodes[0].id,
    target: draftGraph.nodes[draftGraph.nodes.length - 1].id,
    relation: 'LEADS_TO',
    condition: null,
    guidance: 'Proceed to the target step when ready.',
    pitfalls: '',
  })
}

function removeEdge(idx: number) {
  draftGraph.edges.splice(idx, 1)
}

async function initSkeleton() {
  if (!configurationStore.activeAgentId) return
  saving.value = true
  banner.value = null
  try {
    await putProceduralGraph(
      configurationStore.activeAgentId,
      configurationStore.activeConfigurationId,
      { skeleton: true, promote: true, comment: 'Initialized skeleton from Studio' },
    )
    await reloadAll()
    banner.value = { kind: 'ok', text: 'Skeleton procedural graph created and activated.' }
  } catch (e: unknown) {
    banner.value = { kind: 'err', text: e instanceof Error ? e.message : String(e) }
  } finally {
    saving.value = false
  }
}

async function saveGraphVersion(promote: boolean) {
  if (!configurationStore.activeAgentId) return
  saving.value = true
  banner.value = null
  try {
    const cleanGraph: ProceduralGraph = {
      schema_version: 1,
      cycle_policy: draftGraph.cycle_policy,
      nodes: draftGraph.nodes.map((n) => ({
        id: n.id.trim(),
        type: n.type,
        description: n.description ?? '',
        procedure_name:
          n.type === 'ACTION' && n.procedure_name?.trim()
            ? n.procedure_name.trim()
            : null,
      })),
      edges: draftGraph.edges.map((e) => ({
        source: e.source,
        target: e.target,
        relation: e.relation,
        condition: e.condition?.trim() || null,
        guidance: e.guidance.trim() || 'Follow edge transition.',
        pitfalls: e.pitfalls ?? '',
      })),
    }
    const ver = await putProceduralGraph(
      configurationStore.activeAgentId,
      configurationStore.activeConfigurationId,
      {
        graph: cleanGraph,
        promote,
        comment: versionComment.value.trim() || null,
      },
    )
    versionComment.value = ''
    await reloadAll()
    banner.value = {
      kind: 'ok',
      text: `Saved procedural graph v${ver.version_number} (${ver.status}).`,
    }
  } catch (e: unknown) {
    banner.value = { kind: 'err', text: e instanceof Error ? e.message : String(e) }
  } finally {
    saving.value = false
  }
}

function loadVersionIntoEditor(ver: ProceduralGraphVersion) {
  applyGraphToDraft(ver.graph)
  tab.value = 'editor'
  banner.value = {
    kind: 'ok',
    text: `Loaded v${ver.version_number} into editor.`,
  }
}

async function showVersionDiff(ver: ProceduralGraphVersion) {
  try {
    activeDiff.value = await diffProceduralVersion(
      configurationStore.activeAgentId,
      configurationStore.activeConfigurationId,
      ver.id,
    )
  } catch (e: unknown) {
    banner.value = { kind: 'err', text: e instanceof Error ? e.message : String(e) }
  }
}

async function onPromote(versionId: string) {
  try {
    await promoteProceduralVersion(
      configurationStore.activeAgentId,
      configurationStore.activeConfigurationId,
      versionId,
    )
    await reloadAll()
    banner.value = { kind: 'ok', text: 'Promoted version to active.' }
  } catch (e: unknown) {
    banner.value = { kind: 'err', text: e instanceof Error ? e.message : String(e) }
  }
}

async function onRollback(versionId: string) {
  try {
    await rollbackProceduralVersion(
      configurationStore.activeAgentId,
      configurationStore.activeConfigurationId,
      versionId,
      'Rollback from Studio',
    )
    await reloadAll()
    banner.value = { kind: 'ok', text: 'Rolled back procedural graph.' }
  } catch (e: unknown) {
    banner.value = { kind: 'err', text: e instanceof Error ? e.message : String(e) }
  }
}

async function saveSettings() {
  try {
    const cleanGuidance: GuidanceRuntimeSettings = {
      ...guidanceSettings,
      model: guidanceSettings.model?.trim() || null,
    }
    await patchProceduralSettings(
      configurationStore.activeAgentId,
      configurationStore.activeConfigurationId,
      {
        guidance_settings: cleanGuidance,
        evolution_settings: evolutionSettings,
      },
    )
    banner.value = { kind: 'ok', text: 'Procedural guidance & evolution settings saved.' }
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
.proc-page {
  display: flex; flex-direction: column; height: 100%; overflow: hidden; background: #11111d;
}
.proc-header {
  display: flex; align-items: center; justify-content: space-between;
  padding: 12px 24px; background: #0e0e1a; border-bottom: 1px solid #1f1f34; gap: 12px;
}
.header-left, .header-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.page-title { margin: 0; font-size: 17px; font-weight: 700; color: #ededf8; }
.select-sm, .select-xs {
  background: #17172a; border: 1px solid #2d2d48; color: #e4e4f4;
  border-radius: 6px; padding: 5px 9px; font-size: 12px;
}
.select-xs { padding: 3px 6px; font-size: 11px; }
.ver-badge {
  font-family: 'SF Mono', Menlo, monospace; font-size: 11px;
  background: rgba(38, 166, 154, 0.16); color: #80cbc4; padding: 3px 8px; border-radius: 99px;
}
.ver-badge.muted { background: #1d1d30; color: #787896; }

.banner {
  display: flex; justify-content: space-between; padding: 8px 24px; font-size: 12px;
}
.banner.ok { background: rgba(76, 175, 80, 0.14); color: #81c784; }
.banner.err { background: rgba(255, 85, 85, 0.14); color: #ff8a80; }
.banner-close { background: none; border: none; color: inherit; cursor: pointer; }

.proc-tabs {
  display: flex; gap: 4px; padding: 0 24px; background: #0e0e1a; border-bottom: 1px solid #1f1f34;
}
.proc-tab {
  background: none; border: none; border-bottom: 2px solid transparent;
  color: #8888a4; padding: 10px 14px; font-size: 13px; font-weight: 600; cursor: pointer;
}
.proc-tab.active { color: #fff; border-bottom-color: #7c5cfc; }

.editor-split { flex: 1; display: flex; min-height: 0; overflow: hidden; }
.flow-container { flex: 1; position: relative; background: #0c0c16; }
.proc-flow { width: 100%; height: 100%; }
.empty-canvas {
  height: 100%; display: flex; flex-direction: column; align-items: center;
  justify-content: center; gap: 10px; color: #7c7c98;
}
.desc { font-size: 12px; color: #6e6e8a; }

.graph-inspector {
  width: 400px; flex-shrink: 0; background: #141424; border-left: 1px solid #222238;
  display: flex; flex-direction: column; overflow: hidden;
}
.insp-toolbar {
  display: flex; gap: 6px; align-items: center; padding: 10px 12px;
  border-bottom: 1px solid #222238; flex-wrap: wrap;
}
.comment-row { padding: 8px 12px; border-bottom: 1px solid #222238; }
.insp-scroll { flex: 1; overflow-y: auto; padding: 12px; display: flex; flex-direction: column; gap: 8px; }
.insp-heading {
  margin: 6px 0 2px; font-size: 11px; text-transform: uppercase;
  letter-spacing: 0.05em; color: #8484a4;
}
.insp-card {
  background: #0f0f1c; border: 1px solid #24243c; border-radius: 8px;
  padding: 8px; display: flex; flex-direction: column; gap: 6px;
}
.insp-card.selected { border-color: #7c5cfc; }
.row-between { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
.edge-endpoints { display: flex; align-items: center; gap: 4px; flex-wrap: wrap; font-size: 12px; color: #888; }
.del-btn { background: none; border: none; color: #777; cursor: pointer; margin-left: auto; }
.del-btn:hover { color: #ff6666; }

.scroll-pane { flex: 1; overflow-y: auto; padding: 20px 24px; display: flex; flex-direction: column; gap: 18px; }
.settings-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
.card {
  background: #161626; border: 1px solid #24243c; border-radius: 10px;
  padding: 18px; display: flex; flex-direction: column; gap: 12px;
}
.card h3 { margin: 0; font-size: 15px; color: #ededf8; }
.grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.field { display: flex; flex-direction: column; gap: 4px; }
.label { font-size: 12px; font-weight: 600; color: #c0c0d8; }
.check-align { justify-content: flex-end; }
.inline-check { display: inline-flex; align-items: center; gap: 8px; font-size: 12px; color: #cfcfe4; }
.input {
  background: #10101c; border: 1px solid #2b2b46; border-radius: 6px;
  padding: 6px 9px; color: #ededf8; font-size: 12.5px; width: 100%; outline: none;
}
.input-sm { padding: 5px 7px; font-size: 12px; }
.mono { font-family: 'SF Mono', Menlo, monospace; }

.data-table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
.data-table th {
  text-align: left; padding: 9px 12px; background: #0e0e1a; color: #7c7c9a;
  font-size: 11px; text-transform: uppercase; border-bottom: 1px solid #24243c;
}
.data-table td { padding: 9px 12px; border-bottom: 1px solid #1d1d32; color: #d4d4e8; }
.actions-cell { display: flex; gap: 6px; }
.status-pill { font-size: 10px; font-weight: 700; padding: 2px 7px; border-radius: 99px; text-transform: uppercase; }
.st-active { background: rgba(76, 175, 80, 0.2); color: #81c784; }
.st-draft, .st-candidate { background: rgba(33, 150, 243, 0.18); color: #64b5f6; }
.st-rejected, .st-archived { background: rgba(158, 158, 158, 0.16); color: #9e9e9e; }

.diff-box {
  background: #151526; border: 1px solid #2e2e4c; border-radius: 8px; padding: 14px;
}
.diff-box h4 { margin: 0; font-size: 13px; color: #ededf8; }
.diff-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 10px; font-size: 12px; color: #cfcfe4; }
.empty-inline { font-size: 13px; color: #747492; font-style: italic; }

.mini-btn {
  background: #1c1c32; border: 1px solid #303050; color: #d4d4ec;
  font-size: 11px; font-weight: 600; padding: 4px 8px; border-radius: 5px; cursor: pointer;
}
.mini-btn:hover:not(:disabled) { border-color: #7c5cfc; color: #fff; }
.btn-primary {
  background: #7c5cfc; color: #fff; border: none; border-radius: 7px;
  padding: 7px 14px; font-size: 12.5px; font-weight: 600; cursor: pointer;
}
.btn-primary:disabled { opacity: 0.45; cursor: not-allowed; }
.btn-secondary {
  background: #19192c; color: #cfcfe6; border: 1px solid #2e2e4a;
  border-radius: 7px; padding: 7px 12px; font-size: 12.5px; font-weight: 600; cursor: pointer;
}
</style>
