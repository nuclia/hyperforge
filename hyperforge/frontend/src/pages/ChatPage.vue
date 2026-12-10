<template>
  <div class="playground-page">
    <!-- Top Control Bar -->
    <header class="pg-header">
      <div class="pg-header-left">
        <span class="pg-brand">Playground</span>
        <select
          class="pg-select"
          :value="configurationStore.activeAgentId"
          @change="onAgentChange(($event.target as HTMLSelectElement).value)"
        >
          <option v-for="id in configurationStore.agentIds" :key="id" :value="id">
            {{ configurationStore.config[id]?.title || id }} ({{ id }})
          </option>
        </select>

        <select
          v-if="!configurationStore.activeAgent?.flatConfig"
          class="pg-select"
          :value="configurationStore.activeConfigurationId"
          @change="onConfigurationChange(($event.target as HTMLSelectElement).value)"
        >
          <option v-for="id in configurationStore.configurationIds" :key="id" :value="id">
            {{ configurationStore.activeAgent?.configurations[id]?.name || id }} ({{ id }})
          </option>
        </select>

        <select v-model="chatStore.transportMode" class="pg-select">
          <option value="websocket">WebSocket (Interactive + Feedback)</option>
          <option value="ndjson">HTTP POST (NDJSON Stream)</option>
        </select>
      </div>

      <div class="pg-header-right">
        <div class="session-box">
          <span class="sess-lbl">session:</span>
          <input
            class="sess-input"
            :value="chatStore.sessionId"
            title="Session ID (use non-'ephemeral' ID to persist Harness & runtime memory)"
            @change="chatStore.setSessionId(($event.target as HTMLInputElement).value, configurationStore.activeAgentId, configurationStore.activeConfigurationId)"
          />
          <button class="btn-xs" title="Generate new named session" @click="onNewSession">
            ↺ New
          </button>
          <button
            class="btn-xs"
            :class="{ active: chatStore.sessionId === 'ephemeral' }"
            title="Switch to ephemeral session"
            @click="chatStore.setSessionId('ephemeral', configurationStore.activeAgentId, configurationStore.activeConfigurationId)"
          >
            ephemeral
          </button>
        </div>

        <span
          v-if="chatStore.transportMode === 'websocket'"
          :class="['conn-pill', chatStore.connected ? 'on' : 'off']"
        >
          {{ chatStore.connected ? 'WS open' : 'WS idle' }}
        </span>

        <button
          class="btn-xs"
          :class="{ active: showTrace }"
          @click="showTrace = !showTrace"
        >
          {{ showTrace ? 'Hide Trace' : 'Show Trace' }}
        </button>
      </div>
    </header>

    <!-- Split Body: Chat Stream + Deep Trace Inspector -->
    <div class="pg-body">
      <!-- Left: Conversation Column -->
      <div class="chat-col">
        <div ref="messagesEl" class="messages-scroll">
          <div v-if="chatStore.messages.length === 0" class="empty-chat">
            <div class="empty-icon">💬</div>
            <p>Interact with <strong>{{ configurationStore.activeAgentId || 'default' }}</strong> / <code>{{ configurationStore.activeConfigurationId }}</code></p>
            <p class="empty-sub">
              Streams live reasoning, token chunks, tool steps, retrieved contexts, citations, feedback & OAuth over <code>/api/v2/</code>.
            </p>
          </div>

          <div
            v-for="msg in chatStore.messages"
            :key="msg.id"
            class="msg-row"
            :class="[msg.role, { selected: chatStore.selectedMessageId === msg.id }]"
            @click="msg.role === 'assistant' && (chatStore.selectedMessageId = msg.id)"
          >
            <!-- User Message -->
            <div v-if="msg.role === 'user'" class="bubble user-bubble">
              <div class="bubble-text">{{ msg.text }}</div>
              <div v-if="msg.arguments && Object.keys(msg.arguments).length" class="arg-pills">
                <span v-for="(v, k) in msg.arguments" :key="k" class="arg-pill">
                  {{ k }}={{ v }}
                </span>
              </div>
            </div>

            <!-- Assistant Message -->
            <div v-else class="bubble assistant-bubble">
              <div class="msg-summary-bar">
                <span class="mini-stat">⚙ {{ msg.steps.length }} steps</span>
                <span class="mini-stat">📄 {{ msg.contexts.length }} contexts</span>
                <span v-if="msg.citations?.metadata" class="mini-stat">
                  🔗 {{ Object.keys(msg.citations.metadata).length }} citations
                </span>
                <span class="inspect-hint">Click to inspect full trace →</span>
              </div>

              <!-- Live Reasoning Stream -->
              <details v-if="msg.reasoningText" class="reasoning-box" :open="msg.streaming && !msg.text && !msg.streamingText">
                <summary>🧠 Model Reasoning</summary>
                <pre class="reasoning-pre">{{ msg.reasoningText }}</pre>
              </details>

              <!-- Answer Text (final or streaming chunk preview) -->
              <div v-if="msg.text || msg.streamingText" class="answer-text">
                <pre class="answer-pre">{{ msg.text || msg.streamingText }}</pre>
              </div>
              <div v-else-if="msg.streaming" class="streaming-dots">
                <span class="dot" /><span class="dot" /><span class="dot" />
              </div>

              <!-- Citations Footnote Links -->
              <div
                v-if="msg.citations?.metadata && Object.keys(msg.citations.metadata).length > 0"
                class="citations-strip"
              >
                <div
                  v-for="(cmeta, cid) in msg.citations.metadata"
                  :key="cid"
                  class="citation-card"
                >
                  <code>{{ cid }}</code>
                  <span class="cit-ctx">ctx:{{ cmeta.context_id.slice(0, 8) }}</span>
                  <span v-if="cmeta.chunk_index !== null && cmeta.chunk_index !== undefined" class="cit-ctx">
                    #{{ cmeta.chunk_index }}
                  </span>
                  <a
                    v-for="u in cmeta.origin_urls"
                    :key="u"
                    :href="u"
                    target="_blank"
                    rel="noopener noreferrer"
                    class="cit-url"
                    @click.stop
                  >
                    ↗ {{ shortenUrl(u) }}
                  </a>
                </div>
              </div>

              <!-- Answer URLs & Images -->
              <div v-if="msg.answerUrls.length > 0" class="urls-strip">
                <a
                  v-for="url in msg.answerUrls"
                  :key="url"
                  :href="url"
                  target="_blank"
                  rel="noopener noreferrer"
                  class="cit-url"
                  @click.stop
                >
                  🔗 {{ shortenUrl(url) }}
                </a>
              </div>

              <div v-if="Object.keys(msg.images).length > 0" class="images-grid">
                <img
                  v-for="(img, key) in msg.images"
                  :key="key"
                  :src="`data:${img.content_type};base64,${img.b64encoded}`"
                  :alt="String(key)"
                  class="inline-img"
                />
              </div>

              <!-- Interactive Feedback -->
              <div v-if="msg.pendingFeedback" class="feedback-card" @click.stop>
                <div class="fb-header">
                  <strong>🤔 Agent Requested Input</strong>
                  <code>{{ msg.pendingFeedback.module }}</code>
                </div>
                <p class="fb-q">{{ msg.pendingFeedback.question }}</p>
                <FeedbackForm
                  :feedback="msg.pendingFeedback"
                  @submit="(r) => chatStore.submitFeedback(msg.pendingFeedback!.request_id, r)"
                />
              </div>

              <!-- OAuth Prompt -->
              <a
                v-if="msg.pendingOAuthUrl"
                :href="msg.pendingOAuthUrl"
                target="_blank"
                rel="noopener noreferrer"
                class="oauth-link"
                @click.stop
              >
                🔐 Authenticate External Connector
              </a>

              <!-- Error -->
              <div v-if="msg.error" class="err-box">⚠ {{ msg.error }}</div>
            </div>
          </div>
        </div>

        <!-- Optional Request Arguments & Headers Drawer -->
        <div v-if="showArgsDrawer" class="args-drawer">
          <div class="args-col">
            <span class="drawer-title">Configuration Arguments (<code>arguments</code>)</span>
            <KeyValueField v-model="requestArgs" />
          </div>
          <div class="args-col">
            <span class="drawer-title">Forwarded Headers (<code>headers</code>)</span>
            <KeyValueField v-model="requestHeaders" />
          </div>
        </div>

        <!-- Composer -->
        <div class="composer-bar">
          <button
            class="btn-xs"
            :class="{ active: showArgsDrawer }"
            title="Configure configuration arguments & forwarded headers"
            @click="showArgsDrawer = !showArgsDrawer"
          >
            { } Args
          </button>

          <textarea
            ref="inputEl"
            v-model="inputText"
            class="composer-input"
            placeholder="Ask the agent anything… (Enter to send, Shift+Enter for newline)"
            rows="1"
            :disabled="chatStore.streaming"
            @keydown.enter.exact.prevent="onSend"
            @input="autoResize"
          />

          <button
            class="send-btn"
            :disabled="!inputText.trim() || chatStore.streaming"
            @click="onSend"
          >
            {{ chatStore.streaming ? 'Running…' : 'Send ↑' }}
          </button>
        </div>
      </div>

      <!-- Right: Deep Trace & Context Inspector -->
      <aside v-if="showTrace" class="trace-pane">
        <nav class="trace-tabs">
          <button class="t-tab" :class="{ active: traceTab === 'steps' }" @click="traceTab = 'steps'">
            Steps ({{ inspectedSteps.length }})
          </button>
          <button class="t-tab" :class="{ active: traceTab === 'contexts' }" @click="traceTab = 'contexts'">
            Contexts ({{ inspectedContexts.length }})
          </button>
          <button class="t-tab" :class="{ active: traceTab === 'usage' }" @click="traceTab = 'usage'">
            Usage
          </button>
          <button class="t-tab" :class="{ active: traceTab === 'frames' }" @click="traceTab = 'frames'">
            Frames ({{ chatStore.wsFrames.length }})
          </button>
        </nav>

        <div class="trace-body">
          <!-- TAB: STEPS -->
          <div v-if="traceTab === 'steps'" class="trace-list">
            <div v-if="inspectedSteps.length === 0" class="trace-empty">
              No execution steps recorded for this turn yet.
            </div>
            <div
              v-for="(step, idx) in inspectedSteps"
              :key="idx"
              class="step-card"
              :class="{ 'has-err': Boolean(step.error) }"
            >
              <div class="step-top">
                <span class="step-num">#{{ idx + 1 }}</span>
                <code class="step-mod">{{ step.module }}</code>
                <span class="step-time">{{ (step.timeit * 1000).toFixed(0) }} ms</span>
              </div>
              <div class="step-title">{{ step.title }}</div>
              <div class="step-path">{{ step.agent_path }}</div>

              <div v-if="step.input_nuclia_tokens || step.output_nuclia_tokens || step.metadata" class="step-tokens">
                <span v-if="step.metadata?.model">model: <code>{{ step.metadata.model }}</code></span>
                <span v-if="step.metadata?.input_tokens || step.metadata?.output_tokens">
                  tok: {{ Number(step.metadata?.input_tokens ?? 0).toFixed(0) }} in / {{ Number(step.metadata?.output_tokens ?? 0).toFixed(0) }} out
                </span>
                <span v-if="step.input_nuclia_tokens || step.output_nuclia_tokens">
                  NUA: {{ (step.input_nuclia_tokens ?? 0).toFixed(3) }} / {{ (step.output_nuclia_tokens ?? 0).toFixed(3) }}
                </span>
              </div>

              <div v-if="step.external_usage?.length" class="ext-list">
                <span v-for="(eu, ei) in step.external_usage" :key="ei" class="ext-badge">
                  {{ eu.provider }}:{{ eu.operation }} ({{ eu.requests }} req, {{ eu.input_tokens + eu.output_tokens }} tok)
                </span>
              </div>

              <details v-if="step.reason || step.value || step.error">
                <summary>Payload & Reason</summary>
                <div v-if="step.reason" class="step-detail"><strong>Reason:</strong> {{ step.reason }}</div>
                <pre v-if="step.value" class="step-pre">{{ step.value }}</pre>
                <div v-if="step.error" class="step-err"><strong>Error:</strong> {{ step.error }}</div>
              </details>
            </div>
          </div>

          <!-- TAB: CONTEXTS -->
          <div v-else-if="traceTab === 'contexts'" class="trace-list">
            <div v-if="inspectedContexts.length === 0" class="trace-empty">
              No retrieval contexts captured for this turn.
            </div>
            <div v-for="(ctx, ci) in inspectedContexts" :key="ctx.id || ci" class="ctx-card">
              <div class="ctx-header">
                <strong>Context #{{ ci + 1 }}</strong>
                <code>{{ ctx.id.slice(0, 10) }}</code>
                <span v-if="ctx.citations_id" class="cit-pill">{{ ctx.citations_id }}</span>
                <span class="chunk-count">{{ ctx.chunks?.length ?? 0 }} chunks</span>
              </div>

              <div v-if="ctx.summary" class="ctx-summary-box">
                <div class="ctx-lbl">Summary / Answer Attempt</div>
                <div class="ctx-sum-text">{{ ctx.summary }}</div>
              </div>

              <div v-if="ctx.citations?.length" class="ctx-cited">
                Cited IDs: <code>{{ ctx.citations.join(', ') }}</code>
              </div>

              <div v-for="(ch, chi) in ctx.chunks" :key="ch.chunk_id || chi" class="chunk-item">
                <div class="chunk-top">
                  <span class="chunk-title">{{ ch.title || ch.chunk_id }}</span>
                  <code v-if="ch.source" class="chunk-src">{{ ch.source }}</code>
                </div>
                <div v-if="ch.labels?.length" class="chunk-labels">
                  <span v-for="l in ch.labels" :key="l" class="lbl-chip">{{ l }}</span>
                </div>
                <a
                  v-if="ch.origin_url"
                  :href="ch.origin_url"
                  target="_blank"
                  rel="noopener noreferrer"
                  class="cit-url"
                >
                  ↗ {{ shortenUrl(ch.origin_url) }}
                </a>
                <pre class="chunk-pre">{{ ch.text }}</pre>
              </div>

              <div v-if="ctx.structured?.length" class="ctx-structured">
                <div class="ctx-lbl">Structured Blocks ({{ ctx.structured.length }})</div>
                <pre v-for="(s, si) in ctx.structured" :key="si" class="chunk-pre">{{ s }}</pre>
              </div>

              <div v-if="ctx.json_objects?.length" class="ctx-structured">
                <div class="ctx-lbl">JSON Objects ({{ ctx.json_objects.length }})</div>
                <pre v-for="(jo, ji) in ctx.json_objects" :key="ji" class="chunk-pre">{{ JSON.stringify(jo.json_object, null, 2) }}</pre>
              </div>
            </div>
          </div>

          <!-- TAB: USAGE -->
          <div v-else-if="traceTab === 'usage'" class="trace-list">
            <div class="usage-card">
              <h4>Session Cumulative Metrics</h4>
              <div class="usage-grid">
                <div class="u-stat">
                  <span class="u-lbl">Model Tokens (In / Out)</span>
                  <strong>{{ chatStore.sessionTotals.modelIn.toFixed(0) }} / {{ chatStore.sessionTotals.modelOut.toFixed(0) }}</strong>
                </div>
                <div class="u-stat">
                  <span class="u-lbl">Nuclia Tokens (In / Out)</span>
                  <strong>{{ chatStore.sessionTotals.nucliaIn.toFixed(4) }} / {{ chatStore.sessionTotals.nucliaOut.toFixed(4) }}</strong>
                </div>
                <div class="u-stat">
                  <span class="u-lbl">Total Steps / Contexts</span>
                  <strong>{{ chatStore.sessionTotals.totalSteps }} / {{ chatStore.sessionTotals.totalContexts }}</strong>
                </div>
                <div class="u-stat">
                  <span class="u-lbl">Summed Step Time</span>
                  <strong>{{ chatStore.sessionTotals.totalLatency.toFixed(2) }} s</strong>
                </div>
              </div>
            </div>

            <div v-if="chatStore.sessionTotals.externalUsage.length > 0" class="usage-card">
              <h4>External Provider Usage</h4>
              <div
                v-for="(ext, i) in chatStore.sessionTotals.externalUsage"
                :key="i"
                class="ext-row"
              >
                <code>{{ ext.provider }} / {{ ext.operation }}</code>
                <span>{{ ext.model || '—' }}</span>
                <span>{{ ext.requests }} req · {{ ext.input_tokens }} in / {{ ext.output_tokens }} out</span>
              </div>
            </div>

            <RouterLink to="/memory" class="memory-jump">
              Inspect Persisted Memory, Harness Events & Audit Trajectories →
            </RouterLink>
          </div>

          <!-- TAB: FRAMES -->
          <div v-else-if="traceTab === 'frames'" class="trace-list">
            <div class="frames-bar">
              <span>{{ chatStore.wsFrames.length }} protocol frame(s)</span>
              <button class="btn-xs" @click="chatStore.wsFrames.length = 0">Clear</button>
            </div>
            <div
              v-for="(frame, fi) in chatStore.wsFrames"
              :key="fi"
              class="frame-card"
              :class="`f-op-${frame.operation ?? 'out'}`"
            >
              <div class="frame-head">
                <span class="frame-dir">{{ frame.direction === 'out' ? '→ OUT' : '← IN' }}</span>
                <span class="frame-ts">{{ frame.ts }}</span>
                <code v-if="frame.operation !== undefined">{{ opLabel(frame.operation) }}</code>
              </div>
              <pre class="frame-pre">{{ frame.raw }}</pre>
            </div>
          </div>
        </div>
      </aside>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import { RouterLink } from 'vue-router'
import { useChatStore } from '@/stores/chat'
import { useConfigurationStore } from '@/stores/configuration'
import { AnswerOperation } from '@/types/arag'
import FeedbackForm from '@/components/chat/FeedbackForm.vue'
import KeyValueField from '@/components/sidebar/KeyValueField.vue'

const configurationStore = useConfigurationStore()
const chatStore = useChatStore()

const inputText = ref('')
const inputEl = ref<HTMLTextAreaElement | null>(null)
const messagesEl = ref<HTMLElement | null>(null)

const showTrace = ref(true)
const traceTab = ref<'steps' | 'contexts' | 'usage' | 'frames'>('steps')
const showArgsDrawer = ref(false)
const requestArgs = ref<Record<string, string>>({})
const requestHeaders = ref<Record<string, string>>({})

const inspectedSteps = computed(() => chatStore.activeAssistantMessage?.steps ?? [])
const inspectedContexts = computed(
  () => chatStore.activeAssistantMessage?.contexts ?? [],
)

function onAgentChange(agentId: string) {
  configurationStore.setActiveAgent(agentId)
  chatStore.newSession(configurationStore.activeAgentId, configurationStore.activeConfigurationId)
}

function onConfigurationChange(configurationId: string) {
  configurationStore.setActiveConfiguration(configurationId)
  chatStore.newSession(configurationStore.activeAgentId, configurationStore.activeConfigurationId)
}

function onNewSession() {
  chatStore.newSession(configurationStore.activeAgentId, configurationStore.activeConfigurationId)
}

async function onSend() {
  const q = inputText.value.trim()
  if (!q || chatStore.streaming) return
  const agentId = configurationStore.activeAgentId || 'default'
  inputText.value = ''
  await nextTick()
  if (inputEl.value) inputEl.value.style.height = 'auto'
  await chatStore.send(agentId, q, configurationStore.activeConfigurationId || 'default', {
    arguments: { ...requestArgs.value },
    headers: { ...requestHeaders.value },
  })
}

function autoResize(e: Event) {
  const el = e.target as HTMLTextAreaElement
  el.style.height = 'auto'
  el.style.height = Math.min(el.scrollHeight, 180) + 'px'
}

watch(
  () => chatStore.messages.length,
  () =>
    nextTick(() => {
      if (messagesEl.value) {
        messagesEl.value.scrollTop = messagesEl.value.scrollHeight
      }
    }),
)

function shortenUrl(url: string): string {
  try {
    const u = new URL(url)
    return `${u.hostname}${u.pathname.slice(0, 28)}`
  } catch {
    return url.slice(0, 36)
  }
}

const OP_LABELS: Record<number, string> = {
  [AnswerOperation.ANSWER]: 'ANSWER',
  [AnswerOperation.START]: 'START',
  [AnswerOperation.DONE]: 'DONE',
  [AnswerOperation.ERROR]: 'ERROR',
  [AnswerOperation.AGENT_REQUEST]: 'AGENT_REQUEST',
  [AnswerOperation.ANSWER_CHUNK]: 'ANSWER_CHUNK',
  [AnswerOperation.REASONING]: 'REASONING',
}

function opLabel(op: number): string {
  return OP_LABELS[op] ?? `OP_${op}`
}
</script>

<style scoped>
.playground-page {
  display: flex; flex-direction: column; height: 100%; overflow: hidden; background: #11111d;
}
.pg-header {
  display: flex; align-items: center; justify-content: space-between;
  padding: 10px 18px; background: #0d0d18; border-bottom: 1px solid #1f1f34; gap: 10px; flex-wrap: wrap;
}
.pg-header-left, .pg-header-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.pg-brand { font-size: 15px; font-weight: 800; color: #7c5cfc; margin-right: 4px; }
.pg-select {
  background: #17172a; border: 1px solid #2c2c48; color: #e4e4f4;
  border-radius: 6px; padding: 5px 9px; font-size: 12px;
}
.session-box {
  display: flex; align-items: center; gap: 5px; background: #141424;
  border: 1px solid #262640; padding: 3px 7px; border-radius: 6px;
}
.sess-lbl { font-size: 11px; color: #787896; }
.sess-input {
  background: transparent; border: none; color: #cfcfe8;
  font-family: 'SF Mono', Menlo, monospace; font-size: 11.5px; width: 130px; outline: none;
}
.btn-xs {
  background: #1c1c32; border: 1px solid #2f2f4e; color: #c4c4de;
  font-size: 11px; font-weight: 600; padding: 4px 8px; border-radius: 5px; cursor: pointer;
}
.btn-xs.active, .btn-xs:hover { border-color: #7c5cfc; color: #fff; }
.conn-pill { font-size: 11px; font-weight: 600; padding: 3px 8px; border-radius: 99px; }
.conn-pill.on { background: rgba(76, 175, 80, 0.16); color: #81c784; }
.conn-pill.off { background: #1e1e32; color: #7e7e9a; }

.pg-body { flex: 1; display: flex; min-height: 0; overflow: hidden; }
.chat-col { flex: 1; display: flex; flex-direction: column; min-width: 0; overflow: hidden; }
.messages-scroll {
  flex: 1; overflow-y: auto; padding: 20px; display: flex; flex-direction: column; gap: 14px;
}
.empty-chat {
  margin: auto; text-align: center; color: #6e6e8c; max-width: 460px;
  display: flex; flex-direction: column; gap: 8px;
}
.empty-icon { font-size: 44px; opacity: 0.45; }
.empty-sub { font-size: 12px; color: #585874; }

.msg-row { display: flex; }
.msg-row.user { justify-content: flex-end; }
.msg-row.assistant { justify-content: flex-start; cursor: pointer; }

.bubble {
  border-radius: 12px; padding: 12px 15px; display: flex; flex-direction: column; gap: 10px;
}
.user-bubble {
  max-width: 74%; background: #231d45; border: 1px solid #3c3278; color: #f2f0ff;
}
.assistant-bubble {
  width: 100%; max-width: 92%; background: #151526; border: 1px solid #24243e;
}
.msg-row.selected .assistant-bubble { border-color: #7c5cfc; }

.msg-summary-bar {
  display: flex; align-items: center; gap: 10px; font-size: 11px; color: #8888a6;
  border-bottom: 1px solid #202038; padding-bottom: 6px;
}
.mini-stat { background: #10101e; padding: 2px 7px; border-radius: 99px; }
.inspect-hint { margin-left: auto; color: #6c6c8a; font-size: 10.5px; }

.reasoning-box {
  background: #10101d; border: 1px solid #262642; border-radius: 7px; padding: 7px 10px; font-size: 12px; color: #a8a8c8;
}
.reasoning-box summary { cursor: pointer; font-weight: 600; color: #b39ddb; }
.reasoning-pre {
  margin: 6px 0 0; white-space: pre-wrap; font-family: 'SF Mono', Menlo, monospace;
  font-size: 11.5px; color: #9c9cb8; max-height: 180px; overflow-y: auto;
}

.bubble-text, .answer-pre {
  margin: 0; white-space: pre-wrap; word-break: break-word;
  font-family: inherit; font-size: 13.5px; line-height: 1.65; color: #ededf8;
}
.arg-pills { display: flex; gap: 5px; flex-wrap: wrap; }
.arg-pill { font-size: 10.5px; font-family: monospace; background: rgba(255, 255, 255, 0.1); padding: 1px 6px; border-radius: 4px; }

.citations-strip, .urls-strip { display: flex; flex-wrap: wrap; gap: 6px; }
.citation-card {
  display: inline-flex; align-items: center; gap: 6px; background: #101828;
  border: 1px solid #1e3252; border-radius: 6px; padding: 3px 8px; font-size: 11px;
}
.citation-card code { color: #64b5f6; font-weight: 700; }
.cit-ctx { color: #8496b0; font-family: monospace; }
.cit-url { color: #7eb8f7; text-decoration: none; font-size: 11px; }
.cit-url:hover { text-decoration: underline; }

.images-grid { display: flex; gap: 8px; flex-wrap: wrap; }
.inline-img { max-width: 240px; max-height: 180px; border-radius: 8px; border: 1px solid #2b2b46; }

.feedback-card {
  background: #101c30; border: 1px solid #234675; border-radius: 8px; padding: 12px;
  display: flex; flex-direction: column; gap: 8px;
}
.fb-header { display: flex; justify-content: space-between; font-size: 12.5px; color: #e4e4f8; }
.fb-q { margin: 0; font-size: 13px; color: #c4d6ee; }
.oauth-link {
  align-self: flex-start; background: #1e1938; border: 1px solid #7c5cfc;
  color: #c4b5fd; padding: 6px 12px; border-radius: 6px; font-size: 12px; font-weight: 600; text-decoration: none;
}
.err-box {
  background: rgba(255, 85, 85, 0.1); border: 1px solid rgba(255, 85, 85, 0.3);
  color: #ff8a80; padding: 8px 10px; border-radius: 6px; font-size: 12px;
}

.streaming-dots { display: flex; gap: 5px; padding: 4px 0; }
.dot {
  width: 6px; height: 6px; border-radius: 50%; background: #7c5cfc;
  animation: pulse 1.2s infinite ease-in-out;
}
.dot:nth-child(2) { animation-delay: 0.2s; }
.dot:nth-child(3) { animation-delay: 0.4s; }
@keyframes pulse { 0%, 100% { opacity: 0.3; } 50% { opacity: 1; } }

/* Args drawer & composer */
.args-drawer {
  display: grid; grid-template-columns: 1fr 1fr; gap: 14px;
  padding: 12px 18px; background: #0e0e1b; border-top: 1px solid #222238;
}
.args-col { display: flex; flex-direction: column; gap: 6px; }
.drawer-title { font-size: 11px; font-weight: 700; color: #8c8ca8; }

.composer-bar {
  display: flex; align-items: flex-end; gap: 8px; padding: 12px 18px;
  background: #0d0d18; border-top: 1px solid #1f1f34;
}
.composer-input {
  flex: 1; background: #161628; border: 1px solid #2d2d4a; border-radius: 8px;
  padding: 9px 12px; color: #ededf8; font-size: 13.5px; font-family: inherit;
  resize: none; outline: none; line-height: 1.5;
}
.composer-input:focus { border-color: #7c5cfc; }
.send-btn {
  background: #7c5cfc; color: #fff; border: none; border-radius: 8px;
  padding: 9px 18px; font-size: 13px; font-weight: 700; cursor: pointer;
}
.send-btn:disabled { opacity: 0.45; cursor: not-allowed; }

/* Right Trace Inspector */
.trace-pane {
  width: 440px; flex-shrink: 0; background: #0e0e1a; border-left: 1px solid #202036;
  display: flex; flex-direction: column; overflow: hidden;
}
.trace-tabs {
  display: flex; border-bottom: 1px solid #202036; flex-shrink: 0;
}
.t-tab {
  flex: 1; background: none; border: none; border-bottom: 2px solid transparent;
  color: #8484a2; padding: 10px 6px; font-size: 11.5px; font-weight: 700; cursor: pointer;
}
.t-tab.active { color: #fff; border-bottom-color: #7c5cfc; }

.trace-body { flex: 1; overflow-y: auto; padding: 12px; }
.trace-list { display: flex; flex-direction: column; gap: 10px; }
.trace-empty { font-size: 12px; color: #666682; text-align: center; padding: 28px 12px; }

.step-card, .ctx-card, .usage-card, .frame-card {
  background: #151526; border: 1px solid #24243e; border-radius: 8px;
  padding: 10px 12px; display: flex; flex-direction: column; gap: 6px; font-size: 12px;
}
.step-card.has-err { border-color: rgba(255, 85, 85, 0.5); }
.step-top, .ctx-header, .frame-head {
  display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
}
.step-num { font-size: 10.5px; font-weight: 700; color: #8c8ca8; }
.step-mod { color: #b39ddb; font-family: 'SF Mono', Menlo, monospace; font-size: 11.5px; }
.step-time { margin-left: auto; font-family: monospace; font-size: 11px; color: #787896; }
.step-title { font-weight: 600; color: #e8e8f6; }
.step-path { font-family: monospace; font-size: 10.5px; color: #6c6c8a; }
.step-tokens { display: flex; flex-wrap: wrap; gap: 8px; font-size: 11px; color: #9494b4; }
.ext-list { display: flex; flex-wrap: wrap; gap: 4px; }
.ext-badge {
  font-size: 10.5px; background: #13263a; color: #64b5f6; padding: 2px 6px; border-radius: 4px;
}
.step-pre, .chunk-pre, .frame-pre {
  margin: 4px 0 0; padding: 6px 8px; background: #0b0b15; border-radius: 5px;
  font-family: 'SF Mono', Menlo, monospace; font-size: 11px; color: #bdbdd8;
  white-space: pre-wrap; word-break: break-word; max-height: 200px; overflow-y: auto;
}
.step-detail { font-size: 11.5px; color: #c4c4de; margin-top: 4px; }
.step-err { color: #ff8a80; font-size: 11.5px; margin-top: 4px; }

.cit-pill { background: #1b2d48; color: #7eb8f7; font-size: 10.5px; padding: 1px 6px; border-radius: 99px; font-family: monospace; }
.chunk-count { margin-left: auto; font-size: 11px; color: #8484a4; }
.ctx-summary-box { background: #10101e; border-left: 2px solid #7c5cfc; padding: 6px 8px; border-radius: 4px; }
.ctx-lbl { font-size: 10px; font-weight: 700; text-transform: uppercase; color: #8888a8; margin-bottom: 3px; }
.ctx-sum-text { font-size: 11.5px; color: #dcdcf0; white-space: pre-wrap; }
.ctx-cited { font-size: 11px; color: #9494b4; }
.chunk-item { border-top: 1px solid #22223a; padding-top: 8px; display: flex; flex-direction: column; gap: 4px; }
.chunk-top { display: flex; justify-content: space-between; gap: 6px; }
.chunk-title { font-weight: 600; color: #e0e0f4; font-size: 11.5px; }
.chunk-src { font-size: 10.5px; color: #64b5f6; }
.chunk-labels { display: flex; gap: 4px; flex-wrap: wrap; }
.lbl-chip { font-size: 10px; background: #202038; color: #a8a8c8; padding: 1px 5px; border-radius: 4px; }

.usage-card h4 { margin: 0 0 6px; font-size: 12.5px; color: #ededf8; }
.usage-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.u-stat { background: #0f0f1c; padding: 8px; border-radius: 6px; display: flex; flex-direction: column; gap: 3px; }
.u-lbl { font-size: 10.5px; color: #7e7e9c; }
.ext-row { display: flex; flex-direction: column; gap: 2px; border-top: 1px solid #22223a; padding-top: 6px; font-size: 11px; color: #c4c4de; }
.memory-jump {
  display: block; text-align: center; padding: 9px; border-radius: 7px;
  background: #1b1836; border: 1px solid #3c3278; color: #c4b5fd;
  font-size: 12px; font-weight: 600; text-decoration: none;
}

.frames-bar { display: flex; justify-content: space-between; align-items: center; font-size: 11px; color: #8484a2; }
.frame-dir { font-size: 10px; font-weight: 700; color: #b39ddb; }
.frame-ts { font-family: monospace; font-size: 10.5px; color: #6c6c8a; }
.f-op-4 { border-left: 3px solid #ff5555; }
.f-op-3 { border-left: 3px solid #26a69a; }
.f-op-5 { border-left: 3px solid #f5a623; }
</style>
