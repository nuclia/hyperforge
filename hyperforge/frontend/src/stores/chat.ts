import { defineStore } from 'pinia'
import { computed, ref, shallowRef } from 'vue'
import { v4 as uuidv4 } from 'uuid'
import { connectChat } from '@/api/chatWs'
import type { ChatSocket } from '@/api/chatWs'
import { streamChatNdjson } from '@/api/v2'
import { AnswerOperation } from '@/types/arag'
import type {
  AnswerCitations,
  AragAnswer,
  AragContext,
  AragImage,
  AragStep,
  ExternalUsage,
  Feedback,
  Visualization,
} from '@/types/arag'
import { safeOAuthUrl } from '@/utils/oauthUrl'

export type TransportMode = 'websocket' | 'ndjson'

export interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  text: string
  streamingText: string
  reasoningText: string
  contexts: AragContext[]
  steps: AragStep[]
  citations?: AnswerCitations | null
  answerUrls: string[]
  images: Record<string, AragImage>
  structured: string[]
  visualizations: Visualization[]
  generatedTexts: string[]
  arguments?: Record<string, string>
  startedAt: string
  completedAt?: string
  streaming: boolean
  error?: string
  pendingFeedback?: Feedback
  pendingOAuthUrl?: string
}

export interface WsFrame {
  ts: string
  direction: 'in' | 'out'
  operation?: number
  raw: string
}

function makeSessionId(): string {
  return `sess-${uuidv4().replace(/-/g, '').slice(0, 10)}`
}

export const useChatStore = defineStore('chat', () => {
  const messages = ref<ChatMessage[]>([])
  const streaming = ref(false)
  const connected = ref(false)
  const transportMode = ref<TransportMode>('websocket')
  const sessionId = ref<string>(makeSessionId())
  const wsFrames = ref<WsFrame[]>([])
  const selectedMessageId = ref<string | null>(null)

  const socket = shallowRef<ChatSocket | null>(null)
  let socketKey = ''
  let currentAssistant: ChatMessage | null = null

  const activeAssistantMessage = computed<ChatMessage | null>(() => {
    if (selectedMessageId.value) {
      const match = messages.value.find((m) => m.id === selectedMessageId.value)
      if (match && match.role === 'assistant') return match
    }
    for (let i = messages.value.length - 1; i >= 0; i--) {
      if (messages.value[i].role === 'assistant') return messages.value[i]
    }
    return null
  })

  const sessionTotals = computed(() => {
    let nucliaIn = 0
    let nucliaOut = 0
    let modelIn = 0
    let modelOut = 0
    let totalSteps = 0
    let totalContexts = 0
    let totalChunks = 0
    let totalLatency = 0
    const extMap = new Map<string, ExternalUsage>()

    for (const msg of messages.value) {
      if (msg.role !== 'assistant') continue
      totalSteps += msg.steps.length
      totalContexts += msg.contexts.length
      for (const ctx of msg.contexts) {
        totalChunks += ctx.chunks?.length ?? 0
      }
      for (const step of msg.steps) {
        nucliaIn += step.input_nuclia_tokens ?? 0
        nucliaOut += step.output_nuclia_tokens ?? 0
        totalLatency += step.timeit ?? 0
        const meta = step.metadata ?? {}
        modelIn += Number(meta.model_input_tokens ?? meta.input_tokens ?? 0)
        modelOut += Number(meta.model_output_tokens ?? meta.output_tokens ?? 0)
        for (const ext of step.external_usage ?? []) {
          const key = `${ext.provider}:${ext.operation}:${ext.model ?? ''}`
          const prev = extMap.get(key)
          if (prev) {
            prev.input_tokens += ext.input_tokens ?? 0
            prev.output_tokens += ext.output_tokens ?? 0
            prev.requests += ext.requests ?? 0
            prev.units += ext.units ?? 0
          } else {
            extMap.set(key, { ...ext })
          }
        }
      }
    }

    return {
      nucliaIn,
      nucliaOut,
      modelIn,
      modelOut,
      totalSteps,
      totalContexts,
      totalChunks,
      totalLatency,
      externalUsage: Array.from(extMap.values()),
    }
  })

  function _recordFrame(direction: 'in' | 'out', payload: unknown, operation?: number) {
    wsFrames.value.push({
      ts: new Date().toISOString().slice(11, 23),
      direction,
      operation,
      raw: typeof payload === 'string' ? payload : JSON.stringify(payload, null, 2),
    })
  }

  function _ensureSocket(agentId: string, configurationId: string) {
    const desiredKey = `${agentId}::${configurationId}::${sessionId.value}`
    if (socket.value?.isOpen() && socketKey === desiredKey) return

    socket.value?.close()
    socketKey = desiredKey

    socket.value = connectChat(
      agentId,
      configurationId,
      sessionId.value,
      (msg: AragAnswer) => {
        _recordFrame('in', msg, msg.operation)
        if (!currentAssistant) return
        _applyChunk(currentAssistant, msg)
        if (
          msg.operation === AnswerOperation.DONE ||
          msg.operation === AnswerOperation.ERROR
        ) {
          if (!currentAssistant.text && currentAssistant.streamingText) {
            currentAssistant.text = currentAssistant.streamingText
          }
          currentAssistant.completedAt = new Date().toISOString()
          currentAssistant.streaming = false
          streaming.value = false
          currentAssistant = null
        }
      },
      (err: string) => {
        if (currentAssistant) {
          currentAssistant.error = err
          currentAssistant.streaming = false
          currentAssistant = null
        }
        streaming.value = false
        connected.value = false
      },
      () => {
        connected.value = false
        if (currentAssistant) {
          if (!currentAssistant.text && currentAssistant.streamingText) {
            currentAssistant.text = currentAssistant.streamingText
          }
          currentAssistant.streaming = false
          currentAssistant = null
        }
        streaming.value = false
      },
    )
    connected.value = true
  }

  function newSession(agentId?: string, configurationId?: string, customId?: string) {
    socket.value?.close()
    socket.value = null
    socketKey = ''
    messages.value = []
    wsFrames.value = []
    selectedMessageId.value = null
    currentAssistant = null
    streaming.value = false
    connected.value = false
    sessionId.value = customId?.trim() || makeSessionId()
    if (transportMode.value === 'websocket' && agentId && configurationId) {
      _ensureSocket(agentId, configurationId)
    }
  }

  function setSessionId(newId: string, agentId?: string, configurationId?: string) {
    const clean = newId.trim() || makeSessionId()
    if (clean === sessionId.value) return
    newSession(agentId, configurationId, clean)
  }

  async function send(
    agentId: string,
    question: string,
    configurationId = 'default',
    options: {
      arguments?: Record<string, string>
      headers?: Record<string, string>
    } = {},
  ) {
    if (streaming.value || !agentId) return

    messages.value.push({
      id: uuidv4(),
      role: 'user',
      text: question,
      streamingText: '',
      reasoningText: '',
      contexts: [],
      steps: [],
      answerUrls: [],
      images: {},
      structured: [],
      visualizations: [],
      generatedTexts: [],
      arguments: options.arguments,
      startedAt: new Date().toISOString(),
      streaming: false,
    })

    const assistantMsg: ChatMessage = {
      id: uuidv4(),
      role: 'assistant',
      text: '',
      streamingText: '',
      reasoningText: '',
      contexts: [],
      steps: [],
      answerUrls: [],
      images: {},
      structured: [],
      visualizations: [],
      generatedTexts: [],
      startedAt: new Date().toISOString(),
      streaming: true,
    }
    messages.value.push(assistantMsg)
    currentAssistant = messages.value[messages.value.length - 1]
    selectedMessageId.value = currentAssistant.id
    streaming.value = true

    if (transportMode.value === 'ndjson') {
      _recordFrame('out', {
        protocol: 'HTTP POST NDJSON',
        question,
        arguments: options.arguments ?? {},
        headers: options.headers ?? {},
      })
      try {
        for await (const chunk of streamChatNdjson(
          agentId,
          configurationId,
          sessionId.value,
          question,
          options,
        )) {
          _recordFrame('in', chunk, chunk.operation)
          if (currentAssistant) {
            _applyChunk(currentAssistant, chunk)
          }
        }
        if (currentAssistant) {
          if (!currentAssistant.text && currentAssistant.streamingText) {
            currentAssistant.text = currentAssistant.streamingText
          }
          currentAssistant.completedAt = new Date().toISOString()
          currentAssistant.streaming = false
        }
      } catch (e: unknown) {
        if (currentAssistant) {
          currentAssistant.error = e instanceof Error ? e.message : String(e)
          currentAssistant.streaming = false
        }
      } finally {
        streaming.value = false
        currentAssistant = null
      }
      return
    }

    _ensureSocket(agentId, configurationId)
    _recordFrame('out', {
      question,
      arguments: options.arguments ?? {},
      headers: options.headers ?? {},
    })
    socket.value!.sendQuestion(question, options)
  }

  function submitFeedback(requestId: string, response: string) {
    if (!socket.value?.isOpen()) return
    const last = [...messages.value]
      .reverse()
      .find((m: ChatMessage) => m.pendingFeedback?.request_id === requestId)
    if (last) {
      delete last.pendingFeedback
      last.streaming = true
      currentAssistant = last
      streaming.value = true
    }
    _recordFrame('out', { op: 'user_response', request_id: requestId, response })
    socket.value.sendFeedback(requestId, response)
  }

  return {
    messages,
    streaming,
    connected,
    transportMode,
    sessionId,
    wsFrames,
    selectedMessageId,
    activeAssistantMessage,
    sessionTotals,
    newSession,
    setSessionId,
    send,
    submitFeedback,
  }
})

function _applyChunk(msg: ChatMessage, chunk: AragAnswer) {
  if (chunk.operation === AnswerOperation.REASONING && chunk.reasoning?.text) {
    msg.reasoningText += chunk.reasoning.text
  }
  if (
    chunk.operation === AnswerOperation.ANSWER_CHUNK &&
    chunk.streaming_response_chunk?.text
  ) {
    msg.streamingText += chunk.streaming_response_chunk.text
  }
  if (chunk.step) {
    msg.steps.push(chunk.step)
  }
  if (chunk.context) {
    if (!msg.contexts.some((c) => c.id === chunk.context!.id)) {
      msg.contexts.push(chunk.context)
    }
  }
  if (chunk.generated_text) {
    msg.generatedTexts.push(chunk.generated_text)
  }
  if (chunk.possible_answer) {
    const pa = chunk.possible_answer
    if (pa.citations?.metadata && Object.keys(pa.citations.metadata).length > 0) {
      msg.citations = pa.citations
    }
    if (pa.images) {
      Object.assign(msg.images, pa.images)
    }
    if (pa.image_urls?.length) {
      for (const u of pa.image_urls) {
        if (!msg.answerUrls.includes(u)) msg.answerUrls.push(u)
      }
    }
    if (pa.structured?.length) {
      msg.structured.push(...pa.structured)
    }
    if (pa.data_visualizations?.length) {
      msg.visualizations.push(...pa.data_visualizations)
    }
  }
  if (chunk.answer !== undefined && chunk.answer !== null) {
    msg.text = chunk.answer
  }
  if (chunk.answer_citations?.metadata) {
    msg.citations = chunk.answer_citations
  }
  if (chunk.answer_urls?.length) {
    for (const u of chunk.answer_urls) {
      if (!msg.answerUrls.includes(u)) msg.answerUrls.push(u)
    }
  }
  if (chunk.data_visualizations?.length) {
    msg.visualizations.push(...chunk.data_visualizations)
  }
  if (chunk.operation === AnswerOperation.AGENT_REQUEST) {
    if (chunk.feedback) {
      msg.streaming = false
      msg.pendingFeedback = chunk.feedback
    }
    if (chunk.oauth?.oauth_url) {
      msg.pendingOAuthUrl = safeOAuthUrl(chunk.oauth.oauth_url)
    }
  }
  if (chunk.operation === AnswerOperation.ERROR && chunk.exception) {
    msg.error = chunk.exception.detail
  }
}
