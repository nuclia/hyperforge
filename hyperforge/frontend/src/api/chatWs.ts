/**
 * WebSocket chat client for Hyperforge v2 (`/api/v2/agent/.../ws`).
 */

import { AnswerOperation, InteractionOperation } from '@/types/arag'
import type { AragAnswer, UserToAgentInteraction } from '@/types/arag'

export type MessageHandler = (msg: AragAnswer) => void
export type ErrorHandler = (err: string) => void
export type CloseHandler = () => void

export interface ChatSocket {
  sendQuestion(
    question: string,
    options?: {
      arguments?: Record<string, string>
      headers?: Record<string, string>
    },
  ): void
  sendFeedback(requestId: string, response: string): void
  close(): void
  isOpen(): boolean
}

function wsUrl(agentId: string, configurationId: string, sessionId: string): string {
  const proto = window.location.protocol === 'https:' ? 'wss' : 'ws'
  const host = window.location.host
  const query = new URLSearchParams({ keep_open: 'true' })
  if (configurationId !== 'default') query.set('config_id', configurationId)
  return (
    `${proto}://${host}/api/v2/agent/${encodeURIComponent(agentId)}` +
    `/session/${encodeURIComponent(sessionId)}/ws?${query}`
  )
}

export function connectChat(
  agentId: string,
  configurationId: string,
  sessionId: string,
  onMessage: MessageHandler,
  onError: ErrorHandler,
  onClose: CloseHandler,
): ChatSocket {
  const url = wsUrl(agentId, configurationId, sessionId)
  const ws = new WebSocket(url)

  function handleText(text: string) {
    try {
      const msg = JSON.parse(text) as AragAnswer
      if (msg.operation === undefined) {
        onMessage({
          ...msg,
          operation: AnswerOperation.ANSWER,
          answer: msg.answer ?? text,
        })
        return
      }
      onMessage(msg)
    } catch {
      onError('Failed to parse server WebSocket frame')
    }
  }

  ws.onmessage = (event: MessageEvent) => {
    const data: unknown = event.data
    if (typeof data === 'string') {
      handleText(data)
    } else if (data instanceof Blob) {
      data
        .text()
        .then(handleText)
        .catch(() => onError('Failed to decode binary WebSocket frame'))
    } else if (data instanceof ArrayBuffer) {
      handleText(new TextDecoder().decode(data))
    } else {
      onError('Unexpected WebSocket frame type')
    }
  }

  ws.onerror = () => {
    onError('WebSocket connection error')
  }

  ws.onclose = () => {
    onClose()
  }

  function waitOpen(): Promise<void> {
    if (ws.readyState === WebSocket.OPEN) return Promise.resolve()
    return new Promise((resolve, reject) => {
      ws.onopen = () => resolve()
      const prev = ws.onerror
      ws.onerror = (e) => {
        if (prev) (prev as EventListener)(e)
        reject(new Error('WebSocket failed to open'))
      }
    })
  }

  return {
    sendQuestion(question: string, options = {}) {
      const payload = JSON.stringify({
        question,
        headers: options.headers ?? {},
        arguments: options.arguments ?? {},
        operation: InteractionOperation.QUESTION,
      })
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(payload)
      } else {
        waitOpen()
          .then(() => ws.send(payload))
          .catch((e) => onError(String(e)))
      }
    },

    sendFeedback(requestId: string, response: string) {
      const payload: UserToAgentInteraction = {
        op: 'user_response',
        request_id: requestId,
        response,
      }
      ws.send(JSON.stringify(payload))
    },

    close() {
      if (
        ws.readyState === WebSocket.OPEN ||
        ws.readyState === WebSocket.CONNECTING
      ) {
        ws.close()
      }
    },

    isOpen() {
      return ws.readyState === WebSocket.OPEN
    },
  }
}
