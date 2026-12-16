import React, { useEffect, useState } from 'react'
import { isAxiosError } from 'axios'
import { api } from '../api/client'
import type { ChatResponse } from '../types'

type ConversationEntry = {
  id: string
  question: string
  answer: string
  references: ChatResponse['references']
  status: 'pending' | 'success' | 'error'
  errorMessage?: string
}

const HISTORY_KEY = 'rag-ui-chat-history'

const loadHistory = (): ConversationEntry[] => {
  if (typeof window === 'undefined') {
    return []
  }
  try {
    const stored = window.localStorage.getItem(HISTORY_KEY)
    if (!stored) return []
    const parsed = JSON.parse(stored)
    if (!Array.isArray(parsed)) return []
    return parsed.map((item) => ({
      ...item,
      references: Array.isArray(item.references) ? item.references : []
    })) as ConversationEntry[]
  } catch (error) {
    console.warn('Не удалось восстановить историю чата', error)
    return []
  }
}

const persistHistory = (history: ConversationEntry[]) => {
  if (typeof window === 'undefined') return
  try {
    // Keep extended passages out of browser history.
    const snapshot = JSON.stringify(history, (key, value) => key === 'context' ? undefined : value)
    window.localStorage.setItem(HISTORY_KEY, snapshot)
  } catch (error) {
    console.warn('Не удалось сохранить историю чата', error)
  }
}

export function Sources({ references }: Pick<ChatResponse, 'references'>) {
  if (!references.length) {
    return <p className="text-sm text-slate-600">Поиск не нашёл фрагментов для ответа.</p>
  }

  return (
    <section className="rounded bg-slate-50 p-3 text-sm text-slate-700" aria-label="Источники">
      <h2 className="font-semibold mb-2">Источники</h2>
      <ol className="divide-y divide-slate-200">
        {references.map((ref, index) => {
          const filename = ref.filename?.trim()
          const preview = ref.preview || ''
          const expanded = ref.context && ref.context.length > preview.length
          return (
            <li key={index} className="py-2 [overflow-wrap:anywhere]">
              <div className="flex flex-wrap gap-x-2 items-baseline">
                <span className="font-semibold">
                  [{index + 1}] {filename && filename !== 'unknown' ? filename : 'Имя файла неизвестно'}
                </span>
                <span className="text-xs text-slate-600">
                  {Number.isInteger(ref.chunk_ord) && ref.chunk_ord >= 0 && `Фрагмент №${ref.chunk_ord + 1}`}
                  {Number.isFinite(ref.score) && ` · Оценка поиска ${ref.score.toFixed(3)}`}
                </span>
              </div>
              {expanded ? (
                <details className="group mt-1">
                  <summary className="cursor-pointer text-blue-700">
                    <span className="group-open:hidden">Показать весь фрагмент</span>
                    <span className="hidden group-open:inline">Свернуть фрагмент</span>
                    <span className="block text-slate-700 group-open:hidden">{preview}…</span>
                  </summary>
                  <blockquote className="whitespace-pre-wrap mt-1">{ref.context}</blockquote>
                </details>
              ) : (
                <>
                  {!ref.context && <p className="text-xs text-slate-600">Доступно только превью</p>}
                  <blockquote className="whitespace-pre-wrap mt-1">{ref.context || preview || 'Текст недоступен'}</blockquote>
                </>
              )}
            </li>
          )
        })}
      </ol>
    </section>
  )
}

export default function Chat() {
  const [q, setQ] = useState('')
  const [loading, setLoading] = useState(false)
  const [history, setHistory] = useState<ConversationEntry[]>(() => loadHistory())

  useEffect(() => {
    persistHistory(history)
  }, [history])

  const ask = async () => {
    if (!q.trim() || loading) return
    const question = q.trim()
    setLoading(true)
    const entryId = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
    setHistory(prev => ([
      ...prev,
      {
        id: entryId,
        question,
        answer: '',
        references: [],
        status: 'pending'
      }
    ]))
    setQ('')
    try {
      const { data } = await api.post<ChatResponse>('/chat', { question, top_k: 6, include_context: true })
      setHistory(prev => prev.map(item => item.id === entryId ? {
        ...item,
        answer: data.answer ?? '',
        references: data.references ?? [],
        status: 'success'
      } : item))
    } catch (e) {
      const detail = isAxiosError(e) ? e.response?.data?.detail : undefined
      const message = typeof detail === 'string' && detail.trim()
        ? detail : 'Не удалось получить ответ. Проверьте подключение и повторите вопрос.'
      setHistory(prev => prev.map(item => item.id === entryId ? {
        ...item,
        status: 'error',
        errorMessage: message
      } : item))
    } finally {
      setLoading(false)
    }
  }

  const hasHistory = history.length > 0

  return (
    <div className="space-y-6">
      <div className="flex gap-2">
        <input
          value={q}
          onChange={e=>setQ(e.target.value)}
          className="border px-3 py-2 min-w-0 flex-1 rounded"
          placeholder="Задайте вопрос..."
          onKeyDown={e => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault()
              ask()
            }
          }}
        />
        <button
          onClick={ask}
          disabled={loading}
          className="px-4 py-2 rounded bg-blue-600 text-white disabled:opacity-60"
        >
          {loading ? '...' : 'Спросить'}
        </button>
      </div>

      {!hasHistory && (
        <div className="bg-white rounded p-6 shadow text-slate-500">
          Задайте вопрос, чтобы начать диалог. История сообщений появится ниже.
        </div>
      )}

      {hasHistory && (
        <div className="space-y-4">
          {history.map(entry => (
            <div key={entry.id} className="bg-white rounded shadow [overflow-wrap:anywhere]">
              <div className="border-b border-slate-100 px-4 py-3">
                <div className="text-xs uppercase tracking-wide text-slate-400">Вы</div>
                <div className="text-slate-800 whitespace-pre-wrap">{entry.question}</div>
              </div>
              <div className="px-4 py-3 space-y-3">
                <div className="text-xs uppercase tracking-wide text-slate-400">Бот</div>
                {entry.status === 'pending' && (
                  <div className="text-slate-500">Мыслю…</div>
                )}
                {entry.status === 'error' && (
                  <div role="alert" className="text-red-600">{entry.errorMessage}</div>
                )}
                {entry.status === 'success' && (
                  <>
                    <div className="whitespace-pre-wrap text-slate-800">{entry.answer || 'Ответ пустой.'}</div>
                    <Sources references={entry.references} />
                  </>
                )}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
