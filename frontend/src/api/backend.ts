import { isAxiosError } from 'axios'
import type { ChatResponse, Client, SourceDocument } from '../types'
import { api } from './client'

api.interceptors.response.use(undefined, (error: unknown) => {
  if (!isAxiosError(error)) return Promise.reject(error)
  const status = error.response?.status
  const detail = error.response?.data?.detail
  const message = typeof detail === 'string' ? detail : 'Проверьте доступность API и повторите запрос.'
  return Promise.reject(Error(status ? 'HTTP ' + status + ' · ' + message : message))
})

export const backend: Client = {
  async ask(question) {
    const { data } = await api.post<ChatResponse>('/chat', { question, top_k: 6, include_context: true })
    if (!Array.isArray(data.references) || !data.answer?.trim()) throw Error('API вернул неполный ответ.')
    return data
  },
  async documents() {
    const { data } = await api.get<{documents: SourceDocument[]}>('/admin/documents')
    if (!Array.isArray(data.documents)) throw Error('Не удалось получить список документов.')
    return data.documents
  },
  async upload(file, progress) {
    const form = new FormData()
    form.append('file', file)
    const {data} = await api.post<SourceDocument>('/ingest', form, {
      headers: { 'Content-Type': 'multipart/form-data' },
      onUploadProgress: e => {
        if (e.total) progress(Math.min(100, Math.round(100 * e.loaded / e.total)))
      },
    })
    if (!data.filename || !data.chunks) throw Error('API не подтвердил индексацию файла.')
    return data
  },
}
