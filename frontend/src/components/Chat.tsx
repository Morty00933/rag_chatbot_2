import { useState, useRef } from 'react'
import type { ChatEntry, Client, Reference } from '../types'
import { examples, search, samples } from '../demo'
import { Generation, Recall } from './Experiments'

const HISTORY_KEY = 'rag-ui-chat-history'

function loadHistory(): ChatEntry[] {
  try {
    const rows = JSON.parse(window.localStorage.getItem(HISTORY_KEY) ?? '[]')
    if (!Array.isArray(rows)) return []
    return rows.filter(r => r?.id && typeof r.question === 'string' && typeof r.answer === 'string' &&
      r.answer.trim() && Array.isArray(r.references) && r.references.every((ref: Reference) =>
        typeof ref?.filename === 'string' && typeof ref.preview === 'string'))
  } catch { return [] }
}

function excerpt(ref: Reference) {
  const text = ref.context || ref.preview
  const phrase = ref.passage
  const at = phrase ? text.indexOf(phrase) : -1
  if (at < 0 || !phrase) return text || 'Текст недоступен'
  return <>{text.slice(0,at)}<mark>{phrase}</mark>{text.slice(at+phrase.length)}</>
}

function Reader({source, index, demo}: {source?: Reference, index: number, demo: boolean}) {
  if (!source) return <div className="reader blank">
    <h2>Проверка ответа</h2>
    <p>Здесь появится текст найденного фрагмента. Нажмите номер источника в ответе, чтобы сверить цитату.</p>
  </div>
  const name = source.filename && source.filename !== 'unknown' ? source.filename : 'Имя файла неизвестно'
  return <section className="reader">
    <div className="reader-label"><span>Источник [{index + 1}]</span>
      <span>{demo ? 'Совпадение слов' : 'Оценка поиска'} {Number.isFinite(source.score) && source.score.toFixed(3)}</span>
    </div>
    <div className="paper">
      <div className="eyebrow">{Number.isInteger(source.chunk_ord) && source.chunk_ord >= 0 ? 'Фрагмент №' + (source.chunk_ord+1) : 'Фрагмент документа'}</div>
      <h2>{name}</h2>
      {!source.context && <p className="warning">Доступно только сохранённое превью</p>}
      <blockquote>{excerpt(source)}</blockquote>
    </div>
    <div className="note">{demo ? 'Выделена дословная цитата из документа.' : 'Оценка показывает сходство с запросом. Проверьте ответ по тексту.'}</div>
  </section>
}

export default function Chat({client,demo,openLibrary}: {client: Client, demo: boolean, openLibrary: () => void}) {
  const [history, setHistory] = useState<ChatEntry[]>(() => demo ?
    [{id:'first',question:examples[0],...search(examples[0],samples)}] : loadHistory())
  const [entry, setEntry] = useState<ChatEntry|undefined>(history.at(-1))
  const [q,setQ] = useState('')
  const [pending,setPending] = useState(false)
  const [error,setError] = useState('')
  const [notice,setNotice] = useState('')
  const [copy,setCopy] = useState('')
  const [source,setSource] = useState(0)
  const reader = useRef<HTMLDivElement>(null)
  const input = useRef<HTMLTextAreaElement>(null)
  const origin = useRef<{button: HTMLButtonElement, top: number}>()

  function view(item?: ChatEntry) {
    origin.current = undefined
    setEntry(item)
    setSource(0)
    setError('')
    setCopy('')
    setQ('')
    if (!item) input.current?.focus()
  }
  function select(index: number, button: HTMLButtonElement) {
    origin.current = {button, top: button.getBoundingClientRect().top}
    setSource(index)
    requestAnimationFrame(() => {
      const pane = reader.current
      if (!pane || !origin.current) return
      pane.focus({preventScroll:true})
      const target = pane.querySelector('mark') ?? pane.querySelector('.paper') ?? pane
      target.scrollIntoView({block:'nearest'})
      if (target.getBoundingClientRect().top < 54) target.scrollIntoView({block:'start'})
    })
  }
  function returnToChat() {
    const previous = origin.current
    if (!previous?.button.isConnected) {
      input.current?.focus()
      return
    }
    previous.button.focus({preventScroll:true})
    window.scrollBy(0, previous.button.getBoundingClientRect().top - previous.top)
  }
  async function ask(value: string) {
    const question = value.trim()
    if (!question || pending) return
    setPending(true)
    setError('')
    setCopy('')
    setEntry(undefined)
    setQ(question)
    try {
      const row = {id:Date.now().toString(), question, ...await client.ask(question)}
      const updated = [...history,row]
      setHistory(updated)
      view(row)
      if (!demo) {
        try {
          const snapshot = JSON.stringify(updated, (key,v) => key === 'context' ? undefined : v)
          window.localStorage.setItem(HISTORY_KEY,snapshot)
          setNotice('')
        } catch { setNotice('История вопросов не сохранилась на устройстве.') }
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Не удалось получить ответ.')
    } finally { setPending(false) }
  }
  async function copyAnswer() {
    try { await navigator.clipboard.writeText(entry!.answer); setCopy('Скопировано') }
    catch { setCopy('Выделите текст вручную') }
  }
  return <main className="desk">
    <section className="workspace">
      <div className="toolbar">
        <h2>Диалог</h2>
        <select aria-label="История вопросов" value={entry?.id ?? ''} disabled={pending}
          onChange={e => view(history.find(h=>h.id === e.target.value))}>
          <option value="">Новый вопрос</option>
          {[...history].reverse().map(item => <option key={item.id} value={item.id}>{item.question}</option>)}
        </select>
      </div>
      <div className="conversation" aria-live="polite">
        {notice && <p role="status">{notice}</p>}
        {pending && <p role="status">Ищу фрагменты для ответа…</p>}
        {error && <div role="alert">{error} <button className="link" onClick={()=>ask(q)}>Повторить</button></div>}
        {!pending && !entry && !error && <div className="intro">
          <h3>Что нужно найти?</h3>
          <p>Задайте вопрос о документе или <button className="link" onClick={openLibrary}>загрузите файл</button>.</p>
        </div>}
        {entry && <>
          <div className="question">{entry.question}</div>
          <div className="eyebrow">{demo ? 'Поиск по тексту' : 'Ответ модели'}</div>
          <div className="answer">{(demo ? entry.answer.split(/(\[1\])$/) : entry.answer.split(/(\[\d+\])/)).map((text,index) => {
            const n = /^\[(\d+)\]$/.exec(text)
            const i = n ? Number(n[1])-1 : -1
            return entry.references[i] ? <button className="cite" key={index} aria-controls="reader"
              onClick={e => select(i,e.currentTarget)}>{text}</button> : text
          })}</div>
          {entry.references.length > 0 && <div className="sources">
            <h3>Источники поиска · {entry.references.length}</h3>
            {entry.references.map((ref,i) =>
              <button key={i} aria-pressed={i===source} aria-controls="reader" onClick={e => select(i,e.currentTarget)}>
                <span>[{i+1}]</span> {ref.filename || 'Имя файла неизвестно'} <span>↗</span>
              </button>)}
          </div>}
          <button className="copy" onClick={copyAnswer}>{copy || 'Скопировать ответ'}</button>
          {demo && entry.references.length>0 && <Generation key={entry.id} entry={entry}/>}
        </>}
      </div>
      <div className="composer">
        {demo && <Recall/>}
        {demo && <div className="examples">{examples.filter(q=>q !== entry?.question).map(question =>
          <button key={question} disabled={pending} onClick={()=>ask(question)}>{question}</button>)}</div>}
        <form onSubmit={e=>{e.preventDefault(); ask(q)}}>
          <button type="button" className="attach" title="Открыть библиотеку и загрузить файл" aria-label="Добавить документ" onClick={openLibrary}>
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeLinecap="round" strokeWidth="1.8" aria-hidden="true">
              <path d="M20 11L11 20a6 6 0 0 1-8-9l9-9a4 4 0 0 1 6 6L9 17a2 2 0 0 1-3-3l8-8"/>
            </svg>
          </button>
          <textarea aria-label="Вопрос" ref={input} rows={2} placeholder="Задайте вопрос по документам"
            value={q} disabled={pending} onChange={e=>setQ(e.target.value)}
            onKeyDown={e=>{ if(e.key==='Enter' && !e.shiftKey && !e.nativeEvent.isComposing){ e.preventDefault(); ask(q) } }}/>
          <button className="primary" aria-label="Спросить" disabled={!q.trim() || pending}>↑</button>
        </form>
        <div className="note">{demo ? 'Поиск на устройстве. Документы и история очищаются при перезагрузке.' : 'Вопросы, ответы и превью сохраняются в этом браузере.'}</div>
      </div>
    </section>
    <div id="reader" className="source-pane" tabIndex={-1} ref={reader}>
      {entry?.references[source] && <button className="back-to-chat" onClick={returnToChat}>← К диалогу</button>}
      <Reader source={entry?.references[source]} index={source} demo={demo}/>
    </div>
  </main>
}
