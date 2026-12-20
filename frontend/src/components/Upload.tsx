import { useEffect, useRef, useState } from 'react'
import type { Client, SourceDocument } from '../types'

export default function Upload({client, demo, close, onBusy}: {
  client: Client, demo: boolean, close: () => void, onBusy: (busy: boolean) => void
}) {
  const [docs, setDocs] = useState<SourceDocument[]>([])
  const [query, setQuery] = useState('')
  const [loading,setLoading] = useState(false)
  const [listError, setListError] = useState('')
  const [error,setError] = useState('')
  const [progress,setProgress] = useState<number|null>(null)
  const [saved,setSaved] = useState<SourceDocument>()
  const [file,setFile] = useState<File>()
  const input = useRef<HTMLInputElement>(null)
  const [revision, refresh] = useState(0)

  useEffect(() => {
    let current = true
    setLoading(true)
    setListError('')
    client.documents()
      .then(rows => { if (current) setDocs(rows) })
      .catch(e => { if (current) setListError(e.message) })
      .finally(() => { if (current) setLoading(false) })
    return () => { current = false }
  }, [revision, client])

  async function send() {
    if (!file || progress !== null) return
    onBusy(true)
    setProgress(0)
    setError('')
    try {
      const row = await client.upload(file,setProgress)
      setSaved(row)
      setFile(undefined)
      if (input.current) input.current.value = ''
      setQuery('')
      refresh(x => x+1)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Ошибка загрузки. Проверьте файл и повторите попытку.')
    } finally { setProgress(null); onBusy(false) }
  }
  const matches = docs.filter(doc => doc.filename.toLowerCase().includes(query.trim().toLowerCase()))
  return <main className="desk library">
    <section className="workspace">
      <h2>База знаний</h2>
      <input type="search" placeholder="Поиск по имени файла" aria-label="Поиск по имени файла" value={query} onChange={e => setQuery(e.target.value)}/>
      {loading ? <p role="status">Загружаю список…</p> : listError ? <div role="alert">{listError} <button className="link" onClick={() => refresh(x=>x+1)}>Повторить</button></div>
        : !matches.length ? <p>{docs.length ? 'Совпадений нет.' : 'Добавьте первый документ.'}</p> :
          <table><thead><tr><th>Документ</th><th>Фрагменты</th><th>Статус</th></tr></thead>
            <tbody>{matches.map(({filename,chunks},i) => <tr key={i}>
              <td>{filename}</td><td>{chunks}</td><td>{demo ? 'В поиске' : 'Сохранён'}</td>
            </tr>)}</tbody>
          </table>}
      {!demo && docs.length>0 && <p className="note">Здесь показаны сохранённые файлы. Подтверждение индексации приходит при загрузке.</p>}
      <button className="link" disabled={progress !== null} onClick={close}>← К диалогу</button>
    </section>
    <section className="reader">
      <div className="paper">
        <h2>Добавить документ</h2>
        <p>Текстовый файл в UTF-8. {demo ? 'От 50 символов до 256 КБ. Документ остаётся в памяти вкладки до перезагрузки.' : 'Файл будет отправлен на сервер для индексации.'}</p>
        <input ref={input} aria-label="Выберите файл" type="file" disabled={progress !== null} onChange={e => {
          setFile(e.target.files?.[0]); setError(''); setSaved(undefined)
        }}/>
        <button className="primary" disabled={!file || progress !== null} onClick={send}>Добавить в поиск</button>
        {progress !== null && <p role="status">{progress === 100 ? 'Индексация…' : 'Загрузка ' + progress + '%'}</p>}
        {error && <p role="alert">{error}</p>}
        {saved && <div role="status"><p>{saved.filename} · Фрагментов в индексе — {saved.chunks}</p>
          <button className="link" onClick={close}>Задать вопрос →</button></div>}
      </div>
    </section>
  </main>
}
