import { useEffect, useRef, useState } from 'react'
import { benchmark } from '../demo'
import type { ChatEntry } from '../types'

const exact = benchmark(true)
const prefixes = benchmark(false)

export function Recall() {
  return <details className="experiment">
    <summary>Сравнить поиск · {exact.rows.length} вопросов</summary>
    <p>Для {exact.answerable} вопросов заданы документ и ключевая фраза. Ещё на {exact.unanswerable} вопросов в четырёх учебных файлах нет ответа. Тест проверяет поиск по словам без Qwen, Qdrant и ваших файлов.</p>
    {[exact,prefixes].map((r,i)=><p key={i}>
      <strong>{i ? 'Начала слов' : 'Целые слова'}</strong> · нужный файл первым {r.hits}/{r.answerable} · MRR {r.mrr.toFixed(2).replace('.',',')}
      <br/>Верных цитат — {r.citations}, ошибочных — {r.errors}. Отказов — {r.abstentions}, из них обоснованных — {r.correctAbstentions}.
    </p>)}
    <p>Для MRR берём вопросы с ответом. Первое место даёт 1, второе ½, пропуск 0. Ниже можно сверить первые цитаты двух способов поиска.</p>
    <ol>{exact.rows.map((r,i)=><li key={r.question}><details>
      <summary>{r.question}</summary>
      <small>{r.expected ? 'Ожидается ' + r.expected + ' · «' + r.evidence + '»' : 'Ожидается отказ'}</small>
      {[r, prefixes.rows[i]].map((row,method)=><small key={method}>
        {method ? 'Начала слов' : 'Целые слова'} · {row.found
          ? (row.correct ? 'верно' : 'ошибка') + ' · ' + row.found + ' · «' + row.quote + '»'
          : row.expected ? 'пропуск' : 'верный отказ'}
      </small>)}
    </details></li>)}</ol>
  </details>
}

export function Generation({entry}: {entry:ChatEntry}) {
  const worker = useRef<Worker>()
  const timer = useRef<number>()
  const [status,setStatus] = useState('')
  const [answer,setAnswer] = useState('')
  const [busy,setBusy] = useState(false)
  const supported = window.isSecureContext && window.Worker && window.WebAssembly
  function dispose() {
    worker.current?.terminate()
    worker.current = undefined
    clearTimeout(timer.current)
  }
  useEffect(()=>dispose,[])
  function stop(message:string) {
    dispose()
    setBusy(false)
    setStatus(message)
  }
  function run() {
    if (busy || !supported) return
    setAnswer('')
    setStatus('Загружаю Qwen…')
    setBusy(true)
    try {
      const task = new Worker(new URL('../generation-worker.js',import.meta.url),{type:'module'})
      worker.current = task
      timer.current = window.setTimeout(()=>stop('Превышено время ожидания. Цитата остаётся доступной.'),600000)
      task.onerror = ()=>{ if (task===worker.current) stop('Не удалось запустить модель. Проверьте поддержку WebAssembly.') }
      task.onmessage = ({data})=>{
        if (task!==worker.current) return
        if (data.status) setStatus(data.status)
        else if (data.error) stop(data.error)
        else if (data.choice===0) stop('Модель не нашла подходящей цитаты.')
        else {
          const ref = entry.references[data.choice-1]
          setAnswer(ref.passage||ref.preview)
          stop('Выбор Qwen · ['+data.choice+'] '+ref.filename)
        }
      }
      task.postMessage({
        question:entry.question.slice(0,400),
        sources:entry.references.slice(0,3).map(r=>(r.passage||r.preview).slice(0,600)),
      })
    } catch {stop('В этом браузере не удалось запустить фоновый процесс.')}
  }
  return <details className="experiment">
    <summary>Выбор цитаты локальной моделью · Qwen</summary>
    <p>{supported
      ? 'Qwen сравнит до трёх найденных цитат на этом устройстве. Она может ошибиться при выборе. Первый запуск скачает библиотеку с jsDelivr и Qwen2.5 0.5B с Hugging Face (веса ≈ 512 МБ).'
      : 'Нужны HTTPS, WebAssembly и Web Workers. Дословный поиск доступен без загрузки модели.'}</p>
    {supported && <button className="link" onClick={busy ? ()=>stop('Обработка остановлена.') : run}>
      {busy?'Остановить':'Загрузить модель и выбрать цитату'}
    </button>}
    <p role="status">{status}</p>
    {answer && <blockquote>{answer}</blockquote>}
  </details>
}
