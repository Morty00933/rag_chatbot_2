import type { ChatResponse, Client, Reference } from './types'

export const examples = [
  'Когда сдать авансовый отчёт?',
  'Как перенести отпуск?',
  'Какие билеты приложить за проезд?',
  'Кто согласует обучение?',
]

export const samples = [
  {
    filename: 'Командировки.md',
    text: '1. Оформление поездки\nДо поездки согласуйте даты и маршрут с руководителем. Заявку оформите в календаре поездок.\n\n2. Отчёт о расходах\nСотрудник сдаёт авансовый отчёт в течение трёх рабочих дней после возвращения из командировки.\n\n3. Подтверждающие документы\nПриложите билеты и чеки за проживание. Для поездки на поезде подойдёт электронный билет.'
  },
  {
    filename: 'Отпуска.md',
    text: '1. Заявка\nДля оформления отпуска выберите даты в календаре и согласуйте их с руководителем.\n\n2. Изменение дат\nЧтобы перенести отпуск, укажите новые даты в заявке и дождитесь подтверждения руководителя. Коллегам придёт обновлённое приглашение.'
  },
  {
    filename: 'Расходы.txt',
    text: '1. Оплата проезда\nДля возмещения расходов на проезд приложите билеты с указанием маршрута и даты отправления.\n\n2. Оплата такси\nК заявке на такси приложите электронный чек и поясните цель поездки.'
  },
  {
    filename: 'Обучение.txt',
    text: '1. Выбор курса\nОбучение согласует руководитель отдела. В форме укажите стоимость курса, даты занятий и ожидаемый результат.\n\n2. Завершение курса\nПосле обучения поделитесь конспектом с командой на ближайшей встрече.'
  },
]

type DocumentText = typeof samples[number]

const ignored = new Set('как где когда что кто какие какой какую для мне мой про надо нужно после при это или какой сколько день можно будет'.split(' '))
function terms(value: string, exact = false) {
  return [...new Set((value.toLowerCase().replaceAll('ё', 'е').match(/[\p{L}\d]+/gu) || [])
    .filter(word => word.length >= 3 && !ignored.has(word))
    .map(word => !exact && word.length >= 5 ? word.slice(0, 5) : word))]
}

export function chunks(text: string) {
  const blocks: string[] = []
  let current = ''
  for (const paragraph of text.split(/\n\s*\n/)) {
    if (current && current.length + paragraph.length + 2 > 900) {
      blocks.push(current)
      current = ''
    }
    const symbols = Array.from(paragraph)
    for (let i = 0; i < symbols.length; i += 900) {
      if (i) {
        blocks.push(current)
        current = ''
      }
      current += (current ? '\n\n' : '') + symbols.slice(i, i + 900).join('')
    }
  }
  if (current) blocks.push(current)
  return blocks
}

export function search(question: string, library: DocumentText[], exact = false): ChatResponse {
  const query = terms(question, exact)
  const ranked: Reference[] = []
  library.forEach(({text, filename}, document_id) => {
    chunks(text).forEach((context, chunk_ord) => {
      let passage = '', score = 0
      for (const line of context.split('\n')) {
        if (/^(?:#{1,6}\s|\d+\.\s)/.test(line) && line.length < 45 && context.includes('\n')) continue
        for (const sentence of line.split(/(?<=[.!?])\s+/)) {
          const words = terms(sentence, exact)
          const matches = query.filter(t => words.includes(t)).length
          if (matches > 0 && matches / query.length > score) {
            passage = sentence.trim()
            score = matches / query.length
          }
        }
      }
      if (score >= .5) ranked.push({document_id, filename, chunk_ord, context, preview: context.slice(0, 200), passage, score})
    })
  })
  const references = ranked.sort((a,b) => b.score - a.score).slice(0, 6)
  return {
    answer: references.length ? references[0].passage + ' [1]' : 'В документах нет подходящей цитаты. Уточните ключевые слова или добавьте файл.',
    references,
  }
}

// Fixed relevance judgements for the question, not the ranking from the retriever.
export const cases: [string, string][] = [
  [examples[0], 'Командировки.md'], [examples[1], 'Отпуска.md'],
  [examples[2], 'Расходы.txt'], [examples[3], 'Обучение.txt'],
  ['Какими билетами подтвердить проезд?', 'Расходы.txt'],
  ['Согласование отпуска', 'Отпуска.md'],
  ['Кому передать конспекты?', 'Обучение.txt'],
  ['Как получить деньги за такси?', 'Расходы.txt'],
]

export function benchmark(exact: boolean) {
  const rows = cases.map(([question,expected]) => {
    const sources = search(question, samples, exact).references
    const rank = sources.findIndex(s=>s.filename===expected)+1
    return {question,expected,rank,found:sources[0]?.filename}
  })
  return {
    rows,
    hits: rows.filter(r=>r.rank===1).length,
    mrr: rows.reduce((sum,r)=>sum+(r.rank ? 1/r.rank : 0),0)/rows.length,
  }
}

export function createDemo(): Client {
  const library = [...samples]
  const summary = ({filename, text}: DocumentText) => ({filename, chunks: chunks(text).length})
  return {
    async documents() { return library.map(summary) },
    async ask(question) { return search(question, library) },
    async upload(file, progress) {
      if (file.size > 256 * 1024) throw Error('Для демо нужен файл до 256 КБ.')
      let text: string
      try {
        text = new TextDecoder('utf-8', { fatal: true }).decode(await file.arrayBuffer()).replace(/\r\n?/g, '\n').trim()
      } catch {
        throw Error('Не удалось прочитать файл. Проверьте кодировку UTF-8.')
      }
      if (text.includes('\0') || text.length < 50) throw Error('Нужен обычный текст от 50 символов без нулевых байтов.')
      const previous = library.find(doc => doc.filename === file.name)
      if (previous) {
        if (previous.text === text) return summary(previous)
        throw Error('Такое имя уже занято. Переименуйте файл.')
      }
      if (library.length >= samples.length + 10) throw Error('В демо можно добавить 10 файлов. Обновите страницу для сброса.')
      const doc = {filename: file.name, text}
      library.push(doc)
      progress(100)
      return summary(doc)
    },
  }
}
