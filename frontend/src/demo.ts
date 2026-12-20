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
  // Keep the original separators. A reconstructed paragraph may change the source.
  const chars = Array.from(text)
  let start = 0
  while (start < chars.length) {
    let end = Math.min(start + 900, chars.length)
    if (end < chars.length) {
      for (let i = end - 1; i > start; i--) {
        if (chars[i] === '\n' && (chars[i-1] === '\n' || (chars[i-1] === '\r' && chars[i-2] === '\n'))) {
          end = i + 1
          break
        }
      }
    }
    blocks.push(chars.slice(start, end).join(''))
    start = end
  }
  return blocks
}

export function search(question: string, library: DocumentText[], exact = false): ChatResponse {
  const query = terms(question, exact)
  const ranked: Reference[] = []
  library.forEach(({text, filename}, document_id) => {
    chunks(text).forEach((context, chunk_ord) => {
      let passage = '', score = 0
      for (const line of context.split(/[\r\n]/)) {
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
      if (score >= .5) ranked.push({document_id, filename, chunk_ord, context, preview: Array.from(context).slice(0, 200).join(''), passage, score})
    })
  })
  const references = ranked.sort((a,b) => b.score - a.score).slice(0, 6)
  return {
    answer: references.length ? references[0].passage + ' [1]' : 'В документах нет подходящей цитаты. Уточните ключевые слова или добавьте файл.',
    references,
  }
}

// Each label identifies both the primary file and the part that answers the question.
// Missing labels are deliberate negative controls. Search never sees the labels.
type Case = [question: string, file: string, evidence: string] | [question: string, file: null]
export const cases: Case[] = [
  [examples[0], 'Командировки.md', 'трёх рабочих дней'],
  [examples[1], 'Отпуска.md', 'новые даты в заявке'],
  [examples[2], 'Расходы.txt', 'маршрута и даты отправления'],
  [examples[3], 'Обучение.txt', 'руководитель отдела'],
  ['Какими билетами подтвердить проезд?', 'Расходы.txt', 'маршрута и даты отправления'],
  ['Согласование отпуска', 'Отпуска.md', 'согласуйте их с руководителем'],
  ['Кому передать конспекты?', 'Обучение.txt', 'с командой'],
  ['Как получить деньги за такси?', 'Расходы.txt', 'электронный чек'],
  ['Где оформить заявку на поездку?', 'Командировки.md', 'в календаре поездок'],
  ['С кем согласовать маршрут поездки?', 'Командировки.md', 'маршрут с руководителем'],
  ['Подойдёт электронный билет на поезд?', 'Командировки.md', 'подойдёт электронный билет'],
  ['Нужны ли чеки за проживание?', 'Командировки.md', 'чеки за проживание'],
  ['Где выбрать даты отпуска?', 'Отпуска.md', 'в календаре'],
  ['Чьего подтверждения дождаться при переносе отпуска?', 'Отпуска.md', 'подтверждения руководителя'],
  ['Кому придёт обновлённое приглашение?', 'Отпуска.md', 'Коллегам'],
  ['Какой чек приложить к заявке на такси?', 'Расходы.txt', 'электронный чек'],
  ['Надо ли пояснить цель поездки на такси?', 'Расходы.txt', 'поясните цель поездки'],
  ['Где указать стоимость курса?', 'Обучение.txt', 'В форме'],
  ['Указывать ли даты занятий в форме?', 'Обучение.txt', 'даты занятий'],
  ['Когда поделиться конспектом с командой?', 'Обучение.txt', 'ближайшей встрече'],
  ['Какая сумма суточных за рубежом?', null],
  ['Как восстановить пароль от почты?', null],
  ['Где хранится архив чеков за проживание?', null],
  ['Когда выдают зарплату?', null],
  ['Кто оплачивает обучение?', null],
  ['Какой лимит на такси?', null],
]

export function benchmark(exact: boolean) {
  const rows = cases.map(([question,expected,evidence]) => {
    const sources = search(question, samples, exact).references
    const rank = sources.findIndex(s=>s.filename===expected)+1
    const first = sources[0]
    const correct = rank === 1 && !!evidence && !!first.passage?.includes(evidence)
    return {question, expected, evidence, rank, found:first?.filename, quote:first?.passage, correct}
  })
  const positives = rows.filter(r=>r.expected !== null)
  const negatives = rows.filter(r=>r.expected === null)
  return {
    rows,
    answerable: positives.length,
    hits: positives.filter(r=>r.rank===1).length,
    mrr: positives.reduce((sum,r)=>sum+(r.rank ? 1/r.rank : 0),0)/positives.length,
    citations: positives.filter(r=>r.correct).length,
    errors: rows.filter(r=>r.found && !r.correct).length,
    abstentions: rows.filter(r=>!r.found).length,
    unanswerable: negatives.length,
    correctAbstentions: negatives.filter(r=>!r.found).length,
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
        text = new TextDecoder('utf-8', { fatal: true }).decode(await file.arrayBuffer()).trim()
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
