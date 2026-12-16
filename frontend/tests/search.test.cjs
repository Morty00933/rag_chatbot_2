const test = require('node:test')
const assert = require('node:assert/strict')
const { createDemo, search, samples, examples, chunks } = require('../dist-check/demo.js')

test('each example quotes a source in the correct file', () => {
  const sources = ['Командировки.md','Отпуска.md','Расходы.txt','Обучение.txt']
  examples.forEach((question,i) => {
    const { answer,references } = search(question,samples)
    const source = references[0]
    assert.equal(source.filename,sources[i])
    assert.equal(answer,source.passage+' [1]')
    assert.ok(source.context.includes(source.passage))
    assert.ok(source.preview.length <= 200)
  })
})

test('normalizes spelling, never invents citations on no match', () => {
  assert.match(search('АВАНСОВЫЙ ОТЧЕТ',samples).answer,/трёх рабочих дней/)
  for (const q of ['', 'где?', 'Какой цвет у автомобиля?', 'обучение в космическом театре оперы']) {
    assert.equal(search(q,samples).references.length,0)
  }
})

test('a ticket question presents both relevant excerpts', () => {
  const {references} = search('Какие билеты приложить за проезд?',samples)
  assert.deepEqual(references.map(x => x.filename), ['Расходы.txt','Командировки.md'])
  assert.ok(references[0].score > references[1].score)
})

test('duplicate uploads are idempotent and edits need a new name', async () => {
  const demo = createDemo()
  const file = new File(['Собрание начнётся в девять утра в конференц-зале на первом этаже.'], 'Зал.txt')
  await demo.upload(file,()=>{})
  await demo.upload(file,()=>{})
  assert.equal((await demo.documents()).length,5)
  assert.match((await demo.ask('Когда собрание?')).answer,/девять/)
  await assert.rejects(demo.upload(new File([samples[0].text],file.name),()=>{}),/имя/)
  assert.equal((await createDemo().documents()).length,4)
})

test('invalid text, oversized uploads, and empty files leave no index entries', async () => {
  const demo = createDemo()
  for (const content of ['', 'short', 'x'.repeat(256*1024+1), 'x'.repeat(50)+'\0', new Uint8Array([0xFF])]) {
    await assert.rejects(demo.upload(new File([content],'bad.txt'),()=>{}))
  }
  assert.equal((await demo.documents()).length,4)
})

test('long text preserves codepoints and limits results to six chunks', () => {
  const text = 'проверка '.repeat(1200)
  assert.equal(chunks(text).join(''),text)
  assert.equal(search('проверка',[{text,filename:'тест.md'}]).references.length,6)
  assert.equal(chunks('a'.repeat(899)+'🐙b')[0].endsWith('🐙'),true)
})
