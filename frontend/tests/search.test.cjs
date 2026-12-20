const test = require('node:test')
const assert = require('node:assert/strict')
const { createDemo, search, samples, examples, chunks, benchmark } = require('../dist-check/demo.js')

test('Qwen worker only selects existing sources, can abstain and reports download errors', async()=>{
  const source = require('node:fs').readFileSync('src/generation-worker.js','utf8')
  const execute = new Function('self','runtime',source.replace('await import(/* @vite-ignore */ url)','await runtime()'))
  async function run(choice) {
    const messages=[]
    const self={postMessage:m=>messages.push(m)}
    const model = async (prompt,options)=>{
      const logits={data:Float32Array.from([1,2,3,4,5])}
      options.logits_processor[0]([],logits)
      assert.deepEqual([...logits.data],[1,2,3,-Infinity,-Infinity])
      return [{generated_text:[{content:Array.isArray(choice) ? choice.shift() : choice}]}]
    }
    model.tokenizer={encode:s=>[Number(s)]}
    execute(self,async()=>{
      if(choice===null) throw Error('offline')
      return {pipeline:async()=>model,env:{backends:{onnx:{wasm:{}}}}}
    })
    await self.onmessage({data:{question:'Кто?',sources:['А','Б']}})
    return messages.at(-1)
  }
  assert.deepEqual(await run(['2','1']),{choice:2})
  assert.match((await run('1')).error,/перестановке цитат/)
  assert.match((await run(['1','0'])).error,/перестановке цитат/)
  assert.deepEqual(await run('0'),{choice:0})
  for(const s of ['3','2 придуманный ответ','']) assert.match((await run(s)).error,/Ответ получить не удалось/)
  assert.match((await run(null)).error,/Модель не загрузилась/)
})

test('Fixed primary-source labels cover both retrieval methods including misses',()=>{
  const a=benchmark(true), b=benchmark(false)
  assert.equal(a.rows.slice(0,8).filter(r=>r.rank===1).length,5)
  assert.equal(b.rows.slice(0,8).filter(r=>r.rank===1).length,6)
  assert.equal(a.hits,15)
  assert.equal(b.hits,18)
  assert.equal(a.mrr,15/20)
  assert.equal(b.mrr,18/20)
  assert.equal(a.rows[4].rank,0)
  assert.equal(b.rows[4].rank,1)
  assert.equal(b.rows[7].rank,0)
})

test('positive and negative controls count wrong quotes separately from abstentions',()=>{
  for (const exact of [true,false]) {
    const result = benchmark(exact)
    assert.equal(result.answerable,20)
    assert.equal(result.unanswerable,6)
    assert.equal(new Set(result.rows.map(r=>r.question)).size,26)
    assert.equal(result.citations,exact?15:18)
    assert.equal(result.abstentions,exact?9:6)
    assert.equal(result.correctAbstentions,4)
    assert.equal(result.errors,2)
    assert.equal(result.citations + result.errors + result.abstentions,26)
    for (const row of result.rows) {
      if (row.expected) assert.ok(samples.find(s=>s.filename===row.expected)?.text.includes(row.evidence))
      for (const ref of search(row.question,samples,exact).references) {
        const doc = samples[ref.document_id]
        assert.equal(ref.filename,doc.filename)
        assert.ok(doc.text.includes(ref.context))
        assert.ok(ref.context.includes(ref.passage))
        assert.ok(ref.context.startsWith(ref.preview))
      }
    }
  }
})

test('user uploads preserve exact quotes, Unicode and original line breaks', async()=>{
  const demo = createDemo()
  const text = 'А'.repeat(199) + '🍉' + '\r\n\r\n\r\nПеренесите журнал на верхнюю полку.\n \nСтарый журнал хранится отдельно.'
  await demo.upload(new File([text],'Журнал.md'),()=>{})
  const {references:[ref]} = await demo.ask('Куда перенести журнал?')
  assert.equal(ref.filename,'Журнал.md')
  assert.equal(ref.context,text)
  assert.ok(ref.preview.endsWith('🍉'))
  assert.equal(ref.passage,'Перенесите журнал на верхнюю полку.')
  assert.equal(chunks(text.repeat(23)).join(''),text.repeat(23))
})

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
