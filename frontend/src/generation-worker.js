self.onmessage = async ({data:{question,sources}})=>{
  let ready = false
  try {
    const url = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2/dist/transformers.min.js'
    const {pipeline,env} = await import(/* @vite-ignore */ url)
    env.allowLocalModels = false
    env.backends.onnx.wasm.numThreads = 1
    const model = await pipeline('text-generation','onnx-community/Qwen2.5-0.5B-Instruct',{
      revision:'22942cb7d7ba4cc81bb4673549ca4d4614469b5e', dtype:'q8', device:'wasm',
      progress_callback(e) {
        if (e.status==='progress' && e.file.endsWith('.onnx') && Number.isFinite(e.progress)) {
          self.postMessage({status:'Загрузка весов · '+Math.floor(e.progress)+'%'})
        }
      },
    })
    ready = true
    self.postMessage({status:'Сравниваю цитаты на устройстве…'})
    // Restrict decoding to one valid passage number. Zero means abstention.
    const ids = Array.from({length:sources.length+1},(_,i)=>{
      const tokens = model.tokenizer.encode(String(i),{add_special_tokens:false})
      if (tokens.length!==1) throw Error()
      return tokens[0]
    })
    const choose = (_,logits)=>{
      const scores = ids.map(id=>logits.data[id])
      logits.data.fill(-Infinity)
      ids.forEach((id,i)=>{ logits.data[id]=scores[i] })
      return logits
    }
    async function select(passages) {
      const lines = passages.map((s,i)=>'['+(i+1)+'] '+s)
      const [row] = await model([
        {role:'system',content:'Select the single most relevant document for the question. Reply with ONLY its number, e.g. 1 or 2 or 3. Use 0 if no answer.'},
        {role:'user',content:'Question: '+question+'\nDocuments:\n'+lines.join('\n')+'\nNumber:'},
      ], {max_new_tokens:1,logits_processor:[choose],do_sample:false})
      const choice = row.generated_text.at(-1)?.content?.trim()
      if (!/^[0-3]$/.test(choice) || Number(choice)>lines.length) throw Error()
      return Number(choice)
    }
    const choice = await select(sources)
    if (choice && sources.length>1) {
      self.postMessage({status:'Проверяю выбор после перестановки цитат…'})
      const shifted = await select([...sources.slice(1),sources[0]])
      const expected = choice===1 ? sources.length : choice-1
      if (shifted!==expected) {
        self.postMessage({error:'Выбор Qwen меняется при перестановке цитат. Сверьте источники поиска выше.'})
        return
      }
    }
    self.postMessage({choice})
  } catch {
    self.postMessage({error:ready ? 'Ответ получить не удалось. Попробуйте короткий вопрос.' :
      'Модель не загрузилась. Проверьте доступ к Hugging Face и свободную память. Дословный поиск работает отдельно.'})
  }
}
