import { useState } from 'react'
import type { Client } from './types'
import Chat from './components/Chat'
import Upload from './components/Upload'

function initialTab() {
  try { return window.localStorage.getItem('rag-ui-tab') === 'upload' } catch { return false }
}

export default function App({client, demo}: {client: Client, demo: boolean}) {
  const [library,setLibrary] = useState(() => !demo && initialTab())
  const [uploading,setUploading] = useState(false)
  function open(value: boolean) {
    setLibrary(value)
    if (!demo) {
      try { window.localStorage.setItem('rag-ui-tab', value ? 'upload' : 'chat') } catch { /* Optional preference */ }
    }
  }
  return <div className="shell">
    <header>
      <h1><svg aria-hidden="true" width="31" height="32" viewBox="0 0 32 32" fill="none" stroke="currentColor" strokeWidth="2.6" strokeLinejoin="round">
        <path d="M2 9l14-6 14 6-14 6zM2 16l14 6 14-6M2 23l14 6 14-6"/>
      </svg>RAG Chatbot</h1>
      <nav aria-label="Разделы">
        <button disabled={uploading} aria-pressed={!library} onClick={() => open(false)}>Диалог</button>
        <button aria-pressed={library} onClick={() => open(true)}>Документы</button>
      </nav>
      <span className="mode">{demo ? 'Демо · Поиск по словам' : 'Поиск по документам · API'}</span>
      <button className="primary" onClick={() => open(true)}>＋ Загрузить файл</button>
    </header>
    <div hidden={library}><Chat client={client} demo={demo} openLibrary={() => open(true)}/></div>
    {library && <Upload client={client} demo={demo} close={() => open(false)} onBusy={setUploading}/>}
  </div>
}
