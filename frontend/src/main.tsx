import { createRoot } from 'react-dom/client'
import App from './App'
import { createDemo } from './demo'
import './index.css'

async function start() {
  const demo = import.meta.env.MODE === 'demo'
  const root = createRoot(document.getElementById('root')!)
  try {
    const client = import.meta.env.MODE === 'demo' ? createDemo() : (await import('./api/backend')).backend
    root.render(<App client={client} demo={demo}/>)
  } catch {
    root.render(<p role="alert">Не удалось загрузить приложение. Обновите страницу.</p>)
  }
}

void start()
