# RAG Chatbot

Загрузите текстовый документ и задайте вопрос. Рядом с ответом видны имя файла и отрывки, по которым можно проверить вывод модели. В проекте есть два способа индексации. Веб-интерфейс ждёт результат, а для пакетной обработки API возвращает идентификатор фоновой задачи.

[API](backend/server/api/routers/ingest.py) · [Задачи Celery](backend/server/tasks/ingest.py) · [Поиск](backend/server/services/retriever.py) · [Интерфейс React](frontend/src) · [Тесты](backend/tests)

## Как проходит запрос

```mermaid
flowchart LR
    UI[React] -->|POST /ingest| API[FastAPI]
    Client[Клиент API] -->|POST /ingest/jobs| API
    API --> Redis --> Worker[Celery]
    Worker --> Index[Индексация]
    API --> Index
    Index --> Q[Qdrant]
    Index --> D[Файлы с текстом]
    UI -->|POST /chat| Search[Поиск и подготовка ответа]
    Search --> Q
    Search --> D
    Search --> Ollama
```

[Общий обработчик](backend/server/services/documents.py) разбирает Markdown и записывает фрагменты на диск. В Qdrant хранятся векторы и метаданные. Имя и содержимое файла определяют идентификатор документа. Повторная загрузка того же файла обновляет точки с теми же идентификаторами. Изменённый файл создаёт новый документ.

[Обработчик чата](backend/server/api/routers/chat.py) находит кандидатов по векторам и читает исходный текст по идентификаторам. Если доступен CrossEncoder, он уточняет порядок кандидатов. Затем приложение передаёт контекст в Ollama и возвращает ответ с найденными фрагментами.

## Запуск на своём компьютере

Нужны Docker Compose, доступ к реестрам образов и интернет для первой загрузки моделей. Создайте локальный файл настроек из шаблона, если его ещё нет. В PowerShell используйте `Copy-Item .env.example .env`, в Bash — `cp -n .env.example .env`.

```sh
docker compose up -d --build redis qdrant ollama api worker frontend
docker compose exec ollama ollama pull qwen2.5:3b
docker compose ps
```

Откройте [интерфейс](http://localhost:5173) или [Swagger](http://localhost:8010/docs). Загрузите [sample.md](sample.md) и задайте вопрос по одному из его разделов. Проверьте текст цитаты в ответе. Для остановки выполните `docker compose down`. Фрагменты находятся в `backend/data/chunks`, а индексы и веса остаются в томах Docker.

## Фоновая индексация

```sh
curl -F "file=@sample.md" http://localhost:8010/ingest/jobs
```

В Windows используйте `curl.exe`. При ответе HTTP 202 скопируйте поле `job_id` в запрос `GET /ingest/jobs/{job_id}` в Swagger. Дождитесь `SUCCESS` и проверьте число фрагментов в `chunks`. Статус `PENDING` возможен и для неизвестного либо устаревшего идентификатора. При `FAILURE` проверьте `docker compose logs worker`. Состояние очереди и результаты задач хранятся в Redis.

| Запрос | Результат |
| --- | --- |
| `POST /ingest` | Загруженный файл обработан, возвращаются хеш и число фрагментов |
| `POST /ingest/jobs` | Задача принята в очередь. Требуется общий Qdrant и доступ к одним файлам из API и worker |
| `POST /chat` | Поле `question` в JSON. В ответе — `answer` и `references` |
| `GET /health` | Доступность API. Готовность моделей проверяйте запросом к чату |

## Ограничения

- Локальное демо рассчитано на учебные файлы UTF-8. Оба способа загрузки отклоняют ошибочную кодировку, нулевые байты и пустой текст до индексации. Повторная обработка файла с тем же именем и содержимым обновляет существующие точки Qdrant. Фрагменты короче 50 символов отбрасываются. PDF и изображения требуют отдельного извлечения текста.
- Текст фонового задания проходит через Redis. Используйте доверенное окружение. У сервиса нет полноценного разграничения прав, административные маршруты нельзя открывать в интернет.
- Запись на диск и в Qdrant происходит отдельно. При частичном сбое повторите загрузку исходного файла. Поисковые ссылки показывают контекст, достоверность ответа проверяет читатель.
- Для настройки см. [.env.example](.env.example). По умолчанию используются MiniLM, Qdrant и Ollama. Можно отдельно запустить Prometheus, Grafana и Loki через Compose.

## Проверки

```sh
python -m pip install -r backend/requirements.txt
python -m pytest -q backend/tests
cd frontend
npm ci
npm run build
```

[Проверка очереди](backend/tests/test_jobs.py) подменяет отправку в брокер и отдельно исполняет задачу с локальным Qdrant в памяти. [Проверка цитат](backend/tests/test_e2e_ingest_chat.py) использует тестовую генерацию ответа. Для проверки реальной очереди и модели используйте сценарий с Docker выше.
