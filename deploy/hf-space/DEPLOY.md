# Деплой Streamlit UI на Hugging Face Spaces

## 1. Создать Space

1. Открой <https://huggingface.co/new-space>.
2. Поля:
   - **Owner** — твой профиль.
   - **Space name** — `ad-profit-predictor` (или другое).
   - **License** — MIT.
   - **Select SDK** — **Streamlit**.
   - **Hardware** — CPU basic (free).
   - **Visibility** — Public.
3. Нажми **Create Space**. В нашем случае публичный Space создан по адресу: <https://huggingface.co/spaces/novichihin/ad-profit-predictor>.

## 2. Загрузить файлы

Самый простой путь — через UI: на странице Space нажми **Files → Add file → Upload files** и загрузи три файла из этой папки:

- `app.py`
- `requirements.txt`
- `README.md`

После загрузки Space автоматически начнёт сборку (статус **Building**), затем перейдёт в **Running**.

Альтернатива — через git:

```bash
git clone https://huggingface.co/spaces/novichihin/ad-profit-predictor
cd ad-profit-predictor
cp /path/to/repo/deploy/hf-space/{app.py,requirements.txt,README.md} .
git add -A
git commit -m "feat: initial deploy of streamlit ui"
git push
```

## 3. Задать переменную окружения `API_URL`

После того как FastAPI развёрнут на Render (см. `render.yaml`):

1. Открой Space → **Settings → Variables and secrets** → **New variable**.
2. **Name** — `API_URL`.
3. **Value** — `https://ad-profit-api.onrender.com` (без слэша на конце; либо твой собственный URL Render-сервиса).
4. Сохрани. Space автоматически перезапустится с новым окружением.

Если не задать — UI обратится по дефолту к `https://ad-profit-api.onrender.com` (наш публичный сервис).

## 4. Проверить

Открой публичный URL — должна появиться форма на русском. Заполни и нажми **«Рассчитать прибыль»**.

- **Текущий публичный Space:** <https://huggingface.co/spaces/novichihin/ad-profit-predictor>
- Первый запрос займёт ~30 секунд (cold start Render). Дальше — мгновенно.
