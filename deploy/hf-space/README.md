---
title: Ad Campaign Profit Predictor
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.44.1
app_file: app.py
pinned: false
license: mit
---

# Прогноз прибыли рекламной кампании — Streamlit UI

Frontend для модели предсказания прибыли digital-рекламной кампании.

- **Public Space:** <https://huggingface.co/spaces/novichihin/ad-profit-predictor>
- **Backend (FastAPI на Render):** <https://ad-profit-api.onrender.com>
  - URL задаётся через переменную окружения `API_URL` в Space → Settings → Variables.
- **Source repo:** <https://github.com/hsemlcourse/hseml-group-project-novichihin-1>

> Если API в сонном состоянии (Render free tier), первый запрос занимает ~30 секунд (cold start) — UI показывает спиннер «Пробуждаем API…».
