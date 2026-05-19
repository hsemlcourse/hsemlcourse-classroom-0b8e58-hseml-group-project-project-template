"""Streamlit UI для прогноза прибыли рекламной кампании (Hugging Face Space).

Точка входа публичного Hugging Face Space. Зеркалит ``src/ui/app.py`` из основного
репозитория; отличие — ``API_URL`` по умолчанию указывает на публичный FastAPI на Render.

Настройка в Space → Settings → Variables:
    API_URL = https://ad-profit-api.onrender.com
"""

from __future__ import annotations

import os

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "https://ad-profit-api.onrender.com")

PLATFORM_OPTS = ["Facebook", "Google", "TikTok", "Instagram", "LinkedIn", "Twitter"]
AD_PLACEMENT_OPTS = ["Feed", "Search", "Stories", "Sidebar", "Banner"]
DEVICE_OPTS = ["Mobile", "Desktop", "Tablet"]
OS_OPTS = ["Android", "iOS", "Windows", "macOS"]
OBJECTIVE_OPTS = ["Lead Generation", "Engagement", "Conversion", "Brand Awareness"]
INDUSTRY_OPTS = ["E-commerce", "Finance", "Gaming", "Healthcare", "Technology", "Education"]
BUDGET_OPTS = ["Low", "Medium", "High"]
FORMAT_OPTS = ["Text", "Image", "Video", "Carousel"]
SIZE_OPTS = ["728x90", "320x50", "300x250", "160x600", "970x250"]
COPY_LEN_OPTS = ["Short", "Medium", "Long"]
EMOTION_OPTS = ["Curiosity", "Neutral", "Excitement", "Urgency", "Trust"]
AGE_OPTS = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
GENDER_OPTS = ["Male", "Female", "All"]
INTEREST_OPTS = ["Shoppers", "Business Professionals", "Tech Enthusiasts", "Gamers"]
INCOME_OPTS = ["<$50K", "$50K-$100K", ">$100K"]
INTENT_OPTS = ["Low", "Medium", "High"]
DOW_OPTS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# Подписи на русском для select-полей; в API уходит исходное английское значение
# (модель училась на тех же английских строках из датасета).
RU_LABELS: dict[str, dict[str, str]] = {
    "objective": {
        "Lead Generation": "Привлечение лидов",
        "Engagement": "Вовлечение",
        "Conversion": "Конверсия",
        "Brand Awareness": "Узнаваемость бренда",
    },
    "industry": {
        "E-commerce": "E-commerce",
        "Finance": "Финансы",
        "Gaming": "Гейминг",
        "Healthcare": "Здравоохранение",
        "Technology": "Технологии",
        "Education": "Образование",
    },
    "budget": {"Low": "Низкий", "Medium": "Средний", "High": "Высокий"},
    "format": {"Text": "Текст", "Image": "Картинка", "Video": "Видео", "Carousel": "Карусель"},
    "copy_len": {"Short": "Короткий", "Medium": "Средний", "Long": "Длинный"},
    "emotion": {
        "Curiosity": "Любопытство",
        "Neutral": "Нейтральная",
        "Excitement": "Восторг",
        "Urgency": "Срочность",
        "Trust": "Доверие",
    },
    "gender": {"Male": "Мужской", "Female": "Женский", "All": "Все"},
    "interest": {
        "Shoppers": "Покупатели",
        "Business Professionals": "Бизнес-аудитория",
        "Tech Enthusiasts": "Технологии",
        "Gamers": "Геймеры",
    },
    "income": {"<$50K": "< $50K", "$50K-$100K": "$50K-$100K", ">$100K": "> $100K"},
    "intent": {"Low": "Низкое", "Medium": "Среднее", "High": "Высокое"},
    "device": {"Mobile": "Mobile", "Desktop": "Desktop", "Tablet": "Tablet"},
    "placement": {
        "Feed": "Лента",
        "Search": "Поиск",
        "Stories": "Stories",
        "Sidebar": "Боковая панель",
        "Banner": "Баннер",
    },
    "dow": {
        "Monday": "Понедельник",
        "Tuesday": "Вторник",
        "Wednesday": "Среда",
        "Thursday": "Четверг",
        "Friday": "Пятница",
        "Saturday": "Суббота",
        "Sunday": "Воскресенье",
    },
    "age": {a: a for a in AGE_OPTS},
}


def ru(group: str):
    mapping = RU_LABELS.get(group, {})
    return lambda v: mapping.get(v, v)


st.set_page_config(page_title="Прогноз прибыли рекламной кампании", layout="wide")
st.title("Прогноз прибыли рекламной кампании")
st.markdown(
    "Предскажите прибыль рекламной кампании по параметрам таргетинга, креатива и аукциона. "
    f"Бэкенд: `{API_URL}`"
)

col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("Параметры кампании")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("**Канал и размещение**")
        platform = st.selectbox("Платформа", PLATFORM_OPTS)
        ad_placement = st.selectbox("Размещение", AD_PLACEMENT_OPTS, format_func=ru("placement"))
        device_type = st.selectbox("Тип устройства", DEVICE_OPTS, format_func=ru("device"))
        operating_system = st.selectbox("ОС", OS_OPTS)
        campaign_objective = st.selectbox("Цель кампании", OBJECTIVE_OPTS, format_func=ru("objective"))
        industry_vertical = st.selectbox("Индустрия", INDUSTRY_OPTS, format_func=ru("industry"))
        budget_tier = st.selectbox("Бюджет", BUDGET_OPTS, format_func=ru("budget"))

    with c2:
        st.markdown("**Креатив**")
        creative_format = st.selectbox("Формат", FORMAT_OPTS, format_func=ru("format"))
        creative_size = st.selectbox("Размер", SIZE_OPTS)
        ad_copy_length = st.selectbox("Длина текста", COPY_LEN_OPTS, format_func=ru("copy_len"))
        creative_emotion = st.selectbox("Эмоция", EMOTION_OPTS, format_func=ru("emotion"))
        has_call_to_action = st.checkbox("Есть призыв к действию (CTA)", value=True)
        creative_age_days = st.number_input("Возраст креатива (дни)", min_value=0, max_value=1000, value=30)

    with c3:
        st.markdown("**Аудитория**")
        target_audience_age = st.selectbox("Возрастная группа", AGE_OPTS)
        target_audience_gender = st.selectbox("Пол", GENDER_OPTS, format_func=ru("gender"))
        audience_interest_category = st.selectbox("Интересы", INTEREST_OPTS, format_func=ru("interest"))
        income_bracket = st.selectbox("Доход", INCOME_OPTS, format_func=ru("income"))
        purchase_intent_score = st.selectbox("Намерение к покупке", INTENT_OPTS, format_func=ru("intent"))
        retargeting_flag = st.checkbox("Ретаргетинг", value=False)

    st.markdown("---")
    c4, c5 = st.columns(2)

    with c4:
        st.markdown("**Время и сезонность**")
        start_date = st.date_input("Дата старта")
        day_of_week = st.selectbox("День недели", DOW_OPTS, format_func=ru("dow"))
        quarter = st.number_input("Квартал", min_value=1, max_value=4, value=2)
        hour_of_day = st.number_input("Час дня", min_value=0, max_value=23, value=14)
        campaign_day = st.number_input("День кампании", min_value=1, max_value=365, value=10)

    with c5:
        st.markdown("**Метрики трафика**")
        quality_score = st.number_input("Quality score", min_value=1, max_value=10, value=7)
        impressions = st.number_input("Показы", min_value=0, value=50000)
        clicks = st.number_input("Клики", min_value=0, value=500)
        conversions = st.number_input("Конверсии", min_value=0, value=20)
        bounce_rate = st.number_input("Bounce rate (%)", min_value=0.0, max_value=100.0, value=45.0)
        avg_session_duration_seconds = st.number_input("Ср. длительность сессии (сек)", min_value=0.0, value=120.0)
        pages_per_session = st.number_input("Страниц за сессию", min_value=0.0, value=3.5)
        ctr = st.number_input("CTR (%)", min_value=0.0, value=1.0)
        conversion_rate = st.number_input("Conversion rate (%)", min_value=0.0, value=4.0)

    predict_clicked = st.button("Рассчитать прибыль", type="primary", use_container_width=True)

with col_right:
    st.subheader("Результат")

    if predict_clicked:
        payload = {
            "start_date": str(start_date),
            "campaign_objective": campaign_objective,
            "platform": platform,
            "ad_placement": ad_placement,
            "device_type": device_type,
            "operating_system": operating_system,
            "creative_format": creative_format,
            "creative_size": creative_size,
            "ad_copy_length": ad_copy_length,
            "creative_emotion": creative_emotion,
            "target_audience_age": target_audience_age,
            "target_audience_gender": target_audience_gender,
            "audience_interest_category": audience_interest_category,
            "income_bracket": income_bracket,
            "purchase_intent_score": purchase_intent_score,
            "day_of_week": day_of_week,
            "industry_vertical": industry_vertical,
            "budget_tier": budget_tier,
            "has_call_to_action": has_call_to_action,
            "retargeting_flag": retargeting_flag,
            "creative_age_days": creative_age_days,
            "quarter": float(quarter),
            "hour_of_day": float(hour_of_day),
            "campaign_day": float(campaign_day),
            "quality_score": float(quality_score),
            "impressions": float(impressions),
            "clicks": float(clicks),
            "conversions": float(conversions),
            "bounce_rate": bounce_rate,
            "avg_session_duration_seconds": avg_session_duration_seconds,
            "pages_per_session": pages_per_session,
            "CTR": ctr,
            "conversion_rate": conversion_rate,
        }

        try:
            with st.spinner("Пробуждаем API (free tier Render: cold start ~30 сек)…"):
                resp = requests.post(f"{API_URL}/predict", json=payload, timeout=60)
            resp.raise_for_status()
            result = resp.json()
            profit = result["profit_prediction"]

            if profit >= 0:
                st.success(f"Прогноз прибыли: **${profit:,.2f}**")
            else:
                st.error(f"Прогноз прибыли: **${profit:,.2f}** (убыточная кампания)")
        except requests.ConnectionError:
            st.error(
                f"Не удалось подключиться к API ({API_URL}). На бесплатном плане Render сервис "
                "засыпает после 15 минут — первый запрос может занять ~30 секунд."
            )
        except requests.Timeout:
            st.error("API не ответил за 60 секунд (вероятно, cold start). Попробуйте ещё раз.")
        except requests.HTTPError as e:
            st.error(f"Ошибка API: {e.response.status_code} — {e.response.text}")
        except Exception as e:
            st.error(f"Ошибка: {e}")

    st.markdown("---")
    st.subheader("Важность признаков (Permutation Importance)")
    st.caption("Топ-10 признаков по росту RMSE при перемешивании на val-выборке (CP2). По оси X — log10(importance): разрыв между лидером и остальными ~100–300×, оригинальные значения видны во всплывающей подсказке.")

    importance_data = {
        "Признак": [
            "conversions", "industry_vertical", "income_bracket",
            "creative_age_days", "clicks", "avg_session_duration_seconds",
            "campaign_objective", "hour_of_day", "CTR", "creative_emotion",
        ],
        "Importance": [
            76500.0, 7514.0, 4785.9,
            661.4, 542.6, 296.2,
            289.2, 277.1, 231.5, 226.0,
        ],
    }
    df_imp = pd.DataFrame(importance_data)
    df_imp["log_importance"] = np.log10(df_imp["Importance"])

    chart = (
        alt.Chart(df_imp)
        .mark_bar(color="#4C78A8")
        .encode(
            x=alt.X(
                "log_importance:Q",
                title="log10(рост RMSE при перемешивании)",
                axis=alt.Axis(format=".1f"),
            ),
            y=alt.Y("Признак:N", sort="-x", title=None),
            tooltip=[
                alt.Tooltip("Признак:N", title="Признак"),
                alt.Tooltip("Importance:Q", format=",.1f", title="Importance"),
            ],
        )
        .properties(height=320)
    )
    st.altair_chart(chart, use_container_width=True)

    st.markdown("---")
    st.subheader("О модели")
    st.markdown(
        """
- **Модель:** GradientBoostingRegressor (sklearn)
- **Эксперимент:** exp03_tree_tuned (CP2)
- **Val RMSE:** 26 778
- **Test RMSE:** 64 019 | **R²:** 0.733
- **SEED:** 42
"""
    )
