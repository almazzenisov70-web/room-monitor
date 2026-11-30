"""Табло микроклимата кабинета.

Запуск:  streamlit run app.py

Работает в двух режимах:
- есть файл data.csv (колонки: time,temp,hum,co2,light) -> показывает реальные данные;
- файла нет -> показывает тестовые данные, чтобы можно было настроить вид заранее.

Прогноз:
- если рядом лежат model_co2.joblib и features.joblib (их создаёт train.py) -> прогноз делает ИИ;
- иначе -> простой прогноз по тренду последних 30 минут (временная заглушка).
"""
import os

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

try:
    from streamlit_autorefresh import st_autorefresh
except ImportError:  # библиотека необязательна
    st_autorefresh = None

DATA_FILE = "data.csv"
MODEL_FILE = "model_co2.joblib"
FEATURES_FILE = "features.joblib"

COLS = ["temp", "hum", "co2", "light"]
TITLES = {
    "temp": "Температура, °C",
    "hum": "Влажность, %",
    "co2": "CO₂, ppm",
    "light": "Освещённость, лк",
}
HORIZON_STEPS = 6  # 6 шагов по 5 минут = прогноз на 30 минут

st.set_page_config(page_title="Микроклимат кабинета", page_icon="🏫", layout="wide")


# ---------------------------------------------------------------- данные
@st.cache_data(ttl=60)
def demo_data():
    """Придуманные данные за 3 суток: на уроках CO2 и температура растут."""
    idx = pd.date_range(end=pd.Timestamp.now().floor("5min"), periods=3 * 24 * 12, freq="5min")
    rng = np.random.default_rng(42)
    h = idx.hour + idx.minute / 60
    lessons = ((h >= 8) & (h <= 15) & (idx.weekday < 5)).astype(float)
    lessons = pd.Series(lessons, index=idx).rolling(12, min_periods=1).mean()
    daylight = pd.Series(((h >= 7) & (h <= 18)).astype(float), index=idx).rolling(6, min_periods=1).mean()

    df = pd.DataFrame(index=idx)
    df["temp"] = 20.5 + 3 * lessons + rng.normal(0, 0.15, len(idx))
    df["hum"] = 45 - 6 * lessons + rng.normal(0, 0.8, len(idx))
    df["co2"] = 450 + 900 * lessons + rng.normal(0, 20, len(idx))
    df["light"] = 30 + 400 * daylight + rng.normal(0, 10, len(idx))
    return df.clip(lower=0)


def clean(df):
    """Выбрасываем явный мусор: пустые значения и невозможные цифры."""
    df = df[COLS].apply(pd.to_numeric, errors="coerce")
    ok = (
        df["co2"].between(300, 10000)
        & df["temp"].between(-10, 60)
        & df["hum"].between(0, 100)
        & df["light"].ge(0)
    )
    return df[ok]


@st.cache_data(ttl=5)
def load_real():
    df = pd.read_csv(DATA_FILE, parse_dates=["time"])
    df = df.set_index("time").sort_index()
    return clean(df)


# ---------------------------------------------------------------- прогноз
def make_features(d):
    """Те же признаки, что и в train.py (важно, чтобы они совпадали!)."""
    d = d.copy()
    d["hour"] = d.index.hour
    d["weekday"] = d.index.weekday
    for c in COLS:
        for lag in (1, 2, 3):
            d[f"{c}_lag{lag}"] = d[c].shift(lag)
    return d.dropna()


@st.cache_resource(ttl=600)
def load_model():
    import joblib

    return joblib.load(MODEL_FILE), joblib.load(FEATURES_FILE)


def forecast_co2(d):
    """Возвращает (прогноз CO2 через 30 минут, чем он получен)."""
    if os.path.exists(MODEL_FILE) and os.path.exists(FEATURES_FILE):
        try:
            model, feats = load_model()
            x = make_features(d)
            if len(x):
                return float(model.predict(x[feats].tail(1))[0]), "модель ИИ"
        except Exception as e:
            st.sidebar.warning(f"Модель не сработала ({e}). Использую простой тренд.")

    recent = d["co2"].tail(6)
    if len(recent) >= 3:
        slope = np.polyfit(np.arange(len(recent)), recent.values, 1)[0]
        pred = max(0.0, float(recent.iloc[-1] + slope * HORIZON_STEPS))
        return pred, "простой тренд (ИИ ещё не обучен)"
    return None, "мало данных"


def advice(co2_now, co2_pred, temp, hum):
    """Советы по текущим значениям и прогнозу. Возвращает список (уровень, текст)."""
    tips = []
    if co2_now >= 1500:
        tips.append(("error", "CO₂ очень высокий (выше 1500 ppm): срочно проветрите кабинет."))
    elif co2_now >= 1000:
        tips.append(("warning", "CO₂ выше нормы (больше 1000 ppm): откройте окно или дверь."))
    elif co2_pred is not None and co2_pred >= 1000:
        tips.append(("warning", "Скоро CO₂ превысит 1000 ppm: лучше проветрить заранее."))

    if temp > 25:
        tips.append(("warning", "В кабинете жарко: откройте окно или включите кондиционер."))
    elif temp < 19:
        tips.append(("warning", "В кабинете прохладно: проверьте отопление."))

    if hum < 30:
        tips.append(("info", "Воздух слишком сухой: помогут увлажнитель или влажная уборка."))
    elif hum > 60:
        tips.append(("info", "Влажность повышена: проветрите помещение."))

    if not tips:
        tips.append(("success", "Все показатели в норме."))
    return tips


# ---------------------------------------------------------------- боковая панель
st.sidebar.header("Настройки")
refresh_sec = st.sidebar.slider("Обновлять каждые, сек", 5, 60, 10)
hours = st.sidebar.slider("Показывать за последние, часов", 1, 72, 6)
force_demo = st.sidebar.checkbox(
    "Тестовые данные (демо)", value=not os.path.exists(DATA_FILE), key="demo"
)
if st_autorefresh is not None:
    st_autorefresh(interval=refresh_sec * 1000, key="auto_refresh")
else:
    st.sidebar.caption("Для автообновления: pip install streamlit-autorefresh")

# ---------------------------------------------------------------- загрузка
use_demo = force_demo
if not use_demo:
    try:
        raw = load_real()
        if len(raw) < 3:
            raise ValueError("пока слишком мало записей")
    except Exception as e:
        st.sidebar.error(f"Не удалось прочитать {DATA_FILE}: {e}")
        use_demo = True

if use_demo:
    raw = demo_data()
    st.info("Сейчас показаны тестовые данные. Когда машинка начнёт записывать data.csv, "
            "выключите «Тестовые данные» в боковой панели.")

d = raw.resample("5min").mean().interpolate(limit=6).dropna()
if d.empty:
    st.error("Недостаточно данных для отображения.")
    st.stop()

cur = d.iloc[-1]
prev = d.iloc[-1 - HORIZON_STEPS] if len(d) > HORIZON_STEPS else None

# ---------------------------------------------------------------- страница
st.title("🏫 Микроклимат кабинета")

age_min = (pd.Timestamp.now() - raw.index[-1]).total_seconds() / 60
if not use_demo and age_min > 2:
    st.warning(f"Последнее измерение было {age_min:.0f} мин назад. "
               "Проверьте, включена ли машинка и работает ли скрипт приёма данных.")
else:
    st.caption(f"Последнее измерение: {raw.index[-1]:%d.%m.%Y %H:%M:%S}")


def delta(col, fmt):
    return None if prev is None else format(cur[col] - prev[col], fmt)


c1, c2, c3, c4 = st.columns(4)
c1.metric("Температура", f"{cur.temp:.1f} °C", delta("temp", "+.1f"), delta_color="off")
c2.metric("Влажность", f"{cur.hum:.0f} %", delta("hum", "+.0f"), delta_color="off")
c3.metric("CO₂", f"{cur.co2:.0f} ppm", delta("co2", "+.0f"), delta_color="inverse")
c4.metric("Свет", f"{cur.light:.0f} лк", delta("light", "+.0f"), delta_color="off")
st.caption("Стрелки показывают изменение за последние 30 минут.")

# --- прогноз и советы
pred, source = forecast_co2(d)
st.subheader("🤖 Прогноз и советы")
left, right = st.columns([1, 2])
with left:
    if pred is not None:
        st.metric("CO₂ через 30 минут", f"{pred:.0f} ppm",
                  f"{pred - cur.co2:+.0f}", delta_color="inverse")
    else:
        st.metric("CO₂ через 30 минут", "нет данных")
    st.caption(f"Источник прогноза: {source}")
with right:
    for level, text in advice(cur.co2, pred, cur.temp, cur.hum):
        getattr(st, level)(text)

# --- график
st.subheader("📈 История")
param = st.radio("Показатель", COLS, format_func=TITLES.get, horizontal=True)
view = d[d.index >= d.index[-1] - pd.Timedelta(hours=hours)]
fig = px.line(view.rename_axis("time").reset_index(), x="time", y=param,
              labels={"time": "Время", param: TITLES[param]})
if param == "co2":
    fig.add_hline(y=1000, line_dash="dash", annotation_text="норма 1000 ppm")
    if pred is not None:
        fig.add_scatter(x=[d.index[-1] + pd.Timedelta(minutes=30)], y=[pred],
                        mode="markers", marker=dict(size=13, symbol="star"), name="Прогноз")
st.plotly_chart(fig)

with st.expander("Таблица данных"):
    st.dataframe(d.tail(100).sort_index(ascending=False))
    st.download_button("Скачать CSV", d.to_csv().encode("utf-8"), "export.csv", "text/csv")
