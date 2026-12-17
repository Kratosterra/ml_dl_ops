from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


EXAMPLES = Path(__file__).parent / "examples"
st.set_page_config(page_title="Airbnb London", layout="wide")


def read_prices(file):
    try:
        data = pd.read_csv(file)
    except (ValueError, OSError):
        st.error(f"Не удалось прочитать {file.name}. Проверьте формат CSV и кодировку UTF-8.")
        st.stop()

    if "prediction" not in data:
        st.error(f"В файле {file.name} нет столбца prediction.")
        st.stop()

    prices = pd.to_numeric(data["prediction"], errors="coerce")
    valid = np.isfinite(prices) & (prices > 0)
    if not valid.any():
        st.error(f"В файле {file.name} нет положительных числовых прогнозов.")
        st.stop()
    if not valid.all():
        st.warning(f"{file.name} — пропущено строк с некорректной ценой: {(~valid).sum()}.")
    return prices[valid]


st.title("Прогнозы цен на жильё в Лондоне")
st.sidebar.header("Данные")
source = st.sidebar.radio("Источник", ["Пример из проекта", "Загрузить CSV"])

if source == "Пример из проекта":
    files = {"Июнь": EXAMPLES / "june.csv", "Сентябрь": EXAMPLES / "september.csv"}
    st.caption("Inside Airbnb London, 2026 год. Цена за ночь в фунтах. Ridge обучена на мартовском снимке.")
    for label, path in files.items():
        st.sidebar.download_button(f"{label} 2026 · CSV", path.read_bytes(), path.name, "text/csv")
else:
    st.sidebar.caption("Одна строка на объявление. Столбец prediction — цена в GBP за ночь.")
    base = st.sidebar.file_uploader("Базовая выборка", type="csv")
    current = st.sidebar.file_uploader("Новая выборка", type="csv")
    if base is None and current is None:
        st.info("Загрузите один CSV для просмотра или два для сравнения.")
        st.stop()
    files = {}
    if base is not None:
        files["Базовая"] = base
    if current is not None:
        files["Новая"] = current
    st.caption(" · ".join(f"{name} — {file.name}" for name, file in files.items()))

samples = {name: read_prices(file) for name, file in files.items()}
step = st.sidebar.number_input("Ширина интервала, £", min_value=1, value=50, step=5)

summary = pd.DataFrame([
    {
        "Выборка": name,
        "Объявлений": len(prices),
        "Средняя, £": prices.mean(),
        "Медиана, £": prices.median(),
        "Минимум, £": prices.min(),
        "90-й процентиль, £": prices.quantile(0.9),
        "Максимум, £": prices.max(),
    }
    for name, prices in samples.items()
])
st.dataframe(summary.round(2), hide_index=True)

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Распределение цен")
    edges = list(range(0, 11 * step, step))
    labels = [f"{a}–{b}" for a, b in zip(edges, edges[1:])] + [f"{edges[-1]}+"]
    shares = {}
    for name, prices in samples.items():
        counts, _ = np.histogram(prices, bins=[*edges, np.inf])
        shares[name] = counts / len(prices) * 100
    histogram = pd.DataFrame(shares, index=labels)
    st.bar_chart(
        histogram, stack=False, sort=False, x_label="Цена за ночь, £",
        y_label="Доля объявлений, %", height=330,
    )
    st.caption(f"Цена на границе входит в следующий интервал. Последний столбец — от £{edges[-1]}.")

with right:
    levels = np.arange(5, 100, 5)
    quantiles = pd.DataFrame({
        name: prices.quantile(levels / 100).to_numpy()
        for name, prices in samples.items()
    }, index=levels)
    if len(samples) == 2:
        st.subheader("Разница по процентилям")
        first, second = samples
        change = quantiles[second] - quantiles[first]
        st.line_chart(change, x_label="Процентиль", y_label="Разница, £", height=330)
        st.caption(f"{second} минус {first.lower()}. Разница медиан {change.loc[50]:+.2f} £.")
    else:
        st.subheader("Процентили цены")
        st.line_chart(quantiles, x_label="Процентиль", y_label="Цена за ночь, £", height=330)
        st.caption("50-й процентиль соответствует медиане.")

with st.expander("Доли объявлений по интервалам, %"):
    st.dataframe(histogram.round(2).rename_axis("Цена за ночь, £"))
