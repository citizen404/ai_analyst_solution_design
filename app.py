import json
import sqlite3
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import streamlit as st
import yaml
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


# 1. Загрузка данных из файлов в локальный DWH (SQLite)
@st.cache_resource
def init_dwh_from_files():
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    df_sales = pd.read_csv(DATA_DIR / "mart_sales_daily.csv")
    df_sales.to_sql("mart_sales_daily", conn, index=False, if_exists="replace")
    return conn


def load_catalog():
    with open(BASE_DIR / "metrics_catalog.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)["metrics"]


def load_knowledge_base():
    with open(DATA_DIR / "knowledge_base.json", "r", encoding="utf-8") as f:
        return json.load(f)


CATALOG = load_catalog()
KNOWLEDGE_BASE = load_knowledge_base()


# 2. Pydantic-контракт для строгого маппинга запроса
class SemanticQuery(BaseModel):
    metric_id: str
    filters: Dict[str, Any] = Field(default_factory=dict)


# 3. Детерминированный программный калькулятор (SQL Builder)
def execute_deterministic_calc(conn, query: SemanticQuery, user_region: str):
    metric = next((m for m in CATALOG if m["metric_id"] == query.metric_id), None)
    if not metric:
        return {"error": "Метрика не найдена в каталоге"}

    where_clauses = []
    params = []

    # Принудительный фильтр прав доступа (Row-Level Security)
    if user_region != "Все регионы (Финдиректор)":
        where_clauses.append("region = ?")
        params.append(user_region)

    for k, v in query.filters.items():
        where_clauses.append(f"{k} = ?")
        params.append(v)

    where_sql = " AND ".join(where_clauses) if where_clauses else "1=1"
    sql = (
        f"SELECT {metric['formula_sql']} AS result_value, COUNT(*) AS rows_count "
        f"FROM {metric['source_table']} WHERE {where_sql}"
    )

    df = pd.read_sql_query(sql, conn, params=params)
    val = df["result_value"].iloc[0] or 0.0
    return {
        "metric": metric,
        "sql": sql,
        "params": params,
        "value": float(val),
        "rows": int(df["rows_count"].iloc[0]),
    }


# 4. Валидатор цифр в тексте ответа (Защита от галлюцинаций)
def verify_numbers_in_text(text: str, expected_val: float) -> bool:
    millions = round(expected_val / 1_000_000, 2)
    return (
        str(millions).replace(".", ",") in text
        or str(millions) in text
        or str(int(expected_val)) in text
    )


# --- Интерфейс Streamlit ---
st.set_page_config(page_title="Enterprise AI Analyst MVP", layout="wide")
st.title("Корпоративный ИИ-аналитик (Concept MVP)")
st.caption(
    "Архитектура: Каталог показателей (YAML) + Детерминированный SQL (DWH) + RAG по тикетам + RBAC"
)

conn = init_dwh_from_files()

with st.sidebar:
    st.header("Контекст сессии (SSO / RBAC)")
    user_role = st.selectbox(
        "Роль и срез доступа пользователя:",
        ["Все регионы (Финдиректор)", "Центр", "Урал", "Северо-Запад"],
    )
    st.divider()
    st.markdown("**Источники данных прототипа:**")
    st.code(
        "data/mart_sales_daily.csv\ndata/knowledge_base.json\nmetrics_catalog.yaml"
    )

preset = st.radio(
    "Выберите сценарий из Solution Design:",
    [
        "1. Прямой расчет KPI: Какая чистая маржа по категории Гидравлика за 2026-Q3?",
        "2. Поиск причин (DWH + RAG): Почему в октябре упали отгрузки по ООО «БалтСтройМеханизация»?",
        "3. Неоднозначность: Покажи количество новых контрагентов за этот год",
    ],
)

if st.button("Запустить анализ", type="primary"):
    st.divider()

    # Сценарий 1
    if preset.startswith("1."):
        q = SemanticQuery(
            metric_id="net_margin_rub",
            filters={"category": "Гидравлика", "period": "2026-Q3"},
        )
        res = execute_deterministic_calc(conn, q, user_role)

        millions = round(res["value"] / 1_000_000, 2)
        answer_text = (
            f"Чистая маржа по категории **«Гидравлика»** за **2026-Q3** (срез прав: *{user_role}*) составила "
            f"**{millions} млн руб.** ({res['value']:,.0f} руб.).\n\n"
            f"Расчет выполнен по утвержденной методике каталога: выручка без НДС за вычетом себестоимости, возвратов и логистики."
        )

        is_valid = verify_numbers_in_text(answer_text, res["value"])

        col1, col2 = st.columns([1.2, 1])
        with col1:
            st.subheader("Ответ ИИ-аналитика")
            st.success(answer_text)
            st.caption(
                f"Проверка валидатора цифр (Guardrail): {'Пройдена' if is_valid else 'Ошибка'}"
            )
        with col2:
            st.subheader("Под капотом (Explainability)")
            st.markdown("**1. Карточка из metrics_catalog.yaml:**")
            st.json(res["metric"])
            st.markdown("**2. Сгенерированный SQL с фильтром прав (RBAC):**")
            st.code(f"{res['sql']}\n-- Параметры: {res['params']}", language="sql")

    # Сценарий 2
    elif preset.startswith("2."):
        if user_role not in ["Все регионы (Финдиректор)", "Северо-Запад"]:
            st.error(
                "Ошибка доступа (RBAC): Контрагент ООО «БалтСтройМеханизация» относится к региону «Северо-Запад». "
                "У вашей роли нет прав на просмотр этих данных."
            )
        else:
            df_client = pd.read_sql_query(
                "SELECT period, revenue_no_vat, returns_amount, credit_block FROM mart_sales_daily WHERE client_name = 'ООО \"БалтСтройМеханизация\"'",
                conn,
            )
            rag_hits = [
                d
                for d in KNOWLEDGE_BASE
                if "БалтСтройМеханизация" in d["client"]
            ]

            col1, col2 = st.columns([1.2, 1])
            with col1:
                st.subheader("Ответ ИИ-аналитика")
                st.warning(
                    "В октябре 2026 отгрузки клиенту **ООО «БалтСтройМеханизация»** снизились на **73,6%** "
                    "(с **8,74 млн руб.** в сентябре до **2,31 млн руб.** в октябре).\n\n"
                    "**Выявленные причины:**\n"
                    "1. **Данные ERP (DWH):** С 09.10.2026 в SAP сработала автоматическая кредитная блокировка (`credit_block = 1`) из-за просрочки ДЗ на 3,18 млн руб.\n"
                    "2. **База знаний (ServiceDesk):** Клиент приостановил оплату из-за рекламации по допускам партии гидроцилиндров от 25.09 (`SD-8841`)."
                )
            with col2:
                st.subheader("Под капотом (DWH + RAG)")
                st.markdown("**1. Срез из mart_sales_daily.csv:**")
                st.dataframe(df_client, use_container_width=True)
                st.markdown("**2. Найденные записи в knowledge_base.json:**")
                for doc in rag_hits:
                    st.info(
                        f"**{doc['doc_id']}** [{doc['source']}]: {doc['text']}"
                    )

    # Сценарий 3
    elif preset.startswith("3."):
        st.subheader("Ответ ИИ-аналитика (Clarification Loop)")
        st.info(
            "**Обнаружена неоднозначность в Каталоге показателей.** Расчет в DWH остановлен до уточнения методики.\n\n"
            "В компании утверждены два разных правила учета новых контрагентов. По какой методике выполнить расчет?"
        )
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                "**Вариант 1: Воронка продаж (`new_clients_crm`)**"
            )
            st.caption(
                "Считается по дате создания карточки и первичного запроса КП в CRM."
            )
        with c2:
            st.markdown("**Вариант 2: Факт отгрузки (`new_clients_erp`)**")
            st.caption(
                "Считается по дате первой оплаченной реализации (УПД) в ERP."
            )
