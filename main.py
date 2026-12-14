import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
import folium
from streamlit_folium import st_folium

from utils.db import init_db, load_logs
from utils.llm import ask_llm
from utils.rag import load_and_clean_resumes, build_faiss_index, search_chunks

st.set_page_config(
    page_title="HR analytics and AI assistant",
    layout="wide",
)

init_db()

with st.sidebar:
    st.header("Настройки")

    default_key = st.secrets.get("OPENAI_API_KEY", os.getenv("OPENAI_API_KEY", ""))
    default_url = st.secrets.get("DEFAULT_BASE_URL", "https://openai.com")
    default_model = st.secrets.get("MODEL", "gpt-4o-mini")
    default_project = st.secrets.get("PROJECT", "project")

    api_key = st.text_input("API Key", value=default_key, type="password")
    base_url = st.text_input("Base URL (OpenAI-совместимый)", value=default_url)
    model_name = st.text_input("Модель LLM", value=default_model)
    project = st.text_input("Проект", value=default_project)

    temperature = st.slider("Temperature", 0.0, 1.5, 0.4, 0.1)
    max_tokens = st.slider("Max tokens", 128, 4096, 1024, 128)
    system_prompt = st.text_area(
        "Системный промпт",
        value="Ты полезный AI-ассистент HR-аналитика. Отвечай четко, структурированно и на русском языке.",
        height=100,
    )

    st.divider()
    st.header("Данные резюме")
    csv_path = st.text_input("Путь к CSV датасету", value="hh_ru.csv")
    sample_limit = st.number_input("Лимит строк для индексации", 100, 10000, 1000, 100)

df_resumes = load_and_clean_resumes(csv_path, max_rows=int(sample_limit))

tabs = st.tabs([
    "О проекте",
    "Чат с ИИ",
    "RAG по резюме",
    "Статистика LLM",
    "Стат-тесты резюме",
    "Полигоны на карте",
])

with tabs[0]:
    st.title("HR Analytics & RAG Platform на базе Streamlit")
    st.markdown("""
    ### Описание проекта
    Данное веб-приложение объединяет инструменты работы с большими языковыми моделями (LLM), 
    семантический поиск по базе резюме (RAG), статистический анализ рынка труда и геопространственную визуализацию.

    ### Архитектура и функциональность
    1. **Чат с ИИ-сервисом**: подключение к любому OpenAI-совместимому API (OpenAI, ShareLLM, Ollama, vLLM) с настройкой параметров генерации и историей диалога.
    2. **RAG по датасету резюме (hh.ru)**:
       - Текстовые описания опыта и должности разбиваются на чанки с добавлением контекстного префикса (`Должность | Город | ЗП`).
       - Метаданные (город, зарплата, возраст, пол, образование) сохраняются отдельно и отображаются в источниках.
       - Векторизация выполняется мультиязычными/русскоязычными моделями `SentenceTransformers`, поиск — через индекс **FAISS**.
    3. **Телеметрия и статистика LLM**: все запросы (время ответа, входные/выходные токены, тип запроса, ошибки) сохраняются в **SQLite** и визуализируются на интерактивных графиках.
    4. **Статистический анализ резюме**: проверка гипотез с помощью `scipy.stats` (критерии Манна–Уитни, Стьюдента, корреляции Пирсона/Спирмена, хи-квадрат) с расчетом доверительных интервалов и графиками распределений.
    5. **Геоаналитика (Карта полигонов)**: интерактивное добавление координат с валидацией, управление списком точек и отрисовка многоугольника через `Folium`.

    ### Оптимизация производительности
    - `@st.cache_data` используется для загрузки и парсинга CSV-датасета, а также чтения логов из SQLite.
    - `@st.cache_resource` кэширует тяжелые нейросетевые модели эмбеддингов и построенный FAISS-индекс.
    """)

    if not os.path.exists(csv_path):
        st.info(
            f"Файл `{csv_path}` не найден — приложение работает на встроенном демонстрационном наборе данных. "
            "Скачайте датасет с Kaggle и поместите его по указанному пути."
        )

with tabs[1]:
    st.header("Диалог с языковой моделью")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    col_info, col_clear = st.columns([4, 1])
    with col_info:
        st.caption(f"Эндпоинт: `{base_url}` | Модель: `{model_name}`")
    with col_clear:
        if st.button("Очистить диалог", width='stretch'):
            st.session_state.chat_history = []
            st.rerun()

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_prompt = st.chat_input("Введите ваш вопрос к ИИ...")
    if user_prompt:
        st.session_state.chat_history.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        messages_payload = [{"role": "system", "content": system_prompt}] + st.session_state.chat_history

        with st.chat_message("assistant"):
            with st.spinner("Генерация ответа..."):
                try:
                    reply = ask_llm(
                        messages=messages_payload,
                        api_key=api_key,
                        base_url=base_url,
                        project=project,
                        model=model_name,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        request_type="chat",
                    )
                    st.markdown(reply)
                    st.session_state.chat_history.append({"role": "assistant", "content": reply})
                except Exception as e:
                    st.error(f"Ошибка при обращении к API: {e}")

with tabs[2]:
    st.header("Семантический поиск и RAG по резюме")

    if "rag_ready" not in st.session_state:
        st.session_state.rag_ready = False
    if "rag_params" not in st.session_state:
        st.session_state.rag_params = {}

    with st.form("rag_settings_form"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            emb_model = st.selectbox(
                "Модель эмбеддингов",
                [
                    "cointegrated/rubert-tiny2",
                    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                    "intfloat/multilingual-e5-small",
                ],
                help="rubert-tiny2 работает в 5–10 раз быстрее на CPU",
            )
        with c2:
            chunk_size = st.slider("Размер чанка (символов)", 200, 1500, 500, 50)
        with c3:
            overlap = st.slider("Перекрытие (overlap)", 0, 300, 80, 20)
        with c4:
            top_k = st.slider("Top-K чанков", 1, 10, 4)

        apply_btn = st.form_submit_button("⚙️ Применить параметры и построить индекс", type="primary")

    if apply_btn:
        with st.spinner("Загрузка модели и векторизация резюме (при первом запуске скачиваются веса)..."):
            try:
                faiss_index, chunks_store = build_faiss_index(
                    df_resumes,
                    emb_model,
                    chunk_size,
                    overlap,
                )
                st.session_state.faiss_index = faiss_index
                st.session_state.chunks_store = chunks_store
                st.session_state.rag_params = {
                    "emb_model": emb_model,
                    "chunk_size": chunk_size,
                    "overlap": overlap,
                    "top_k": top_k,
                    "rows": len(df_resumes),
                }
                st.session_state.rag_ready = True
            except Exception as e:
                st.session_state.rag_ready = False
                st.error(f"Ошибка при построении индекса: {e}")

    if not st.session_state.rag_ready:
        st.info("Выберите параметры выше и нажмите **«Применить параметры и построить индекс»**, чтобы начать поиск.")
    else:
        p = st.session_state.rag_params
        st.success(
            f"Индекс активен: {len(st.session_state.chunks_store)} чанков из {p['rows']} резюме | "
            f"Модель: `{p['emb_model']}` | Чанк: {p['chunk_size']} (overlap {p['overlap']}) | Top-K: {top_k}"
        )

        rag_query = st.text_input(
            "Задайте вопрос по базе кандидатов:",
            placeholder="Например: Какие навыки и зарплатные ожидания у Python-разработчиков в Москве?",
        )

        if st.button("🔍 Найти и сформировать ответ", type="primary") and rag_query:
            retrieved = search_chunks(
                rag_query,
                st.session_state.faiss_index,
                st.session_state.chunks_store,
                p["emb_model"],
                top_k=top_k,
            )

            context_blocks = []
            for i, item in enumerate(retrieved, 1):
                context_blocks.append(f"Источник #{i} (релевантность {item['score']:.3f}):\n{item['text']}")
            context_str = "\n\n".join(context_blocks)

            augmented_prompt = (
                "Используй ТОЛЬКО приведенные ниже фрагменты резюме кандидатов, чтобы ответить на вопрос пользователя. "
                "Если данных недостаточно, честно скажи об этом.\n\n"
                f"КОНТЕКСТ:\n{context_str}\n\n"
                f"ВОПРОС ПОЛЬЗОВАТЕЛЯ: {rag_query}"
            )

            with st.spinner("LLM анализирует найденные резюме..."):
                try:
                    rag_answer = ask_llm(
                        messages=[
                            {"role": "system", "content": st.sidebar["system_prompt"]},
                            {"role": "user", "content": augmented_prompt},
                        ],
                        api_key=st.sidebar["api_key"],
                        base_url=st.sidebar["base_url"],
                        project=st.sidebar["project"],
                        model=st.sidebar["model_name"],
                        temperature=st.sidebar["temperature"],
                        max_tokens=st.sidebar["max_tokens"],
                        request_type="rag",
                    )
                    st.subheader("Ответ модели")
                    st.markdown(rag_answer)
                except Exception as e:
                    st.error(f"Ошибка LLM: {e}")

            st.subheader("Использованные источники и метаданные")
            for i, item in enumerate(retrieved, 1):
                title_pos = item["metadata"].get("Желаемая должность", "Резюме")
                with st.expander(f"Источник #{i} — {title_pos} (Score: {item['score']:.3f})"):
                    st.json(item["metadata"])
                    st.write("**Текст чанка:**", item["text"])


with tabs[3]:
    st.header("Мониторинг и статистика запросов к ИИ-сервису")

    logs_df = load_logs()

    if logs_df.empty:
        st.warning("Логи запросов пока пусты. Отправьте хотя бы один запрос во вкладке «Чат с ИИ» или «RAG».")
    else:
        # Фильтры
        f1, f2 = st.columns(2)
        with f1:
            selected_types = st.multiselect(
                "Фильтр по типу запроса",
                options=logs_df["request_type"].unique().tolist(),
                default=logs_df["request_type"].unique().tolist(),
            )
        with f2:
            selected_models = st.multiselect(
                "Фильтр по модели",
                options=logs_df["model"].unique().tolist(),
                default=logs_df["model"].unique().tolist(),
            )

        filtered_logs = logs_df[
            (logs_df["request_type"].isin(selected_types)) & (logs_df["model"].isin(selected_models))
        ]

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        total_reqs = len(filtered_logs)
        error_reqs = (filtered_logs["status"] == "error").sum()
        error_rate = (error_reqs / total_reqs * 100) if total_reqs > 0 else 0.0
        m1.metric("Всего запросов", total_reqs)
        m2.metric("Успешных", int((filtered_logs["status"] == "success").sum()))
        m3.metric("Ошибок (%)", f"{error_reqs} ({error_rate:.1f}%)")
        m4.metric("Средняя задержка", f"{filtered_logs['latency_sec'].mean():.2f} с")
        m5.metric("Всего токенов", int(filtered_logs["total_tokens"].sum()))
        m6.metric("Ср. токенов / запрос", f"{filtered_logs['total_tokens'].mean():.0f}")
        st.divider()
        g1, g2 = st.columns(2)
        with g1:
            fig_lat = px.line(
            filtered_logs,
            x="timestamp",
            y="latency_sec",
            color="request_type",
            markers=True,
            title="Динамика времени ответа LLM (секунды)",
            labels={"timestamp": "Время запроса", "latency_sec": "Задержка (сек)", "request_type": "Тип запроса"},
            color_discrete_sequence=px.colors.qualitative.Set2,
            )
            st.plotly_chart(fig_lat, width='stretch')
        with g2:
            fig_tok = px.bar(
            filtered_logs,
            x="id",
            y=["prompt_tokens", "completion_tokens"],
            title="Распределение токенов по запросам (Prompt vs Completion)",
            labels={"id": "ID запроса", "value": "Количество токенов", "variable": "Тип токенов"},
            color_discrete_sequence=px.colors.qualitative.Pastel,
            )
            st.plotly_chart(fig_tok, width='stretch')
        g3, g4 = st.columns(2)
        with g3:
            type_counts = filtered_logs["request_type"].value_counts().reset_index()
            type_counts.columns = ["request_type", "count"]
            fig_pie = px.pie(
            type_counts,
            names="request_type",
            values="count",
            title="Доля запросов по типам (Chat vs RAG)",
            color_discrete_sequence=px.colors.qualitative.Safe,
            )
            st.plotly_chart(fig_pie, width='stretch')
        with g4:
            status_counts = filtered_logs["status"].value_counts().reset_index()
            status_counts.columns = ["status", "count"]
            fig_stat = px.bar(
            status_counts,
            x="status",
            y="count",
            color="status",
            title="Статусы выполнения запросов (Успех / Ошибка)",
            labels={"status": "Статус", "count": "Количество запросов"},
            color_discrete_sequence=px.colors.qualitative.Bold,
            )
            st.plotly_chart(fig_stat, width='stretch')
        with st.expander("Показать таблицу логов SQLite"):
            st.dataframe(filtered_logs.sort_values("id", ascending=False), width='stretch')

with tabs[4]:
    st.header("Статистическая проверка гипотез по датасету резюме")
    alpha = st.slider("Уровень значимости (α)", min_value=0.01, max_value=0.10, value=0.05, step=0.01)

    test_choice = st.selectbox(
        "Выберите статистический тест:",
        [
            "1. Сравнение двух групп: U-критерий Манна–Уитни и t-тест (например, ЗП или опыт по полу/городу)",
            "2. Корреляционный анализ: Пирсон и Спирмен (связь возраста, стажа и зарплаты)",
            "3. Таблица сопряженности: Критерий Хи-квадрат Пирсона (категориальные признаки)",
        ],
    )

    if test_choice.startswith("1."):
        col_num = st.selectbox(
            "Числовой признак:",
            ["salary_num", "age", "exp_months"],
            format_func=lambda x: {
                "salary_num": "Желаемая зарплата (руб.)",
                "age": "Возраст (лет)",
                "exp_months": "Опыт работы (мес.)",
            }[x],
        )

        col_cat = st.selectbox(
            "Группирующий признак:",
            ["gender", "city_clean"],
            format_func=lambda x: {
                "gender": "Пол",
                "city_clean": "Город",
            }[x],
        )

        valid_groups = df_resumes[col_cat].value_counts()
        valid_groups = valid_groups[valid_groups >= 5].index.tolist()

        if len(valid_groups) < 2:
            st.warning("Недостаточно групп с размером >= 5 для сравнения.")
        else:
            g_col1, g_col2 = st.columns(2)
            with g_col1:
                grp1_name = st.selectbox("Группа 1", valid_groups, index=0)
            with g_col2:
                grp2_name = st.selectbox("Группа 2", valid_groups, index=min(1, len(valid_groups) - 1))

            s1 = df_resumes[df_resumes[col_cat] == grp1_name][col_num].dropna()
            s2 = df_resumes[df_resumes[col_cat] == grp2_name][col_num].dropna()

            if len(s1) < 3 or len(s2) < 3 or grp1_name == grp2_name:
                st.warning("Выберите две разные группы с достаточным числом наблюдений.")
            else:
                u_stat, p_u = stats.mannwhitneyu(s1, s2, alternative="two-sided")
                t_stat, p_t = stats.ttest_ind(s1, s2, equal_var=False)

                diff_mean = s1.mean() - s2.mean()
                se_diff = np.sqrt(s1.var(ddof=1) / len(s1) + s2.var(ddof=1) / len(s2))
                df_welch = (s1.var(ddof=1) / len(s1) + s2.var(ddof=1) / len(s2)) ** 2 / (
                    (s1.var(ddof=1) / len(s1)) ** 2 / (len(s1) - 1)
                    + (s2.var(ddof=1) / len(s2)) ** 2 / (len(s2) - 1)
                )
                ci_low, ci_high = stats.t.interval(1 - alpha, df=df_welch, loc=diff_mean, scale=se_diff)

                r1, r2, r3 = st.columns(3)
                r1.metric("U-статистика Манна–Уитни", f"{u_stat:.1f}", f"p-value = {p_u:.4f}")
                r2.metric("t-статистика Уэлча", f"{t_stat:.3f}", f"p-value = {p_t:.4f}")
                r3.metric(f"{int((1 - alpha) * 100)}% ДИ разности средних", f"[{ci_low:.1f}; {ci_high:.1f}]")

                if p_u < alpha:
                    st.success(
                        f"**Решение по H₀ (при α = {alpha}):** Отвергаем нулевую гипотезу (p = {p_u:.4f} < {alpha}). "
                        f"Между группами «{grp1_name}» (медиана = {s1.median():.1f}) и «{grp2_name}» "
                        f"(медиана = {s2.median():.1f}) существуют статистически значимые различия."
                    )
                else:
                    st.info(
                        f"**Решение по H₀ (при α = {alpha}):** Нет оснований отвергнуть нулевую гипотезу (p = {p_u:.4f} ≥ {alpha}). "
                        f"Статистически значимых различий между группами «{grp1_name}» и «{grp2_name}» не выявлено."
                    )

                plot_df = df_resumes[df_resumes[col_cat].isin([grp1_name, grp2_name])].dropna(subset=[col_num])
                fig_box = px.box(
                    plot_df,
                    x=col_cat,
                    y=col_num,
                    color=col_cat,
                    points="outliers",
                    title=f"Сравнение распределений по группам ({grp1_name} vs {grp2_name})",
                    labels={col_cat: "Группа", col_num: "Значение показателя"},
                    color_discrete_sequence=px.colors.qualitative.Set1,
                )
                st.plotly_chart(fig_box, width='stretch')

    elif test_choice.startswith("2."):
        num_labels = {
            "salary_num": "Желаемая зарплата (руб.)",
            "age": "Возраст (лет)",
            "exp_months": "Опыт работы (мес.)",
        }
        c_x, c_y = st.columns(2)
        with c_x:
            var_x = st.selectbox("Переменная X:", list(num_labels.keys()), index=2, format_func=lambda k: num_labels[k])
        with c_y:
            var_y = st.selectbox("Переменная Y:", list(num_labels.keys()), index=0, format_func=lambda k: num_labels[k])

        sub = df_resumes[[var_x, var_y]].dropna()
        if len(sub) < 5 or var_x == var_y:
            st.warning("Выберите две разные переменные с достаточным количеством данных.")
        else:
            r_p, p_p = stats.pearsonr(sub[var_x], sub[var_y])
            r_s, p_s = stats.spearmanr(sub[var_x], sub[var_y])

            z = np.arctanh(r_p)
            se_z = 1.0 / np.sqrt(len(sub) - 3)
            z_crit = stats.norm.ppf(1 - alpha / 2)
            ci_low, ci_high = np.tanh([z - z_crit * se_z, z + z_crit * se_z])

            k1, k2, k3 = st.columns(3)
            k1.metric("Корреляция Пирсона (r)", f"{r_p:.3f}", f"p-value = {p_p:.4f}")
            k2.metric("Корреляция Спирмена (ρ)", f"{r_s:.3f}", f"p-value = {p_s:.4f}")
            k3.metric(f"{int((1 - alpha) * 100)}% ДИ для r Пирсона", f"[{ci_low:.3f}; {ci_high:.3f}]")

            if p_s < alpha:
                st.success(
                    f"**Решение по H₀ (при α = {alpha}):** Отвергаем H₀ об отсутствии связи (p = {p_s:.4f} < {alpha}). "
                    f"Выявлена статистически значимая монотонно-корреляционная связь (ρ = {r_s:.3f})."
                )
            else:
                st.info(
                    f"**Решение по H₀ (при α = {alpha}):** Не отвергаем H₀ (p = {p_s:.4f} ≥ {alpha}). "
                    "Значимой корреляции между выбранными признаками не обнаружено."
                )

            fig_scat = px.scatter(
                sub,
                x=var_x,
                y=var_y,
                opacity=0.65,
                title=f"Диаграмма рассеяния: {num_labels[var_x]} и {num_labels[var_y]}",
                labels={var_x: num_labels[var_x], var_y: num_labels[var_y]},
                color_discrete_sequence=["#1f77b4"],
            )
            st.plotly_chart(fig_scat, width='stretch')

    else:
        sub_chi = df_resumes[df_resumes["gender"].isin(["Мужчина", "Женщина"])].dropna(subset=["salary_num"]).copy()
        if len(sub_chi) < 10:
            st.warning("Недостаточно данных для построения таблицы сопряженности.")
        else:
            med_sal = sub_chi["salary_num"].median()
            sub_chi["salary_level"] = np.where(
                sub_chi["salary_num"] >= med_sal,
                f"Выше медианы (≥{med_sal:.0f})",
                f"Ниже медианы (<{med_sal:.0f})",
            )
            ct = pd.crosstab(sub_chi["gender"], sub_chi["salary_level"])
            chi2, p_chi, dof, ex = stats.chi2_contingency(ct)

            n_obs = ct.sum().sum()
            cramers_v = np.sqrt(chi2 / (n_obs * (min(ct.shape) - 1)))

            st.write("**Таблица сопряженности (Пол × Уровень желаемой зарплаты):**")
            st.dataframe(ct)

            c_m1, c_m2, c_m3 = st.columns(3)
            c_m1.metric("Статистика χ²", f"{chi2:.3f}", f"df = {dof}")
            c_m2.metric("p-value", f"{p_chi:.4f}")
            c_m3.metric("V Крамера (сила связи)", f"{cramers_v:.3f}")

            if p_chi < alpha:
                st.success(
                    f"**Решение по H₀ (при α = {alpha}):** Отвергаем H₀ о независимости признаков (p = {p_chi:.4f} < {alpha}). "
                    "Уровень зарплатных ожиданий статистически связан с полом кандидата."
                )
            else:
                st.info(
                    f"**Решение по H₀ (при α = {alpha}):** Нет оснований отвергнуть H₀ (p = {p_chi:.4f} ≥ {alpha}). "
                    "Признаки статистически независимы."
                )

            ct_long = ct.reset_index().melt(id_vars="gender", var_name="Уровень ЗП", value_name="Количество")
            fig_chi = px.bar(
                ct_long,
                x="gender",
                y="Количество",
                color="Уровень ЗП",
                barmode="group",
                title="Распределение уровня зарплаты по полу (таблица сопряженности)",
                labels={"gender": "Пол", "Количество": "Число резюме"},
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            st.plotly_chart(fig_chi, width='stretch')

with tabs[5]:
    st.header("Построение многоугольника по координатам")

    if "polygon_points" not in st.session_state:
        st.session_state.polygon_points = [
            {"name": "Точка 1 (Кремль)", "lat": 55.7520, "lon": 37.6175},
            {"name": "Точка 2 (Парк Горького)", "lat": 55.7298, "lon": 37.6019},
            {"name": "Точка 3 (МГУ)", "lat": 55.7033, "lon": 37.5309},
        ]
    if "draw_polygon" not in st.session_state:
        st.session_state.draw_polygon = False

    col_form, col_map = st.columns([1, 2])

    with col_form:
        st.subheader("Добавить вершину")
        with st.form("coord_form", clear_on_submit=True):
            pt_name = st.text_input("Название объекта", placeholder="Например: Офис №4")
            lat_str = st.text_input("Широта (Latitude, от -90 до 90)", placeholder="55.7558")
            lon_str = st.text_input("Долгота (Longitude, от -180 до 180)", placeholder="37.6173")
            submitted = st.form_submit_button("Добавить объект в список")

            if submitted:
                try:
                    lat = float(lat_str.replace(",", "."))
                    lon = float(lon_str.replace(",", "."))
                    if not (-90.0 <= lat <= 90.0):
                        st.error("Широта должна быть в диапазоне от -90 до 90.")
                    elif not (-180.0 <= lon <= 180.0):
                        st.error("Долгота должна быть в диапазоне от -180 до 180.")
                    else:
                        label = pt_name.strip() or f"Точка {len(st.session_state.polygon_points) + 1}"
                        st.session_state.polygon_points.append({"name": label, "lat": lat, "lon": lon})
                        st.success(f"Добавлено: {label} ({lat}, {lon})")
                except ValueError:
                    st.error("Ошибка валидации: введите корректные числовые координаты.")

        st.subheader("Список координат")
        if st.session_state.polygon_points:
            st.dataframe(pd.DataFrame(st.session_state.polygon_points), width='stretch')
        else:
            st.info("Список точек пуст.")

        b1, b2 = st.columns(2)
        with b1:
            if st.button("Отрисовать многоугольник", type="primary", width='stretch'):
                if len(st.session_state.polygon_points) < 3:
                    st.error("Для построения многоугольника нужно минимум 3 точки!")
                else:
                    st.session_state.draw_polygon = True
        with b2:
            if st.button("Очистить список", width='stretch'):
                st.session_state.polygon_points = []
                st.session_state.draw_polygon = False
                st.rerun()

    with col_map:
        pts = st.session_state.polygon_points
        center = [np.mean([p["lat"] for p in pts]), np.mean([p["lon"] for p in pts])] if pts else [55.7512, 37.6184]

        m = folium.Map(location=center, zoom_start=11)

        for idx, p in enumerate(pts, 1):
            folium.Marker(
                location=[p["lat"], p["lon"]],
                popup=f"{idx}. {p['name']} ({p['lat']}, {p['lon']})",
                tooltip=p["name"],
                icon=folium.Icon(color="blue", icon="info-sign"),
            ).add_to(m)

        if st.session_state.draw_polygon and len(pts) >= 3:
            coords = [[p["lat"], p["lon"]] for p in pts]
            folium.Polygon(
                locations=coords,
                color="#e63946",
                weight=3,
                fill=True,
                fill_color="#457b9d",
                fill_opacity=0.35,
                tooltip=f"Многоугольник ({len(pts)} вершин)",
            ).add_to(m)

        st_folium(m, width=None, height=520)