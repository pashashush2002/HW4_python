import os
import re
import numpy as np
import pandas as pd
import faiss
import streamlit as st
from sentence_transformers import SentenceTransformer

@st.cache_data
def load_and_clean_resumes(csv_path: str, max_rows: int = 1500) -> pd.DataFrame:
    """Загружает и подготавливает датасет резюме hh.ru с точными заголовками."""
    if not os.path.exists(csv_path):
        raise RuntimeError(f"Файл {csv_path} не найден!")
    else:
        df = pd.read_csv(
            csv_path,
            sep=";",
            nrows=max_rows,
            encoding="utf-8",
            on_bad_lines="skip",
        )

    exact_map = {
        "Пол, возраст": "gender_age",
        "ЗП": "salary_raw",
        "Ищет работу на должность:": "position",
        "Город, переезд, командировки": "city",
        "Занятость": "employment",
        "График": "schedule",
        "Опыт работы": "experience_text",
        "Последнее/нынешнее место работы": "last_company",
        "Последняя/нынешняя должность": "last_position",
        "Образование и ВУЗ": "education",
        "Обновление резюме": "updated_at",
        "Авто": "car",
    }

    df = df.rename(columns=exact_map)

    for col in exact_map.values():
        if col not in df.columns:
            df[col] = "Не указано"
        df[col] = df[col].fillna("Не указано").astype(str)

    def parse_salary(val: str) -> float:
        s = str(val).lower()
        digits = re.sub(r"[^\d]", "", s)
        if not digits:
            return np.nan
        amount = float(digits)
        if "usd" in s or "$" in s:
            amount *= 90.0
        elif "eur" in s or "€" in s:
            amount *= 100.0
        elif "kzt" in s or "тенге" in s:
            amount *= 0.2
        return amount

    def parse_age(val: str) -> float:
        m = re.search(r"(\d{2})\s*(?:год|лет)", str(val))
        return float(m.group(1)) if m else np.nan

    def parse_gender(val: str) -> str:
        s = str(val).lower()
        if "муж" in s:
            return "Мужчина"
        if "жен" in s:
            return "Женщина"
        return "Не указано"

    def parse_exp_months(val: str) -> float:
        # В датасете hh в начале поля "Опыт работы" обычно идет "Опыт работы X лет Y месяцев"
        head = str(val)[:120]
        years = re.search(r"(\d+)\s*(?:год|лет)", head)
        months = re.search(r"(\d+)\s*месяц", head)
        total = (int(years.group(1)) * 12 if years else 0) + (int(months.group(1)) if months else 0)
        return float(total) if total > 0 else np.nan

    df["salary_num"] = df["salary_raw"].apply(parse_salary)
    # Отсекаем явные выбросы/ошибки ввода (меньше 15 тыс. и больше 1.5 млн руб.)
    df.loc[(df["salary_num"] < 15_000) | (df["salary_num"] > 1_500_000), "salary_num"] = np.nan

    df["age"] = df["gender_age"].apply(parse_age)
    df["gender"] = df["gender_age"].apply(parse_gender)
    df["exp_months"] = df["experience_text"].apply(parse_exp_months)
    # Из поля "Москва , не готов к переезду..." берем только название города до запятой
    df["city_clean"] = df["city"].apply(lambda x: str(x).split(",")[0].strip())

    return df

@st.cache_resource(show_spinner=False)
def load_embedding_model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)

def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        start += step
    return chunks

@st.cache_resource(show_spinner=False)
def build_faiss_index(df: pd.DataFrame, model_name: str, chunk_size: int, overlap: int):
    model = load_embedding_model(model_name)
    safe_overlap = min(overlap, max(0, chunk_size - 50))
    chunks_data = []

    for idx, row in df.iterrows():
        prefix = f"[Должность: {row['position']} | Город: {row['city_clean']} | ЗП: {row['salary_raw']}] "
        exp_clean = str(row["experience_text"])[:3000]
        full_text = (
            f"Желаемая должность: {row['position']}. "
            f"Последняя должность: {row['last_position']} ({row['last_company']}). "
            f"График: {row['schedule']}, {row['employment']}. "
            f"Опыт: {exp_clean}"
        )
        text_parts = chunk_text(full_text, chunk_size=chunk_size, overlap=safe_overlap)

        for part_i, part in enumerate(text_parts):
            enriched_chunk = prefix + part
            chunks_data.append({
                "resume_id": int(idx),
                "chunk_id": part_i,
                "text": enriched_chunk,
                "metadata": {
                    "Желаемая должность": row["position"],
                    "Последняя должность": row["last_position"],
                    "Последнее место работы": row["last_company"],
                    "Город": row["city_clean"],
                    "Зарплата": row["salary_raw"],
                    "Пол и возраст": row["gender_age"],
                    "График и занятость": f"{row['schedule']} / {row['employment']}",
                    "Образование": row["education"],
                    "Авто": row["car"],
                },
            })

    texts = [item["text"] for item in chunks_data]
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    return index, chunks_data

def search_chunks(query: str, index, chunks_data: list[dict], model_name: str, top_k: int = 4) -> list[dict]:
    model = load_embedding_model(model_name)
    q_emb = model.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    scores, indices = index.search(q_emb, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if 0 <= idx < len(chunks_data):
            item = chunks_data[idx].copy()
            item["score"] = float(score)
            results.append(item)
    return results
