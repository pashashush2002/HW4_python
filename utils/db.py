import sqlite3
from datetime import datetime
import pandas as pd
import streamlit as st

DB_PATH = "llm_logs.db"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS request_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            request_type TEXT,
            model TEXT,
            latency_sec REAL,
            prompt_tokens INTEGER,
            completion_tokens INTEGER,
            total_tokens INTEGER,
            status TEXT,
            error_message TEXT
        )
    """)
    conn.commit()
    conn.close()


def log_request(
    request_type: str,
    model: str,
    latency_sec: float,
    prompt_tokens: int,
    completion_tokens: int,
    status: str = "success",
    error_message: str = "",
):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        """
        INSERT INTO request_logs 
        (timestamp, request_type, model, latency_sec, prompt_tokens, completion_tokens, total_tokens, status, error_message)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now().isoformat(),
            request_type,
            model,
            round(latency_sec, 3),
            prompt_tokens,
            completion_tokens,
            prompt_tokens + completion_tokens,
            status,
            error_message,
        ),
    )
    conn.commit()
    conn.close()
    load_logs.clear()


@st.cache_data(ttl=60)
def load_logs() -> pd.DataFrame:
    init_db()
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM request_logs", conn)
    conn.close()
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df
