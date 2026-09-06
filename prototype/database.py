"""SQLite storage for conversations and ratings."""
import sqlite3, os, csv, io
from datetime import datetime

DB_PATH = os.environ.get("DB_PATH", "./conversations.db")


def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_conn() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS conversations (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id  TEXT,
            user_msg    TEXT NOT NULL,
            intent      TEXT,
            confidence  REAL,
            sentiment   TEXT,
            bot_reply   TEXT,
            latency_ms  REAL,
            created_at  TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS ratings (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id INTEGER REFERENCES conversations(id),
            relevance       INTEGER,   -- 1-5 Likert (was 'satisfaction')
            tone_ok         INTEGER,   -- 1 = yes, 0 = no
            empathy_ok      INTEGER,   -- 1 = yes, 0 = no (new field)
            created_at      TEXT DEFAULT (datetime('now'))
        );
        """)


def save_conversation(session_id, user_msg, intent, confidence,
                      sentiment, bot_reply, latency_ms=None) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            """INSERT INTO conversations
               (session_id, user_msg, intent, confidence, sentiment, bot_reply, latency_ms)
               VALUES (?,?,?,?,?,?,?)""",
            (session_id, user_msg, intent, confidence, sentiment, bot_reply, latency_ms)
        )
        return cur.lastrowid


def save_rating(conversation_id: int, relevance: int,
                tone_ok: bool, empathy_ok: bool = None):
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO ratings (conversation_id, relevance, tone_ok, empathy_ok)
               VALUES (?,?,?,?)""",
            (conversation_id, relevance, int(tone_ok),
             int(empathy_ok) if empathy_ok is not None else None)
        )


def export_csv() -> str:
    with get_conn() as conn:
        rows = conn.execute("""
            SELECT c.id, c.session_id, c.user_msg, c.intent, c.confidence,
                   c.sentiment, c.bot_reply, c.latency_ms,
                   r.relevance, r.tone_ok, r.empathy_ok, c.created_at
            FROM   conversations c
            LEFT JOIN ratings r ON r.conversation_id = c.id
            ORDER  BY c.id
        """).fetchall()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "session_id", "user_msg", "intent", "confidence",
                     "sentiment", "bot_reply", "latency_ms",
                     "relevance", "tone_ok", "empathy_ok", "created_at"])
    for row in rows:
        writer.writerow(list(row))
    return buf.getvalue()


def get_stats() -> dict:
    with get_conn() as conn:
        total    = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        rated    = conn.execute("SELECT COUNT(*) FROM ratings").fetchone()[0]
        avg_rel  = conn.execute("SELECT AVG(relevance) FROM ratings").fetchone()[0]
        tone_pct = conn.execute(
            "SELECT AVG(tone_ok)*100 FROM ratings WHERE tone_ok IS NOT NULL"
        ).fetchone()[0]
        empathy_pct = conn.execute(
            "SELECT AVG(empathy_ok)*100 FROM ratings WHERE empathy_ok IS NOT NULL"
        ).fetchone()[0]
        intents = conn.execute(
            """SELECT intent, COUNT(*) as n FROM conversations
               GROUP BY intent ORDER BY n DESC LIMIT 10"""
        ).fetchall()
        avg_conf = conn.execute(
            "SELECT AVG(confidence) FROM conversations WHERE confidence IS NOT NULL"
        ).fetchone()[0]
        avg_lat  = conn.execute(
            "SELECT AVG(latency_ms) FROM conversations WHERE latency_ms IS NOT NULL"
        ).fetchone()[0]
    return {
        "total_conversations":   total,
        "rated_conversations":   rated,
        "avg_relevance":         round(avg_rel,  2) if avg_rel  else None,
        "tone_appropriate_pct":  round(tone_pct, 1) if tone_pct else None,
        "empathy_appropriate_pct": round(empathy_pct, 1) if empathy_pct else None,
        "avg_confidence":        round(avg_conf, 4) if avg_conf else None,
        "avg_latency_ms":        round(avg_lat,  2) if avg_lat  else None,
        "top_intents": [{"intent": r["intent"], "count": r["n"]} for r in intents],
    }
