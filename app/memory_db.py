from datetime import datetime
import os
import sqlite3
import unicodedata

DB_PATH = os.getenv("MEMORY_DB_PATH", "/app/app/artur_memory.db")


def _normalize(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower().strip())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


def add_memory(content: str, category: str = "nota") -> dict:
    cat = _normalize(category)
    if cat not in ("dato", "nota"):
        cat = "nota"
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO memories (category, content, created_at) VALUES (?, ?, ?)",
            (cat, content.strip(), now),
        )
        return {"id": cur.lastrowid, "category": cat, "content": content.strip(), "created_at": now}


def list_memories(category: str = "todos", limit: int = 15) -> list[dict]:
    cat = _normalize(category)
    with _connect() as conn:
        if cat in ("dato", "nota"):
            rows = conn.execute(
                "SELECT id, category, content, created_at FROM memories WHERE category = ? ORDER BY id DESC LIMIT ?",
                (cat, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, category, content, created_at FROM memories ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
    return [dict(r) for r in rows]


def search_memories(query: str) -> list[dict]:
    tokens = [t for t in _normalize(query).split() if len(t) >= 2]
    if not tokens:
        return list_memories(limit=10)

    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, category, content, created_at FROM memories ORDER BY id DESC"
        ).fetchall()

    scored = []
    for r in rows:
        norm_content = _normalize(r["content"])
        hits = sum(1 for t in tokens if t in norm_content)
        if hits > 0:
            scored.append((hits, dict(r)))

    scored.sort(key=lambda item: (item[0], item[1]["id"]), reverse=True)
    return [item[1] for item in scored[:8]]


def delete_memory(reference: str) -> list[dict]:
    ref = reference.strip()
    deleted = []
    with _connect() as conn:
        if ref.isdigit():
            row = conn.execute(
                "SELECT id, category, content, created_at FROM memories WHERE id = ?",
                (int(ref),),
            ).fetchone()
            if row:
                conn.execute("DELETE FROM memories WHERE id = ?", (int(ref),))
                deleted.append(dict(row))
            return deleted

        norm_ref = _normalize(ref)
        tokens = [t for t in norm_ref.split() if len(t) >= 2]
        rows = conn.execute(
            "SELECT id, category, content, created_at FROM memories ORDER BY id DESC"
        ).fetchall()

        for r in rows:
            norm_content = _normalize(r["content"])
            if norm_ref in norm_content or (tokens and all(t in norm_content for t in tokens)):
                conn.execute("DELETE FROM memories WHERE id = ?", (r["id"],))
                deleted.append(dict(r))
                break  # Borra solo la coincidencia más reciente por seguridad
    return deleted