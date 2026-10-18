import re
import sqlite3
from pathlib import Path
from contextlib import contextmanager

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "arthur_memory.db"


@contextmanager
def get_connection():
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA busy_timeout = 10000")
        connection.execute("PRAGMA foreign_keys = ON")
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT 'New conversation',
                created_at TEXT NOT NULL DEFAULT
                    (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                updated_at TEXT NOT NULL DEFAULT
                    (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT
                    (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                FOREIGN KEY(conversation_id)
                    REFERENCES conversations(id) ON DELETE CASCADE
            )
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_conversation
            ON messages(conversation_id, id)
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'general',
                created_at TEXT NOT NULL DEFAULT
                    (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                updated_at TEXT NOT NULL DEFAULT
                    (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            )
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_memories_category
            ON memories(category)
        """)


def create_conversation(conversation_id, title="New conversation"):
    with get_connection() as connection:
        connection.execute(
            "INSERT INTO conversations (id, title) VALUES (?, ?)",
            (conversation_id, title[:100]),
        )


def conversation_exists(conversation_id):
    with get_connection() as connection:
        row = connection.execute(
            "SELECT 1 FROM conversations WHERE id = ?",
            (conversation_id,),
        ).fetchone()
        return row is not None


def add_message(conversation_id, role, content):
    with get_connection() as connection:
        connection.execute(
            """INSERT INTO messages (conversation_id, role, content)
               VALUES (?, ?, ?)""",
            (conversation_id, role, content),
        )
        connection.execute(
            """UPDATE conversations
               SET updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
               WHERE id = ?""",
            (conversation_id,),
        )
        if role == "user":
            connection.execute(
                """UPDATE conversations SET title = ?
                   WHERE id = ? AND title = 'New conversation'""",
                (content[:80], conversation_id),
            )


def get_messages(conversation_id, limit=30):
    with get_connection() as connection:
        rows = connection.execute(
            """SELECT role, content, created_at FROM (
                   SELECT id, role, content, created_at
                   FROM messages WHERE conversation_id = ?
                   ORDER BY id DESC LIMIT ?
               ) ORDER BY id ASC""",
            (conversation_id, limit),
        ).fetchall()
        return [dict(row) for row in rows]


def list_conversations(limit=50):
    with get_connection() as connection:
        rows = connection.execute(
            """SELECT c.id, c.title, c.created_at, c.updated_at,
                      COUNT(m.id) AS message_count
               FROM conversations c
               LEFT JOIN messages m ON m.conversation_id = c.id
               GROUP BY c.id
               ORDER BY c.updated_at DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]


def save_memory(content, category="general"):
    content = content.strip()
    category = category.strip().lower() or "general"
    if not content:
        raise ValueError("Memory content cannot be empty.")

    with get_connection() as connection:
        existing = connection.execute(
            """SELECT id FROM memories
               WHERE content = ? COLLATE NOCASE""",
            (content,),
        ).fetchone()

        if existing:
            connection.execute(
                """UPDATE memories
                   SET category = ?,
                       updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                   WHERE id = ?""",
                (category, existing["id"]),
            )
            return existing["id"]

        cursor = connection.execute(
            "INSERT INTO memories (content, category) VALUES (?, ?)",
            (content, category),
        )
        return cursor.lastrowid


def list_memories(query=None, limit=100):
    with get_connection() as connection:
        if query and query.strip():
            words = re.findall(r"[a-zA-Z0-9_'-]{2,}", query.lower())
            words = list(dict.fromkeys(words))[:8]
            if words:
                conditions = " OR ".join(
                    ["content LIKE ? COLLATE NOCASE"] * len(words)
                    + ["category LIKE ? COLLATE NOCASE"] * len(words)
                )
                params = (
                    [f"%{word}%" for word in words]
                    + [f"%{word}%" for word in words]
                    + [limit]
                )
                rows = connection.execute(
                    f"""SELECT id, content, category, created_at, updated_at
                        FROM memories WHERE {conditions}
                        ORDER BY updated_at DESC LIMIT ?""",
                    params,
                ).fetchall()
            else:
                rows = []
        else:
            rows = connection.execute(
                """SELECT id, content, category, created_at, updated_at
                   FROM memories ORDER BY updated_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]


def delete_memory(memory_id):
    with get_connection() as connection:
        cursor = connection.execute(
            "DELETE FROM memories WHERE id = ?", (memory_id,)
        )
        return cursor.rowcount > 0
