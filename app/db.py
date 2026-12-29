"""SQLite-first persistence with optional PostgreSQL backend.

Existing SQLite databases are migrated additively; approval and audit rows are
never dropped or recreated.
"""
from __future__ import annotations
import sqlite3, json, os, uuid, datetime
from contextlib import contextmanager
from .config import DATABASE_PATH, DATABASE_URL


class _PostgresConnection:
    def __init__(self, connection):
        self.connection = connection
    def execute(self, sql, params=()):
        return self.connection.execute(sql.replace("?", "%s"), params)


@contextmanager
def connect():
    if DATABASE_URL:
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:
            raise RuntimeError("DATABASE_URL is configured but psycopg is not installed. Install psycopg[binary].") from exc
        raw = psycopg.connect(DATABASE_URL, row_factory=dict_row)
        try:
            yield _PostgresConnection(raw)
            raw.commit()
        except Exception:
            raw.rollback()
            raise
        finally:
            raw.close()
    else:
        os.makedirs(os.path.dirname(DATABASE_PATH) or ".", exist_ok=True)
        raw = sqlite3.connect(DATABASE_PATH)
        raw.row_factory = sqlite3.Row
        try:
            yield raw
            raw.commit()
        except Exception:
            raw.rollback()
            raise
        finally:
            raw.close()


def init_db():
    with connect() as c:
        if DATABASE_URL:
            c.execute("""CREATE TABLE IF NOT EXISTS approvals(
                id TEXT PRIMARY KEY, user_id TEXT, action TEXT, payload TEXT,
                status TEXT, created_at TEXT, reviewer TEXT)""")
            c.execute("""CREATE TABLE IF NOT EXISTS audit(
                id BIGSERIAL PRIMARY KEY, user_id TEXT, event TEXT, detail TEXT, created_at TEXT)""")
            c.execute("""CREATE TABLE IF NOT EXISTS agent_memory(
                id BIGSERIAL PRIMARY KEY, user_id TEXT, memory_type TEXT, content TEXT, created_at TEXT)""")
        else:
            c.execute("CREATE TABLE IF NOT EXISTS approvals(id TEXT PRIMARY KEY, user_id TEXT, action TEXT, payload TEXT, status TEXT, created_at TEXT, reviewer TEXT)")
            c.execute("CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, event TEXT, detail TEXT, created_at TEXT)")
        c.execute("""CREATE TABLE IF NOT EXISTS token_usage(
            id TEXT PRIMARY KEY, user_id TEXT, source TEXT, session_id TEXT,
            prompt_tokens BIGINT, completion_tokens BIGINT, total_tokens BIGINT,
            estimated_cost_usd DOUBLE PRECISION, created_at TEXT)""")
        c.execute("CREATE TABLE IF NOT EXISTS chat(session_id TEXT, role TEXT, content TEXT, created_at TEXT)")
        if not DATABASE_URL:
            c.execute("CREATE TABLE IF NOT EXISTS agent_memory(id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, memory_type TEXT, content TEXT, created_at TEXT)")
        c.execute("CREATE TABLE IF NOT EXISTS crm_mock(customer_id TEXT PRIMARY KEY, status TEXT, note TEXT)")
        if DATABASE_URL:
            c.execute("""CREATE TABLE IF NOT EXISTS mock_email_outbox(
                id TEXT PRIMARY KEY, recipient TEXT, subject TEXT, body TEXT,
                status TEXT, created_at TEXT)""")
        else:
            c.execute("""CREATE TABLE IF NOT EXISTS mock_email_outbox(
                id TEXT PRIMARY KEY, recipient TEXT, subject TEXT, body TEXT,
                status TEXT, created_at TEXT)""")


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def audit(user_id, event, detail):
    with connect() as c:
        c.execute("INSERT INTO audit(user_id,event,detail,created_at) VALUES(?,?,?,?)",
                  (user_id, event, str(detail)[:4000], utc_now()))


def create_approval(user_id, action, payload):
    aid = str(uuid.uuid4())
    with connect() as c:
        c.execute("INSERT INTO approvals VALUES(?,?,?,?,?,?,?)",
                  (aid, user_id, action, json.dumps(payload), "PENDING", utc_now(), None))
    audit(user_id, "approval_pending", action)
    return aid


def get_approval(aid):
    with connect() as c:
        return c.execute("SELECT * FROM approvals WHERE id=?", (aid,)).fetchone()


def resolve_approval(aid, decision, reviewer):
    with connect() as c:
        cursor = c.execute(
            "UPDATE approvals SET status=?, reviewer=? WHERE id=? AND status='PENDING'",
            (decision.upper(), reviewer, aid)
        )
        if cursor.rowcount != 1:
            return None
        return c.execute("SELECT * FROM approvals WHERE id=?", (aid,)).fetchone()


def execute_approved_action(row):
    """Execute only local mock effects after a successful approval transition."""
    payload = json.loads(row["payload"] or "{}")
    action = row["action"]
    if action == "mock_crm_update":
        customer_id = str(payload.get("customer_id") or "demo-customer")
        status = str(payload.get("status") or "reviewed")
        note = str(payload.get("note") or payload.get("request") or "Approved mock CRM update")[:1000]
        with connect() as c:
            c.execute("""INSERT INTO crm_mock(customer_id,status,note) VALUES(?,?,?)
                ON CONFLICT(customer_id) DO UPDATE SET status=excluded.status,note=excluded.note""",
                (customer_id, status, note))
        result = {"executed": True, "effect": "mock_crm_record_updated", "customer_id": customer_id}
    elif action == "mock_email":
        with connect() as c:
            c.execute("INSERT INTO mock_email_outbox VALUES(?,?,?,?,?,?)",
                      (str(uuid.uuid4()), str(payload.get("recipient") or "not-specified"),
                       str(payload.get("subject") or "Approved draft")[:200],
                       str(payload.get("body") or payload.get("request") or "")[:4000],
                       "MOCK_QUEUED", utc_now()))
        result = {"executed": True, "effect": "mock_email_queued", "external_email_sent": False}
    else:
        result = {"executed": False, "effect": "no_registered_mock_action"}
    audit(row["user_id"], "approved_action_executed", json.dumps(result))
    return result


def save_agent_memory(user_id, content, memory_type="long_term"):
    with connect() as c:
        c.execute("INSERT INTO agent_memory(user_id,memory_type,content,created_at) VALUES(?,?,?,?)",
                  (user_id, memory_type, str(content)[:3000], utc_now()))
        # Keep a bounded long-term record per user.
        if DATABASE_URL:
            c.execute("""DELETE FROM agent_memory WHERE user_id=? AND id NOT IN
                (SELECT id FROM agent_memory WHERE user_id=? ORDER BY id DESC LIMIT 50)""",
                (user_id, user_id))
        else:
            c.execute("""DELETE FROM agent_memory WHERE user_id=? AND rowid NOT IN
                (SELECT rowid FROM agent_memory WHERE user_id=? ORDER BY id DESC LIMIT 50)""",
                (user_id, user_id))


def get_agent_memory(user_id, limit=10):
    with connect() as c:
        rows = c.execute("SELECT memory_type,content,created_at FROM agent_memory WHERE user_id=? ORDER BY id DESC LIMIT ?",
                         (user_id, limit)).fetchall()
    return [dict(row) for row in reversed(rows)]


def save_chat(session_id, role, content):
    with connect() as c:
        c.execute(
            "INSERT INTO chat(session_id,role,content,created_at) VALUES(?,?,?,?)",
            (session_id, role, content, utc_now())
        )
        c.execute(
            """DELETE FROM chat
               WHERE session_id = ?
               AND rowid NOT IN (
                   SELECT rowid FROM chat WHERE session_id = ?
                   ORDER BY rowid DESC LIMIT 10
               )""",
            (session_id, session_id)
        ) if not DATABASE_URL else c.execute(
            """DELETE FROM chat WHERE session_id=? AND ctid NOT IN
               (SELECT ctid FROM chat WHERE session_id=? ORDER BY created_at DESC LIMIT 10)""",
            (session_id, session_id)
        )


def get_chat_history(session_id, limit=10):
    with connect() as c:
        rows = c.execute(
            "SELECT role,content FROM chat WHERE session_id=? ORDER BY created_at DESC LIMIT ?",
            (session_id, limit)
        ).fetchall()
    return [dict(row) for row in reversed(rows)]


def save_token_usage(user_id, source, prompt_tokens, completion_tokens,
                     session_id=None, estimated_cost_usd=0.0):
    prompt_tokens = max(0, int(prompt_tokens))
    completion_tokens = max(0, int(completion_tokens))
    total_tokens = prompt_tokens + completion_tokens
    with connect() as c:
        c.execute(
            """INSERT INTO token_usage
            (id,user_id,source,session_id,prompt_tokens,completion_tokens,
             total_tokens,estimated_cost_usd,created_at)
            VALUES(?,?,?,?,?,?,?,?,?)""",
            (str(uuid.uuid4()), str(user_id), str(source), session_id,
             prompt_tokens, completion_tokens, total_tokens,
             float(estimated_cost_usd), utc_now())
        )
