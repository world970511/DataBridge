"""
대화 이력 저장소 모듈 — 채팅 세션과 메시지를 PostgreSQL에 영속화.

Streamlit session_state는 새로고침·WebSocket 재연결 시 초기화되므로,
대화 맥락(agent.conversation)을 유지하려면 이력을 DB에 저장해야 합니다.
사용자별로 여러 대화 세션을 두고, 세션을 다시 열면 이전 메시지와 맥락이 복원됩니다.

테이블 스키마 (db/init.sql 참조, 기존 배포는 ensure_schema()가 자동 생성):
    chat_sessions  (id, user_id, title, created_at, updated_at)
    chat_messages  (id, session_id, role, content, payload JSONB, created_at)

payload에는 UI 복원과 맥락 추출에 필요한 필드(sql, intent, tables, data 일부 등)를 저장합니다.
조회 결과 행은 _MAX_STORED_ROWS까지만 저장합니다.

의존 모듈:
    - db.connection: execute_query(), get_cursor() — PostgreSQL 접근
"""

import json
import logging
import threading

from db.connection import execute_query, get_cursor

logger = logging.getLogger(__name__)

# 메시지 payload에 저장할 조회 결과 최대 행 수 (UI 재표시용)
_MAX_STORED_ROWS = 200

# payload로 저장할 메시지 필드
_PAYLOAD_KEYS = (
    "data", "sql", "images", "groups", "duplicates", "success", "intent",
    "sql_category", "approval_id", "tables", "resolved_question",
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS chat_sessions (
    id          SERIAL PRIMARY KEY,
    user_id     VARCHAR(100) NOT NULL,
    title       VARCHAR(200),
    created_at  TIMESTAMPTZ DEFAULT NOW(),
    updated_at  TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_chat_sessions_user ON chat_sessions(user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS chat_messages (
    id          BIGSERIAL PRIMARY KEY,
    session_id  INTEGER NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
    role        VARCHAR(20) NOT NULL,
    content     TEXT,
    payload     JSONB,
    created_at  TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_chat_messages_session ON chat_messages(session_id, id);
"""

_schema_ready = False
_schema_lock = threading.Lock()


def ensure_schema():
    """chat_sessions/chat_messages 테이블이 없으면 생성 (프로세스당 1회)."""
    global _schema_ready
    if _schema_ready:
        return
    with _schema_lock:
        if _schema_ready:
            return
        with get_cursor() as cur:
            cur.execute(_SCHEMA_SQL)
        _schema_ready = True


def create_session(user_id: str, title: str) -> int:
    """새 대화 세션을 만들고 id를 반환. title은 첫 질의 앞부분을 권장."""
    ensure_schema()
    with get_cursor() as cur:
        cur.execute(
            "INSERT INTO chat_sessions (user_id, title) VALUES (%s, %s) RETURNING id",
            (user_id, title[:200]),
        )
        return cur.fetchone()[0]


def list_sessions(user_id: str, limit: int = 20) -> list[dict]:
    """사용자의 대화 세션을 최근 사용 순으로 조회."""
    ensure_schema()
    return execute_query(
        """
        SELECT id, title, created_at, updated_at
        FROM chat_sessions
        WHERE user_id = %s
        ORDER BY updated_at DESC
        LIMIT %s
        """,
        (user_id, limit),
    )


def get_messages(session_id: int, user_id: str) -> list[dict]:
    """
    세션의 메시지를 시간순으로 조회하여 chat_history 형식으로 반환.

    다른 사용자의 세션이면 빈 리스트를 반환합니다.
    """
    ensure_schema()
    rows = execute_query(
        """
        SELECT m.role, m.content, m.payload
        FROM chat_messages m
        JOIN chat_sessions s ON s.id = m.session_id
        WHERE m.session_id = %s AND s.user_id = %s
        ORDER BY m.id
        """,
        (session_id, user_id),
    )
    messages = []
    for row in rows:
        msg = {"role": row["role"], "content": row["content"] or ""}
        msg.update(row["payload"] or {})
        messages.append(msg)
    return messages


def add_message(session_id: int, message: dict):
    """메시지 1건을 저장하고 세션의 updated_at을 갱신."""
    ensure_schema()
    payload = {k: message[k] for k in _PAYLOAD_KEYS if message.get(k) is not None}
    if isinstance(payload.get("data"), list) and len(payload["data"]) > _MAX_STORED_ROWS:
        payload["data"] = payload["data"][:_MAX_STORED_ROWS]

    with get_cursor() as cur:
        cur.execute(
            "INSERT INTO chat_messages (session_id, role, content, payload) VALUES (%s, %s, %s, %s)",
            (
                session_id,
                message.get("role", "user"),
                message.get("content", ""),
                json.dumps(payload, ensure_ascii=False, default=str) if payload else None,
            ),
        )
        cur.execute(
            "UPDATE chat_sessions SET updated_at = NOW() WHERE id = %s",
            (session_id,),
        )
