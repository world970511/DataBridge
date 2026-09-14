"""
대화 맥락 모듈 — 이전 대화 이력을 바탕으로 후속 질의를 독립 질의로 재작성.

오케스트레이터와 각 에이전트는 질의 1건 단위로 동작(stateless)합니다.
이 모듈은 채팅 이력에서 "직전에 무엇을 조회했는지"를 구조화된 컨텍스트로 추출하고,
"그중 서울만", "월별로 다시" 같은 후속 질의를 이력 없이도 이해 가능한
독립 질의("sales 테이블에서 서울 지역 매출만 보여줘")로 재작성합니다.

재작성된 질의를 기존 파이프라인(의도 분류 → 에이전트)에 그대로 넣기 때문에
에이전트 코드는 대부분 수정할 필요가 없습니다. SQL 에이전트만 직전 SQL을
추가로 받아 수정 기반으로 SQL을 생성합니다.

컨텍스트 형식 (build_context 반환값):
    {
        "turns": [{"role": "user"|"assistant", "content": str}, ...],  — 최근 대화 (잘림)
        "last_question": str | None,   — 직전 사용자 질의 (재작성된 경우 재작성본)
        "last_intent": str | None,     — 직전 응답의 의도 (data, document, ...)
        "last_sql": str | None,        — 직전에 실행된 SQL
        "last_tables": list[str],      — 직전 SQL이 참조한 테이블
        "last_columns": list[str],     — 직전 조회 결과 컬럼
    }

의존 모듈:
    - agent._llm: generate() — 후속 질의 재작성
"""

import logging
import re

from agent._llm import generate

logger = logging.getLogger(__name__)

# 프롬프트에 넣을 최근 메시지 수 (user+assistant 합산)
_MAX_TURNS = 6
# 프롬프트에 넣을 메시지 1건당 최대 글자 수
_MAX_CONTENT_CHARS = 400

# 이전 대화를 가리키는 표현. 포함되면 후속 질의로 판단합니다.
_FOLLOWUP_MARKERS = [
    # 지시어/참조
    "그거", "그것", "이거", "이것", "저거", "그 결과", "이 결과", "위 결과", "위의", "위에서",
    "방금", "아까", "이전", "앞의", "앞에서", "해당", "거기", "여기서", "그중", "그 중",
    "그 테이블", "이 테이블", "그 문서", "이 문서", "그 이미지", "그 데이터", "이 데이터",
    # 수정/추가 요청
    "다시", "대신", "말고", "추가로", "더 ", "만 보여", "만 뽑", "만 알려", "기준으로",
    "정렬", "별로", "그럼", "그러면", "그리고",
    # English
    "that", "those", "them", "it ", "previous", "above", "same", "instead", "also", "only",
]

# 이 길이 이하의 짧은 질의는 대부분 앞 대화에 기대는 후속 질의입니다 ("월별로", "상위 5개").
_SHORT_QUESTION_CHARS = 12

_REWRITE_SYSTEM_PROMPT = """You rewrite a follow-up question into a standalone question.

Given the recent conversation and the user's new question, rewrite the new question so that
it can be understood WITHOUT the conversation. Resolve references such as "that", "those",
"그거", "그중", "방금 결과" using the conversation, and carry over the table names, document names,
filters and conditions that the new question depends on.

Rules:
- Output ONLY the rewritten question on a single line. No explanation, no quotes.
- Keep the user's language (Korean stays Korean).
- If the new question is already standalone or unrelated to the conversation, output it unchanged.
- Do not answer the question.
"""


def build_context(history: list[dict] | None, max_turns: int = _MAX_TURNS) -> dict:
    """
    채팅 이력(ui/chat.py의 chat_history 형식)에서 대화 컨텍스트를 추출.

    Args:
        history: [{role, content, sql?, intent?, data?, tables?, resolved_question?}, ...]
                 현재 질의는 포함하지 않은 이전 메시지 목록.
        max_turns: 프롬프트에 포함할 최근 메시지 수.

    Returns:
        모듈 docstring의 컨텍스트 딕셔너리. 이력이 없으면 turns가 빈 리스트.
    """
    context = {
        "turns": [],
        "last_question": None,
        "last_intent": None,
        "last_sql": None,
        "last_tables": [],
        "last_columns": [],
    }
    if not history:
        return context

    for msg in history[-max_turns:]:
        content = (msg.get("content") or "").strip()
        if msg.get("role") == "user" and msg.get("resolved_question"):
            content = msg["resolved_question"]
        if len(content) > _MAX_CONTENT_CHARS:
            content = content[:_MAX_CONTENT_CHARS] + "…"
        context["turns"].append({"role": msg.get("role", "user"), "content": content})

    for msg in reversed(history):
        role = msg.get("role")
        if role == "user" and context["last_question"] is None:
            context["last_question"] = msg.get("resolved_question") or msg.get("content")
        if role == "assistant":
            if context["last_intent"] is None and msg.get("intent"):
                context["last_intent"] = msg["intent"]
            if context["last_sql"] is None and msg.get("sql"):
                context["last_sql"] = msg["sql"]
                context["last_tables"] = list(msg.get("tables") or [])
                context["last_columns"] = _columns_of(msg)
        if context["last_question"] and context["last_intent"] and context["last_sql"]:
            break

    return context


def is_followup(question: str, context: dict) -> bool:
    """
    질의가 이전 대화에 기대는 후속 질의인지 규칙 기반으로 판단.

    이력이 없으면 항상 False. 참조 표현이 있거나 질의가 매우 짧으면 True.
    판단이 틀려도 재작성 프롬프트가 독립 질의는 그대로 반환하므로 결과는 안전합니다.
    """
    if not context or not context.get("turns"):
        return False

    q = question.strip().lower()
    if len(re.sub(r"\s+", "", q)) <= _SHORT_QUESTION_CHARS:
        return True
    return any(marker in q for marker in _FOLLOWUP_MARKERS)


def contextualize_question(question: str, context: dict) -> str:
    """
    후속 질의를 대화 맥락을 반영한 독립 질의로 재작성.

    이전 응답에 조회 결과 요약(실데이터)이 포함될 수 있으므로
    에이전트용 모델(purpose="agent", 로컬 모델 권장)을 사용합니다.

    LLM 호출 실패나 비정상 응답이면 원래 질의를 반환합니다.
    """
    prompt = _format_rewrite_prompt(question, context)
    response = generate(
        prompt=prompt,
        system=_REWRITE_SYSTEM_PROMPT,
        purpose="agent",
        temperature=0.0,
    )
    rewritten = _clean_rewrite(response)
    if not rewritten:
        logger.warning("Follow-up rewrite failed, using original question")
        return question

    logger.info(f"Follow-up rewritten: '{question[:50]}' → '{rewritten[:80]}'")
    return rewritten


def format_sql_context(context: dict) -> str:
    """
    SQL 에이전트 프롬프트에 덧붙일 직전 조회 정보 블록.

    직전 SQL이 없으면 빈 문자열을 반환합니다.
    """
    if not context or not context.get("last_sql"):
        return ""

    lines = [
        "Previous query in this conversation (modify it if the new question refines or extends it):",
        f"- Question: {context.get('last_question') or ''}",
        f"- SQL: {context['last_sql']}",
    ]
    if context.get("last_columns"):
        lines.append(f"- Result columns: {', '.join(context['last_columns'])}")
    return "\n".join(lines)


def _format_rewrite_prompt(question: str, context: dict) -> str:
    lines = ["Conversation:"]
    for turn in context.get("turns", []):
        speaker = "User" if turn["role"] == "user" else "Assistant"
        lines.append(f"{speaker}: {turn['content']}")
    if context.get("last_sql"):
        lines.append(f"(Last executed SQL: {context['last_sql']})")
    lines.append("")
    lines.append(f"New question: {question}")
    lines.append("Standalone question:")
    return "\n".join(lines)


def _clean_rewrite(response: str) -> str:
    """LLM 응답에서 재작성된 질의 한 줄만 추출. 비정상이면 빈 문자열."""
    if not response:
        return ""
    # <think> 블록을 내보내는 추론 모델 대응
    text = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    line = re.sub(r"^(standalone question|rewritten question|질문)\s*[:：]\s*", "", lines[0], flags=re.IGNORECASE)
    line = line.strip().strip('"\'“”‘’`').strip()
    if len(line) > 500:
        return ""
    return line


def _columns_of(msg: dict) -> list[str]:
    if msg.get("columns"):
        return list(msg["columns"])
    data = msg.get("data")
    if data and isinstance(data, list) and isinstance(data[0], dict):
        return list(data[0].keys())
    return []
