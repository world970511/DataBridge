"""
DataBridge 채팅 페이지.

자연어 질의를 입력받아 AI 에이전트(SQL/문서/이미지)를 호출하고,
결과를 채팅 형식으로 표시합니다. SQL 실행 결과는 DataFrame 테이블로,
이미지 검색 결과는 썸네일 그리드로 표시됩니다.

대화 맥락 유지:
    이전 메시지를 process_query(history=...)로 넘겨 "그중 서울만" 같은 후속 질의를 처리합니다.
    대화는 agent.chat_store로 DB에 저장되어 새로고침 후에도 최근 대화가 복원되며,
    상단에서 이전 대화를 골라 이어서 질문하거나 새 대화를 시작할 수 있습니다.
    DB 저장에 실패하면 session_state만으로 동작합니다(새로고침 시 이력 소실).

Streamlit session_state 키:
    - "chat_history": list[dict] — 채팅 이력 [{role, content, data?, sql?, images?, ...}]
    - "chat_session_id": int | None — 현재 대화 세션 id (None이면 첫 질문 시 생성)
    - "chat_user": str — chat_history를 불러온 사용자 (사용자 전환 시 재로딩)

의존 모듈:
    - agent.orchestrator: process_query() — 질의 라우팅 + 에이전트 호출
    - agent.chat_store: 대화 세션/메시지 저장·조회
    - auth.session: get_current_user() — 현재 로그인 사용자 조회
"""

import logging
from pathlib import Path

import streamlit as st
import pandas as pd

from agent.orchestrator import process_query
from agent import chat_store
from auth.session import get_current_user

logger = logging.getLogger(__name__)


def _init_chat_state(user_id: str):
    """채팅 세션 상태 초기화. 처음 열거나 사용자가 바뀌면 가장 최근 대화를 복원."""
    if st.session_state.get("chat_user") == user_id and "chat_history" in st.session_state:
        return

    st.session_state["chat_user"] = user_id
    st.session_state["chat_history"] = []
    st.session_state["chat_session_id"] = None

    try:
        sessions = chat_store.list_sessions(user_id, limit=1)
        if sessions:
            _switch_session(sessions[0]["id"], user_id)
    except Exception as e:
        logger.warning(f"Failed to restore chat session: {e}")


def _switch_session(session_id: int | None, user_id: str):
    """현재 대화를 session_id로 전환 (None이면 새 대화)."""
    st.session_state["chat_session_id"] = session_id
    st.session_state["chat_history"] = []
    if session_id is None:
        return
    try:
        st.session_state["chat_history"] = chat_store.get_messages(session_id, user_id)
    except Exception as e:
        logger.warning(f"Failed to load chat messages: {e}")


def _render_session_bar(user_id: str):
    """이전 대화 선택 + 새 대화 버튼."""
    try:
        sessions = chat_store.list_sessions(user_id)
    except Exception as e:
        logger.debug(f"Chat sessions unavailable: {e}")
        return

    current = st.session_state["chat_session_id"]
    labels = {
        s["id"]: f"{s['title'] or '대화'} · {s['updated_at']:%m/%d %H:%M}"
        for s in sessions
    }
    options = [None] + list(labels)
    if current is not None and current not in labels:
        options.insert(1, current)

    col1, col2 = st.columns([4, 1])
    with col1:
        choice = st.selectbox(
            "대화 선택",
            options,
            index=options.index(current),
            format_func=lambda sid: "🆕 새 대화" if sid is None else labels.get(sid, f"대화 #{sid}"),
            label_visibility="collapsed",
        )
    with col2:
        new_clicked = st.button("➕ 새 대화", use_container_width=True)

    if new_clicked and current is not None:
        _switch_session(None, user_id)
        st.rerun()
    elif choice != current:
        _switch_session(choice, user_id)
        st.rerun()


def _save_turn(user_id: str, user_msg: dict, assistant_msg: dict):
    """질문/응답 한 쌍을 DB에 저장. 첫 질문이면 세션을 생성."""
    try:
        session_id = st.session_state["chat_session_id"]
        if session_id is None:
            session_id = chat_store.create_session(user_id, user_msg["content"][:50])
            st.session_state["chat_session_id"] = session_id
        chat_store.add_message(session_id, user_msg)
        chat_store.add_message(session_id, assistant_msg)
    except Exception as e:
        logger.warning(f"Failed to save chat turn: {e}")


def _render_message_body(msg: dict):
    """어시스턴트/사용자 메시지 본문과 첨부 결과(테이블, SQL, 이미지)를 표시."""
    st.markdown(msg.get("content") or "응답을 생성하지 못했습니다.")

    if msg.get("resolved_question"):
        st.caption(f"🔗 이전 대화를 반영해 이렇게 이해했어요: {msg['resolved_question']}")

    # SQL 결과 테이블 표시
    if msg.get("data") and len(msg["data"]) > 0:
        df = pd.DataFrame(msg["data"])
        st.dataframe(df, use_container_width=True)

    # SQL 코드 표시
    if msg.get("sql"):
        with st.expander("🔍 실행된 SQL"):
            st.code(msg["sql"], language="sql")

    # 이미지 결과 표시
    if msg.get("images"):
        _render_image_results(msg["images"])

    # 이미지 그룹 표시
    if msg.get("groups"):
        _render_image_groups(msg["groups"])

    # 중복 이미지 표시
    if msg.get("duplicates"):
        _render_duplicate_images(msg["duplicates"])


def render_chat_page():
    """
    채팅 페이지를 렌더링.

    1. 대화 선택 바 표시 (이전 대화 이어가기 / 새 대화)
    2. 채팅 이력을 st.chat_message로 순차 표시
    3. st.chat_input으로 사용자 입력 대기
    4. 입력 시 이전 이력과 함께 process_query() 호출 → 결과를 이력에 추가하고 DB에 저장
    """
    user = get_current_user()
    user_id = user["username"] if user else "system"
    _init_chat_state(user_id)

    st.title("💬 Chat")
    st.caption("자연어로 데이터를 조회하거나 문서/이미지를 검색하세요. 이전 대화를 이어서 질문할 수 있습니다.")

    _render_session_bar(user_id)

    # 기존 채팅 이력 표시 (재작성 캡션은 어시스턴트 메시지에만 표시)
    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg.get("content", ""))
            else:
                _render_message_body(msg)

    # 사용자 입력
    user_input = st.chat_input("질문을 입력하세요...")

    if user_input:
        previous_history = list(st.session_state["chat_history"])
        user_msg = {"role": "user", "content": user_input}
        st.session_state["chat_history"].append(user_msg)

        with st.chat_message("user"):
            st.markdown(user_input)

        # AI 응답 생성
        with st.chat_message("assistant"):
            with st.spinner("🤔 생각 중..."):
                try:
                    result = process_query(user_input, user_id=user_id, history=previous_history)
                except Exception as e:
                    logger.error(f"process_query failed: {e}")
                    result = {
                        "success": False,
                        "answer": f"시스템 오류가 발생했습니다: {str(e)}",
                        "data": [],
                        "sql": None,
                    }

            assistant_msg = {
                "role": "assistant",
                "content": result.get("answer", ""),
                "data": result.get("data", []),
                "sql": result.get("sql"),
                "images": result.get("images") or None,
                "groups": result.get("groups"),
                "duplicates": result.get("duplicates"),
                "success": result.get("success", False),
                "intent": result.get("intent"),
                "sql_category": result.get("sql_category"),
                "approval_id": result.get("approval_id"),
                "tables": result.get("tables"),
                "resolved_question": result.get("resolved_question"),
            }
            _render_message_body(assistant_msg)

        # 재작성된 질의는 다음 턴의 맥락 추출에도 사용
        if result.get("resolved_question"):
            user_msg["resolved_question"] = result["resolved_question"]

        st.session_state["chat_history"].append(assistant_msg)
        _save_turn(user_id, user_msg, assistant_msg)


def _render_image_results(images: list[dict]):
    """
    이미지 검색 결과를 4열 썸네일 그리드로 표시.

    각 이미지에 썸네일 경로가 있으면 이미지를, 없으면 파일명만 표시합니다.
    유사도 점수가 있으면 캡션에 포함합니다.
    """
    if not images:
        return

    # 그룹/중복 정보만 있는 결과는 별도 렌더러에서 처리
    has_similarity = any("similarity" in img for img in images)
    if not has_similarity:
        return

    cols = st.columns(4)
    for idx, img in enumerate(images):
        with cols[idx % 4]:
            name = img.get("image_name", "unknown")
            similarity = img.get("similarity")
            thumb = img.get("thumbnail_path", "")

            caption = name
            if similarity is not None:
                caption += f" ({similarity:.0%})"

            if thumb and Path(thumb).is_file():
                st.image(thumb, caption=caption, use_container_width=True)
            else:
                st.markdown(f"🖼️ {caption}")


def _render_image_groups(groups: dict):
    """
    클러스터링 그룹 결과를 아코디언(expander) + 썸네일 그리드로 표시.
    """
    if not groups:
        return

    from catalog.catalog import get_image_by_name

    for group_id, members in groups.items():
        with st.expander(f"그룹 {group_id + 1} ({len(members)}장)", expanded=False):
            cols = st.columns(min(4, len(members)))
            for idx, name in enumerate(members):
                with cols[idx % len(cols)]:
                    info = get_image_by_name(name)
                    thumb = info.get("thumbnail_path", "") if info else ""
                    if thumb and Path(thumb).is_file():
                        st.image(thumb, caption=name, use_container_width=True)
                    else:
                        st.markdown(f"🖼️ {name}")


def _render_duplicate_images(duplicates: list[list[str]]):
    """
    중복 이미지 그룹을 경고 배너 + 그룹별 컨테이너로 표시.

    정보 표시만 수행하며 삭제 버튼은 제공하지 않습니다.
    """
    if not duplicates:
        return

    from catalog.catalog import get_image_by_name

    st.info("ℹ️ 아래는 시각적으로 유사한 이미지 그룹입니다. 삭제가 필요하면 데이터 관리 페이지를 이용해 주세요.")

    for idx, group in enumerate(duplicates, 1):
        with st.container(border=True):
            st.markdown(f"**중복 그룹 {idx}** ({len(group)}장)")
            cols = st.columns(min(4, len(group)))
            for j, name in enumerate(group):
                with cols[j % len(cols)]:
                    info = get_image_by_name(name)
                    thumb = info.get("thumbnail_path", "") if info else ""
                    if thumb and Path(thumb).is_file():
                        st.image(thumb, caption=name, use_container_width=True)
                    else:
                        st.markdown(f"🖼️ {name}")
