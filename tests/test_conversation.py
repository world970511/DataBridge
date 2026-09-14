"""
대화 맥락 모듈 테스트.

agent/conversation.py의 컨텍스트 추출·후속 질의 판단·재작성과,
orchestrator.process_query(history=...)의 재작성 반영 흐름을 mock 기반으로 검증합니다.

실행:
    pytest tests/test_conversation.py -v -m unit
"""

from unittest.mock import patch

import pytest

from agent.conversation import (
    build_context,
    is_followup,
    contextualize_question,
    format_sql_context,
    _clean_rewrite,
)
from agent.orchestrator import process_query


@pytest.fixture
def sales_history():
    return [
        {"role": "user", "content": "sales 테이블에서 지역별 매출 보여줘"},
        {
            "role": "assistant",
            "content": "서울이 가장 높습니다.",
            "intent": "data",
            "sql": "SELECT region, SUM(amount) AS total FROM sales GROUP BY region",
            "tables": ["sales"],
            "data": [{"region": "서울", "total": 100}],
        },
    ]


@pytest.mark.unit
class TestBuildContext:

    def test_empty_history(self):
        ctx = build_context(None)
        assert ctx["turns"] == []
        assert ctx["last_sql"] is None

    def test_extracts_last_query_state(self, sales_history):
        ctx = build_context(sales_history)
        assert ctx["last_question"] == "sales 테이블에서 지역별 매출 보여줘"
        assert ctx["last_intent"] == "data"
        assert ctx["last_sql"].startswith("SELECT region")
        assert ctx["last_tables"] == ["sales"]
        assert ctx["last_columns"] == ["region", "total"]
        assert len(ctx["turns"]) == 2

    def test_prefers_resolved_question(self, sales_history):
        history = sales_history + [
            {"role": "user", "content": "그중 서울만", "resolved_question": "sales 테이블에서 서울 매출 보여줘"},
            {"role": "assistant", "content": "100원", "intent": "data"},
        ]
        ctx = build_context(history)
        assert ctx["last_question"] == "sales 테이블에서 서울 매출 보여줘"
        assert ctx["turns"][2]["content"] == "sales 테이블에서 서울 매출 보여줘"

    def test_truncates_turns_and_content(self):
        history = [{"role": "user", "content": "x" * 1000} for _ in range(20)]
        ctx = build_context(history)
        assert len(ctx["turns"]) == 6
        assert len(ctx["turns"][0]["content"]) <= 401


@pytest.mark.unit
class TestIsFollowup:

    def test_no_history_is_never_followup(self):
        assert is_followup("그중 서울만", build_context([])) is False

    def test_reference_marker(self, sales_history):
        assert is_followup("그중에서 매출 상위 3개 지역만 알려줘", build_context(sales_history))

    def test_short_question(self, sales_history):
        assert is_followup("월별로", build_context(sales_history))

    def test_standalone_question(self, sales_history):
        assert not is_followup("products 테이블의 카테고리 목록 조회해줘", build_context(sales_history))


@pytest.mark.unit
class TestContextualize:

    @patch("agent.conversation.generate", return_value="sales 테이블에서 서울 지역 매출만 보여줘")
    def test_rewrite(self, mock_gen, sales_history):
        out = contextualize_question("그중 서울만", build_context(sales_history))
        assert out == "sales 테이블에서 서울 지역 매출만 보여줘"
        prompt = mock_gen.call_args.kwargs["prompt"]
        assert "그중 서울만" in prompt and "FROM sales" in prompt
        assert mock_gen.call_args.kwargs["purpose"] == "agent"

    @patch("agent.conversation.generate", return_value="")
    def test_llm_failure_returns_original(self, mock_gen, sales_history):
        assert contextualize_question("그중 서울만", build_context(sales_history)) == "그중 서울만"

    def test_clean_rewrite(self):
        assert _clean_rewrite('<think>hmm</think>\nStandalone question: "서울 매출"\n설명') == "서울 매출"
        assert _clean_rewrite("   ") == ""

    def test_format_sql_context(self, sales_history):
        text = format_sql_context(build_context(sales_history))
        assert "FROM sales" in text and "region, total" in text
        assert format_sql_context(build_context([])) == ""


@pytest.mark.unit
class TestProcessQueryWithHistory:

    @patch("agent.orchestrator.detect_language", return_value="en")
    @patch("agent.orchestrator.log_action")
    @patch("agent.orchestrator.classify_intent", return_value="data")
    @patch("agent.orchestrator.sql_agent.process")
    @patch("agent.conversation.generate", return_value="sales 테이블에서 서울 지역 매출만 보여줘")
    def test_followup_is_rewritten_and_context_passed(
        self, mock_gen, mock_sql, mock_classify, mock_log, mock_lang, sales_history
    ):
        mock_sql.return_value = {"success": True, "answer": "100"}

        result = process_query("그중 서울만", user_id="kim", history=sales_history)

        assert result["resolved_question"] == "sales 테이블에서 서울 지역 매출만 보여줘"
        mock_classify.assert_called_once_with("sales 테이블에서 서울 지역 매출만 보여줘")
        args, kwargs = mock_sql.call_args
        assert args[0] == "sales 테이블에서 서울 지역 매출만 보여줘"
        assert kwargs["context"]["last_sql"].startswith("SELECT region")

    @patch("agent.orchestrator.detect_language", return_value="en")
    @patch("agent.orchestrator.log_action")
    @patch("agent.orchestrator.classify_intent", return_value="data")
    @patch("agent.orchestrator.sql_agent.process")
    @patch("agent.conversation.generate")
    def test_no_history_skips_rewrite(self, mock_gen, mock_sql, mock_classify, mock_log, mock_lang):
        mock_sql.return_value = {"success": True, "answer": "100"}

        result = process_query("sales 테이블에서 지역별 매출 보여줘", user_id="kim")

        assert result["resolved_question"] is None
        mock_gen.assert_not_called()
        assert mock_sql.call_args.kwargs["context"] is None
