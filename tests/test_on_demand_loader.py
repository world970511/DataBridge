"""
온디맨드 적재 테스트.

watcher/loader/on_demand_loader.py의 load_table()/ensure_table_loaded()와
agent/sql_agent.py의 실행 직전 자동 적재(_ensure_referenced_tables_loaded) 동작을
mock 기반으로 검증합니다. 실제 DB나 파일 적재는 수행하지 않습니다.

실행:
    pytest tests/test_on_demand_loader.py -v -m unit
"""

from unittest.mock import patch

import pytest

from agent.sql_agent import (
    process,
    _extract_referenced_tables,
    _ensure_referenced_tables_loaded,
)
from approval.sql_classifier import SqlCategory
from watcher.loader.on_demand_loader import load_table, ensure_table_loaded


# ============================================
# load_table() 테스트
# ============================================

@pytest.mark.unit
class TestLoadTable:
    """load_table() — 카탈로그 상태/원본 파일에 따른 적재 분기."""

    @patch("watcher.loader.on_demand_loader.get_table_info", return_value=None)
    def test_unknown_table(self, mock_info):
        result = load_table("nope")
        assert result["success"] is False
        assert "등록되어 있지 않습니다" in result["message"]

    @patch("watcher.loader.on_demand_loader.update_load_status")
    @patch("watcher.loader.on_demand_loader.get_table_info")
    def test_already_loaded_skips(self, mock_info, mock_update):
        mock_info.return_value = {"load_status": "loaded", "row_count": 10}
        result = load_table("sales")
        assert result["success"] is True
        assert result["row_count"] == 10
        mock_update.assert_not_called()

    @patch("watcher.loader.on_demand_loader.update_load_status")
    @patch("watcher.loader.on_demand_loader.get_table_info")
    def test_missing_source_file_marks_failed(self, mock_info, mock_update, tmp_path):
        mock_info.return_value = {
            "load_status": "pending",
            "source_file": str(tmp_path / "gone.csv"),
            "file_type": "csv",
        }
        result = load_table("gone")
        assert result["success"] is False
        mock_update.assert_called_once_with("gone", "failed")

    @patch("watcher.loader.csv_loader.load_csv", return_value="sales")
    @patch("watcher.loader.on_demand_loader.update_load_status")
    @patch("watcher.loader.on_demand_loader.get_table_info")
    def test_pending_csv_loads(self, mock_info, mock_update, mock_load, tmp_path):
        csv = tmp_path / "sales.csv"
        csv.write_text("a\n1\n", encoding="utf-8")
        mock_info.side_effect = [
            {"load_status": "pending", "source_file": str(csv),
             "file_type": "csv", "data_category": "statistics"},
            {"load_status": "loaded", "row_count": 1},
        ]
        result = load_table("sales")
        assert result["success"] is True
        assert result["row_count"] == 1
        mock_load.assert_called_once_with(str(csv), data_category="statistics")
        mock_update.assert_not_called()


# ============================================
# ensure_table_loaded() 테스트
# ============================================

@pytest.mark.unit
class TestEnsureTableLoaded:
    """ensure_table_loaded() — failed 상태는 자동 재시도하지 않음."""

    @patch("watcher.loader.on_demand_loader.load_table")
    @patch("watcher.loader.on_demand_loader.get_table_info")
    def test_failed_is_not_retried(self, mock_info, mock_load):
        mock_info.return_value = {"load_status": "failed"}
        assert ensure_table_loaded("sales") is False
        mock_load.assert_not_called()

    @patch("watcher.loader.on_demand_loader.load_table")
    @patch("watcher.loader.on_demand_loader.get_table_info")
    def test_pending_is_loaded(self, mock_info, mock_load):
        mock_info.return_value = {"load_status": "pending"}
        mock_load.return_value = {"success": True}
        assert ensure_table_loaded("sales") is True
        mock_load.assert_called_once_with("sales")


# ============================================
# sql_agent 실행 직전 자동 적재 테스트
# ============================================

@pytest.mark.unit
class TestExtractReferencedTables:
    """_extract_referenced_tables() — SQL 테이블 참조 추출."""

    def test_schema_qualified_and_quoted(self):
        sql = 'SELECT * FROM public.sales s JOIN "products" p ON s.id = p.id'
        assert _extract_referenced_tables(sql) == ["sales", "products"]

    def test_write_statements(self):
        assert _extract_referenced_tables("INSERT INTO mart_a SELECT * FROM t1") == ["mart_a", "t1"]
        assert _extract_referenced_tables("UPDATE sales SET a = 1") == ["sales"]

    def test_identifier_containing_keyword_is_not_matched(self):
        assert _extract_referenced_tables("SELECT updated_at FROM x") == ["x"]


@pytest.mark.unit
class TestEnsureReferencedTablesLoaded:
    """_ensure_referenced_tables_loaded() — 상태별 반환값."""

    @patch("agent.sql_agent.log_action")
    @patch("watcher.loader.on_demand_loader.load_table")
    @patch("catalog.catalog.get_table_load_status")
    def test_pending_loads_and_returns_none(self, mock_status, mock_load, mock_log):
        mock_status.return_value = "pending"
        mock_load.return_value = {"success": True, "message": "ok"}
        assert _ensure_referenced_tables_loaded("SELECT * FROM sales", "kim") is None
        mock_load.assert_called_once_with("sales")

    @patch("agent.sql_agent.log_action")
    @patch("watcher.loader.on_demand_loader.load_table")
    @patch("catalog.catalog.get_table_load_status")
    def test_load_failure_returns_message(self, mock_status, mock_load, mock_log):
        mock_status.return_value = "pending"
        mock_load.return_value = {"success": False, "message": "원본 파일을 찾을 수 없습니다: x"}
        msg = _ensure_referenced_tables_loaded("SELECT * FROM sales", "kim")
        assert "원본 파일" in msg

    @patch("watcher.loader.on_demand_loader.load_table")
    @patch("catalog.catalog.get_table_load_status")
    def test_failed_status_returns_message_without_retry(self, mock_status, mock_load):
        mock_status.return_value = "failed"
        msg = _ensure_referenced_tables_loaded("SELECT * FROM sales", "kim")
        assert "재시도" in msg
        mock_load.assert_not_called()

    @patch("catalog.catalog.get_table_load_status", side_effect=Exception("db down"))
    def test_catalog_error_does_not_block(self, mock_status):
        assert _ensure_referenced_tables_loaded("SELECT * FROM sales", "kim") is None


@pytest.mark.unit
class TestProcessLoadOrdering:
    """process() — 승인이 필요한 SQL은 적재하지 않고, 적재 실패 시 실행하지 않음."""

    @patch("agent.sql_agent._ensure_referenced_tables_loaded")
    @patch("agent.sql_agent.create_request", return_value=7)
    @patch("agent.sql_agent.generate")
    @patch("agent.sql_agent.get_all_tables_summary", return_value="### sales")
    @patch("agent.sql_agent.log_action")
    def test_needs_approval_does_not_load(self, mock_log, mock_schema, mock_gen, mock_create, mock_ensure):
        mock_gen.return_value = "```sql\nDELETE FROM sales\n```"
        result = process("삭제해줘", user_id="kim")
        assert result["sql_category"] == SqlCategory.NEEDS_APPROVAL.value
        mock_ensure.assert_not_called()

    @patch("agent.sql_agent.execute_select")
    @patch("agent.sql_agent._ensure_referenced_tables_loaded", return_value="적재 실패")
    @patch("agent.sql_agent.generate")
    @patch("agent.sql_agent.get_all_tables_summary", return_value="### sales")
    @patch("agent.sql_agent.log_action")
    def test_load_failure_stops_execution(self, mock_log, mock_schema, mock_gen, mock_ensure, mock_exec):
        mock_gen.return_value = "```sql\nSELECT * FROM sales\n```"
        result = process("보여줘", user_id="kim")
        assert result["success"] is False
        assert result["answer"] == "적재 실패"
        mock_exec.assert_not_called()
