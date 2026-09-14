"""
온디맨드 데이터 적재 모듈 — 카탈로그에 pending 상태로 등록된 파일을 실제 DB에 적재.

파일 감지 시 메타데이터만 등록(pending)하고, 사용자가 채팅이나 UI에서
데이터를 요청하면 이 모듈을 통해 실제 PostgreSQL 테이블을 생성합니다.

사용 시나리오:
1. 사용자가 "sales 데이터 보여줘" → sql_agent가 sales 테이블이 pending인 것을 감지
   → load_table("sales") 호출 → DB 적재 후 쿼리 실행
2. 사용자가 UI에서 "적재" 버튼 클릭 → load_table() 호출
3. 사용자가 "이 파일로 마트 만들어줘" → 해당 파일 적재 후 마트 생성

의존 모듈:
    - catalog.catalog: get_table_info(), update_load_status()
    - watcher.loader.csv_loader: load_csv()
    - watcher.loader.excel_loader: load_excel()
"""

import logging
from pathlib import Path
from typing import Optional

from catalog.catalog import get_table_info, update_load_status

logger = logging.getLogger(__name__)


def load_table(table_name: str) -> dict:
    """
    pending 상태인 테이블을 실제 DB에 적재.

    카탈로그에서 테이블 정보를 조회하여 원본 파일 경로와 파일 유형을 확인한 후,
    적절한 로더(csv_loader 또는 excel_loader)를 호출합니다.
    적재 성공 시 load_status를 'loaded'로, 실패 시 'failed'로 업데이트합니다.

    Args:
        table_name: 카탈로그에 등록된 테이블명.

    Returns:
        {
            "success": bool,
            "table_name": str,
            "message": str,
            "row_count": int | None,
        }
    """
    table_info = get_table_info(table_name)
    if not table_info:
        return {
            "success": False,
            "table_name": table_name,
            "message": f"카탈로그에 '{table_name}' 테이블이 등록되어 있지 않습니다.",
            "row_count": None,
        }

    load_status = table_info.get("load_status", "loaded")
    if load_status == "loaded":
        return {
            "success": True,
            "table_name": table_name,
            "message": f"'{table_name}' 테이블은 이미 적재되어 있습니다.",
            "row_count": table_info.get("row_count", 0),
        }

    source_file = table_info.get("source_file", "")
    file_type = table_info.get("file_type", "")
    data_category = table_info.get("data_category", "statistics")

    if not source_file or not Path(source_file).exists():
        update_load_status(table_name, "failed")
        return {
            "success": False,
            "table_name": table_name,
            "message": f"원본 파일을 찾을 수 없습니다: {source_file}",
            "row_count": None,
        }

    logger.info(f"On-demand loading: {table_name} from {source_file} (type={file_type})")

    try:
        if file_type == "csv":
            from watcher.loader.csv_loader import load_csv
            result = load_csv(source_file, data_category=data_category)
        elif file_type == "excel":
            from watcher.loader.excel_loader import load_excel
            result = load_excel(source_file, data_category=data_category)
        else:
            update_load_status(table_name, "failed")
            return {
                "success": False,
                "table_name": table_name,
                "message": f"지원하지 않는 파일 유형입니다: {file_type}",
                "row_count": None,
            }

        if result:
            # load_csv는 str, load_excel은 list[str] 반환
            loaded_info = get_table_info(table_name)
            row_count = loaded_info.get("row_count", 0) if loaded_info else 0
            logger.info(f"On-demand load complete: {table_name} ({row_count} rows)")
            return {
                "success": True,
                "table_name": table_name,
                "message": f"'{table_name}' 테이블이 성공적으로 적재되었습니다 ({row_count:,}행).",
                "row_count": row_count,
            }
        else:
            update_load_status(table_name, "failed")
            return {
                "success": False,
                "table_name": table_name,
                "message": f"'{table_name}' 테이블 적재에 실패했습니다.",
                "row_count": None,
            }

    except Exception as e:
        logger.exception(f"On-demand load failed: {table_name}")
        update_load_status(table_name, "failed")
        return {
            "success": False,
            "table_name": table_name,
            "message": f"적재 중 오류가 발생했습니다: {str(e)[:200]}",
            "row_count": None,
        }


def load_tables_by_source(source_file: str) -> list[dict]:
    """
    특정 원본 파일에서 파생된 모든 pending 테이블을 적재.

    하나의 Excel 파일이 여러 시트(테이블)를 생성할 수 있으므로
    source_file로 관련 테이블을 모두 찾아 적재합니다.

    Args:
        source_file: 원본 파일 경로.

    Returns: 각 테이블의 적재 결과 딕셔너리 리스트.
    """
    from catalog.catalog import get_tables_by_source

    tables = get_tables_by_source(source_file)
    results = []
    for t in tables:
        if t.get("load_status") == "pending":
            result = load_table(t["table_name"])
            results.append(result)
    return results


def ensure_table_loaded(table_name: str) -> bool:
    """
    테이블이 적재되어 있는지 확인하고, pending이면 자동 적재.

    failed 상태는 원본 파일 문제일 가능성이 높으므로 자동 재시도하지 않습니다.
    재시도는 load_table()을 명시적으로 호출하세요 (데이터 관리 UI의 재시도 버튼).

    Args:
        table_name: 확인할 테이블명.

    Returns: 테이블이 사용 가능하면 True, 아니면 False.
    """
    table_info = get_table_info(table_name)
    if not table_info:
        return False

    status = table_info.get("load_status", "loaded")
    if status == "loaded":
        return True

    if status == "pending":
        return load_table(table_name)["success"]

    return False
