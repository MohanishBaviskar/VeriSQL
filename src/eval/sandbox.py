import sqlite3
import time
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple
import sqlglot
from sqlglot import exp

FORBIDDEN_NODES = (
    exp.Insert, exp.Update, exp.Delete, exp.Drop,
    exp.Alter, exp.Create, exp.Command,
)

@dataclass
class ExecResult:
    status: str  # "OK", "AST_REJECTED", "SQL_ERROR", "TIMEOUT"
    rows: Optional[List[Tuple[Any, ...]]] = None
    error: Optional[str] = None
    elapsed_ms: float = 0.0

def validate_read_only_sql(sql: str) -> Tuple[bool, str]:
    if not sql or not sql.strip():
        return False, "Empty SQL"
    try:
        stmts = sqlglot.parse(sql, read="sqlite")
    except Exception as e:
        return False, f"AST parse error: {e}"
    if len(stmts) != 1 or stmts[0] is None:
        return False, f"Expected single statement, got {len(stmts)}"
    stmt = stmts[0]
    if not isinstance(stmt, (exp.Select, exp.Union)):
        return False, f"Only SELECT/UNION allowed, got {type(stmt).__name__}"
    if stmt.find(*FORBIDDEN_NODES) is not None:
        return False, "Forbidden write/DDL operation detected"
    return True, "OK"

def execute_readonly(db_path: str, sql: str, timeout_s: float = 5.0) -> ExecResult:
    ok, reason = validate_read_only_sql(sql)
    if not ok:
        return ExecResult(status="AST_REJECTED", error=reason)

    t0 = time.perf_counter()
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    deadline = time.monotonic() + timeout_s
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10000)
    try:
        rows = conn.execute(sql).fetchall()
        return ExecResult(status="OK", rows=rows, elapsed_ms=(time.perf_counter() - t0) * 1000)
    except sqlite3.OperationalError as e:
        msg = str(e)
        status = "TIMEOUT" if "interrupted" in msg.lower() else "SQL_ERROR"
        return ExecResult(status=status, error=msg, elapsed_ms=(time.perf_counter() - t0) * 1000)
    except Exception as e:
        return ExecResult(status="SQL_ERROR", error=str(e), elapsed_ms=(time.perf_counter() - t0) * 1000)
    finally:
        conn.close()
