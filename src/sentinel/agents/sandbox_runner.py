import difflib
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sentinel.warehouse.contracts import validate_mart_features
from sentinel.warehouse.duckdb_client import DuckDBWarehouse

_SAFE_FILE_RE = re.compile(r"^[A-Za-z0-9_.-]+\.sql$")


@dataclass
class SandboxVerificationResult:
    syntax_valid: bool
    source_distinct_orders: int
    patched_distinct_orders: int
    row_loss_pct: float
    contract_violations: list[dict[str, Any]]
    unified_diff: str
    error_message: str = ""


def governance_critic_issues(
    sandbox_result: SandboxVerificationResult,
) -> list[str]:
    issues: list[str] = []
    if not sandbox_result.syntax_valid:
        issues.append(
            f"SQL_SYNTAX_ERROR: {sandbox_result.error_message}"
        )
    if sandbox_result.row_loss_pct > 1.0:
        issues.append(
            "SILENT_ROW_LOSS_VIOLATION: Patch dropped "
            f"{sandbox_result.row_loss_pct}% of distinct orders "
            "(>1% limit)."
        )
    if sandbox_result.contract_violations:
        issues.append(
            "CONTRACT_VIOLATIONS_REMAIN: "
            f"{sandbox_result.contract_violations}"
        )
    return issues


def test_sql_patch_in_sandbox(
    wh: DuckDBWarehouse,
    sql_dir: Path,
    target_file: str,
    patched_sql: str,
    run_id: str = "verify",
) -> SandboxVerificationResult:
    if not _SAFE_FILE_RE.fullmatch(target_file):
        raise ValueError(f"Unsafe target SQL filename: {target_file}")

    folder = Path(sql_dir)
    original_path = folder / target_file
    if not original_path.is_file():
        raise FileNotFoundError(f"Target SQL file does not exist: {original_path}")

    original_sql = original_path.read_text(encoding="utf-8")
    diff = "".join(
        difflib.unified_diff(
            original_sql.splitlines(keepends=True),
            patched_sql.splitlines(keepends=True),
            fromfile=f"a/{target_file}",
            tofile=f"b/{target_file}",
        )
    )

    with wh.ephemeral_sandbox(run_id) as (conn, sandbox_schema):
        source_orders_row = conn.execute(
            "SELECT COUNT(DISTINCT order_id) FROM raw.orders"
        ).fetchone()
        source_orders = int(source_orders_row[0]) if source_orders_row else 0
        try:
            for sql_file in sorted(folder.glob("*.sql")):
                raw_sql = (
                    patched_sql
                    if sql_file.name == target_file
                    else sql_file.read_text(encoding="utf-8")
                )
                rewritten = (
                    raw_sql.replace("stg.", f"{sandbox_schema}.stg_")
                    .replace("mart.", f"{sandbox_schema}.mart_")
                )
                conn.execute(rewritten)

            mart_table = f"{sandbox_schema}.mart_ml_order_features"
            mart_df = conn.execute(
                f"SELECT * FROM {mart_table}"
            ).df()
        except Exception as exc:  # noqa: BLE001
            return SandboxVerificationResult(
                syntax_valid=False,
                source_distinct_orders=source_orders,
                patched_distinct_orders=0,
                row_loss_pct=100.0,
                contract_violations=[],
                unified_diff=diff,
                error_message=f"{type(exc).__name__}: {exc}",
            )

    patched_orders = int(mart_df["order_id"].nunique()) if not mart_df.empty else 0
    row_loss_pct = round(
        max(
            0.0,
            (source_orders - patched_orders) / max(source_orders, 1) * 100.0,
        ),
        3,
    )
    violations = [
        asdict(violation)
        for violation in validate_mart_features(mart_df)
    ]
    return SandboxVerificationResult(
        syntax_valid=True,
        source_distinct_orders=source_orders,
        patched_distinct_orders=patched_orders,
        row_loss_pct=row_loss_pct,
        contract_violations=violations,
        unified_diff=diff,
    )
