from dataclasses import dataclass, field
from pathlib import Path

import sqlglot
from sqlglot import exp


@dataclass
class SQLModelNode:
    file_name: str
    target_table: str
    upstream_tables: list[str]
    referenced_columns: list[str]
    sql_text: str
    column_lineage: dict[str, list[str]] = field(default_factory=dict)


def _table_name(table: exp.Table) -> str:
    parts = [table.catalog, table.db, table.name]
    return ".".join(part.lower() for part in parts if part)


def _source_relations(
    query: exp.Select, cte_lineage: dict[str, dict[str, list[str]]]
) -> dict[str, str | dict[str, list[str]]]:
    relations: list[exp.Expression] = []
    from_clause = query.args.get("from_")
    if from_clause is not None:
        if from_clause.this is not None:
            relations.append(from_clause.this)
        relations.extend(from_clause.expressions)
    relations.extend(
        join.this for join in query.args.get("joins") or [] if join.this is not None
    )

    sources: dict[str, str | dict[str, list[str]]] = {}
    for relation in relations:
        alias = relation.alias_or_name.lower()
        if isinstance(relation, exp.Table):
            table = _table_name(relation)
            cte_name = relation.name.lower()
            sources[alias] = cte_lineage.get(cte_name, table)
    return sources


def _select_column_lineage(
    query: exp.Expression,
    inherited_ctes: dict[str, dict[str, list[str]]] | None = None,
) -> dict[str, list[str]]:
    if not isinstance(query, exp.Select):
        raise TypeError(
            f"Column lineage requires a SELECT query, got {type(query).__name__}"
        )

    cte_lineage = dict(inherited_ctes or {})
    with_clause = query.args.get("with_")
    if with_clause is not None:
        for cte in with_clause.expressions:
            cte_lineage[cte.alias_or_name.lower()] = _select_column_lineage(
                cte.this, cte_lineage
            )

    sources = _source_relations(query, cte_lineage)
    column_lineage: dict[str, list[str]] = {}

    def resolve(column: exp.Column) -> set[str]:
        source = sources.get(column.table.lower()) if column.table else None
        if source is None and not column.table and len(sources) == 1:
            source = next(iter(sources.values()))
        if isinstance(source, str):
            return {f"{source}.{column.name.lower()}"}
        if isinstance(source, dict):
            return set(source.get(column.name.lower(), []))
        if column.table:
            return {f"{column.table.lower()}.{column.name.lower()}"}
        return {column.name.lower()}

    def resolve_star() -> set[str]:
        result: set[str] = set()
        for source in sources.values():
            if isinstance(source, str):
                result.add(f"{source}.*")
            else:
                for source_columns in source.values():
                    result.update(source_columns)
        return result

    for projection in query.expressions:
        output_name = projection.alias_or_name
        if not output_name:
            continue
        expression = projection.this if isinstance(projection, exp.Alias) else projection
        sources_for_column: set[str] = set()
        for column in expression.find_all(exp.Column):
            sources_for_column.update(resolve(column))
        if any(True for _ in expression.find_all(exp.Star)):
            sources_for_column.update(resolve_star())
        column_lineage[output_name.lower()] = sorted(sources_for_column)

    return column_lineage


def parse_sql_dag_lineage(sql_dir: Path) -> dict[str, SQLModelNode]:
    folder = Path(sql_dir)
    if not folder.is_dir():
        raise FileNotFoundError(f"SQL pipeline directory does not exist: {folder}")
    sql_files = sorted(folder.glob("*.sql"))
    if not sql_files:
        raise FileNotFoundError(f"No SQL pipeline files found in: {folder}")

    dag: dict[str, SQLModelNode] = {}
    for sql_file in sql_files:
        sql_text = sql_file.read_text(encoding="utf-8")
        statements = sqlglot.parse(sql_text, read="duckdb")
        if len(statements) != 1 or statements[0] is None:
            raise ValueError(f"{sql_file.name} must contain exactly one SQL statement")
        statement = statements[0]
        if statement.key != "create" or not isinstance(statement.this, exp.Table):
            raise ValueError(
                f"{sql_file.name} must create a table from a SELECT query"
            )
        if (
            statement.expression is None
            or statement.expression.key != "select"
        ):
            raise ValueError(
                f"{sql_file.name} must create a table from a SELECT query"
            )

        target_table = _table_name(statement.this)
        if target_table in dag:
            raise ValueError(f"Multiple SQL files create {target_table}")
        query = statement.expression
        cte_names = {
            cte.alias_or_name.lower()
            for cte in query.find_all(exp.CTE)
            if cte.alias_or_name
        }
        upstream_tables = {
            _table_name(table)
            for table in query.find_all(exp.Table)
            if table.name.lower() not in cte_names
        }
        upstream_tables.discard(target_table)
        referenced_columns = sorted(
            {
                column.name.lower()
                for column in query.find_all(exp.Column)
                if column.name
            }
        )
        dag[target_table] = SQLModelNode(
            file_name=sql_file.name,
            target_table=target_table,
            upstream_tables=sorted(upstream_tables),
            referenced_columns=referenced_columns,
            sql_text=sql_text,
            column_lineage=_select_column_lineage(query),
        )
    return dag


def trace_upstream_chain(
    dag: dict[str, SQLModelNode], failing_table: str
) -> list[SQLModelNode]:
    nodes = {table.lower(): node for table, node in dag.items()}
    visited: set[str] = set()
    active: set[str] = set()
    ordered: list[SQLModelNode] = []

    def visit(table: str) -> None:
        key = table.lower()
        if key in active:
            raise ValueError(f"Cycle detected in SQL lineage at {table}")
        if key in visited or key not in nodes:
            return
        active.add(key)
        node = nodes[key]
        for upstream in node.upstream_tables:
            visit(upstream)
        active.remove(key)
        visited.add(key)
        ordered.append(node)

    visit(failing_table)
    return ordered
