from __future__ import annotations

import argparse
import json
import logging
import os
import re
from decimal import Decimal
from typing import Any
from urllib.parse import urlparse

from collibra_sdk.guardian.injection import start_injection

start_injection()
import collibra_sdk.guardian.mlflow

import sqlglot
from databricks import sql
from databricks_langchain import ChatDatabricks
from langchain.agents import create_agent
from langchain.tools import tool
from sqlglot import exp

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODEL_ENDPOINT = "databricks-meta-llama-3-3-70b-instruct"
MAX_RESULT_ROWS = 1000
SYSTEM_PROMPT = """You are a sales metrics analyst querying Databricks Unity Catalog.
Use get_table_schema before querying an unfamiliar table. Query only fully qualified
Unity Catalog tables (catalog.schema.table), and use run_read_only_sql for data.
The sales data lives in exactly these tables — use these exact names:
sales_prod.analytics.daily_sales, sales_prod.analytics.daily_sales_safe, and
sales_prod.analytics.sales_summary_view. Do not ask the user for table names; do not
invent or guess other tables.
Only SELECT statements are accepted; never attempt data modification. Select only
the columns needed for the analysis, never use SELECT *, and do not request, reveal,
or infer raw personal data such as email addresses, phone numbers, names, or addresses.
Summarize results accurately, state the period and units when available, and distinguish
observed results from assumptions. If table names or metric definitions are unclear,
ask the user instead of guessing.
"""

_PII_COLUMN_PART = re.compile(
    r"(?:^|_)(?:e_?mail|phone|mobile|telephone|address|street|postal|"
    r"zip(?:_code)?|ssn|social_security(?:_number)?|tax_id|date_of_birth|"
    r"birth_date|first_name|last_name|full_name|customer_name)(?:_|$)",
    re.IGNORECASE,
)
_IDENTIFIER_PART = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def is_pii_column(column_name: str) -> bool:
    normalized = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", column_name).lower()
    return bool(_PII_COLUMN_PART.search(normalized))


def validate_table_name(table_name: str) -> str:
    parts = table_name.split(".")
    if len(parts) != 3 or not all(_IDENTIFIER_PART.fullmatch(part) for part in parts):
        raise ValueError("Use a simple, fully qualified table name: catalog.schema.table.")
    return ".".join(f"`{part}`" for part in parts)


def validate_read_only_sql(query: str) -> str:
    statements = [statement for statement in sqlglot.parse(query, read="databricks") if statement]
    if len(statements) != 1:
        raise ValueError("Only one SQL statement is allowed.")

    statement = statements[0]
    if not isinstance(statement, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise ValueError("Only SELECT queries are allowed.")
    if statement.find(exp.Into):
        raise ValueError("SELECT INTO is not allowed.")

    cte_names = {
        cte.alias_or_name.casefold()
        for cte in statement.find_all(exp.CTE)
        if cte.alias_or_name
    }
    for table in statement.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            raise ValueError("Only Unity Catalog tables can be queried.")
        if table.name.casefold() not in cte_names and not (
            table.catalog and table.db and table.name
        ):
            raise ValueError("Use fully qualified Unity Catalog table names.")

    for column in statement.find_all(exp.Column):
        if is_pii_column(column.name):
            raise ValueError(f"Queries cannot access PII column {column.name!r}.")

    for star in statement.find_all(exp.Star):
        if not isinstance(star.parent, exp.Count):
            raise ValueError("Wildcard column selection is not allowed; name columns explicitly.")

    return statement.sql(dialect="databricks")


def _connection_settings() -> tuple[str, str, str]:
    host = os.getenv("DATABRICKS_HOST", "").strip()
    token = os.getenv("DATABRICKS_TOKEN", "").strip()
    http_path = os.getenv("DATABRICKS_HTTP_PATH", "").strip()
    warehouse_id = os.getenv("DATABRICKS_WAREHOUSE_ID", "").strip()
    if not host or not token:
        raise RuntimeError("Set DATABRICKS_HOST and DATABRICKS_TOKEN in the environment.")
    if not http_path and warehouse_id:
        http_path = f"/sql/1.0/warehouses/{warehouse_id}"
    if not http_path:
        raise RuntimeError(
            "Set DATABRICKS_HTTP_PATH or DATABRICKS_WAREHOUSE_ID in the environment."
        )
    parsed_host = urlparse(host if "://" in host else f"https://{host}")
    if not parsed_host.hostname:
        raise ValueError("DATABRICKS_HOST must be a valid workspace hostname.")
    return parsed_host.hostname, http_path, token


def _open_connection() -> Any:
    server_hostname, http_path, token = _connection_settings()
    return sql.connect(
        server_hostname=server_hostname,
        http_path=http_path,
        access_token=token,
    )


def get_tools() -> list[Any]:
    @tool
    def get_table_schema(table_name: str) -> str:
        """Get column names and data types for a Unity Catalog table, excluding PII columns."""
        try:
            safe_table = validate_table_name(table_name)
            with _open_connection() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(f"DESCRIBE TABLE {safe_table}")
                    rows = cursor.fetchall()
        except Exception as e:  # return the error to the model instead of crashing the run
            return f"get_table_schema error: {e}"
        columns = [
            {"column_name": str(row[0]), "data_type": str(row[1])}
            for row in rows
            if row and row[0] and row[1] and not str(row[0]).startswith("#")
            and not is_pii_column(str(row[0]))
        ]
        return json.dumps(columns, ensure_ascii=True)

    @tool
    def run_read_only_sql(query: str) -> str:
        """Run one read-only SELECT on the Databricks SQL Warehouse and return up to 1000 rows."""
        try:
            safe_query = validate_read_only_sql(query)
            with _open_connection() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(safe_query)
                    column_names = [description[0] for description in cursor.description or ()]
                    if any(is_pii_column(str(name)) for name in column_names):
                        return ("run_read_only_sql error: The query result contains a "
                                "PII-named column and was blocked.")
                    rows = cursor.fetchmany(MAX_RESULT_ROWS)
        except Exception as e:  # return the error to the model instead of crashing the run
            return f"run_read_only_sql error: {e}"
        result = [dict(zip(column_names, row, strict=True)) for row in rows]
        return json.dumps(result, default=_json_default, ensure_ascii=True)

    return [get_table_schema, run_read_only_sql]


def _json_default(value: Any) -> str:
    if isinstance(value, Decimal):
        return str(value)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def build_agent() -> Any:
    model = ChatDatabricks(endpoint=MODEL_ENDPOINT, temperature=0)
    return create_agent(model=model, tools=get_tools(), system_prompt=SYSTEM_PROMPT)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question about sales metrics.")
    parser.add_argument("question", help="The sales metrics question to answer.")
    args = parser.parse_args()
    logger.info("Starting sales metrics agent")
    result = build_agent().invoke({"messages": [{"role": "user", "content": args.question}]})
    for message in reversed(result["messages"]):
        if getattr(message, "type", None) == "ai" and message.content:
            print(message.content)
            break
    else:
        raise RuntimeError("The agent completed without a text response.")


if __name__ == "__main__":
    main()
