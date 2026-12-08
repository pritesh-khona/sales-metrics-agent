import pytest

from sales_agent import is_pii_column, validate_read_only_sql, validate_table_name


@pytest.mark.parametrize(
    "column",
    [
        "email",
        "customer_email",
        "customerEmail",
        "phone_number",
        "shipping_address",
        "first_name",
    ],
)
def test_pii_columns_are_recognized(column: str) -> None:
    assert is_pii_column(column)


@pytest.mark.parametrize(
    "query",
    [
        "INSERT INTO main.sales.orders VALUES (1)",
        "UPDATE main.sales.orders SET amount = 0",
        "DELETE FROM main.sales.orders",
        "DROP TABLE main.sales.orders",
        "SELECT customer_email FROM main.sales.orders",
        "SELECT * FROM main.sales.orders",
        "SELECT amount FROM main.sales.orders; DELETE FROM main.sales.orders",
        "SELECT amount INTO main.sales.copy FROM main.sales.orders",
        "SELECT amount FROM sales.orders",
    ],
)
def test_unsafe_queries_are_rejected(query: str) -> None:
    with pytest.raises(ValueError):
        validate_read_only_sql(query)


def test_safe_select_is_accepted() -> None:
    assert (
        validate_read_only_sql(
            "SELECT region, SUM(net_sales) AS revenue FROM main.sales.orders GROUP BY region"
        )
        == "SELECT region, SUM(net_sales) AS revenue FROM `main`.`sales`.`orders` GROUP BY region"
    )


def test_count_star_is_allowed_for_aggregations() -> None:
    assert "COUNT(*)" in validate_read_only_sql(
        "SELECT COUNT(*) AS order_count FROM main.sales.orders"
    )


@pytest.mark.parametrize("table_name", ["orders", "main.orders", "main.sales.orders; DROP TABLE x"])
def test_table_name_must_be_fully_qualified_and_simple(table_name: str) -> None:
    with pytest.raises(ValueError):
        validate_table_name(table_name)
