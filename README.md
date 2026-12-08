# Databricks Sales Metrics Agent

A LangChain `create_agent` for sales analysis over Unity Catalog. The agent uses
Databricks Foundation Model APIs through `ChatDatabricks` with the
`databricks-meta-llama-3-3-70b-instruct` endpoint.

## Setup

Use Python 3.12 or newer and create the virtual environment in this folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --find-links ./vendor -e '.[dev]'
```

Set these environment variables in your shell or secret manager. Do not put
tokens in source files:

- `DATABRICKS_HOST`
- `DATABRICKS_TOKEN`
- `DATABRICKS_HTTP_PATH` or `DATABRICKS_WAREHOUSE_ID`

`DATABRICKS_HOST` and `DATABRICKS_TOKEN` authenticate both the model and SQL
connector. The identity should have only the required `SELECT` and table-metadata
permissions on the intended Unity Catalog tables and SQL Warehouse.

## Run

```bash
python sales_agent.py "Summarize monthly net sales by region for 2025."
```

The agent has only two tools: `get_table_schema` (PII-named columns are omitted)
and `run_read_only_sql`. The SQL tool parses and rejects non-`SELECT` statements,
multiple statements, wildcard projections, PII-named column references, and
non-Unity-Catalog table functions. It fetches at most 1,000 result rows. Keep
warehouse permissions read-only as a second enforcement layer.

## Model Serving

`serving.py` wraps the agent in MLflow's `ResponsesAgent` and registers it using
`mlflow.models.set_model`. Use that module as the model-from-code entry point
when logging and deploying to Databricks Model Serving.

For Model Serving, include the Guardian wheels from `vendor/` in the logged
model's `code_paths` and `pip_requirements` (as `./code/<wheel>` entries).
Deploy with `COLLIBRA_GUARDIAN_ENFORCEMENT_MODE=enforce`; set the MLflow
experiment to `/Shared/sales-metrics-agent` before deployment if the deploy
script does not already select one. This project has no deployment script, so
these settings must be applied by the code or process that logs and deploys the
model.

## Tests

```bash
pytest
```

## Example answer

Illustrative only; this is not a live query result. The exact answer depends on
the available catalog tables and their data:

> Net sales increased 8.4% from January to February 2025, from $1.25M to $1.36M.
> The West region contributed the largest share in February (34%). This uses
> net sales as reported by the table; no customer-level personal data was used.
