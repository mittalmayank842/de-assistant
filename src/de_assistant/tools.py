"""The six tools, in one place, so the MCP server and the HTTP API share them."""
from __future__ import annotations

from . import catalog, lineage, ops, rag


def search_docs(query: str, k: int = 4) -> list[dict]:
    """Semantic search over pipeline documentation (runbooks, rules, table docs)."""
    return rag.search(query, k)


def get_table_metadata(table: str) -> dict:
    """Schema, row count, Delta version and last operation for a table like 'gold.daily_metrics'."""
    return catalog.describe(table)


def classify_pii(table: str) -> dict:
    """Label each column of a table as 'pii' or 'none' from its name and sample values."""
    return catalog.classify_pii(table)


def trace_lineage(table: str) -> dict:
    """Upstream sources and downstream consumers of a table."""
    return lineage.trace(table)


def pipeline_status() -> dict:
    """Last run, hours since it finished, SLA breach flag, per-layer row counts, and recent log errors."""
    return {**ops.status(), "recent_errors": ops.logs()["error_lines"]}


def trigger_pipeline(reuse: bool = True, confirm: bool = False) -> dict:
    """Start a pipeline run. Dry run unless confirm=True."""
    return ops.trigger(reuse=reuse, confirm=confirm)


TOOLS = {f.__name__: f for f in
         [search_docs, get_table_metadata, classify_pii, trace_lineage, pipeline_status, trigger_pipeline]}

NO_DATA = ("No pipeline data on this host: the Delta tables and run report live with the pipeline, "
           "so this tool needs PIPELINE_HOME pointing at a crypto-market-pipeline checkout. "
           "Docs search and lineage still work.")


# Only these read the pipeline's Delta tables or run report. Errors in the others (docs search, lineage) are real
# errors and must surface, not be reported as missing data.
NEEDS_DATA = {"get_table_metadata", "classify_pii", "pipeline_status", "trigger_pipeline"}


def run(name: str, args: dict):
    """Run a tool and count the outcome; on a host without the pipeline's data, say so instead of failing."""
    from . import config, metrics
    try:
        result = TOOLS[name](**args)
        metrics.TOOL_CALLS.labels(name, "ok").inc()
        return result
    except Exception:
        if name in NEEDS_DATA and not config.LAKE.exists():
            metrics.TOOL_CALLS.labels(name, "no_data").inc()
            return {"error": NO_DATA}
        metrics.TOOL_CALLS.labels(name, "error").inc()
        raise
