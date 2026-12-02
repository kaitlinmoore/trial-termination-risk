"""Shared fixtures: synthetic trials in both views, in the archive view's table layout.

`feature_views` reads tests/fixtures/feature_views.yaml and returns
{"latest": tables, "archive": tables}, each a dict of DataFrames with every column of
`extract.TABLE_COLUMNS` (absent ones NULL) in the dtypes the real views use.
"""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from trial_termination_risk.archives.extract import (
    DATE_COLUMNS,
    INTEGER_COLUMNS,
    TABLE_COLUMNS,
)
from trial_termination_risk.archives.view import MONTH_ONLY_FLAGS

FIXTURES = Path(__file__).parent / "fixtures"


def view_tables(raw: dict) -> dict[str, pd.DataFrame]:
    """DataFrames in the view layout from lists of row dicts."""
    tables = {}
    for table, cols in TABLE_COLUMNS.items():
        extra = list(MONTH_ONLY_FLAGS) if table == "studies" else []
        df = pd.DataFrame(raw.get(table) or [], columns=[*cols, *extra])
        for c in df:
            if c in DATE_COLUMNS:
                df[c] = pd.to_datetime(df[c])
            elif c in INTEGER_COLUMNS:
                df[c] = pd.to_numeric(df[c]).astype("Int64")
            elif c in MONTH_ONLY_FLAGS:
                df[c] = df[c].astype("boolean").fillna(False).astype(bool)
            else:
                df[c] = df[c].astype("string")
        tables[table] = df
    return tables


@pytest.fixture
def feature_views() -> dict[str, dict[str, pd.DataFrame]]:
    raw = yaml.safe_load((FIXTURES / "feature_views.yaml").read_text(encoding="utf-8"))
    return {view: view_tables(raw[view]) for view in ("latest", "archive")}
