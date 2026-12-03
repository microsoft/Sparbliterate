"""Deterministic sparse directional editing of residual-writer columns."""

from .core import (
    ColumnEditResult,
    ColumnStatistics,
    RankedColumn,
    SelectionResult,
    apply_column_edit,
    column_statistics,
    greedy_select,
    rank_columns,
    unit_difference,
)

__all__ = [
    "ColumnEditResult", "ColumnStatistics", "RankedColumn", "SelectionResult",
    "apply_column_edit", "column_statistics", "greedy_select", "rank_columns",
    "unit_difference",
]
