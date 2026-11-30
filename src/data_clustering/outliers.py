"""Lightweight outlier indicators."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def iqr_mask(series: pd.Series, factor: float = 1.5) -> pd.Series:
    clean = series.dropna()
    if clean.empty:
        return pd.Series(False, index=series.index)
    q1, q3 = clean.quantile([0.25, 0.75])
    iqr = q3 - q1
    if iqr == 0:
        return pd.Series(False, index=series.index)
    result = (series < q1 - factor * iqr) | (series > q3 + factor * iqr)
    return result.fillna(False)


def zscore_mask(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    clean = series.dropna()
    if clean.empty or clean.std() == 0:
        return pd.Series(False, index=series.index)
    result = ((series - clean.mean()) / clean.std()).abs() > threshold
    return result.fillna(False)


def detect_outliers(dataframe: pd.DataFrame) -> dict[str, Any]:
    """Return lightweight IQR, z-score and multivariate distance indicators."""
    numerical = [
        column for column in dataframe.columns
        if pd.api.types.is_numeric_dtype(dataframe[column])
        and not pd.api.types.is_bool_dtype(dataframe[column])
    ]
    per_column: dict[str, dict[str, int]] = {}
    iqr_rows = set()
    z_rows = set()
    for column in numerical:
        iqr = iqr_mask(dataframe[column])
        zscore = zscore_mask(dataframe[column])
        iqr_rows.update(dataframe.index[iqr].tolist())
        z_rows.update(dataframe.index[zscore].tolist())
        per_column[str(column)] = {
            "iqr": int(iqr.sum()),
            "zscore": int(zscore.sum()),
        }

    distance_rows: list[Any] = []
    usable = dataframe[numerical].dropna()
    if len(numerical) >= 2 and len(usable) >= 3:
        k = min(5, len(usable) - 1)
        scaled = StandardScaler().fit_transform(usable)
        distances = NearestNeighbors(n_neighbors=k + 1).fit(scaled).kneighbors(scaled)[0]
        scores = distances[:, 1:].mean(axis=1)
        if np.std(scores) > 0:
            distance_flags = np.abs((scores - scores.mean()) / scores.std()) > 3
            distance_rows = usable.index[distance_flags].tolist()

    candidate_rows = sorted(set(iqr_rows) | set(z_rows) | set(distance_rows))
    return {
        "columns_checked": [str(column) for column in numerical],
        "per_column": per_column,
        "iqr_row_indices": sorted(iqr_rows),
        "zscore_row_indices": sorted(z_rows),
        "distance_row_indices": distance_rows,
        "candidate_row_indices": candidate_rows,
        "candidate_row_count": len(candidate_rows),
    }
