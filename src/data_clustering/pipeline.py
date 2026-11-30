"""Modality-aware preprocessing pipelines."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any
from io import BytesIO

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from PIL import Image

from .preprocessing import PreprocessingError, preprocess_dataset


@dataclass
class PipelineResult:
    modality: str
    features: pd.DataFrame
    report: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "modality": self.modality,
            "features_shape": list(self.features.shape),
            "report": self.report,
        }


def extract_image_pixel_features(content: bytes, max_side: int = 48) -> PipelineResult:
    """Convert one uploaded image into a lightweight pixel and position feature matrix."""
    try:
        with Image.open(BytesIO(content)) as image:
            rgb = image.convert("RGB")
            width, height = rgb.size
            scale = min(1.0, max_side / max(width, height))
            resized = rgb.resize(
                (max(1, int(width * scale)), max(1, int(height * scale))),
                Image.Resampling.BILINEAR,
            )
            pixels = np.asarray(resized, dtype=np.float32)
    except Exception as error:
        raise PreprocessingError(f"Could not read image pixels: {error}") from error

    output_height, output_width = pixels.shape[:2]
    y_coordinates, x_coordinates = np.mgrid[0:output_height, 0:output_width]
    features = np.concatenate([
        pixels.reshape(-1, 3),
        x_coordinates.reshape(-1, 1) / max(output_width - 1, 1),
        y_coordinates.reshape(-1, 1) / max(output_height - 1, 1),
    ], axis=1)
    scaled = StandardScaler().fit_transform(features)
    feature_names = ["red", "green", "blue", "relative_x", "relative_y"]
    return PipelineResult(
        "image",
        pd.DataFrame(scaled, columns=feature_names),
        {
            "method": "RGB pixels plus relative spatial coordinates",
            "original_size": [width, height],
            "processed_size": [output_width, output_height],
            "pixel_count": int(output_width * output_height),
            "max_side": max_side,
            "feature_names": feature_names,
        },
    )


def detect_streaming_columns(dataframe: pd.DataFrame) -> list[str]:
    """Detect common streaming/sequence column names without reading external systems."""
    names = (
        "stream", "streaming", "event_time", "timestamp", "event_timestamp",
        "sequence", "seq", "batch", "partition", "offset",
    )
    return [
        str(column) for column in dataframe.columns
        if str(column).lower() in names
        or any(token in str(column).lower() for token in ("timestamp", "event_time"))
    ]


def build_modality_pipeline(dataframe: pd.DataFrame) -> PipelineResult:
    """Route a DataFrame through a lightweight modality-specific pipeline."""
    text_columns = [
        column for column in dataframe.select_dtypes(include=["object", "string"]).columns
        if dataframe[column].dropna().astype(str).str.len().mean() >= 25
    ]
    datetime_columns = list(dataframe.select_dtypes(include=["datetime"]).columns)
    streaming_columns = detect_streaming_columns(dataframe)

    if text_columns:
        vectorizer = TfidfVectorizer(max_features=500, stop_words="english")
        matrix = vectorizer.fit_transform(
            dataframe[text_columns].fillna("").astype(str).agg(" ".join, axis=1)
        )
        features = pd.DataFrame(
            matrix.toarray(),
            index=dataframe.index,
            columns=[f"tfidf_{name}" for name in vectorizer.get_feature_names_out()],
        )
        return PipelineResult(
            "text",
            features,
            {
                "text_columns": [str(column) for column in text_columns],
                "method": "TF-IDF",
                "max_features": 500,
                "excluded_datetime_columns": [str(column) for column in datetime_columns],
            },
        )

    if datetime_columns or streaming_columns:
        work = dataframe.copy()
        feature_columns: list[str] = []
        for column in datetime_columns:
            values = pd.to_datetime(work[column], errors="coerce")
            work[f"{column}_year"] = values.dt.year
            work[f"{column}_month"] = values.dt.month
            work[f"{column}_day"] = values.dt.day
            work[f"{column}_dayofweek"] = values.dt.dayofweek
            feature_columns.extend([
                f"{column}_year", f"{column}_month", f"{column}_day", f"{column}_dayofweek",
            ])
        if streaming_columns:
            modality = "streaming"
        else:
            modality = "time-series"
        work = work.drop(columns=datetime_columns + streaming_columns, errors="ignore")
        usable = [column for column in work.columns if pd.api.types.is_numeric_dtype(work[column])]
        if not usable:
            raise PreprocessingError("No numerical features remain after time/stream preparation.")
        processed, report = preprocess_dataset(work[usable])
        return PipelineResult(
            modality,
            processed,
            {
                **report,
                "time_columns": [str(column) for column in datetime_columns],
                "streaming_columns": [str(column) for column in streaming_columns],
                "extracted_features": [str(column) for column in feature_columns],
            },
        )

    processed, report = preprocess_dataset(dataframe)
    return PipelineResult("tabular", processed, report)
