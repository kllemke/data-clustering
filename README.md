# Data Clustering

Data Clustering is a Python project for profiling datasets and exploring
clustering algorithms. It supports tabular files, individual media files,
text, date/time columns, streaming-style columns, and media references stored
in tabular data.

The project provides:

- a Python API for loading, profiling, preprocessing, and clustering data;
- a command-line interface for JSON dataset reports;
- a Streamlit web interface for interactive analysis and preprocessing; and
- timestamped JSON reports for executed clustering runs.

> **Scope:** the clustering implementations are lightweight, transparent
> reference implementations intended for experimentation and MVP workflows.
> They are not substitutes for optimized native implementations of algorithms
> such as CURE or CHAMELEON.

## Features

- Detect numerical, categorical, boolean, text, datetime, time-series,
  uncertain/probabilistic, and multimedia characteristics.
- Recommend clustering algorithms from a rule-based survey of common methods.
- Execute 14 clustering approaches with configurable cluster counts and seeds.
- Calculate Silhouette and Calinski-Harabasz scores when the cluster layout
  permits them.
- Generate PCA coordinates for two-dimensional visualization.
- Preprocess numerical and categorical columns without modifying the source
  DataFrame.
- Extract image dimensions and image pixel features.
- Extract audio and video stream metadata with FFprobe when available.
- Save every clustering run as a separate JSON file in `clustering_runs/`.

## Supported inputs

| Type | Formats |
| --- | --- |
| Tabular | CSV, TSV, TXT, Excel (`.xlsx`, `.xls`, `.xlsm`), JSON, Parquet (`.parquet`, `.pq`) |
| Images | BMP, GIF, JPEG, PNG, TIFF, WebP |
| Audio | AAC, FLAC, M4A, MP3, OGG, WAV, WMA |
| Video | AVI, MKV, MOV, MP4, MPEG, MPG, WebM, WMV |

Parquet requires PyArrow. Image metadata requires Pillow. Audio and video
container/stream metadata requires an FFprobe executable on `PATH`.

## Installation

The project requires Python 3.10 or newer.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[frontend]"
```

For the Python API and CLI without Streamlit:

```powershell
python -m pip install -e .
```

Cross-platform Python commands work as well if the virtual environment is
activated:

```bash
python -m pip install -e ".[frontend]"
```

## Quick start

### Streamlit interface

```powershell
python -m streamlit run app.py
```

Upload a supported file and select **Analyze file**. For tabular data, the UI
shows dataset summaries, column profiles, missing values, duplicate rows,
detected time-series characteristics, recommendations, preprocessing, and
clustering controls.

Uploaded content is written to a temporary location during analysis. The
application does not send uploaded files to an external service.

### Command-line interface

```powershell
python -m data_clustering path\to\dataset.csv
```

The command writes an indented JSON profile to standard output.

```powershell
python -m data_clustering path\to\media-folder
```

A directory is inspected for supported image, audio, and video files.

### Python API

```python
from data_clustering import analyze_file

report = analyze_file(r"path\to\dataset.csv")
print(report.to_dict())
```

```python
import pandas as pd

from data_clustering import (
    build_modality_pipeline,
    run_clustering,
    save_run,
)

data = pd.DataFrame({
    "age": [20, 22, 45, 48],
    "income": [30_000, 32_000, 75_000, 78_000],
})

pipeline = build_modality_pipeline(data)
runs = run_clustering(
    pipeline.features,
    ["K-Means", "DBSCAN", "Ensemble Clustering"],
    k_values={
        "K-Means": 2,
        "DBSCAN_eps": 0.5,
        "Ensemble Clustering": 2,
    },
    seed=42,
)

run_path = save_run({
    "source": "example.csv",
    "pipeline": pipeline.to_dict(),
    "runs": [run.to_dict() for run in runs],
})
print(run_path)
```

## Preprocessing

`preprocess_dataset()`:

- removes duplicate rows;
- median-imputes and standardizes numerical columns;
- mode-imputes and one-hot encodes categorical and boolean columns;
- raises `PreprocessingError` for unsupported or unusable inputs; and
- preserves original row indices for the surviving rows.

It never modifies the input DataFrame.

```python
from data_clustering import preprocess_dataset

processed, report = preprocess_dataset(data)
print(processed.head())
print(report)
```

The Streamlit preprocessing view lets you choose columns explicitly. Dates,
free text, and media references are excluded by default. Selecting a string
column explicitly encodes its complete values as categories; the general
preprocessing pipeline does not perform TF-IDF, timestamp extraction,
embeddings, or dimension reduction.

## Modality routing

`build_modality_pipeline()` routes a DataFrame through a lightweight pipeline:

- **text:** TF-IDF features for object/string columns with longer text;
- **time-series:** date components from detected datetime columns;
- **streaming:** sequence or timestamp-style columns are routed with numeric
  features;
- **tabular:** median/mode imputation, scaling, and one-hot encoding;
- **image:** RGB plus relative spatial coordinates for one uploaded image.

The routing is heuristic and is not a full modality-agnostic model.

## Clustering output

A completed run includes:

- algorithm name and parameters;
- seed;
- row cluster assignments;
- cluster sizes;
- Silhouette Score, if it can be calculated;
- Calinski-Harabasz Index, if it can be calculated;
- PCA coordinates for visualization; and
- success, warning, or error status.

Every requested run is saved as a separate timestamped file under
`clustering_runs/`. The directory is intentionally ignored by Git.

Supported execution names include:

`K-Means`, `PAM`, `AGNES`, `DIANA`, `CURE`, `CHAMELEON`, `STING`,
`OPTIGRID`, `DBSCAN`, `DENCLUE`, `Fuzzy C-Means (FCM)`, `FLAME`,
`SOM (Self-Organizing Maps)`, and `Ensemble Clustering`.

## Ordinal categories

Pandas ordered categoricals are detected automatically. For an ordered
category that is not represented as an ordered pandas categorical or a
recognized scale, provide an explicit order:

```python
from data_clustering import analyze_dataframe

report = analyze_dataframe(
    data,
    ordinal_orders={
        "rating": ["poor", "fair", "good", "excellent"],
    },
)
```

## Tests

Run the test suite:

```powershell
python -m pytest -q
```

Run the original terminal demo and its processing checks:

```powershell
python tests/test_dataset_processing.py
```

## Documentation

- [Documentation index](docs/README.md)
- [Python API](docs/API.md)
- [Command-line interface](docs/CLI.md)
- [Algorithms and limitations](docs/ALGORITHMS.md)
