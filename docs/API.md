# Python API

Install the project in editable mode before importing `data_clustering`:

```powershell
python -m pip install -e .
```

## Analyze a file

```python
from data_clustering import analyze_file

analysis = analyze_file("dataset.csv")
report = analysis.to_dict()
```

`analyze_file()` accepts:

- a supported table file;
- one supported image, audio, or video file; or
- a directory containing supported multimedia files.

It raises `FileNotFoundError` for missing paths and `ValueError` for
unsupported formats or invalid table types.

## Analyze a DataFrame

```python
from data_clustering import analyze_dataframe

analysis = analyze_dataframe(dataframe, source="memory")
```

`source` is optional metadata. To declare ordered categories:

```python
analysis = analyze_dataframe(
    dataframe,
    ordinal_orders={"priority": ["low", "medium", "high"]},
)
```

The report contains row and column counts, detected data types, per-column
profiles, missing-value and duplicate-row counts, uncertainty indicators,
time-series profiles, multimedia references, outlier candidates, and
algorithm recommendations.

## Load a table

```python
from data_clustering import load_table

dataframe = load_table("dataset.xlsx")
```

Supported formats match `TABLE_EXTENSIONS`: CSV, TSV, TXT, XLS/XLSX/XLSM,
JSON, and Parquet.

## Dataset information

```python
from data_clustering import get_dataset_info

info = get_dataset_info(dataframe)
```

The result separates numerical, categorical, boolean, and unsupported columns
and contains missing-value and duplicate-row counts.

## Preprocess tabular data

```python
from data_clustering import (
    PreprocessingError,
    preprocess_dataset,
    print_preprocessing_report,
)

try:
    processed, report = preprocess_dataset(dataframe)
except PreprocessingError as error:
    print(error)
else:
    print(processed)
    print_preprocessing_report(report)
```

Duplicate rows are removed, numerical values are median-imputed and scaled,
and categorical or boolean values are mode-imputed and one-hot encoded.
Datetime, free-text, multimedia, and unsupported object data should be
excluded before calling this general-purpose tabular function.

## Build a modality pipeline

```python
from data_clustering import build_modality_pipeline

pipeline = build_modality_pipeline(dataframe)
print(pipeline.modality)
print(pipeline.features)
print(pipeline.to_dict())
```

Pipeline modalities are `tabular`, `text`, `time-series`, `streaming`, or
`image`.

For one image:

```python
from data_clustering import extract_image_pixel_features

pipeline = extract_image_pixel_features(image_bytes, max_side=48)
```

This creates RGB and relative spatial-coordinate features. It does not create
cross-image embeddings.

## Run clustering

```python
from data_clustering import run_clustering

runs = run_clustering(
    pipeline.features,
    ["K-Means", "DBSCAN"],
    k_values={"K-Means": 3, "DBSCAN_eps": 0.5},
    seed=42,
)

for run in runs:
    print(run.algorithm, run.status, run.cluster_sizes)
```

Each result is a `ClusteringRun` with assignments, parameters, metrics, PCA
coordinates, status, and warning text. `run.to_dict()` provides a JSON-ready
dictionary.

Algorithm names and implementation behavior are documented in
[Algorithms and limitations](ALGORITHMS.md).

## Save clustering runs

```python
from data_clustering import save_run, list_runs

path = save_run({
    "source": "dataset.csv",
    "pipeline": pipeline.to_dict(),
    "runs": [run.to_dict() for run in runs],
})

print(list_runs())
```

`save_run()` writes to `clustering_runs/` by default and never overwrites an
existing run. The filename contains a UTC timestamp and a shortened source
name.
