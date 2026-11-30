# Documentation

This documentation describes the public behavior of the project.

| Document | Purpose |
| --- | --- |
| [Python API](API.md) | Loading, profiling, preprocessing, clustering, and run storage |
| [Command-line interface](CLI.md) | Terminal usage and output format |
| [Algorithms and limitations](ALGORITHMS.md) | Recommendation logic and implementation scope |

## Project layout

```text
app.py                              Streamlit interface
src/data_clustering/               Installable Python package
  analysis.py                      File loading and dataset profiling
  dataset_info.py                  Dataset summaries and column groups
  detection/                       Modality-specific detectors
  preprocessing/preprocessing.py   Tabular preprocessing
  pipeline.py                      Modality-aware feature preparation
  clustering.py                    Lightweight clustering implementations
  recommendations.py               Rule-based algorithm recommendations
  run_store.py                     Timestamped JSON run storage
  cli.py                           Command-line entry point
tests/                             Unit and Streamlit tests
clustering_runs/                   Generated run reports
```
