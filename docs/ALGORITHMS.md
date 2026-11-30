# Algorithms and implementation scope

The package separates algorithm recommendation from algorithm execution.

## Recommendations

`recommend_algorithms()` is a rule-based engine. It evaluates detected text,
numerical, categorical, boolean, time-series, uncertain, and multimedia
characteristics, then returns algorithm names with rationale, preparation
steps, risks, evaluation metrics, and suggested parameters.

Recommendations are heuristics, not guarantees. Their quality depends on data
quality, feature preparation, cluster count, scale, density, and the presence
of noise.

## Executable algorithms

`run_clustering()` provides lightweight implementations of:

| Algorithm | Execution approach |
| --- | --- |
| K-Means | Scikit-learn K-Means |
| PAM | Reduced-coordinate medoid implementation using the available feature matrix |
| AGNES | Scikit-learn agglomerative clustering |
| DIANA | Divisive split approximation |
| CURE | K-Means-derived representative-points approximation |
| CHAMELEON | k-NN graph and agglomerative approximation |
| STING | Grid/statistical approximation |
| OPTIGRID | Grid/projection approximation |
| DBSCAN | Scikit-learn DBSCAN |
| DENCLUE | Density-neighbourhood approximation |
| Fuzzy C-Means | Membership optimization |
| FLAME | K-nearest-neighbour seeded approximation |
| SOM | Lightweight prototype/self-organizing update |
| Ensemble Clustering | Majority consensus across three aligned K-Means solutions |

Advanced survey algorithms use reduced-cost approximations. They expose
parameters and status in each report but do not represent full native
implementations.

## Evaluation

The metrics are calculated only when they are meaningful:

- Silhouette Score requires at least two clusters and fewer clusters than rows.
- Calinski-Harabasz Score requires at least two usable clusters.
- PCA coordinates use two components for visualization only. PCA is never used
  to train the clustering runs.

Rows, assignments, and metrics are returned together. The run status is
`completed` for successful algorithms and `error` for algorithms that cannot
produce a valid partition.

## Important limitations

- The package does not bundle pretrained text, image, audio, or video models.
- Text uses lightweight TF-IDF features.
- Time-series routing extracts date components, not a complete forecasting or
  sequence model.
- Streaming data is detected from column names and available numerical
  features; it is not connected to a live data stream.
- Image clustering on one uploaded image segments pixels using RGB and spatial
  coordinates.
- Audio and video clustering require external modality-specific feature
  extraction.
- FFprobe provides metadata, not learned media embeddings.
- Recommendations do not replace domain review or external validation.
