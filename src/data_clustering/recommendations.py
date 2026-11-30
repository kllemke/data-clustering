"""Rule-based algorithm recommendations from detected data characteristics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping

import pandas as pd

@dataclass
class AlgorithmRecommendation:
    algorithm: str
    rationale: str
    preprocessing: List[str]
    risks: List[str] | None = None
    evaluation: List[str] | None = None
    parameters: Dict[str, Any] | None = None
    source: str = "Project rule set based on the provided Oyelade et al. survey"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def recommend_algorithms(
    dataframe: pd.DataFrame | None = None, *, analysis: Mapping[str, Any] | None = None
) -> List[AlgorithmRecommendation]:
    """Suggest approaches from an existing analysis, or analyze a DataFrame once."""
    if analysis is None:
        if dataframe is None:
            raise TypeError("Provide a DataFrame or an analysis report.")
        # Import locally to keep the public DataFrame API without a circular import.
        from .analysis import analyze_dataframe
        return analyze_dataframe(dataframe).recommendations

    recommendations: List[AlgorithmRecommendation] = []
    columns = analysis.get("columns", {})
    time_profiles = analysis.get("time_series", [])
    text_columns = [
        name for name, profile in columns.items()
        if profile.get("text", {}).get("is_text")
        and (profile["text"]["average_word_count"] >= 3
             or profile["text"]["average_text_length"] >= 25)
    ]
    numeric_columns = [
        name for name, profile in columns.items() if profile["kind"] == "numerical"
    ]
    categorical_columns = [
        name for name, profile in columns.items()
        if profile["kind"] in {"categorical", "boolean"}
        and name not in text_columns and not profile.get("is_datetime")
        and not profile.get("multimedia")
    ]
    media_types = set((analysis.get("multimedia") or {}).get("file_type_counts", {}))

    def add(name: str, rationale: str, preprocessing: List[str],
            risks: List[str], parameters: Dict[str, Any]) -> None:
        if any(item.algorithm == name for item in recommendations):
            return
        recommendations.append(AlgorithmRecommendation(
            algorithm=name,
            rationale=rationale,
            preprocessing=preprocessing,
            risks=risks,
            evaluation=["Silhouette Score", "Calinski-Harabasz Index", "Cluster-size distribution"],
            parameters=parameters,
        ))

    if text_columns:
        add(
            "TF-IDF + K-Means",
            f"Natural-language text columns detected: {', '.join(text_columns)}.",
            ["Vectorize text with TF-IDF", "Normalize sparse vectors", "Choose cluster count"],
            ["K-Means assumes approximately spherical clusters", "TF-IDF ignores word order", "High-dimensional sparse vectors need cluster-count validation"],
            {"n_clusters": "3-10, validated by the metrics", "n_init": 10, "random_state": 42},
        )
        add(
            "PAM",
            f"Text columns are discrete/high-dimensional modalities and PAM supports text and dissimilarity matrices: {', '.join(text_columns)}.",
            ["Vectorize text with TF-IDF", "Normalize sparse vectors", "Use cosine or Manhattan distance"],
            ["PAM is vulnerable to initialization and can be impractical for very large datasets", "High dimensionality and vocabulary size increase cost"],
            {"n_clusters": "3-10, validated by the selected metrics", "max_iterations": 20},
        )
        add(
            "SOM (Self-Organizing Maps)",
            "SOM is suitable for a large high-dimensional text representation and provides a low-dimensional topological view.",
            ["Vectorize text", "Limit TF-IDF features", "Normalize vectors"],
            ["Learning and map-size parameters require tuning", "Map training is slower than direct partitioning"],
            {"n_clusters": "3-10", "map_nodes": "derived from cluster count"},
        )
        add(
            "Ensemble Clustering",
            "An ensemble is appropriate because text partition stability can vary by initialization.",
            ["Build several text partitions", "Align and combine labels", "Review consensus stability"],
            ["Requires several executions", "Consensus may hide local disagreements"],
            {"members": 3, "consensus": "majority"},
        )
    if time_profiles:
        predictability = [
            score for profile in time_profiles
            for score in profile["predictability"].values()
        ]
        rationale = f"Time-indexed numerical signals detected in {len(time_profiles)} time column(s)."
        if predictability:
            rationale += f" Average predictability indicator: {sum(predictability) / len(predictability):.2f}."
        add(
            "DBSCAN",
            rationale + " Density-based clustering is identified for time-series/stream data.",
            ["Align or resample intervals", "Extract low-cost time features", "Scale each feature"],
            ["eps and min_samples are important", "Weak handling of varying-density clusters"],
            {"eps": "estimated from feature scale", "min_samples": 5},
        )
        add(
            "Fuzzy C-Means (FCM)",
            "FCM is suitable when a time series can belong to more than one pattern.",
            ["Align and scale series", "Construct fixed-length features"],
            ["Requires cluster count", "Membership is sensitive to noise"],
            {"n_clusters": "3-10", "m": 2.0},
        )
        add(
            "FLAME",
            "FLAME captures non-spherical and neighbourhood-based time-series patterns.",
            ["Build neighbour relationships", "Scale time features"],
            ["Neighbour/tolerance parameters require tuning", "The MVP uses a KNN-seed approximation"],
            {"neighbours": "dataset-size dependent"},
        )
    if numeric_columns:
        add(
            "Gaussian Mixture Model",
            f"Numerical features detected: {', '.join(numeric_columns)}.",
            ["Scale numerical features", "Select covariance type", "Try several component counts"],
            ["Sensitive to initialization", "Requires component count", "More parameters than K-Means"],
            {"n_components": "3-10", "covariance_type": "full", "random_state": 42},
        )
        add(
            "SOM (Self-Organizing Maps)",
            "SOM provides a low-dimensional topology for numerical feature space when large datasets need a visual overview.",
            ["Scale numerical features", "Choose map/node count", "Review topology and quantization"],
            ["Node count and learning parameters require tuning", "Not an exact partitioning objective"],
            {"n_clusters": "3-10", "learning_rate": 0.2},
        )
        add(
            "DBSCAN",
            "DBSCAN is useful for numerical data with arbitrary cluster shapes and useful outlier labels.",
            ["Scale numerical features", "Choose eps from k-neighbour distance", "Set min_samples"],
            ["eps and min_samples require tuning", "Poor performance for varying density and high dimensions"],
            {"eps": "estimated from feature scale", "min_samples": 5},
        )
        add(
            "K-Means",
            f"Spherical numerical clusters are a likely compact-fit target: {', '.join(numeric_columns)}.",
            ["Impute missing values", "Scale numerical features", "Try several cluster counts"],
            ["Sensitive to noise and initialization", "Assumes spherical, similarly sized clusters", "Requires k"],
            {"n_clusters": "3-10, select by metrics", "n_init": 10, "random_state": 42},
        )
        add(
            "PAM",
            "PAM uses actual observations as medoids and is robust to mean distortion in numerical or discrete data.",
            ["Scale numerical features", "Use a lightweight dissimilarity matrix"],
            ["No built-in very large-dataset support", "Requires k", "Swap phase has additional cost"],
            {"n_clusters": "3-10", "metric": "Manhattan", "iterations": 20},
        )
        add(
            "AGNES",
            "Agglomerative hierarchical clustering provides a small-cluster to large-cluster view and works for numerical data.",
            ["Scale numerical features", "Select a linkage rule", "Consider a dendrogram only on small samples"],
            ["O(n^2) memory/time behavior", "Early merges cannot be undone"],
            {"n_clusters": "3-10", "linkage": "average"},
        )
    if categorical_columns:
        add(
            "PAM",
            f"Categorical and boolean features detected: {', '.join(categorical_columns)}. PAM can use a dissimilarity matrix.",
            ["One-hot encode categories", "Optionally reduce high-cardinality categories", "Use Manhattan or Gower distance"],
            ["Many one-hot dimensions can increase distance sparsity", "Requires k"],
            {"n_clusters": "3-10", "metric": "Manhattan"},
        )
        add(
            "Fuzzy C-Means (FCM)",
            "FCM can expose partial membership for overlapping categorical encodings.",
            ["One-hot encode categories", "Scale indicator columns"],
            ["FCM assumes Euclidean-like feature space", "Requires k and fuzziness parameter m"],
            {"n_clusters": "3-10", "m": 2.0},
        )
    if media_types:
        add(
            "PAM",
            f"Media references detected: {', '.join(sorted(media_types))}. PAM is applicable after modality-specific embedding.",
            ["Extract modality-specific embeddings outside this MVP", "Normalize embedding vectors"],
            ["No embeddings are generated automatically", "Multimedia feature extraction may require substantial memory"],
            {"n_clusters": "3-10", "distance": "embedding distance"},
        )
        add(
            "SOM (Self-Organizing Maps)",
            "SOM can map multimedia embeddings to an understandable low-dimensional topology.",
            ["Extract embeddings", "Normalize vectors", "Choose a small map/node count"],
            ["Requires embedding quality and tuning", "No multimedia embedding extractor is enabled in the MVP"],
            {"n_clusters": "3-10"},
        )
    if numeric_columns:
        add(
            "DIANA",
            "DIANA is a divisive hierarchical option when a top-down split is preferable to agglomerative merging.",
            ["Scale numerical features", "Limit analysis to manageable samples", "Choose split depth"],
            ["Divisive splitting is rigid once a split is made", "The MVP uses a reduced-cost farthest-split approximation"],
            {"n_clusters": "3-10"},
        )
        add(
            "CURE",
            "CURE is a candidate for non-spherical numerical clusters and clusters with differing sizes.",
            ["Scale numerical features", "Use representative points", "Reduce outlier sensitivity"],
            ["Partition and representative-count parameters require tuning", "The MVP uses representative points rather than the native CURE implementation"],
            {"n_clusters": "3-10", "representatives": "dataset dependent"},
        )
        add(
            "CHAMELEON",
            "CHAMELEON is a graph-based hierarchical candidate for varying-shape numerical clusters.",
            ["Build an initial neighbourhood graph", "Partition into small sub-clusters", "Merge by connectivity and proximity"],
            ["Graph construction is more expensive", "The MVP uses a k-NN and agglomerative approximation"],
            {"n_clusters": "3-10"},
        )
        add(
            "STING",
            "STING is a grid candidate for very large spatial or multidimensional datasets.",
            ["Discretize numerical features into grid cells", "Build the grid hierarchy", "Set density thresholds"],
            ["Requires a grid/density parameter", "Grid boundaries can split natural clusters", "The MVP uses a fixed 5-by-5 feature grid approximation"],
            {"density": "dataset dependent", "grid_levels": "dataset dependent"},
        )
        add(
            "OPTIGRID",
            "OPTIGRID is a high-dimensional grid candidate that cuts in low-density regions.",
            ["Scale features", "Select informative projections", "Find low-density cutting planes"],
            ["Projection and cut parameters are sensitive", "The MVP uses recursive histogram-gap cuts rather than native projection search"],
            {"n_clusters": "3-10"},
        )
        add(
            "DENCLUE",
            "DENCLUE is a density candidate for compact clusters and outlier elimination in numerical data.",
            ["Scale numerical features", "Estimate local density", "Set influence/sigma thresholds"],
            ["Density parameters require tuning", "Not robust to arbitrary high-dimensional density estimates", "The MVP uses Gaussian-neighbour influence approximating density attraction"],
            {"sigma": "estimated from scale", "xi": "dataset dependent"},
        )
    if numeric_columns or categorical_columns or media_types:
        add(
            "Ensemble Clustering",
            "The ensemble is a robust candidate when multiple partitions disagree and a consensus is preferable.",
            ["Run several lightweight partitions", "Align cluster labels", "Combine by a stability or majority consensus"],
            ["Additional executions increase cost", "A consensus can hide minority structures"],
            {"members": 3, "consensus": "majority"},
        )
    if not recommendations:
        recommendations.append(
            AlgorithmRecommendation(
                "Manual feature review before clustering",
                "No supported clustering feature type was detected reliably.",
                ["Inspect column types and sample values", "Provide a tabular CSV, TSV, Excel, JSON, or Parquet dataset"],
            )
        )
    return recommendations
