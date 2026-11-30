import pandas as pd
import pytest
from io import BytesIO
from PIL import Image

from data_clustering.clustering import run_clustering
from data_clustering.outliers import detect_outliers
from data_clustering.pipeline import build_modality_pipeline
from data_clustering.recommendations import recommend_algorithms
from data_clustering.run_store import save_run
from data_clustering.pipeline import extract_image_pixel_features


def test_modality_pipeline_prepares_tabular_and_text_features():
    tabular = pd.DataFrame({"x": [1, 2, 3, 4], "category": ["a", "a", "b", "b"]})
    tabular_result = build_modality_pipeline(tabular)
    assert tabular_result.modality == "tabular"
    assert tabular_result.features.shape[0] == 4

    text = pd.DataFrame({
        "review": [
            "Excellent product with fast delivery",
            "Terrible product and slow delivery",
            "Excellent quality and good customer service",
            "Slow support and poor quality",
        ]
    })
    text_result = build_modality_pipeline(text)
    assert text_result.modality == "text"
    assert text_result.features.shape[0] == 4


def test_outlier_detection_is_not_destructive():
    dataframe = pd.DataFrame({"value": [1.0, 1.1, 1.2, 100.0]})
    report = detect_outliers(dataframe)
    assert report["columns_checked"] == ["value"]
    assert report["candidate_row_count"] >= 1
    assert dataframe["value"].iloc[-1] == 100.0


def test_lightweight_clustering_returns_metrics_and_pca():
    features = pd.DataFrame({
        "x": [0.0, 0.1, 0.2, 10.0, 10.1, 10.2],
        "y": [0.0, 0.1, 0.2, 10.0, 10.1, 10.2],
    })
    runs = run_clustering(
        features,
        ["K-Means", "PAM", "AGNES", "DBSCAN", "Fuzzy C-Means (FCM)", "SOM (Self-Organizing Maps)", "Ensemble Clustering"],
        k_values={"K-Means": 2, "PAM": 2, "AGNES": 2, "DBSCAN_eps": 2.0, "Fuzzy C-Means (FCM)": 2, "SOM (Self-Organizing Maps)": 2, "Ensemble Clustering": 2},
    )
    assert len(runs) == 7
    assert all(run.labels or run.status == "error" for run in runs)
    kmeans = next(run for run in runs if run.algorithm == "K-Means")
    assert kmeans.status == "completed"
    assert kmeans.silhouette_score is not None
    assert kmeans.calinski_harabasz_score is not None
    assert len(kmeans.pca_coordinates) == 6


def test_all_survey_algorithms_can_be_requested():
    features = pd.DataFrame({
        "x": [0.0, 0.1, 0.2, 10.0, 10.1, 10.2],
        "y": [0.0, 0.2, 0.1, 10.0, 10.2, 10.1],
    })
    algorithms = [
        "K-Means", "PAM", "AGNES", "DIANA", "CURE", "CHAMELEON",
        "STING", "OPTIGRID", "DBSCAN", "DENCLUE",
        "Fuzzy C-Means (FCM)", "FLAME", "SOM (Self-Organizing Maps)",
        "Ensemble Clustering",
    ]
    k_values = {algorithm: 2 for algorithm in algorithms}
    k_values["DBSCAN_eps"] = 2.0
    runs = run_clustering(features, algorithms, k_values=k_values)
    assert len(runs) == len(algorithms)
    assert {run.algorithm for run in runs} == set(algorithms)
    assert all(run.status in {"completed", "error"} for run in runs)


def test_single_image_is_convertible_to_pixel_features():
    buffer = BytesIO()
    Image.new("RGB", (60, 40), color=(120, 80, 20)).save(buffer, format="PNG")
    pipeline = extract_image_pixel_features(buffer.getvalue(), max_side=10)
    assert pipeline.modality == "image"
    assert pipeline.features.shape[1] == 5
    assert pipeline.features.shape[0] == pipeline.report["pixel_count"]
    assert pipeline.report["original_size"] == [60, 40]


def test_recommendations_include_survey_candidates(tmp_path):
    dataframe = pd.DataFrame({"x": [1, 2, 3, 4], "y": [4, 3, 2, 1]})
    recommendations = recommend_algorithms(dataframe)
    names = {item.algorithm for item in recommendations}
    assert {"K-Means", "PAM", "AGNES", "DBSCAN", "CURE", "SOM (Self-Organizing Maps)", "Ensemble Clustering"} <= names


def test_each_run_is_written_to_a_new_json_file(tmp_path):
    first = save_run({"source": "one.csv", "runs": []}, tmp_path)
    second = save_run({"source": "two.csv", "runs": []}, tmp_path)
    assert first != second
    assert first.exists()
    assert second.exists()
