"""Lightweight clustering execution and evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


@dataclass
class ClusteringRun:
    algorithm: str
    parameters: dict[str, Any]
    labels: list[int]
    cluster_sizes: dict[str, int]
    silhouette_score: float | None
    calinski_harabasz_score: float | None
    pca_coordinates: list[list[float]] | None
    seed: int
    status: str
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _metrics(matrix: np.ndarray, labels: np.ndarray) -> tuple[float | None, float | None, str | None]:
    unique = np.unique(labels)
    usable = len(unique) >= 2 and len(unique) < len(labels)
    if not usable:
        return None, None, "Metrics require at least two clusters and fewer clusters than rows."
    silhouette = None
    calinski = None
    try:
        silhouette = round(float(silhouette_score(matrix, labels)), 6)
    except Exception:
        pass
    try:
        calinski = round(float(calinski_harabasz_score(matrix, labels)), 6)
    except Exception:
        pass
    return silhouette, calinski, None


def _pca(matrix: np.ndarray) -> list[list[float]] | None:
    if len(matrix) < 2 or matrix.shape[1] < 2:
        return None
    components = PCA(n_components=2, random_state=42).fit_transform(matrix)
    return [[round(float(x), 6), round(float(y), 6)] for x, y in components]


def _pam(matrix: np.ndarray, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    medoids = rng.choice(len(matrix), size=k, replace=False)
    for _ in range(20):
        distances = np.abs(matrix[:, None, :] - matrix[None, medoids, :]).sum(axis=2)
        labels = distances.argmin(axis=1)
        changed = False
        for cluster in range(k):
            members = np.flatnonzero(labels == cluster)
            if not len(members):
                continue
            sub_distances = np.abs(matrix[members, None, :] - matrix[members][None, :, :]).sum(axis=2).sum(axis=1)
            candidate = members[int(np.argmin(sub_distances))]
            if candidate != medoids[cluster]:
                medoids[cluster] = candidate
                changed = True
        if not changed:
            break
    distances = np.abs(matrix[:, None, :] - matrix[medoids][None, :, :]).sum(axis=2)
    return distances.argmin(axis=1)


def _fcm(matrix: np.ndarray, k: int, seed: int, m: float = 2.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    membership = rng.random((len(matrix), k))
    membership /= membership.sum(axis=1, keepdims=True)
    for _ in range(100):
        weighted = membership ** m
        centers = weighted.T @ matrix / weighted.sum(axis=0)[:, None]
        distances = np.linalg.norm(matrix[:, None, :] - centers[None, :, :], axis=2)
        distances = np.maximum(distances, 1e-12)
        inverse = distances ** (-2 / (m - 1))
        updated = inverse / inverse.sum(axis=1, keepdims=True)
        if np.linalg.norm(updated - membership) < 1e-5:
            break
        membership = updated
    return membership.argmax(axis=1)


def _som(matrix: np.ndarray, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(matrix), size=min(k, len(matrix)), replace=False)
    weights = matrix[sample].copy()
    for _ in range(min(100, len(matrix))):
        row = matrix[rng.integers(len(matrix))]
        best = int(np.argmin(np.linalg.norm(weights - row, axis=1)))
        weights[best] += 0.2 * (row - weights[best])
    return np.argmin(np.linalg.norm(matrix[:, None, :] - weights[None, :, :], axis=2), axis=1)


def _align_labels(reference: np.ndarray, labels: np.ndarray) -> np.ndarray:
    reference_values = np.unique(reference)
    label_values = np.unique(labels)
    if not len(reference_values) or not len(label_values):
        return labels
    contingency = np.zeros((len(reference_values), len(label_values)), dtype=int)
    reference_index = {value: i for i, value in enumerate(reference_values)}
    label_index = {value: i for i, value in enumerate(label_values)}
    for old, new in zip(reference, labels):
        contingency[reference_index[old], label_index[new]] += 1
    rows, cols = linear_sum_assignment(contingency.max() - contingency)
    mapping = {label_values[col]: reference_values[row] for row, col in zip(rows, cols)}
    return np.array([mapping.get(value, value) for value in labels], dtype=int)


def _ensemble(matrix: np.ndarray, k: int, seed: int) -> np.ndarray:
    solutions = []
    for offset in range(3):
        solution = KMeans(n_clusters=k, n_init=10, random_state=seed + offset).fit_predict(matrix)
        if not solutions:
            solutions.append(solution)
        else:
            solutions.append(_align_labels(solutions[0], solution))
    return np.array([np.bincount(row).argmax() for row in np.array(solutions).T])


def _diana(matrix: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Lightweight divisive hierarchy: repeatedly split the cluster with largest spread."""
    labels = np.zeros(len(matrix), dtype=int)
    rng = np.random.default_rng(seed)
    next_label = 1
    while len(np.unique(labels)) < k:
        counts = []
        for label in np.unique(labels):
            members = np.flatnonzero(labels == label)
            if len(members) < 2:
                counts.append((float("-inf"), label))
                continue
            spread = float(np.sum(np.var(matrix[members], axis=0)))
            counts.append((spread, label))
        _, source = max(counts, key=lambda item: item[0])
        members = np.flatnonzero(labels == source)
        if len(members) < 2:
            break
        center = matrix[members].mean(axis=0)
        distances = np.linalg.norm(matrix[members] - center, axis=1)
        first = members[int(np.argmax(distances))]
        opposite_distances = np.linalg.norm(matrix[members] - matrix[first], axis=1)
        second = members[int(np.argmax(opposite_distances))]
        if np.array_equal(matrix[first], matrix[second]):
            split_point = rng.choice(len(members), size=len(members) // 2, replace=False)
            split_members = members[split_point]
        else:
            distance_to_first = np.linalg.norm(matrix[members] - matrix[first], axis=1)
            distance_to_second = np.linalg.norm(matrix[members] - matrix[second], axis=1)
            split_members = members[distance_to_second < distance_to_first]
        if not len(split_members) or len(split_members) == len(members):
            break
        labels[split_members] = next_label
        next_label += 1
    return _align_labels(KMeans(n_clusters=min(k, len(matrix)), n_init=10, random_state=seed).fit_predict(matrix), labels)


def _cure(matrix: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Lightweight CURE approximation using k seed medoids and scattered representatives."""
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(matrix)
    initial = kmeans.predict(matrix)
    representatives: list[np.ndarray] = []
    for cluster in range(k):
        members = np.flatnonzero(initial == cluster)
        if not len(members):
            representatives.append(np.zeros((1, matrix.shape[1]), dtype=float))
            continue
        center = matrix[members].mean(axis=0)
        first = members[int(np.argmax(np.linalg.norm(matrix[members] - center, axis=1)))]
        chosen = [first]
        for _ in range(3):
            candidates = [item for item in members if item not in chosen]
            if not candidates:
                break
            distances = np.max([
                np.linalg.norm(matrix[candidate] - matrix[chosen], axis=1)
                for candidate in candidates
            ], axis=1) if len(chosen) else np.zeros(len(candidates))
            chosen.append(candidates[int(np.argmax(distances))])
        representatives.append(matrix[np.asarray(chosen)])

    distances = np.zeros((len(matrix), k), dtype=float)
    for cluster, points in enumerate(representatives):
        distances[:, cluster] = np.min(
            np.linalg.norm(matrix[:, None, :] - points[None, :, :], axis=2),
            axis=1,
        )
    return distances.argmin(axis=1)


def _chameleon(matrix: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Lightweight CHAMELEON approximation using k-NN subclusters and agglomerative merging."""
    subcluster_count = min(len(matrix), max(k * 3, k + 2))
    if subcluster_count < k:
        subcluster_count = k
    subcluster_count = min(subcluster_count, len(matrix))
    sub_labels = KMeans(n_clusters=subcluster_count, n_init=5, random_state=seed).fit_predict(matrix)
    neighbours = NearestNeighbors(n_neighbors=min(8, len(matrix))).fit(matrix)
    connectivity = neighbours.kneighbors_graph(matrix, mode="connectivity")
    small = AgglomerativeClustering(
        n_clusters=k,
        linkage="average",
        metric="euclidean",
        connectivity=connectivity,
    ).fit_predict(matrix)
    return _align_labels(sub_labels, small)


def _sting(matrix: np.ndarray, k: int) -> np.ndarray:
    """Lightweight STING approximation using histogram grid cells and dense-cell aggregation."""
    minimum = matrix.min(axis=0)
    maximum = matrix.max(axis=0)
    spans = np.maximum(maximum - minimum, 1e-12)
    grid = np.floor((matrix - minimum) / (spans / 5)).astype(int)
    grid = np.minimum(grid, 4)
    cell_keys = pd.Series([tuple(row) for row in grid]).value_counts()
    dense_keys = set(cell_keys.index[:min(k * 2, len(cell_keys))])
    dense_mask = np.array([tuple(row) in dense_keys for row in grid])
    result = np.full(len(matrix), -1, dtype=int)
    dense_points = matrix[dense_mask]
    if len(dense_points) >= k:
        result[dense_mask] = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(dense_points)
    elif len(matrix):
        result[:] = KMeans(n_clusters=min(k, len(matrix)), n_init=10, random_state=42).fit_predict(matrix)
    return result


def _optigrid(matrix: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Lightweight OPTIGRID approximation by recursively cutting low-density histogram gaps."""
    labels = np.zeros(len(matrix), dtype=int)
    groups: dict[int, np.ndarray] = {0: np.arange(len(matrix))}
    next_label = 1
    while len(groups) < k:
        candidates = []
        for label, indices in groups.items():
            if len(indices) < 2:
                continue
            subset = matrix[indices]
            for feature in range(matrix.shape[1]):
                values = subset[:, feature]
                if np.unique(values).size < 2:
                    continue
                counts, edges = np.histogram(values, bins=min(12, len(values)))
                valleys = np.argsort(counts[:-1] + counts[1:])
                if not len(valleys):
                    continue
                cut_index = int(valleys[0])
                cut = (edges[cut_index] + edges[cut_index + 1]) / 2
                left = indices[values < cut]
                right = indices[values >= cut]
                if len(left) and len(right):
                    candidates.append((len(left) * len(right), abs(cut - np.median(values)), label, left, right))
        if not candidates:
            break
        _, _, label, left, right = max(candidates, key=lambda item: (item[0], item[1]))
        del groups[label]
        groups[label] = left
        groups[next_label] = right
        next_label += 1
    for label, indices in groups.items():
        labels[indices] = label
    return _align_labels(
        KMeans(n_clusters=min(k, len(matrix)), n_init=10, random_state=seed).fit_predict(matrix),
        labels,
    )


def _denclue(matrix: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Lightweight DENCLUE approximation using Gaussian influence and density attraction."""
    if len(matrix) < 2:
        return np.zeros(len(matrix), dtype=int)
    neighbours = NearestNeighbors(n_neighbors=min(8, len(matrix))).fit(matrix)
    distances, indices = neighbours.kneighbors(matrix)
    bandwidth = max(float(np.median(distances[:, 1:] if distances.shape[1] > 1 else distances)), 1e-6)
    densities = np.zeros(len(matrix), dtype=float)
    for i, neighbour_indices in enumerate(indices):
        neighbour_distances = np.linalg.norm(matrix[neighbour_indices] - matrix[i], axis=1)
        densities[i] = np.exp(-(neighbour_distances ** 2) / (2 * bandwidth ** 2)).sum()

    dense_threshold = np.percentile(densities, 20)
    dense = np.flatnonzero(densities >= dense_threshold)
    labels = np.full(len(matrix), -1, dtype=int)
    if len(dense):
        cluster_count = min(k, len(dense))
        if cluster_count >= 2:
            labels[dense] = KMeans(n_clusters=cluster_count, n_init=10, random_state=seed).fit_predict(matrix[dense])
            mode_centers = labels[dense]
            labels[dense] = mode_centers
        else:
            labels[dense] = 0
    return labels


def _flame(matrix: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Lightweight FLAME approximation using a KNN neighbourhood graph."""
    neighbour_count = min(6, len(matrix))
    neighbours = NearestNeighbors(n_neighbors=neighbour_count).fit(matrix)
    graph = neighbours.kneighbors_graph(matrix, mode="distance")
    dense_local = np.asarray(graph.sum(axis=1)).ravel()
    dense_indices = np.argsort(dense_local)[:max(k, 1)]
    if len(dense_indices) < k:
        dense_indices = np.arange(min(k, len(matrix)))
    seed_points = matrix[dense_indices[:k]]
    distances = np.linalg.norm(matrix[:, None, :] - seed_points[None, :, :], axis=2)
    labels = distances.argmin(axis=1)
    if np.unique(labels).size < k:
        labels = KMeans(n_clusters=min(k, len(matrix)), n_init=10, random_state=seed).fit_predict(matrix)
    return labels


def run_clustering(
    dataframe: pd.DataFrame,
    algorithms: list[str],
    *,
    k_values: dict[str, int] | None = None,
    seed: int = 42,
) -> list[ClusteringRun]:
    """Execute supported lightweight algorithms and return structured results."""
    matrix = dataframe.to_numpy(dtype=float)
    if len(matrix) == 0:
        raise ValueError("Cannot cluster an empty dataset.")
    if not np.isfinite(matrix).all():
        raise ValueError("Clustering features must contain only finite numeric values.")

    k_values = k_values or {}
    runs: list[ClusteringRun] = []
    for algorithm in algorithms:
        k = min(max(int(k_values.get(algorithm, 3)), 2), max(2, len(matrix) - 1))
        try:
            if algorithm == "K-Means":
                labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(matrix)
                parameters = {"n_clusters": k, "n_init": 10}
            elif algorithm == "PAM":
                labels = _pam(matrix, k, seed)
                parameters = {"n_clusters": k, "metric": "Manhattan", "iterations": 20}
            elif algorithm == "AGNES":
                labels = AgglomerativeClustering(n_clusters=k, linkage="average").fit_predict(matrix)
                parameters = {"n_clusters": k, "linkage": "average"}
            elif algorithm == "DIANA":
                labels = _diana(matrix, k, seed)
                parameters = {"n_clusters": k, "method": "lightweight divisive farthest-split", "random_state": seed}
            elif algorithm == "CURE":
                labels = _cure(matrix, k, seed)
                parameters = {"n_clusters": k, "representatives": 3, "shrink_factor": "none (lightweight MVP)", "random_state": seed}
            elif algorithm == "CHAMELEON":
                labels = _chameleon(matrix, k, seed)
                parameters = {"n_clusters": k, "knn": 8, "subclusters": "k*3", "merge": "average agglomeration"}
            elif algorithm == "STING":
                labels = _sting(matrix, k)
                parameters = {"n_clusters": k, "grid_size": 5, "dense_cells": "top k*2"}
            elif algorithm == "OPTIGRID":
                labels = _optigrid(matrix, k, seed)
                parameters = {"n_clusters": k, "histogram_bins": 12, "method": "recursive low-density histogram gaps"}
            elif algorithm == "DENCLUE":
                labels = _denclue(matrix, k, seed)
                parameters = {"n_clusters": k, "bandwidth": "median 8-neighbour distance", "density_threshold": "20th percentile"}
            elif algorithm == "FLAME":
                labels = _flame(matrix, k, seed)
                parameters = {"n_clusters": k, "knn": min(6, len(matrix)), "seed_selection": "lowest local KNN distance"}
            elif algorithm == "DBSCAN":
                eps = float(k_values.get("DBSCAN_eps", 0.5))
                labels = DBSCAN(eps=eps, min_samples=int(k_values.get("DBSCAN_min_samples", 5))).fit_predict(matrix)
                parameters = {"eps": eps, "min_samples": int(k_values.get("DBSCAN_min_samples", 5))}
            elif algorithm == "Fuzzy C-Means (FCM)":
                labels = _fcm(matrix, k, seed)
                parameters = {"n_clusters": k, "m": 2.0, "iterations": 100}
            elif algorithm == "SOM (Self-Organizing Maps)":
                labels = _som(matrix, k, seed)
                parameters = {"map_nodes": k, "learning_rate": 0.2, "iterations": min(100, len(matrix))}
            elif algorithm == "Ensemble Clustering":
                labels = _ensemble(matrix, k, seed)
                parameters = {"n_clusters": k, "members": 3, "consensus": "majority"}
            else:
                raise ValueError(
                    f"{algorithm} is documented as a candidate but has no lightweight executor in this MVP."
                )
        except Exception as error:
            runs.append(ClusteringRun(
                algorithm=algorithm,
                parameters={"requested_n_clusters": k},
                labels=[],
                cluster_sizes={},
                silhouette_score=None,
                calinski_harabasz_score=None,
                pca_coordinates=None,
                seed=seed,
                status="error",
                warning=str(error),
            ))
            continue

        labels_array = np.asarray(labels)
        sizes = pd.Series(labels_array).value_counts().sort_index().to_dict()
        silhouette, calinski, warning = _metrics(matrix, labels_array)
        runs.append(ClusteringRun(
            algorithm=algorithm,
            parameters=parameters,
            labels=[int(label) for label in labels_array],
            cluster_sizes={str(key): int(value) for key, value in sizes.items()},
            silhouette_score=silhouette,
            calinski_harabasz_score=calinski,
            pca_coordinates=_pca(matrix),
            seed=seed,
            status="completed",
            warning=warning,
        ))
    return runs
