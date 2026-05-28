from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RegimeConfig:
    n_clusters: int = 2
    window_length: int = 35
    step_size: int = 7
    max_iter: int = 100
    tolerance: float = 1e-8
    n_init: int = 10
    random_state: Optional[int] = 42


def compute_log_returns(prices: Iterable[float]) -> np.ndarray:
    price_array = np.asarray(list(prices), dtype=float)
    if len(price_array) < 2:
        raise ValueError("At least two prices are required to compute log returns.")
    if np.any(price_array <= 0):
        raise ValueError("Prices must be positive to compute log returns.")
    return np.diff(np.log(price_array))


def create_sliding_windows(
    returns: np.ndarray,
    window_length: int,
    step_size: int,
) -> list[np.ndarray]:
    if window_length <= 1:
        raise ValueError("window_length must be greater than 1.")
    if step_size <= 0:
        raise ValueError("step_size must be positive.")
    if step_size > window_length:
        raise ValueError("step_size must be less than or equal to window_length.")

    return [
        returns[start : start + window_length]
        for start in range(0, len(returns) - window_length + 1, step_size)
    ]


def wasserstein_distance_1d(left: np.ndarray, right: np.ndarray, p: int = 1) -> float:
    if p < 1:
        raise ValueError("p must be at least 1.")

    left_sorted = np.sort(left)
    right_sorted = np.sort(right)

    if len(left_sorted) != len(right_sorted):
        n_points = max(len(left_sorted), len(right_sorted))
        quantiles = np.linspace(0, 1, n_points + 1)[1:]
        left_sorted = np.quantile(left_sorted, quantiles)
        right_sorted = np.quantile(right_sorted, quantiles)

    return float(np.mean(np.abs(left_sorted - right_sorted) ** p) ** (1 / p))


def wasserstein_barycenter_1d(distributions: list[np.ndarray], p: int = 1) -> np.ndarray:
    if not distributions:
        raise ValueError("Cannot compute a barycenter for an empty cluster.")

    n_atoms = max(len(distribution) for distribution in distributions)
    quantiles = np.linspace(0, 1, n_atoms + 1)[1:]
    values = np.vstack([np.quantile(distribution, quantiles) for distribution in distributions])

    if p == 1:
        return np.median(values, axis=0)
    return np.mean(values, axis=0)


class WassersteinRegimeEngine:
    def __init__(self, config: RegimeConfig) -> None:
        self.config = config
        self.centroids_: list[np.ndarray] = []
        self.labels_: Optional[np.ndarray] = None
        self.inertia_: float = np.inf

    def fit_predict(self, prices: pd.Series) -> pd.DataFrame:
        prices = prices.dropna().astype(float)
        returns = compute_log_returns(prices.to_numpy())
        windows = create_sliding_windows(
            returns,
            self.config.window_length,
            self.config.step_size,
        )
        if len(windows) < self.config.n_clusters:
            raise ValueError(
                "Not enough return windows for clustering. "
                "Use more bars or reduce window_length."
            )

        labels = self._fit_windows(windows)
        ordered_labels = self._order_labels_by_variance(windows, labels)

        window_end_indexes = [
            start + self.config.window_length
            for start in range(
                0,
                len(returns) - self.config.window_length + 1,
                self.config.step_size,
            )
        ]
        result = pd.DataFrame(
            {
                "close": prices.iloc[window_end_indexes].to_numpy(),
                "log_return_mean": [float(np.mean(window)) for window in windows],
                "log_return_volatility": [float(np.std(window)) for window in windows],
                "regime": ordered_labels,
            },
            index=prices.index[window_end_indexes],
        )
        result["regime_name"] = np.where(
            result["regime"] == 0,
            "low_volatility",
            "high_volatility",
        )
        return result

    def _fit_windows(self, windows: list[np.ndarray]) -> np.ndarray:
        rng = np.random.default_rng(self.config.random_state)
        best_labels: Optional[np.ndarray] = None
        best_centroids: list[np.ndarray] = []
        best_inertia = np.inf

        for _ in range(self.config.n_init):
            centroid_indexes = rng.choice(
                len(windows),
                size=self.config.n_clusters,
                replace=False,
            )
            centroids = [np.sort(windows[index].copy()) for index in centroid_indexes]

            for _iteration in range(self.config.max_iter):
                labels = self._assign(windows, centroids)
                next_centroids = self._update(windows, labels, centroids)
                movement = sum(
                    wasserstein_distance_1d(old, new)
                    for old, new in zip(centroids, next_centroids)
                )
                centroids = next_centroids
                if movement < self.config.tolerance:
                    break

            inertia = self._inertia(windows, labels, centroids)
            if inertia < best_inertia:
                best_inertia = inertia
                best_labels = labels.copy()
                best_centroids = [centroid.copy() for centroid in centroids]

        if best_labels is None:
            raise RuntimeError("Wasserstein clustering did not produce labels.")

        self.labels_ = best_labels
        self.centroids_ = best_centroids
        self.inertia_ = best_inertia
        return best_labels

    def _assign(self, windows: list[np.ndarray], centroids: list[np.ndarray]) -> np.ndarray:
        labels = np.zeros(len(windows), dtype=int)
        for index, window in enumerate(windows):
            distances = [
                wasserstein_distance_1d(window, centroid)
                for centroid in centroids
            ]
            labels[index] = int(np.argmin(distances))
        return labels

    def _update(
        self,
        windows: list[np.ndarray],
        labels: np.ndarray,
        centroids: list[np.ndarray],
    ) -> list[np.ndarray]:
        next_centroids: list[np.ndarray] = []
        for cluster_id in range(self.config.n_clusters):
            cluster_windows = [
                window for window, label in zip(windows, labels) if label == cluster_id
            ]
            if cluster_windows:
                next_centroids.append(wasserstein_barycenter_1d(cluster_windows))
            else:
                next_centroids.append(centroids[cluster_id])
        return next_centroids

    def _inertia(
        self,
        windows: list[np.ndarray],
        labels: np.ndarray,
        centroids: list[np.ndarray],
    ) -> float:
        return float(
            sum(
                wasserstein_distance_1d(window, centroids[label])
                for window, label in zip(windows, labels)
            )
        )

    def _order_labels_by_variance(
        self,
        windows: list[np.ndarray],
        labels: np.ndarray,
    ) -> np.ndarray:
        cluster_variances = []
        for cluster_id in range(self.config.n_clusters):
            cluster_windows = [
                window for window, label in zip(windows, labels) if label == cluster_id
            ]
            if cluster_windows:
                cluster_variances.append(float(np.mean([np.var(w) for w in cluster_windows])))
            else:
                cluster_variances.append(float("inf"))

        cluster_order = np.argsort(cluster_variances)
        mapping = {old_label: new_label for new_label, old_label in enumerate(cluster_order)}
        return np.array([mapping[label] for label in labels], dtype=int)
