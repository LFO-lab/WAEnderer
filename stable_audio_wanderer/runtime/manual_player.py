"""
Manual navigation engine over low-dimensional timbre embeddings.
"""

import threading
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class ManualFrame:
    """Manual navigation result for one query step."""

    nearest_index: int
    distance: float
    query_point: np.ndarray
    is_wandering: bool = False
    wander_progress: float = 0.0


class ManualNavigationEngine:
    """
    Enhanced manual navigation with timbral wandering.

    Faders define target timbre region, but engine can wander within similar timbres.
    When wandering is enabled (wander_k > 1), the engine smoothly transitions between
    nearby timbrally similar vectors instead of repeating the exact nearest neighbor.

    Wandering parameters:
    - wander_k: Number of nearest neighbors to consider (1 = disabled)
    - wander_speed: Transition speed between neighbors (0.0 = instant, 1.0 = slow)
    """

    _MIN_PERCENTILE = 0.01
    _MAX_PERCENTILE = 0.99

    def __init__(
        self,
        manual_points: np.ndarray,
        fader_p01: np.ndarray,
        fader_p99: np.ndarray,
        desc_weighted: Optional[np.ndarray] = None,
        pca_components: Optional[np.ndarray] = None,
        pca_mean: Optional[np.ndarray] = None,
        reducer: str = "pca",
        desc_interp_k: int = 8,
        coarse_k: int = 96,
        refine_k: int = 16,
        leafsize: int = 32,
        wander_k: int = 1,
        wander_speed: float = 0.0,
    ):
        points = np.asarray(manual_points, dtype=np.float32)
        p01 = np.asarray(fader_p01, dtype=np.float32).reshape(-1)
        p99 = np.asarray(fader_p99, dtype=np.float32).reshape(-1)
        if points.ndim != 2:
            raise ValueError(f"manual_points must be [N, D], got {points.shape}")
        if points.shape[1] < 3:
            raise ValueError(f"manual_points must have at least 3 dims, got {points.shape[1]}")
        if p01.shape[0] != points.shape[1] or p99.shape[0] != points.shape[1]:
            raise ValueError("manual percentile ranges must match manual_points dim.")
        if points.shape[0] == 0:
            raise ValueError("manual_points is empty.")

        self.manual_points = points
        self.control_dim = int(points.shape[1])
        self.fader_p01 = p01
        self.fader_p99 = p99
        self._sorted_axes = points.T.copy(order="C")
        self._sorted_axes.sort(axis=1)
        self._uniform_slice_distribution = False
        self.tree = cKDTree(self.manual_points, leafsize=max(1, int(leafsize)))
        self.reducer = str(reducer).lower().strip()
        if self.reducer not in ("pca", "umap"):
            raise ValueError(f"Unsupported reducer: {self.reducer}")
        self.desc_interp_k = int(max(1, desc_interp_k))
        self.search_mode = "legacy"
        self.coarse_k = int(max(1, min(self.N, coarse_k)))
        self.refine_k = int(max(1, min(self.N, refine_k)))
        self.desc_weighted = None
        self.pca_components = None
        self.pca_mean = None

        if desc_weighted is not None:
            desc = np.asarray(desc_weighted, dtype=np.float32)
            components = (
                np.asarray(pca_components, dtype=np.float32)
                if pca_components is not None
                else np.asarray([], dtype=np.float32)
            )
            mean = (
                np.asarray(pca_mean, dtype=np.float32).reshape(-1)
                if pca_mean is not None
                else np.asarray([], dtype=np.float32)
            )
            if desc.ndim != 2 or desc.shape[0] != points.shape[0]:
                raise ValueError(
                    "desc_weighted must be shape [N, D] aligned with manual_points."
                )
            self.desc_weighted = desc
            if components.size > 0 and mean.size > 0:
                if components.ndim != 2 or components.shape[0] != self.control_dim:
                    raise ValueError(
                        f"pca_components must be shape [{self.control_dim}, D]."
                    )
                if mean.shape[0] != components.shape[1]:
                    raise ValueError(
                        "pca_mean must be shape [D] matching pca_components."
                    )
                if desc.shape[1] != components.shape[1]:
                    raise ValueError(
                        "desc_weighted dim mismatch with pca_components second dimension."
                    )
                self.pca_components = components
                self.pca_mean = mean
            if self.reducer == "pca" and (
                self.pca_components is None or self.pca_mean is None
            ):
                raise ValueError("PCA reducer requires pca_components and pca_mean.")
            self.search_mode = "two_stage"

        # Wandering parameters
        self.wander_k = int(max(1, min(64, wander_k)))
        self.wander_speed = float(np.clip(wander_speed, 0.0, 1.0))

        # Wandering state
        self._faders = np.full(self.control_dim, 0.5, dtype=np.float32)
        self._nearest_index = 0
        self._nearest_distance = float("inf")
        self._current_position = None  # Current position in embedding space
        self._source_position = None  # Interpolation origin for active wander segment
        self._target_position = None  # Target position in embedding space
        self._wander_progress = 0.0  # 0.0 to 1.0 interpolation
        self._current_target_idx = 0  # Current target index
        self._lock = threading.Lock()

    @property
    def N(self) -> int:
        return int(self.manual_points.shape[0])

    def set_faders(self, faders) -> None:
        arr = np.asarray(faders, dtype=np.float32).reshape(-1)
        if arr.shape[0] != self.control_dim:
            raise ValueError(
                f"Expected {self.control_dim} control values, got {arr.shape[0]}"
            )
        arr = np.clip(arr, 0.0, 1.0)
        with self._lock:
            self._faders = arr
            self._reset_wander_position()

    def _reset_wander_position(self) -> None:
        self._current_position = None
        self._source_position = None
        self._target_position = None
        self._wander_progress = 0.0

    def set_uniform_slice_distribution(self, enabled: bool) -> bool:
        """Change the fader scale and report whether the target needs refreshing."""
        if not isinstance(enabled, bool):
            raise ValueError("uniform slice distribution requires a boolean")
        with self._lock:
            if enabled == self._uniform_slice_distribution:
                return False
            self._uniform_slice_distribution = enabled
            self._reset_wander_position()
            return True

    def set_wander_params(self, k: int = None, speed: float = None) -> None:
        """Set wandering parameters."""
        with self._lock:
            if k is not None:
                self.wander_k = int(max(1, min(64, k)))
            if speed is not None:
                self.wander_speed = float(np.clip(speed, 0.0, 1.0))

    def _faders_to_query(self, faders: np.ndarray) -> np.ndarray:
        if self._uniform_slice_distribution:
            percentile_span = self._MAX_PERCENTILE - self._MIN_PERCENTILE
            ranks = (self._MIN_PERCENTILE + faders.astype(np.float64) * percentile_span) * (
                self.N - 1
            )
            lower = np.floor(ranks).astype(np.intp)
            upper = np.minimum(lower + 1, self.N - 1)
            axes = np.arange(self.control_dim)
            fraction = ranks - lower
            return (
                (1.0 - fraction) * self._sorted_axes[axes, lower]
                + fraction * self._sorted_axes[axes, upper]
            ).astype(np.float32)

        span = np.maximum(self.fader_p99 - self.fader_p01, 1e-6)
        return self.fader_p01 + faders * span

    def uniform_faders_for_point(self, index: int) -> np.ndarray:
        """Return the percentile faders for a selected corpus point."""
        if type(index) is not int or not 0 <= index < self.N:
            raise ValueError("invalid manual corpus point index")
        if self.N == 1:
            return np.full(self.control_dim, 0.5, dtype=np.float32)

        ranks = np.empty(self.control_dim, dtype=np.float64)
        for axis, (values, coordinate) in enumerate(
            zip(self._sorted_axes, self.manual_points[index])
        ):
            first = np.searchsorted(values, coordinate, side="left")
            last = np.searchsorted(values, coordinate, side="right") - 1
            ranks[axis] = (first + last) / 2.0  # Use the middle rank for ties.
        percentile_span = self._MAX_PERCENTILE - self._MIN_PERCENTILE
        faders = (ranks / (self.N - 1) - self._MIN_PERCENTILE) / percentile_span
        return np.clip(faders, 0.0, 1.0).astype(np.float32)

    def _find_neighborhood(
        self, query_point: np.ndarray, k: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Find k-nearest neighbors and their distances."""
        distances, indices = self.tree.query(query_point, k=k)
        # cKDTree returns scalars when k == 1; normalize to 1D arrays.
        indices = np.atleast_1d(indices).astype(np.int32)
        distances = np.atleast_1d(distances).astype(np.float32)
        return indices, distances

    def _query_to_descriptor(
        self,
        query_point: np.ndarray,
        neighborhood_hint: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if self.reducer == "pca" and self.pca_components is not None and self.pca_mean is not None:
            centered = query_point @ self.pca_components
            return (self.pca_mean + centered).astype(np.float32)

        if neighborhood_hint is None or np.asarray(neighborhood_hint).size == 0:
            idx, distances = self._find_neighborhood(
                query_point, k=min(self.N, self.desc_interp_k)
            )
        else:
            idx = np.asarray(neighborhood_hint, dtype=np.int32).reshape(-1)
            if idx.shape[0] > self.desc_interp_k:
                idx = idx[: self.desc_interp_k]
            points = self.manual_points[idx]
            distances = np.linalg.norm(points - query_point[None, :], axis=1).astype(
                np.float32
            )

        weights = 1.0 / (distances + 1e-6)
        weights = weights / (weights.sum() + 1e-8)
        query_desc = (self.desc_weighted[idx] * weights[:, None]).sum(axis=0)
        return query_desc.astype(np.float32)

    def _two_stage_neighborhood(
        self, query_point: np.ndarray, k_needed: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        coarse_size = int(min(self.N, max(k_needed, self.coarse_k)))
        coarse_indices, _ = self._find_neighborhood(query_point, coarse_size)
        coarse_indices = coarse_indices.reshape(-1)
        query_desc = self._query_to_descriptor(
            query_point, neighborhood_hint=coarse_indices
        )
        candidate_desc = self.desc_weighted[coarse_indices]
        distances = np.linalg.norm(candidate_desc - query_desc[None, :], axis=1).astype(
            np.float32
        )
        order = np.argsort(distances)
        refine_size = int(min(coarse_indices.shape[0], max(k_needed, self.refine_k)))
        keep = order[:refine_size]
        return coarse_indices[keep].astype(np.int32), distances[keep].astype(np.float32)

    def _select_wander_target(
        self,
        neighborhood: np.ndarray,
        distances: np.ndarray,
        current_target_idx: int = -1,
    ) -> int:
        """Select a new target from neighborhood based on wander parameters."""
        if self.wander_k <= 1 or neighborhood.shape[0] <= 1:
            return int(neighborhood[0])  # Stay at nearest

        candidate_mask = neighborhood != int(current_target_idx)
        if np.any(candidate_mask):
            candidates = neighborhood[candidate_mask]
            candidate_distances = distances[candidate_mask]
        else:
            candidates = neighborhood
            candidate_distances = distances

        # Create probability distribution favoring closer points
        max_dist = float(np.max(candidate_distances)) + 1e-8
        probs = np.exp(-candidate_distances / max_dist)
        probs = probs / (probs.sum() + 1e-8)

        choice = int(np.random.choice(len(candidates), p=probs))
        return int(candidates[choice])

    def _progress_step_size(self) -> float:
        """
        Convert [0,1] wander_speed into interpolation increment.
        0.0 means instant jumps; 1.0 means the slowest smooth transition.
        """
        if self.wander_speed <= 0.0:
            return 1.0
        return float(0.02 + (1.0 - self.wander_speed) * 0.28)

    def _step_from_faders(self, faders: Optional[np.ndarray] = None) -> ManualFrame:
        with self._lock:
            if faders is None:
                faders = self._faders
            else:
                self._faders = faders.copy()
            query = self._faders_to_query(faders)

            # Find neighborhood
            k = int(max(1, min(self.wander_k, self.N)))
            if self.search_mode == "two_stage":
                neighborhood, distances = self._two_stage_neighborhood(query, k_needed=k)
            else:
                neighborhood, distances = self._find_neighborhood(query, k)
            nearest_idx = int(neighborhood[0])

            # Update wandering state.
            if self._current_position is None:
                # First call - initialize at nearest
                self._current_position = self.manual_points[nearest_idx].copy()
                self._source_position = self._current_position.copy()
                self._target_position = self._current_position.copy()
                self._wander_progress = 1.0
                self._current_target_idx = nearest_idx
            else:
                if self.wander_k <= 1:
                    # Wandering disabled: hard-lock to nearest query neighbor.
                    self._current_position = self.manual_points[nearest_idx].copy()
                    self._source_position = self._current_position.copy()
                    self._target_position = self._current_position.copy()
                    self._current_target_idx = nearest_idx
                    self._wander_progress = 1.0
                else:
                    # Keep the current target until the transition completes.
                    current_in_neighborhood = np.any(
                        neighborhood == int(self._current_target_idx)
                    )
                    need_new_target = (self._wander_progress >= 0.999) or (
                        not current_in_neighborhood
                    )
                    if need_new_target:
                        target_idx = self._select_wander_target(
                            neighborhood,
                            distances,
                            current_target_idx=self._current_target_idx,
                        )
                        self._current_target_idx = int(target_idx)
                        self._source_position = self._current_position.copy()
                        self._target_position = self.manual_points[target_idx].copy()
                        self._wander_progress = 0.0

                    step_size = self._progress_step_size()
                    self._wander_progress = min(1.0, self._wander_progress + step_size)
                    self._current_position = (
                        (1.0 - self._wander_progress) * self._source_position
                        + self._wander_progress * self._target_position
                    )

            current_position = self._current_position.copy()
            wander_progress = float(self._wander_progress)

            # Find actual nearest neighbor to current position for output.
            final_k = 1
            if self.search_mode == "two_stage":
                final_indices, final_distances = self._two_stage_neighborhood(
                    current_position, k_needed=final_k
                )
            else:
                final_indices, final_distances = self._find_neighborhood(
                    current_position, final_k
                )
            final_idx = int(final_indices[0])
            final_dist = float(final_distances[0])

            self._nearest_index = final_idx
            self._nearest_distance = final_dist

            is_wandering = self.wander_k > 1 and wander_progress < 0.999

        return ManualFrame(
            nearest_index=final_idx,
            distance=final_dist,
            query_point=current_position if current_position is not None else query,
            is_wandering=is_wandering,
            wander_progress=wander_progress,
        )

    def step(self) -> ManualFrame:
        return self._step_from_faders()

    def step_with_faders(self, faders) -> ManualFrame:
        arr = np.asarray(faders, dtype=np.float32).reshape(-1)
        if arr.shape[0] != self.control_dim:
            raise ValueError(
                f"Expected {self.control_dim} control values, got {arr.shape[0]}"
            )
        arr = np.clip(arr, 0.0, 1.0)
        return self._step_from_faders(arr)

    def get_state(self) -> dict:
        with self._lock:
            position = (
                self._current_position.tolist()
                if isinstance(self._current_position, np.ndarray)
                else None
            )
            return {
                "faders": self._faders.tolist(),
                "uniform_slice_distribution": self._uniform_slice_distribution,
                "control_dim": int(self.control_dim),
                "nearest_index": int(self._nearest_index),
                "distance": float(self._nearest_distance),
                "wander_k": int(self.wander_k),
                "wander_speed": float(self.wander_speed),
                "search_mode": str(self.search_mode),
                "reducer": str(self.reducer),
                "coarse_k": int(self.coarse_k),
                "refine_k": int(self.refine_k),
                "is_wandering": bool(
                    self.wander_k > 1 and self._wander_progress < 0.999
                ),
                "wander_progress": float(self._wander_progress),
                "position": position,
            }

    def get_current_query(self) -> Tuple[np.ndarray, int, float]:
        with self._lock:
            query = self._faders_to_query(self._faders)
            return query, int(self._nearest_index), float(self._nearest_distance)
