"""Select corpus frames by their normalized scalar audio descriptors."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import sqrt
from numbers import Integral, Real
from threading import Lock

import numpy as np

from ..io.descriptor_corpus import DescriptorCorpus


MAX_ACTIVE_AXES = 5
ANCHOR_DISTANCE_MARGIN = 0.02


@dataclass(frozen=True)
class DescriptorMatch:
    frame_index: int
    distance: float


class DescriptorNavigationEngine:
    """Accept control snapshots from any thread and search on one producer."""

    def __init__(self, corpus: DescriptorCorpus):
        if corpus.values is None:
            raise ValueError(corpus.reason or "Descriptor corpus is unavailable")

        self._values = corpus.values
        self._columns_by_axis = {axis: index for index, axis in enumerate(corpus.axis_ids)}
        self._medians = np.median(self._values, axis=0)
        self._controls_lock = Lock()
        self._targets = {axis: self.default_target(axis) for axis in corpus.default_axes}
        self._continuity_revision = 0

        self._prepared_axes: tuple[str, ...] = ()
        self._active_values: np.ndarray | None = None
        self._matched_revision = -1
        self._last_target_values: tuple[float, ...] = ()
        self._last_match: DescriptorMatch | None = None

    def get_targets(self) -> dict[str, float]:
        with self._controls_lock:
            return self._targets.copy()

    def default_target(self, axis: str) -> float:
        return float(self._medians[self._columns_by_axis[axis]])

    def _validate_axes(self, axes: Sequence[str]) -> None:
        if not 1 <= len(axes) <= MAX_ACTIVE_AXES:
            raise ValueError(f"Select one to {MAX_ACTIVE_AXES} descriptor axes")
        for axis in axes:
            if not isinstance(axis, str) or axis not in self._columns_by_axis:
                raise ValueError(f"Unavailable descriptor axis: {axis!r}")
        if len(set(axes)) != len(axes):
            raise ValueError("Descriptor axes must be unique")

    def _replace_targets(self, targets: dict[str, float]) -> None:
        # Called with the controls lock held. The producer may still read the old snapshot.
        if targets.keys() != self._targets.keys():
            self._continuity_revision += 1
        self._targets = targets

    def set_targets(self, targets: Mapping[str, float]) -> None:
        """Replace the complete selection and its targets atomically."""
        if not isinstance(targets, Mapping):
            raise ValueError("Descriptor targets must be a mapping from axes to values")
        updated = dict(targets)
        self._validate_axes(tuple(updated))
        for axis, value in updated.items():
            if not isinstance(value, Real) or isinstance(value, bool) or not 0.0 <= value <= 1.0:
                raise ValueError(f"Target for {axis!r} must be a finite number between zero and one")
            updated[axis] = float(value)
        with self._controls_lock:
            self._replace_targets(updated)

    def set_active_axes(self, axes: Sequence[str], *, presented_index: int | None = None) -> None:
        """Keep existing targets and seed each new axis from playback or its median."""
        axes = tuple(axes)
        self._validate_axes(axes)
        defaults = self._medians
        if (
            isinstance(presented_index, Integral)
            and not isinstance(presented_index, bool)
            and 0 <= presented_index < len(self._values)
        ):
            defaults = self._values[presented_index]
        with self._controls_lock:
            targets = {
                axis: self._targets.get(axis, float(defaults[self._columns_by_axis[axis]]))
                for axis in axes
            }
            self._replace_targets(targets)

    def reset(self) -> None:
        """Clear the previous anchor for the next search and preserve the targets."""
        with self._controls_lock:
            self._continuity_revision += 1

    def step(self) -> DescriptorMatch:
        """Resolve the latest complete target snapshot on the navigation producer."""
        with self._controls_lock:
            targets = self._targets
            revision = self._continuity_revision

        # Use corpus column order so rearranging controls leaves the search unchanged.
        axes = tuple(axis for axis in self._columns_by_axis if axis in targets)
        target_values = tuple(targets[axis] for axis in axes)
        previous = self._last_match if revision == self._matched_revision else None
        if previous is not None and target_values == self._last_target_values:
            return previous

        if axes != self._prepared_axes:
            indices = [self._columns_by_axis[axis] for axis in axes]
            self._active_values = np.take(self._values, indices, axis=1).astype(np.float64)
            self._prepared_axes = axes

        offsets = self._active_values - target_values
        squared_distances = np.einsum("ij,ij->i", offsets, offsets)
        frame_index = int(np.argmin(squared_distances))
        distance = sqrt(squared_distances[frame_index] / len(axes))
        if previous is not None and previous.frame_index != frame_index:
            previous_distance = sqrt(squared_distances[previous.frame_index] / len(axes))
            if previous_distance <= distance + ANCHOR_DISTANCE_MARGIN:
                frame_index, distance = previous.frame_index, previous_distance

        self._matched_revision = revision
        self._last_target_values = target_values
        self._last_match = DescriptorMatch(frame_index, distance)
        return self._last_match
