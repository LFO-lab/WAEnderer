"""Frame-aligned corpus data for descriptor navigation."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from zipfile import BadZipFile

import numpy as np


DESCRIPTOR_AXES = {
    "spec_centroid": "Brightness (spectral centroid)",
    "loudness_log_rms": "Level (log-RMS)",
    "spec_spread": "Spectral spread",
    "spec_flatness": "Spectral flatness",
    "spec_rolloff": "Spectral rolloff",
    "spec_skew": "Spectral skewness",
    "spec_kurtosis": "Spectral kurtosis",
    "spec_crest": "Spectral crest factor",
    "pitch_log_hz": "Pitch (log-Hz)",
    "pitch_conf": "Pitch confidence estimate",
}

# Manual multiplies both pitch columns by the squared confidence per frame.
_RAW_ONLY_AXES = {"pitch_log_hz", "pitch_conf"}


@dataclass(frozen=True)
class DescriptorCorpus:
    values: np.ndarray | None = field(default=None, repr=False, compare=False)
    axis_ids: tuple[str, ...] = ()
    scale: str | None = None
    reason: str | None = None

    @property
    def default_axes(self) -> tuple[str, ...]:
        return self.axis_ids[:2]

    def metadata(self) -> dict:
        return {
            "available": self.values is not None,
            "scale": self.scale,
            "reason": self.reason,
            "catalog": [
                {"id": axis, "label": DESCRIPTOR_AXES[axis]} for axis in self.axis_ids
            ],
            "default_axes": list(self.default_axes),
        }


def load_descriptor_corpus(
    corpus: Mapping[str, np.ndarray], *, expected_frames: int
) -> DescriptorCorpus:
    """Load raw measurements or a min–max view of the archived Manual columns."""
    raw_names, raw_values = "descriptor_nav_names", "descriptor_nav_values"
    uses_raw = raw_names in corpus or raw_values in corpus
    if uses_raw:
        names_key, values_key = raw_names, raw_values
    else:
        names_key, values_key = "manual_desc_names", "manual_desc_weighted"
        if names_key not in corpus or values_key not in corpus:
            return DescriptorCorpus(reason="This corpus has no named audio descriptors.")

    try:
        names = np.asarray(corpus[names_key])
        if names.ndim != 1 or names.size == 0 or names.dtype.kind not in "US":
            raise ValueError(f"{names_key} must contain a list of descriptor names")
        column_names = names.astype(str).tolist()
        if any(not name.strip() for name in column_names) or len(set(column_names)) != len(column_names):
            raise ValueError(f"{names_key} must contain nonempty, unique names")
        if uses_raw and set(column_names) - DESCRIPTOR_AXES.keys():
            raise ValueError(f"{names_key} contains unknown descriptor names")

        values = np.asarray(corpus[values_key])
        if expected_frames < 1 or values.shape != (expected_frames, len(column_names)):
            raise ValueError(f"{values_key} shape does not match latent frames and descriptor names")
        if values.dtype.kind not in "fiu":
            raise ValueError(f"{values_key} must contain real numeric values")
    except (KeyError, ValueError, OSError, EOFError, BadZipFile) as exc:
        return DescriptorCorpus(reason=f"Invalid corpus descriptor data: {exc}")

    columns_by_name = {name: index for index, name in enumerate(column_names)}
    axis_ids = []
    normalized_columns = []
    for axis in DESCRIPTOR_AXES:
        if axis not in columns_by_name or (not uses_raw and axis in _RAW_ONLY_AXES):
            continue
        column = values[:, columns_by_name[axis]].astype(np.float64)
        if not np.isfinite(column).all():
            continue
        low, high = float(column.min()), float(column.max())
        span = high - low
        if span == 0 or not np.isfinite(span):
            continue
        normalized_columns.append(((column - low) / span).astype(np.float32))
        axis_ids.append(axis)

    if not axis_ids:
        return DescriptorCorpus(reason="No supported audio descriptor has varying finite values.")

    normalized = np.column_stack(normalized_columns)
    normalized.setflags(write=False)
    return DescriptorCorpus(
        values=normalized,
        axis_ids=tuple(axis_ids),
        scale="exact" if uses_raw else "approximate",
    )
