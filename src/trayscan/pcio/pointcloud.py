"""The canonical in-memory point cloud representation.

Every pcio loader returns one of these, regardless of source format, so
the rest of the codebase is format-agnostic from here on.

Units: xyz in metres, timestamp in seconds (UNIX epoch, float).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PointCloud:
    xyz: np.ndarray                       # (N, 3) float32, metres
    intensity: np.ndarray | None = None   # (N,) float32
    ring: np.ndarray | None = None        # (N,) int, which laser beam
    timestamp: np.ndarray | None = None   # (N,) float64, seconds
    label: np.ndarray | None = None       # (N,) int, semantic/class label
    normals: np.ndarray | None = None     # (N, 3) float32, unit vectors
    frame: str = "unknown"                # name of the coordinate frame
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.xyz.ndim != 2 or self.xyz.shape[1] != 3:
            raise ValueError(
                f"PointCloud.xyz must be shape (N, 3), got {self.xyz.shape}."
            )
        N = self.xyz.shape[0]

        # np.asarray (not np.array) only copies when the dtype actually
        # needs converting. Point clouds can be large enough that an
        # unconditional copy on every construction is a real cost, unlike
        # Transform's tiny 4x4 matrices -- a loader that already produced
        # the right dtype pays nothing here; anything else gets converted
        # once, and the caller's original array is left untouched either way.
        self.xyz = np.asarray(self.xyz, dtype=np.float32)

        # normals get the same (N, 3) shape check as xyz, not the (N,)
        # check the scalar fields below get.
        if self.normals is not None:
            if self.normals.ndim != 2 or self.normals.shape != (N, 3):
                raise ValueError(
                    f"PointCloud.normals must be shape ({N}, 3), got {self.normals.shape}."
                )
            self.normals = np.asarray(self.normals, dtype=np.float32)

        for attr_name, dtype in [
            ("intensity", np.float32),
            ("ring", np.int32),
            ("label", np.int32),
            # timestamp is float64 on purpose, not float32: a raw UNIX
            # timestamp is already ~1.7e9, and float32 carries only about
            # 7 significant decimal digits -- at that magnitude its
            # precision is roughly +/-200 seconds, useless for anything
            # needing per-point timing (motion compensation in Phase 6
            # needs sub-millisecond precision).
            ("timestamp", np.float64),
        ]:
            arr = getattr(self, attr_name)
            if arr is None:
                continue
            if arr.shape[0] != N or arr.ndim != 1:
                raise ValueError(
                    f"PointCloud attribute '{attr_name}' must be shape ({N},), got shape {arr.shape}."
                )
            setattr(self, attr_name, np.asarray(arr, dtype=dtype))
