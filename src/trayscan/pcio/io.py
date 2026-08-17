"""Format-agnostic point cloud I/O.

load() dispatches on file extension to a format-specific private loader,
each of which returns a canonical PointCloud. Callers of load() never
need to know which format a file was.
"""

from pathlib import Path

import laspy
import numpy as np
import open3d as o3d

# FIX: this import is wrong, and it's the reason nothing in this file
# can even run yet -- confirmed two different ways so far:
#   from pypcd import pypcd        -> ImportError: cStringIO doesn't
#       exist in Python 3 at all (old pypcd is a Python-2-only package)
#   from pypcd4 import pypcd       -> ImportError: pypcd4 has no
#       attribute/submodule called "pypcd" -- confirmed directly
# What pypcd4 actually exposes at its top level is a class called
# PointCloud. This file already has its OWN PointCloud class (imported
# just below) -- importing pypcd4's under the same name would silently
# shadow one of them, so alias it on the way in:
#   from pypcd4 import PointCloud as PCDPointCloud
from .pointcloud import PointCloud
from pypcd4 import PointCloud as PCDPointCloud
from .preprocess import voxel_downsample

def load(path: str | Path, **kwargs) -> PointCloud:
    # Step 1: convert path to a pathlib.Path if it isn't already, and
    #   look at its suffix (path.suffix, e.g. ".pcd", ".ply", ".las",
    #   ".laz", ".bin", ".npz").
    path = Path(path)
    suffix = path.suffix.lower()

    # Step 2: dispatch to one private helper per format --
    #   _load_pcd, _load_ply, _load_las, _load_bin, _load_npz. Keep the
    #   format-specific parsing details contained inside each helper;
    #   don't let five different parsing branches live in one function.
    if suffix == ".pcd":
        return _load_pcd(path, **kwargs)
    elif suffix == ".ply":
        return _load_ply(path, **kwargs)
    elif suffix in (".las", ".laz"):
        return _load_las(path, **kwargs)
    elif suffix == ".bin":
        return _load_bin(path, **kwargs)
    elif suffix == ".npz":
        return _load_npz(path, **kwargs)

    # Step 3: raise a clear ValueError naming the unsupported extension
    #   if it doesn't match anything -- don't silently guess a format
    #   from content.
    if suffix not in (".pcd", ".ply", ".las", ".laz", ".bin", ".npz"):
        raise ValueError(f"Unsupported point cloud file extension '{suffix}' in path '{path}'.")


def _load_pcd(path: Path, **kwargs) -> PointCloud:
    # Needs a full rewrite against pypcd4's real API -- it doesn't have
    # a .pc_data dict the way this is written for. What it actually has
    # (verified directly against the installed version):
    #
    # Step 1: pc = PCDPointCloud.from_path(str(path))
    pc = PCDPointCloud.from_path(str(path))

    # Step 2: pc.fields is a tuple of field-name strings present in THIS
    #   specific file (e.g. ("x", "y", "z", "intensity") -- different
    #   PCD files can carry different fields, which is exactly why you
    #   check membership rather than assuming).
    

    # Step 3: xyz = pc.numpy(("x", "y", "z"))  -- this returns an
    #   (N, 3) array directly, no manual vstack/transpose needed.
    xyz = pc.numpy(("x", "y", "z"))

    # Step 4: for intensity and ring: `if "intensity" in pc.fields`
    #   before calling pc.numpy(("intensity",)) -- and note that comes
    #   back shaped (N, 1), not (N,), so flatten it (.reshape(-1) or
    #   [:, 0]) before handing it to PointCloud, which expects (N,).
    if "intensity" in pc.fields:
        intensity = pc.numpy(("intensity",)).reshape(-1)
    else:
        intensity = None
    if "ring" in pc.fields:
        ring = pc.numpy(("ring",)).reshape(-1)
    else:
        ring = None
    if "timestamp" in pc.fields:
        timestamp_us = pc.numpy(("timestamp",)).reshape(-1) # TruckScenes stores per-point timestamps as microseconds
        timestamp = timestamp_us / 1e6
    else:
        timestamp = None

    # Step 5: return PointCloud(xyz=..., intensity=..., ring=...) --
    #   the keyword is `xyz`, not `points` (PointCloud has no `points`
    #   field at all -- every constructor call in this file that uses
    #   `points=` will raise TypeError as written).
    return PointCloud(xyz=xyz, intensity=intensity, ring=ring, timestamp=timestamp)


def _load_ply(path: Path, **kwargs) -> PointCloud:
    pcd = o3d.t.io.read_point_cloud(str(path))
    xyz = pcd.point["positions"].numpy()
    intensity = pcd.point["intensity"].numpy().reshape(-1) if "intensity" in pcd.point else None
    ring = pcd.point["ring"].numpy().reshape(-1) if "ring" in pcd.point else None
    timestamp = pcd.point["timestamp"].numpy().reshape(-1) if "timestamp" in pcd.point else None
    return PointCloud(xyz=xyz, intensity=intensity, ring=ring, timestamp=timestamp)


def _load_las(path: Path, **kwargs) -> PointCloud:
    with laspy.open(str(path)) as las_file:
        las = las_file.read()
        xyz = np.vstack((las.x, las.y, las.z)).T

        
        if 'intensity' in las.point_format.dimension_names:
            intensity = las.intensity.reshape(-1)
        else:
            intensity = None

        ring = None # LAS point format 3 has no per-beam-ID field.

        if 'gps_time' in las.point_format.dimension_names:
            timestamp = las.gps_time.reshape(-1)
        else:
            timestamp = None

    return PointCloud(xyz=xyz, intensity=intensity, ring=ring, timestamp=timestamp)


def _load_bin(path: Path, **kwargs) -> PointCloud:
    xyz_intensity = np.fromfile(str(path), dtype=np.float32).reshape(-1, 4)
    return PointCloud(xyz=xyz_intensity[:, :3], intensity=xyz_intensity[:, 3], ring=None, timestamp=None)


def _load_npz(path: Path, **kwargs) -> PointCloud:
    data = np.load(str(path))
    xyz = data['xyz']  # matches the key _save_npz writes
    intensity = data['intensity'] if 'intensity' in data else None
    ring = data['ring'] if 'ring' in data else None
    timestamp = data['timestamp'] if 'timestamp' in data else None
    label = data['label'] if 'label' in data else None

    return PointCloud(xyz=xyz, intensity=intensity, ring=ring, timestamp=timestamp, label=label)


def save(cloud: PointCloud, path: str | Path) -> None:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pcd":
        _save_pcd(cloud, path)
    elif suffix == ".ply":
        _save_ply(cloud, path)
    elif suffix in (".las", ".laz"):
        _save_las(cloud, path)
    elif suffix == ".bin":
        _save_bin(cloud, path)
    elif suffix == ".npz":
        _save_npz(cloud, path)
    else:
        raise ValueError(f"Unsupported point cloud file extension '{suffix}' in path '{path}'.")


def _save_pcd(cloud: PointCloud, path: Path) -> None:
    if cloud.intensity is not None:
        pcd = PCDPointCloud.from_xyzi_points(np.hstack((cloud.xyz, cloud.intensity.reshape(-1, 1))))
    else:
        pcd = PCDPointCloud.from_xyz_points(cloud.xyz)
    pcd.save(str(path)) # PCD here doesn't support ring/timestamp.


def _save_ply(cloud: PointCloud, path: Path) -> None:
    # Tensor API throughout: plain numpy arrays go straight into
    # pcd.point[...], no Vector3dVector/DoubleVector/IntVector wrappers
    # -- those belong to the older, separate o3d.geometry.PointCloud API
    # and don't work here. Non-xyz fields are (N, 1), not (N,).
    pcd = o3d.t.geometry.PointCloud()
    pcd.point['positions'] = cloud.xyz
    if cloud.intensity is not None:
        pcd.point['intensity'] = cloud.intensity.reshape(-1, 1)
    if cloud.ring is not None:
        pcd.point['ring'] = cloud.ring.reshape(-1, 1)
    if cloud.timestamp is not None:
        pcd.point['timestamp'] = cloud.timestamp.reshape(-1, 1)
    o3d.t.io.write_point_cloud(str(path), pcd)


def _save_las(cloud: PointCloud, path: Path) -> None:
    header = laspy.LasHeader(point_format=3, version="1.2")
    las = laspy.LasData(header)
    las.x = cloud.xyz[:, 0]
    las.y = cloud.xyz[:, 1]
    las.z = cloud.xyz[:, 2]

    if cloud.intensity is not None:
        las.intensity = cloud.intensity

    # LAS point format 3 has no per-beam-ID field so ring cannot be saved.

    if cloud.timestamp is not None:
        las.gps_time = cloud.timestamp

    las.write(str(path))


def _save_bin(cloud: PointCloud, path: Path) -> None:
    data = np.hstack((cloud.xyz, cloud.intensity[:, np.newaxis] if cloud.intensity is not None else np.zeros((cloud.xyz.shape[0], 1))))
    data.astype(np.float32).tofile(str(path))


def _save_npz(cloud: PointCloud, path: Path) -> None:
    fields = {"xyz": cloud.xyz}
    if cloud.intensity is not None:
        fields["intensity"] = cloud.intensity
    if cloud.ring is not None:
        fields["ring"] = cloud.ring
    if cloud.timestamp is not None:
        fields["timestamp"] = cloud.timestamp
    if cloud.label is not None:
        fields["label"] = cloud.label
    np.savez(str(path), **fields)


def iter_chunks_laz(path: str | Path, voxel_size: float, points_per_chunk: int = 1_000_000):
    """Stream a LAZ file in chunks, voxel-downsampling each chunk as it's
    read, so a file far larger than available RAM never needs to be
    fully materialised at once.

    Yields PointCloud chunks (already downsampled), not the whole file.
    """
    laspy_chunk_iterator = _get_laspy_chunk_iterator(path, points_per_chunk)

    for chunk in laspy_chunk_iterator:
        downsampled_chunk = voxel_downsample(chunk, voxel_size)
        yield downsampled_chunk


def _get_laspy_chunk_iterator(path: str | Path, points_per_chunk: int):
    """Return a lazily-evaluated iterator over chunks of points from a LAZ file.

    Each chunk is a PointCloud with at most `points_per_chunk` points.
    """
   
    path = Path(path)
    with laspy.open(path) as las_file:
        for points in las_file.chunk_iterator(points_per_chunk):
            xyz = np.vstack((points.x, points.y, points.z)).T
            intensity = points.intensity if 'intensity' in points.point_format.dimension_names else None
            yield PointCloud(xyz=xyz, intensity=intensity)



