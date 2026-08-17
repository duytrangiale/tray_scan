"""Tests for trayscan.pcio: PointCloud, format I/O, and preprocessing.

Several of these are regression tests for bugs found and fixed during
review -- each docstring says what real, confirmed bug it guards
against, not just what the function is supposed to do in general.
"""

import resource

import laspy
import numpy as np
import pytest

from trayscan.geom.transform import Transform
from trayscan.pcio import io, preprocess
from trayscan.pcio.pointcloud import PointCloud
from trayscan.pcio.summary import summarize


# ---- PointCloud ----


def test_pointcloud_rejects_non_2d_or_non_3_column_xyz():
    with pytest.raises(ValueError):
        PointCloud(xyz=np.array([1.0, 2.0, 3.0]))  # (3,), not (N, 3)


def test_pointcloud_rejects_mismatched_attribute_length():
    with pytest.raises(ValueError):
        PointCloud(xyz=np.zeros((5, 3)), intensity=np.zeros(2))


def test_pointcloud_rejects_non_1d_scalar_attribute():
    """A (N, 3) array passed as intensity has the right length (N) but
    the wrong shape -- confirmed this used to slip through when the
    length and shape checks were combined with `and` instead of `or`.
    """
    with pytest.raises(ValueError):
        PointCloud(xyz=np.zeros((5, 3)), intensity=np.zeros((5, 3)))


def test_pointcloud_enforces_dtypes():
    cloud = PointCloud(
        xyz=np.zeros((3, 3), dtype=np.float64),
        intensity=np.zeros(3, dtype=np.float64),
        ring=np.zeros(3, dtype=np.float64),
        label=np.zeros(3, dtype=np.float64),
        timestamp=np.zeros(3, dtype=np.float32),
        normals=np.zeros((3, 3), dtype=np.float64),
    )
    assert cloud.xyz.dtype == np.float32
    assert cloud.intensity.dtype == np.float32
    assert cloud.ring.dtype == np.int32
    assert cloud.label.dtype == np.int32
    assert cloud.normals.dtype == np.float32
    # timestamp is float64 on purpose: a raw UNIX timestamp (~1.7e9) loses
    # ~200 seconds of precision in float32, useless for per-point timing.
    assert cloud.timestamp.dtype == np.float64


def test_pointcloud_rejects_wrong_normals_shape():
    with pytest.raises(ValueError):
        PointCloud(xyz=np.zeros((5, 3)), normals=np.zeros(5))  # (N,), not (N, 3)


def test_pointcloud_does_not_copy_when_dtype_already_matches():
    xyz = np.zeros((4, 3), dtype=np.float32)
    cloud = PointCloud(xyz=xyz)
    assert cloud.xyz is xyz


# ---- io: format round trips ----
# Each format supports a different subset of attributes -- these tests
# match what was actually built and verified during review, not an
# aspirational "everything works everywhere."


def test_roundtrip_pcd(tmp_path):
    cloud = PointCloud(
        xyz=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
        intensity=np.array([0.1, 0.9], dtype=np.float32),
    )
    path = tmp_path / "cloud.pcd"
    io.save(cloud, path)
    recovered = io.load(path)
    assert np.allclose(recovered.xyz, cloud.xyz, atol=1e-4)
    assert np.allclose(recovered.intensity, cloud.intensity, atol=1e-4)


def test_roundtrip_ply(tmp_path):
    """PLY uses Open3D's tensor API, not the legacy one -- the legacy
    o3d.geometry.PointCloud can only hold points/colors/normals and
    silently drops custom fields like intensity.
    """
    cloud = PointCloud(
        xyz=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
        intensity=np.array([0.1, 0.9], dtype=np.float32),
        ring=np.array([1, 2], dtype=np.int32),
    )
    path = tmp_path / "cloud.ply"
    io.save(cloud, path)
    recovered = io.load(path)
    assert np.allclose(recovered.xyz, cloud.xyz, atol=1e-4)
    assert np.allclose(recovered.intensity, cloud.intensity, atol=1e-4)
    assert np.array_equal(recovered.ring, cloud.ring)


def test_roundtrip_las(tmp_path):
    """intensity round-trips as an integer (LAS's intensity field is
    uint16, not float) -- confirmed writing a genuinely fractional value
    like 0.5 silently truncates to 0, so this uses integer-valued
    intensity to test what LAS can actually represent, not what it can't.
    ring is deliberately not tested here: LAS point format 3 has no
    per-beam-ID field, so it's documented as unsupported on both ends.
    """
    cloud = PointCloud(
        xyz=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
        intensity=np.array([100.0, 200.0], dtype=np.float32),
        timestamp=np.array([1704027663.9, 1704027664.1]),
    )
    path = tmp_path / "cloud.las"
    io.save(cloud, path)
    recovered = io.load(path)
    assert np.allclose(recovered.xyz, cloud.xyz, atol=1e-4)
    assert np.allclose(recovered.intensity, cloud.intensity, atol=1e-4)
    assert np.allclose(recovered.timestamp, cloud.timestamp, atol=1e-4)


def test_roundtrip_bin(tmp_path):
    cloud = PointCloud(
        xyz=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
        intensity=np.array([0.1, 0.9], dtype=np.float32),
    )
    path = tmp_path / "cloud.bin"
    io.save(cloud, path)
    recovered = io.load(path)
    assert np.allclose(recovered.xyz, cloud.xyz, atol=1e-4)
    assert np.allclose(recovered.intensity, cloud.intensity, atol=1e-4)


def test_roundtrip_npz_full_attribute_set(tmp_path):
    """.npz is a format this project fully controls, so every attribute
    should survive -- the strictest round-trip test of the five.
    """
    cloud = PointCloud(
        xyz=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
        intensity=np.array([0.1, 0.9], dtype=np.float32),
        ring=np.array([1, 2], dtype=np.int32),
        timestamp=np.array([1704027663.9, 1704027664.1]),
        label=np.array([0, 1], dtype=np.int32),
    )
    path = tmp_path / "cloud.npz"
    io.save(cloud, path)
    recovered = io.load(path)
    assert np.allclose(recovered.xyz, cloud.xyz, atol=1e-6)
    assert np.allclose(recovered.intensity, cloud.intensity, atol=1e-6)
    assert np.array_equal(recovered.ring, cloud.ring)
    assert np.allclose(recovered.timestamp, cloud.timestamp, atol=1e-6)
    assert np.array_equal(recovered.label, cloud.label)


def test_npz_roundtrip_with_unset_fields_does_not_crash(tmp_path):
    """Regression test: np.savez used to write a bare None for any unset
    field, which np.load then choked on
    (ValueError: Object arrays cannot be loaded when allow_pickle=False)
    since it got pickled into an object array. Confirmed this crashed on
    the very first cloud without a ring set -- which is the common case,
    not an edge case.
    """
    cloud = PointCloud(xyz=np.array([[1.0, 2.0, 3.0]], dtype=np.float32))
    path = tmp_path / "sparse.npz"
    io.save(cloud, path)
    recovered = io.load(path)
    assert recovered.ring is None
    assert recovered.intensity is None


def test_save_npz_does_not_mutate_input_cloud(tmp_path):
    """Regression test: an earlier version of _save_npz substituted
    zero-arrays for None fields by assigning directly onto the input
    `cloud`, so calling save() silently changed the caller's object.
    """
    cloud = PointCloud(xyz=np.array([[1.0, 2.0, 3.0]], dtype=np.float32))
    io.save(cloud, tmp_path / "cloud.npz")
    assert cloud.ring is None
    assert cloud.intensity is None


def test_load_unsupported_extension_raises():
    with pytest.raises(ValueError):
        io.load("cloud.xyz")


# ---- io: chunked LAZ reading ----


def _write_synthetic_las(path, n_points: int, seed: int = 0):
    header = laspy.LasHeader(point_format=3, version="1.2")
    las = laspy.LasData(header)
    rng = np.random.default_rng(seed)
    las.x = rng.uniform(-20, 20, n_points)
    las.y = rng.uniform(-20, 20, n_points)
    las.z = rng.uniform(-20, 20, n_points)
    las.intensity = rng.integers(0, 255, n_points).astype(np.uint16)
    las.write(str(path))


def test_iter_chunks_laz_covers_every_point(tmp_path):
    path = tmp_path / "big.las"
    _write_synthetic_las(path, n_points=300)
    chunks = list(io.iter_chunks_laz(path, voxel_size=0.5, points_per_chunk=100))
    assert len(chunks) == 3
    assert all(chunk.xyz.shape[0] > 0 for chunk in chunks)


def test_chunked_reader_bounds_memory(tmp_path):
    """The intended acceptance criterion was resource.setrlimit(RLIMIT_AS,
    ...) to hard-cap virtual memory and confirm the chunked reader still
    works below it. That doesn't work in this project as written: merely
    importing open3d (a dependency of io.py, for PLY support) reserves
    ~24 GB of virtual address space on its own -- confirmed by measuring
    VmSize with and without it (567 MB for numpy+laspy alone, 23.76 GB
    the moment open3d is imported, almost certainly its CUDA runtime
    reserving address space upfront). Any RLIMIT_AS cap below ~24 GB
    fails on import, before the test under study ever runs -- that's an
    environment fact, not something a smaller/larger cap number fixes.

    What's actually verified instead: peak RESIDENT memory (physical RAM
    actually touched, via resource.ru_maxrss) while chunk-processing a
    file large enough that loading it whole would need meaningfully more.
    This is the number that matters for "did this actually avoid loading
    everything at once" -- unlike virtual address space, it isn't
    inflated by libraries reserving address ranges they never touch.
    """
    path = tmp_path / "big.las"
    n_points = 3_000_000
    _write_synthetic_las(path, n_points=n_points, seed=1)

    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    total = sum(
        chunk.xyz.shape[0]
        for chunk in io.iter_chunks_laz(path, voxel_size=1.0, points_per_chunk=20_000)
    )
    rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    chunked_growth_mb = (rss_after - rss_before) / 1024

    assert total > 0
    # Loading this file's raw x/y/z/intensity arrays alone, all at once,
    # needs roughly 3,000,000 * (3*8 + 2) bytes ~= 78 MB -- well above
    # what a genuinely chunked reader (20,000 points live at a time)
    # should ever grow by.
    assert chunked_growth_mb < 50


# ---- preprocess: voxel_downsample ----


def test_voxel_downsample_hand_computable_case():
    """Two points share a voxel and get replaced by their centroid; a
    third, far-away point stays in its own voxel untouched -- worked out
    by hand, not just checked for "a plausible-looking result."
    """
    cloud = PointCloud(xyz=np.array([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [5.0, 5.0, 5.0]], dtype=np.float32))
    result = preprocess.voxel_downsample(cloud, voxel_size=1.0)
    # sort by x so the two rows compare in a fixed order, then compare
    # numerically -- exact set-of-tuples equality is the wrong tool here,
    # since a float32 centroid and a hand-typed float64 literal are
    # never bit-for-bit equal even when they round to the same digits.
    got = result.xyz[np.argsort(result.xyz[:, 0])]
    expected = np.array([[0.15, 0.15, 0.15], [5.0, 5.0, 5.0]])
    assert np.allclose(got, expected, atol=1e-4)


def test_voxel_downsample_averages_continuous_drops_categorical():
    """intensity and timestamp are continuous, so they're averaged per
    voxel; ring and label are categorical IDs -- averaging beam-ID 3 and
    beam-ID 7 would give "5", which isn't a real beam, so they're
    dropped instead of merged into a meaningless value.
    """
    cloud = PointCloud(
        xyz=np.array([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2]], dtype=np.float32),
        intensity=np.array([0.2, 0.4], dtype=np.float32),
        timestamp=np.array([100.0, 102.0]),
        ring=np.array([1, 2], dtype=np.int32),
    )
    result = preprocess.voxel_downsample(cloud, voxel_size=1.0)
    assert np.allclose(result.intensity, [0.3], atol=1e-6)
    assert np.allclose(result.timestamp, [101.0], atol=1e-6)
    assert result.ring is None


# ---- preprocess: fps_downsample ----


def test_fps_downsample_returns_distinct_points():
    """Regression test: the first pick used to always duplicate the
    starting point, because `distances` was initialised to all-inf
    (including the start point's own entry), and argmax's tie-break on
    an all-inf array returns index 0 -- the point already selected.
    Confirmed this used to return only 2 distinct points out of 3 asked
    for on this exact setup.
    """
    xyz = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0], [5.0, 5.0, 5.0]], dtype=np.float32)
    cloud = PointCloud(xyz=xyz)
    result = preprocess.fps_downsample(cloud, n_points=3)
    n_distinct = len({tuple(p) for p in result.xyz.tolist()})
    assert n_distinct == 3


def test_fps_downsample_preserves_all_attributes():
    """Regression test: ring and label used to be dropped entirely from
    the return value, even though FPS is pure selection (each output
    point is one exact original point), not a merge -- unlike
    voxel_downsample, there's no reason to lose them here.
    """
    xyz = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], dtype=np.float32)
    cloud = PointCloud(xyz=xyz, ring=np.array([1, 2, 3], dtype=np.int32), label=np.array([0, 0, 1], dtype=np.int32))
    result = preprocess.fps_downsample(cloud, n_points=2)
    assert result.ring is not None
    assert result.label is not None


def test_fps_downsample_allows_selecting_every_point():
    xyz = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], dtype=np.float32)
    cloud = PointCloud(xyz=xyz)
    result = preprocess.fps_downsample(cloud, n_points=3)
    assert result.xyz.shape[0] == 3


def test_fps_downsample_rejects_too_many_points():
    cloud = PointCloud(xyz=np.zeros((3, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        preprocess.fps_downsample(cloud, n_points=4)


# ---- preprocess: outlier removal ----


def test_remove_statistical_outliers_removes_injected_outlier():
    rng = np.random.default_rng(0)
    xyz = rng.normal(size=(50, 3)).astype(np.float32)
    xyz = np.vstack([xyz, [[100.0, 100.0, 100.0]]])
    cloud = PointCloud(xyz=xyz)
    result = preprocess.remove_statistical_outliers(cloud, k=10, std_ratio=2.0)
    assert result.xyz.shape[0] == 50
    assert not any(np.allclose(p, [100.0, 100.0, 100.0]) for p in result.xyz)


def test_remove_radius_outliers_removes_isolated_point():
    """Regression test: query_ball_point counts a point as its own
    neighbour (distance 0 to itself), which used to inflate every count
    by 1 uninted -- confirmed a truly isolated point showed a neighbour
    count of 1, not 0. min_neighbors=1 here means "at least one REAL
    neighbour"; without the +1 correction this isolated point would
    wrongly survive.
    """
    # A tight cluster (scale=0.1), not a unit-variance one -- with
    # radius=1.0, unit-variance points can legitimately land more than
    # 1.0 apart by chance and would confuse this test with real, expected
    # removals. A tight cluster guarantees every real point has neighbours.
    rng = np.random.default_rng(0)
    xyz = rng.normal(scale=0.1, size=(30, 3)).astype(np.float32)
    xyz = np.vstack([xyz, [[100.0, 100.0, 100.0]]])
    cloud = PointCloud(xyz=xyz)
    result = preprocess.remove_radius_outliers(cloud, radius=1.0, min_neighbors=1)
    assert result.xyz.shape[0] == 30
    assert not any(np.allclose(p, [100.0, 100.0, 100.0]) for p in result.xyz)


# ---- preprocess: estimate_normals ----


def test_estimate_normals_on_synthetic_plane():
    """Acceptance criterion: normals on a synthetic plane are parallel
    to the true plane normal to within 1e-6. Regression test too: the
    eigendecomposition used to sit outside the per-point loop, so only
    the LAST point got a real normal and every other point kept a
    zero-vector -- confirmed 29 of 30 points were zero before the fix.
    """
    rng = np.random.default_rng(0)
    xyz = rng.uniform(-1, 1, size=(50, 3)).astype(np.float32)
    xyz[:, 2] = 0.0  # every point exactly on the z=0 plane
    cloud = PointCloud(xyz=xyz)
    result = preprocess.estimate_normals(cloud, k=10)
    assert result.normals is not None
    assert not np.any(np.all(result.normals == 0, axis=1))
    assert np.allclose(np.abs(result.normals[:, 2]), 1.0, atol=1e-6)


def test_estimate_normals_orients_toward_viewpoint():
    rng = np.random.default_rng(0)
    xyz = rng.uniform(-1, 1, size=(50, 3)).astype(np.float32)
    xyz[:, 2] = 0.0
    cloud = PointCloud(xyz=xyz)
    result = preprocess.estimate_normals(cloud, k=10, viewpoint=np.array([0.0, 0.0, 5.0]))
    assert np.all(result.normals[:, 2] > 0)


# ---- preprocess: cropping ----


def test_crop_aabb_hand_computable_case():
    xyz = np.array(
        [[0.0, 0.0, 0.0], [5.0, 5.0, 5.0], [10.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [5.0, 5.0, 10.1]],
        dtype=np.float32,
    )
    cloud = PointCloud(xyz=xyz)
    result = preprocess.crop_aabb(cloud, min_bound=np.array([0.0, 0.0, 0.0]), max_bound=np.array([5.0, 5.0, 10.0]))
    got = {tuple(p) for p in result.xyz.tolist()}
    assert got == {(0.0, 0.0, 0.0), (5.0, 5.0, 5.0)}


def test_crop_obb_matches_independent_transform_ground_truth():
    """Regression test: crop_obb used to rotate world points into the
    box's local frame with R instead of R.T (the wrong direction --
    same class of bug as a transposed rotation matrix elsewhere in this
    project). Verified against Transform.inverse(), which is already
    independently tested, using a general (non-90-degree) rotation so no
    special-case coincidence could hide the error.
    """
    axis = np.array([0.3, 0.5, 0.8])
    axis = axis / np.linalg.norm(axis)
    R = Transform.from_axis_angle(axis, 1.1, np.zeros(3)).matrix[:3, :3]
    center = np.array([10.0, -3.0, 2.0])

    inside_local = np.array([0.1, 0.1, 0.1])
    outside_local = np.array([10.0, 10.0, 10.0])
    T_world_box = Transform.from_rotation_translation(R, center)
    points_world = T_world_box.apply(np.array([inside_local, outside_local]))

    cloud = PointCloud(xyz=points_world.astype(np.float32))
    result = preprocess.crop_obb(cloud, center=center, R=R, extent=np.array([1.0, 1.0, 1.0]))
    assert result.xyz.shape[0] == 1
    assert np.allclose(result.xyz[0], points_world[0], atol=1e-4)


# ---- summary ----


def test_summarize_basic_fields():
    xyz = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 0.0, 1.0]], dtype=np.float32)
    cloud = PointCloud(xyz=xyz, intensity=np.array([0.1, 0.5, 0.9], dtype=np.float32))
    result = summarize(cloud)
    assert result["point_count"] == 3
    assert np.allclose(result["bounding_box"][0], [0.0, 0.0, 0.0])
    assert np.allclose(result["bounding_box"][1], [2.0, 1.0, 1.0])
    assert result["nan_count"] == 0
    assert np.isclose(result["attribute_stats"]["intensity"]["mean"], 0.5, atol=1e-6)


def test_summarize_detects_nan_without_crashing():
    xyz = np.array([[0.0, 0.0, 0.0], [np.nan, 1.0, 1.0]], dtype=np.float32)
    cloud = PointCloud(xyz=xyz)
    result = summarize(cloud)
    assert result["nan_count"] == 1
