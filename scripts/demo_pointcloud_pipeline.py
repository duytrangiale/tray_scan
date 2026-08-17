"""L1.2 demonstration: the pcio pipeline on two genuinely different real
point clouds, back to back.

1. A USGS 3DEP tile over the Black Mesa coal mine, Arizona -- an aerial
   LiDAR octree (EPT) node from the public AWS dataset. Sparse, huge
   footprint, real mining terrain relief.
2. A MAN TruckScenes automotive LiDAR sweep (already used in L1.1's demo)
   -- dense, compact, truck-scale.

Both run through the same pipeline: chunked/streamed load with voxel
downsampling, crop to a region of interest, statistical outlier removal,
normal estimation, save to .npz. The point is seeing how differently the
two behave, not that the numbers match.

Run: python scripts/demo_pointcloud_pipeline.py
"""

import resource
from pathlib import Path

import numpy as np

from trayscan.pcio import io, preprocess
from trayscan.pcio.pointcloud import PointCloud
from trayscan.pcio.summary import summarize

REPO_ROOT = Path(__file__).resolve().parent.parent
COAL_MINE_LAZ = REPO_ROOT / "data" / "external" / "usgs_3dep" / "black_mesa_coal_mine_2012.laz"
TRUCKSCENES_PCD = (
    REPO_ROOT / "data" / "external" / "truckscenes" / "man-truckscenes"
    / "samples" / "LIDAR_TOP_FRONT" / "LIDAR_TOP_FRONT_1692868171700983.pcd"
)
OUTPUT_DIR = REPO_ROOT / "reports"


def peak_rss_mb() -> float:
    """Peak resident memory (physical RAM actually touched) so far, in MB.

    Not virtual memory (VmSize) -- open3d alone reserves ~24 GB of
    virtual address space on import (its CUDA runtime initialising),
    which makes VmSize meaningless as a "how much memory did this
    actually use" signal in this environment. RSS is what matters.
    """
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def merge_chunks(chunks: list[PointCloud]) -> PointCloud:
    """Concatenate a list of PointCloud chunks into one. iter_chunks_laz
    deliberately leaves merging to the caller -- its own job is just
    streaming and downsampling one chunk at a time without ever holding
    more than one raw chunk in memory.
    """
    def concat(attr: str) -> np.ndarray | None:
        values = [getattr(c, attr) for c in chunks]
        if any(v is None for v in values):
            return None
        return np.concatenate(values, axis=0)

    return PointCloud(
        xyz=np.concatenate([c.xyz for c in chunks], axis=0),
        intensity=concat("intensity"),
        timestamp=concat("timestamp"),
    )


def run_pipeline(cloud: PointCloud, *, voxel_size: float, crop_half_extent: float, label: str) -> PointCloud:
    print(f"  [{label}] loaded: {cloud.xyz.shape[0]} points")

    cloud = preprocess.voxel_downsample(cloud, voxel_size=voxel_size)
    print(f"  [{label}] after voxel_downsample (voxel={voxel_size}): {cloud.xyz.shape[0]} points")

    # float64 cast is load-bearing here, not just tidiness: xyz.mean(axis=0)
    # on the raw float32 array can land *outside* the data's own true
    # min/max range when coordinates are large (confirmed directly: ~9.6 km
    # off, for this coal mine tile's ~12.3 million-magnitude projected
    # coordinates). At that magnitude float32 has so little precision left
    # that a 2D full-array reduction and a single-column reduction of the
    # exact same data can disagree by kilometres. Casting up before
    # averaging keeps the (still float32-rounded, ~1.5 m per point, fine
    # at a 15 m voxel size) coordinates from being summed with float32
    # accumulation, which is the part that actually breaks catastrophically.
    center = cloud.xyz.astype(np.float64).mean(axis=0)
    cloud = preprocess.crop_aabb(
        cloud,
        min_bound=center - crop_half_extent,
        max_bound=center + crop_half_extent,
    )
    print(f"  [{label}] after crop_aabb (+/-{crop_half_extent} around centroid): {cloud.xyz.shape[0]} points")

    cloud = preprocess.remove_statistical_outliers(cloud, k=min(10, max(4, cloud.xyz.shape[0] - 1)))
    print(f"  [{label}] after remove_statistical_outliers: {cloud.xyz.shape[0]} points")

    cloud = preprocess.estimate_normals(cloud, k=min(10, max(4, cloud.xyz.shape[0] - 1)))
    print(f"  [{label}] normals estimated: {cloud.normals is not None}")

    return cloud


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 1. USGS 3DEP coal mine tile ----
    print("=== USGS 3DEP: Black Mesa coal mine (Arizona) ===")
    rss_before = peak_rss_mb()

    # This specific file is one EPT octree node (depth 2), not the full
    # survey -- the full dataset is 1.38 billion points across the whole
    # region. Even this single small node averages ~31 m between points
    # (it's a coarse visualization-tier sample, not a full-resolution
    # ground survey), which is why the voxel size below is metres, not
    # the guide's suggested 10 cm -- 10 cm voxels would be a no-op on
    # data this sparse. Worth knowing when comparing to the TruckScenes
    # numbers below: "aerial LiDAR" here specifically means "one coarse
    # EPT node," not "dense raw survey data."
    chunks = list(io.iter_chunks_laz(COAL_MINE_LAZ, voxel_size=15.0, points_per_chunk=20_000))
    coal_mine = merge_chunks(chunks)
    coal_mine = run_pipeline(coal_mine, voxel_size=15.0, crop_half_extent=1000.0, label="coal mine")

    rss_after = peak_rss_mb()
    print(f"  [coal mine] peak RSS growth during pipeline: {rss_after - rss_before:.1f} MB")

    coal_mine_summary = summarize(coal_mine)
    print("  [coal mine] summary:", {k: v for k, v in coal_mine_summary.items() if k != "attribute_stats"})

    coal_mine_out = OUTPUT_DIR / "p1_2_coal_mine_processed.npz"
    io.save(coal_mine, coal_mine_out)
    print(f"  [coal mine] saved: {coal_mine_out}")

    # ---- 2. MAN TruckScenes LiDAR sweep ----
    print()
    print("=== MAN TruckScenes: LIDAR_TOP_FRONT sweep ===")
    rss_before = peak_rss_mb()

    truck_cloud = io.load(TRUCKSCENES_PCD)
    truck_cloud = run_pipeline(truck_cloud, voxel_size=0.1, crop_half_extent=15.0, label="truck sweep")

    rss_after = peak_rss_mb()
    print(f"  [truck sweep] peak RSS growth during pipeline: {rss_after - rss_before:.1f} MB")

    truck_summary = summarize(truck_cloud)
    print("  [truck sweep] summary:", {k: v for k, v in truck_summary.items() if k != "attribute_stats"})

    truck_out = OUTPUT_DIR / "p1_2_truckscenes_processed.npz"
    io.save(truck_cloud, truck_out)
    print(f"  [truck sweep] saved: {truck_out}")

    # ---- 3. The actual point of the exercise: how differently they behave ----
    print()
    print("=== Comparison ===")
    print(f"  point density (points / bounding-box volume):")
    print(f"    coal mine:   {coal_mine_summary['density']:.6f} points/m^3")
    print(f"    truck sweep: {truck_summary['density']:.6f} points/m^3")
    print(f"  bounding box extent (m):")
    coal_extent = coal_mine_summary["bounding_box"][1] - coal_mine_summary["bounding_box"][0]
    truck_extent = truck_summary["bounding_box"][1] - truck_summary["bounding_box"][0]
    print(f"    coal mine:   {coal_extent}")
    print(f"    truck sweep: {truck_extent}")


if __name__ == "__main__":
    main()
