"""Point cloud preprocessing: downsampling, outlier removal, normals,
cropping. Every function takes and returns a PointCloud (or a plain
(N,3) array where a function is really about geometry, not the full
attribute set -- decide which fits each function and be consistent).
"""

import numpy as np

from .pointcloud import PointCloud

from scipy.spatial import cKDTree


def _mean_per_voxel(values: np.ndarray, inverse_indices: np.ndarray, counts: np.ndarray, n_voxels: int) -> np.ndarray:
    """Average a per-point scalar field (e.g. intensity, timestamp) into
    one value per voxel, using the same grouping voxel_downsample already
    computed for xyz.
    """
    sums = np.zeros(n_voxels)
    np.add.at(sums, inverse_indices, values)
    return sums / counts


def voxel_downsample(cloud: PointCloud, voxel_size: float) -> PointCloud:
    """Replace all points inside each voxel_size cube with their centroid.

    This is the one to hand-verify on a case you can compute yourself
    before trusting it on real data (see the acceptance criteria).
    """
    # Step 1: for every point, compute which voxel (grid cell) it falls
    #   into: np.floor(xyz / voxel_size).astype(int) gives you an
    #   integer (i, j, k) coordinate per point -- points with the same
    #   (i, j, k) are in the same cube.
    voxel_indices = np.floor(cloud.xyz / voxel_size).astype(int)

    # Step 2: group points by that integer coordinate. np.unique with
    #   axis=0 and return_inverse=True on the array of (i,j,k) triples
    #   is one clean way to get, for every point, which group it belongs
    #   to, and the list of distinct groups.
    unique_voxels, inverse_indices = np.unique(voxel_indices, axis=0, return_inverse=True)

    # np.add.at scatter-adds into sum_coords in place (it returns None,
    # not a new array -- assigning its result is the bug this used to
    # have). Sorting points by voxel first doesn't speed this up --
    # add.at costs the same regardless of input order -- so it's left
    # out; a genuinely faster version would sort and use np.split (or a
    # cumulative-sum-at-group-boundaries trick) instead of add.at
    # entirely, if this ever shows up as a real bottleneck.
    sum_coords = np.zeros((unique_voxels.shape[0], 3))
    np.add.at(sum_coords, inverse_indices, cloud.xyz)
    counts = np.bincount(inverse_indices)
    downsampled_points = sum_coords / counts[:, np.newaxis]

    # Step 4, decided: intensity and timestamp are continuous quantities,
    # so they're averaged per voxel the same way xyz is -- a mean
    # intensity/capture-time for the merged points is physically
    # meaningful. ring and label are categorical IDs, not quantities --
    # averaging beam-ID 3 and beam-ID 7 gives "5", which isn't a real
    # beam and means nothing, so there's no principled value to assign a
    # merged point. They're dropped (None) rather than averaged.
    n_voxels = unique_voxels.shape[0]
    intensity = _mean_per_voxel(cloud.intensity, inverse_indices, counts, n_voxels) if cloud.intensity is not None else None
    timestamp = _mean_per_voxel(cloud.timestamp, inverse_indices, counts, n_voxels) if cloud.timestamp is not None else None

    return PointCloud(xyz=downsampled_points, intensity=intensity, timestamp=timestamp)


def fps_downsample(cloud: PointCloud, n_points: int) -> PointCloud:
    """Farthest point sampling: pick n_points spread evenly over the
    cloud's shape, not just a random subset.
    """
    if n_points > len(cloud.xyz):
            raise ValueError(f"Requested {n_points} points, but cloud only has {len(cloud.xyz)} points.")
    
    # Step 1: pick a starting point (index 0 is fine, or random -- note
    #   in a comment which you chose and that it's an arbitrary choice).
    selected_indices = [0]

    # Step 2: maintain an array of "distance to the nearest point picked
    #   so far," one entry per point in the cloud, initialised to
    #   infinity, updated every time you pick a new point (each point's
    #   distance shrinks to min(current distance, distance to the point
    #   you just picked) -- this running-minimum trick is what keeps
    #   this from being an O(n_points * N^2) algorithm).
    distances = np.linalg.norm(cloud.xyz - cloud.xyz[0], axis=1)   

    # Step 3: repeat n_points times: pick whichever remaining point has
    #   the LARGEST "distance to nearest already-picked point" (that's
    #   the "farthest" in farthest point sampling), add it to your
    #   selection, then update the running distances from step 2.
    for _ in range(n_points - 1):
        # Find the point with the largest minimum distance
        furthest_idx = np.argmax(distances)
        selected_indices.append(furthest_idx)

        # Update distances to the newly selected point
        new_distances = np.linalg.norm(cloud.xyz - cloud.xyz[furthest_idx], axis=1)
        distances = np.minimum(distances, new_distances)

    return PointCloud(xyz=cloud.xyz[selected_indices],
                      intensity=cloud.intensity[selected_indices] if cloud.intensity is not None else None,
                      timestamp=cloud.timestamp[selected_indices] if cloud.timestamp is not None else None,
                      ring=cloud.ring[selected_indices] if cloud.ring is not None else None,
                      label=cloud.label[selected_indices] if cloud.label is not None else None,
                      normals=cloud.normals[selected_indices] if cloud.normals is not None else None)


def remove_statistical_outliers(cloud: PointCloud, k: int = 20, std_ratio: float = 2.0) -> PointCloud:
    """Flag a point as an outlier if its average distance to its k
    nearest neighbours is more than std_ratio standard deviations above
    the mean of that quantity across the whole cloud.
    """
    # Step 1: build a KD-tree over cloud.xyz (Open3D's KDTreeFlann, or
    #   scipy.spatial.cKDTree -- either is a legitimate choice here,
    #   this is exactly the kind of thing you use a library for, not
    #   reimplement).
    kd_tree = cKDTree(cloud.xyz)

    # Step 2: query every point at once instead of looping in Python --
    #   cKDTree.query accepts the whole (N,3) array directly and returns
    #   (N, k+1) distances/indices in one vectorized call, which is far
    #   faster than N individual single-point queries.
    distances, _ = kd_tree.query(cloud.xyz, k=k + 1)
    avg_distances = distances[:, 1:].mean(axis=1)  # exclude column 0: the point itself, distance 0

    # Step 3: compute the mean and standard deviation of that
    #   per-point average-distance value, across every point in the
    #   cloud.
    mean_avg_distance = np.mean(avg_distances)
    std_avg_distance = np.std(avg_distances)

    # Step 4: keep only the points whose average-distance is within
    #   mean + std_ratio * std -- this is the z-score threshold from
    #   Part 5 above, applied here rather than just described.
    threshold = mean_avg_distance + std_ratio * std_avg_distance
    keep = avg_distances <= threshold

    return PointCloud(xyz=cloud.xyz[keep],
                      intensity=cloud.intensity[keep] if cloud.intensity is not None else None,
                      timestamp=cloud.timestamp[keep] if cloud.timestamp is not None else None,
                      ring=cloud.ring[keep] if cloud.ring is not None else None,
                      label=cloud.label[keep] if cloud.label is not None else None,
                      normals=cloud.normals[keep] if cloud.normals is not None else None)


def remove_radius_outliers(cloud: PointCloud, radius: float, min_neighbors: int) -> PointCloud:
    # Step 1: build a KD-tree, same as above.
    kd_tree = cKDTree(cloud.xyz)

    # Step 2: for every point, count how many other points fall within
    #   `radius` of it (a radius query, not a k-nearest query).
    neighbour_counts = kd_tree.query_ball_point(cloud.xyz, radius, return_length=True)

    # Step 3: keep only points whose neighbour count is >= min_neighbors.
    keep = neighbour_counts >= min_neighbors + 1  # +1 to include the point itself

    return PointCloud(xyz=cloud.xyz[keep],
                      intensity=cloud.intensity[keep] if cloud.intensity is not None else None,
                      timestamp=cloud.timestamp[keep] if cloud.timestamp is not None else None,
                      ring=cloud.ring[keep] if cloud.ring is not None else None,
                      label=cloud.label[keep] if cloud.label is not None else None,
                      normals=cloud.normals[keep] if cloud.normals is not None else None)


def estimate_normals(cloud: PointCloud, k: int = 20, viewpoint: np.ndarray | None = None) -> PointCloud:
    """Attach a (N,3) unit-normal to every point via local PCA."""
    # Step 1: build a KD-tree over cloud.xyz.
    kd_tree = cKDTree(cloud.xyz)

    # Step 2: for every point, gather its k nearest neighbours and
    #   compute their covariance matrix (np.cov, remembering it expects
    #   variables-as-rows by default -- check the `rowvar` argument
    #   against how your neighbourhood array is shaped, this is an easy
    #   place to silently transpose something).
    normals = np.zeros_like(cloud.xyz)
    for i, point in enumerate(cloud.xyz):
        distances, indices = kd_tree.query(point, k=k + 1)  # +1 to include the point itself
        neighbors = cloud.xyz[indices[1:]]  # exclude the point itself
        covariance_matrix = np.cov(neighbors.T)  # transpose to get variables-as-rows

    # Step 3: eigen-decompose that covariance matrix (np.linalg.eigh --
    #   use eigh not eig, since the covariance matrix is symmetric, and
    #   eigh both exploits that and guarantees real-valued, sorted
    #   output). The eigenvector belonging to the SMALLEST eigenvalue is
    #   your normal direction, per Part 6 above.
        eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
        normals[i] = eigenvectors[:, np.argmin(eigenvalues)]

    # Step 4: resolve the sign ambiguity -- if a viewpoint was given,
    #   flip the normal so it points toward the viewpoint (check the
    #   dot product between the normal and (viewpoint - point); flip if
    #   negative).
    if viewpoint is not None:
        to_viewpoint = viewpoint - cloud.xyz
        dot_products = np.einsum('ij,ij->i', normals, to_viewpoint)
        normals[dot_products < 0] *= -1

    return PointCloud(xyz=cloud.xyz, normals=normals)


def crop_aabb(cloud: PointCloud, min_bound: np.ndarray, max_bound: np.ndarray) -> PointCloud:
    """Keep only points inside an axis-aligned box."""
    # A boolean mask built from four comparisons (>=min and <=max, per
    # axis, all ANDed together) is the whole function. Genuinely this
    # simple -- don't overthink it.
    mask = np.all((cloud.xyz >= min_bound) & (cloud.xyz <= max_bound), axis=1)
    return PointCloud(xyz=cloud.xyz[mask],
                      intensity=cloud.intensity[mask] if cloud.intensity is not None else None,
                      timestamp=cloud.timestamp[mask] if cloud.timestamp is not None else None,
                      ring=cloud.ring[mask] if cloud.ring is not None else None,
                      label=cloud.label[mask] if cloud.label is not None else None,
                      normals=cloud.normals[mask] if cloud.normals is not None else None)


def crop_obb(cloud: PointCloud, center: np.ndarray, R: np.ndarray, extent: np.ndarray) -> PointCloud:
    """Keep only points inside an oriented (rotated) box."""
    # Step 1: transform every point into the box's own local frame:
    #   subtract the center, then rotate by R.T (this is exactly
    #   Transform.inverse()'s logic applied to a set of points -- you
    #   could even build a Transform from (R, center) and call
    #   .inverse().apply(points) here instead of writing the algebra
    #   out again).
    # Step 2: in that local frame the box is just an axis-aligned box
    #   centered at the origin -- reuse the same logic as crop_aabb with
    #   min_bound = -extent/2, max_bound = +extent/2.
    local_points = (cloud.xyz - center) @ R
    min_bound = -extent / 2
    max_bound = extent / 2
    mask = np.all((local_points >= min_bound) & (local_points <= max_bound), axis=1)
    return PointCloud(xyz=cloud.xyz[mask],
                      intensity=cloud.intensity[mask] if cloud.intensity is not None else None,
                      timestamp=cloud.timestamp[mask] if cloud.timestamp is not None else None,
                      ring=cloud.ring[mask] if cloud.ring is not None else None,
                      label=cloud.label[mask] if cloud.label is not None else None,
                      normals=cloud.normals[mask] if cloud.normals is not None else None)
