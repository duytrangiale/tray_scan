from .pointcloud import PointCloud
import numpy as np

def summarize(cloud: PointCloud) -> dict:
    """Point count, bounding box, a density estimate, attribute ranges,
    and a NaN/inf count. You'll run this on every new file you load, so
    make the output readable at a glance, not just technically complete.
    """
    # Step 1: point count is just cloud.xyz.shape[0].
    point_count = cloud.xyz.shape[0]

    # Step 2: bounding box is cloud.xyz.min(axis=0) and .max(axis=0).
    min_bound = cloud.xyz.min(axis=0)
    max_bound = cloud.xyz.max(axis=0)

    # Step 3: density = point count / bounding box volume. Using the full
    #   3D volume rather than a 2D footprint on purpose: this project's
    #   clouds are heaps and stockpiles with real height variation, not
    #   flat ground-plane scans, so the z-extent is part of what "how
    #   dense is this cloud" should actually mean here.
    volume = np.prod(max_bound - min_bound)
    density = point_count / volume if volume > 0 else float('inf')

    # Step 4: for every non-None optional attribute (intensity, ring,
    #   timestamp, label), report its min/max/mean.
    attribute_stats = {}
    for attr_name, attr_values in [('intensity', cloud.intensity), ('ring', cloud.ring), 
                                   ('timestamp', cloud.timestamp), ('label', cloud.label), 
                                   ('normals', cloud.normals)]:
        if attr_values is not None:
            attribute_stats[attr_name] = {
                'min': np.nanmin(attr_values),
                'max': np.nanmax(attr_values),
                'mean': np.nanmean(attr_values)
            }

    # Step 5: count NaN and inf values in xyz (np.isnan, np.isinf) --
    #   real sensor files do contain these sometimes, and finding out
    #   from a summary function beats finding out from a mysterious
    #   crash three functions later.
    nan_count = np.sum(np.isnan(cloud.xyz))
    inf_count = np.sum(np.isinf(cloud.xyz))

    # Return the summary as a dictionary.
    return {
        'point_count': point_count,
        'bounding_box': (min_bound, max_bound),
        'density': density,
        'attribute_stats': attribute_stats,
        'nan_count': nan_count,
        'inf_count': inf_count
    }
