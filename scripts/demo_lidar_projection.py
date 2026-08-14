"""L1.1 demonstration: project a real LiDAR sweep onto a camera image.

Loads one MAN TruckScenes mini sample and uses this project's own
Transform / PinholeCamera / TransformTree -- built from the dataset's
calibration -- to overlay the LiDAR point cloud on the camera image,
coloured by depth. The truckscenes-devkit is used only for reading the
dataset's files and calibration tables; every geometric computation
(frame composition, projection, distortion) is this project's own code.

If the projected points land on the truck/road/objects in the image, the
geometry is right. If they are offset or mirrored, see
docs/notes/L1.1-transforms-and-camera-model.md's debugging checklist.

Run: python scripts/demo_lidar_projection.py
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from truckscenes import TruckScenes
from truckscenes.utils.data_classes import LidarPointCloud

from trayscan.geom.camera import PinholeCamera
from trayscan.geom.frames import TransformTree
from trayscan.geom.transform import Transform

DATAROOT = Path(__file__).resolve().parent.parent / "data" / "external" / "truckscenes" / "man-truckscenes"
LIDAR_CHANNEL = "LIDAR_TOP_FRONT"
CAMERA_CHANNEL = "CAMERA_LEFT_FRONT"
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "reports" / "figures" / "p1_lidar_projection.png"


def ego_from_calibrated_sensor(trucksc: TruckScenes, calibrated_sensor_token: str) -> Transform:
    """T_ego_sensor from a calibrated_sensor record.

    TruckScenes stores this the same way nuScenes does: translation in
    metres, rotation as a quaternion in (w, x, y, z) order -- matching
    this project's own Transform.from_quaternion convention exactly, so
    no reordering is needed.
    """
    record = trucksc.get("calibrated_sensor", calibrated_sensor_token)
    q = np.array(record["rotation"])
    t = np.array(record["translation"])
    return Transform.from_quaternion(q, t)


def main() -> None:
    trucksc = TruckScenes(version="v1.2-mini", dataroot=str(DATAROOT), verbose=True)

    scene = trucksc.scene[0]
    sample = trucksc.get("sample", scene["first_sample_token"])
    print(f"Scene: {scene['name']}")

    lidar_sd = trucksc.get("sample_data", sample["data"][LIDAR_CHANNEL])
    cam_sd = trucksc.get("sample_data", sample["data"][CAMERA_CHANNEL])

    # --- Build this project's own geometry from the dataset's calibration ---
    # Both sensors are calibrated relative to the ego/body frame, not
    # directly to each other -- exactly the situation TransformTree is
    # for: register both known edges, resolve the one that's needed.
    tree = TransformTree()
    tree.add_edge("ego", "lidar", ego_from_calibrated_sensor(trucksc, lidar_sd["calibrated_sensor_token"]))
    tree.add_edge("ego", "cam", ego_from_calibrated_sensor(trucksc, cam_sd["calibrated_sensor_token"]))
    T_cam_lidar = tree.resolve("cam", "lidar")

    cam_calib = trucksc.get("calibrated_sensor", cam_sd["calibrated_sensor_token"])
    K = np.array(cam_calib["camera_intrinsic"])
    # TruckScenes camera images are already undistorted/rectified.
    dist = np.zeros(5)
    image_size = (cam_sd["width"], cam_sd["height"])
    camera = PinholeCamera(K, dist, image_size)

    # --- Load the actual sweep and image ---
    lidar_path = DATAROOT / lidar_sd["filename"]
    points_lidar = LidarPointCloud.from_file(str(lidar_path)).points[:3].T.astype(np.float64)

    image_path = DATAROOT / cam_sd["filename"]
    image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
    print(f"Loaded {points_lidar.shape[0]} LiDAR points and a {image.shape[1]}x{image.shape[0]} image")

    # --- The actual geometry: move points into the camera frame, project ---
    points_cam = T_cam_lidar.apply(points_lidar)
    pixels, valid = camera.project(points_cam)
    depth = points_cam[:, 2]
    print(f"{valid.sum()}/{len(valid)} points land inside the image and in front of the camera")

    # --- Overlay, coloured by depth ---
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.imshow(image)
    scatter = ax.scatter(
        pixels[valid, 0], pixels[valid, 1],
        c=depth[valid], cmap="turbo", s=3, alpha=0.7,
    )
    plt.colorbar(scatter, ax=ax, label="depth (m)")
    ax.set_title(f"{LIDAR_CHANNEL} -> {CAMERA_CHANNEL}: {scene['name']}")
    ax.axis("off")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
