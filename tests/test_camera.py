"""Tests for trayscan.geom.camera.PinholeCamera.

Uses a realistic-ish intrinsic matrix and Brown-Conrady distortion
coefficients throughout, since several bugs in this class only showed up
with real distortion values and points away from the image centre.
"""

import cv2
import numpy as np
import pytest

from trayscan.geom.camera import PinholeCamera

K = np.array([[800.0, 0.0, 640.0], [0.0, 800.0, 360.0], [0.0, 0.0, 1.0]])
DIST = np.array([-0.18, 0.05, 0.001, -0.0005, 0.0])
IMAGE_SIZE = (1280, 720)


def make_camera(dist=None) -> PinholeCamera:
    return PinholeCamera(K, DIST if dist is None else dist, IMAGE_SIZE)


# ---- constructor validation ----


def test_constructor_rejects_bad_K_shape():
    with pytest.raises(ValueError):
        PinholeCamera(np.eye(4), DIST, IMAGE_SIZE)


def test_constructor_rejects_bad_dist_shape():
    with pytest.raises(ValueError):
        PinholeCamera(K, np.zeros(3), IMAGE_SIZE)


def test_constructor_rejects_bad_image_size():
    with pytest.raises(ValueError):
        PinholeCamera(K, DIST, (1280,))


# ---- project() ----


def test_principal_axis_projects_to_principal_point():
    """A point on the optical axis, (0, 0, Z), must land at exactly
    (cx, cy) for any Z > 0 -- the acceptance-criterion test. True even
    with distortion: every term in the distortion formula has a factor
    of x or y, both zero here, so distort(0, 0) = (0, 0) always.
    """
    cam = make_camera()
    for z in [1.0, 5.0, 50.0]:
        pixels, valid = cam.project(np.array([[0.0, 0.0, z]]))
        assert valid[0]
        assert np.allclose(pixels[0], [K[0, 2], K[1, 2]], atol=1e-9)


def test_points_behind_camera_are_invalid():
    cam = make_camera()
    points = np.array([[0.1, 0.1, -1.0], [0.1, 0.1, 0.0], [0.1, 0.1, 5.0]])
    _, valid = cam.project(points)
    assert list(valid) == [False, False, True]


def test_points_outside_image_bounds_are_invalid():
    cam = make_camera()
    # A point far off to the side of the optical axis at close range
    # projects way outside the 1280x720 image.
    points = np.array([[100.0, 100.0, 1.0], [0.1, 0.1, 5.0]])
    _, valid = cam.project(points)
    assert list(valid) == [False, True]


def test_zero_distortion_reduces_to_ideal_pinhole():
    """A hand-computable sanity case: with no distortion, project() is
    just the bare pinhole formula u = fx*(X/Z) + cx, v = fy*(Y/Z) + cy.
    """
    cam = make_camera(dist=np.zeros(5))
    point = np.array([[0.5, -0.25, 2.0]])
    pixels, valid = cam.project(point)
    expected_u = 800.0 * (0.5 / 2.0) + 640.0
    expected_v = 800.0 * (-0.25 / 2.0) + 360.0
    assert valid[0]
    assert np.allclose(pixels[0], [expected_u, expected_v], atol=1e-9)


def test_matches_cv2_projectPoints():
    """Regression check against the reference implementation. Zero
    rotation/translation since points are already given in the camera
    frame, matching this class's own convention.
    """
    cam = make_camera()
    rng = np.random.default_rng(0)
    points = rng.uniform(-1.0, 1.0, size=(20, 3))
    points[:, 2] = rng.uniform(2.0, 10.0, size=20)

    pixels, _ = cam.project(points)
    cv_pixels, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), K, DIST)
    assert np.allclose(pixels, cv_pixels.reshape(-1, 2), atol=1e-6)


# ---- unproject() / undistort_points() ----


def test_project_unproject_roundtrip():
    cam = make_camera()
    rng = np.random.default_rng(1)
    points = rng.uniform(-1.0, 1.0, size=(30, 3))
    points[:, 2] = rng.uniform(2.0, 10.0, size=30)

    pixels, valid = cam.project(points)
    recovered = cam.unproject(pixels, points[:, 2])
    assert np.allclose(recovered[valid], points[valid], atol=1e-6)


def test_project_unproject_roundtrip_near_image_corner():
    """Regression test for the exact bug found while reviewing this
    class: a point with a large normalized radius (near the image edge,
    where distortion is strongest) used to round-trip with a 0.43 mm
    error because undistort_points() stopped after a fixed 5 iterations
    regardless of whether it had actually converged. This specific point
    was the one that exposed it.
    """
    cam = make_camera()
    point = np.array([[-1.42198524, -0.79118526, 1.6074692]])
    pixels, valid = cam.project(point)
    assert valid[0]
    recovered = cam.unproject(pixels, point[:, 2])
    assert np.allclose(recovered, point, atol=1e-6)


def test_distortion_roundtrip():
    """Distort then undistort recovers the original (ideal, undistorted)
    pixel to within 0.1 px -- the acceptance criterion, tested directly
    on undistort_points() rather than through the full project/unproject
    pipeline.
    """
    cam = make_camera()
    x, y = 0.4, -0.3  # normalized ideal coordinates, away from centre

    ideal_pixel = np.array([[K[0, 0] * x + K[0, 2], K[1, 1] * y + K[1, 2]]])
    x_dist, y_dist = cam._distort(np.array([x]), np.array([y]))
    distorted_pixel = np.array([[K[0, 0] * x_dist[0] + K[0, 2], K[1, 1] * y_dist[0] + K[1, 2]]])

    recovered = cam.undistort_points(distorted_pixel)
    assert np.allclose(recovered, ideal_pixel, atol=0.1)


# ---- undistort_image() ----


def test_undistort_image_is_noop_with_zero_distortion():
    cam = make_camera(dist=np.zeros(5))
    rng = np.random.default_rng(2)
    image = rng.integers(0, 255, size=(IMAGE_SIZE[1], IMAGE_SIZE[0], 3), dtype=np.uint8)
    undistorted = cam.undistort_image(image)
    assert np.array_equal(undistorted, image)


def test_undistort_image_keeps_self_K_valid():
    """The behaviour the K-consistency fix is actually for: draw a marker
    at a point's DISTORTED projection (what project() gives you, i.e.
    where it really appears in a real-lens image), undistort the image,
    and check the marker has moved to that point's IDEAL projection
    (zero-distortion, same K) -- because self.K describes the geometry
    of the undistorted image, not the original one.
    """
    cam = make_camera()
    ideal_cam = make_camera(dist=np.zeros(5))
    point = np.array([[0.3, 0.4, 3.0]])

    distorted_pixel, _ = cam.project(point)
    ideal_pixel, _ = ideal_cam.project(point)

    image = np.zeros((IMAGE_SIZE[1], IMAGE_SIZE[0]), dtype=np.uint8)
    cv2.circle(image, tuple(np.round(distorted_pixel[0]).astype(int)), radius=3, color=255, thickness=-1)

    undistorted = cam.undistort_image(image)
    ys, xs = np.nonzero(undistorted > 127)
    marker_centroid = np.array([xs.mean(), ys.mean()])

    assert np.allclose(marker_centroid, ideal_pixel[0], atol=2.0)
