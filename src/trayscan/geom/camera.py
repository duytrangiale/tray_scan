"""Pinhole camera model with lens distortion.

Points passed to project() must already be in the camera's own frame.
Moving them there from another frame is a separate Transform step.

Units: pixels for image coordinates, metres for 3D points and depth.
"""

import numpy as np


class PinholeCamera:
    """K: (3,3) intrinsic matrix, [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
    dist: (5,) distortion coefficients, (k1, k2, p1, p2, k3) -- the
        Brown-Conrady / "plumb bob" model OpenCV uses.
    image_size: (width, height) in pixels.

    Deliberately no skew term is used anywhere in this class, even though
    a general 3x3 intrinsic matrix has a slot for it (K[0, 1]). This was
    checked against cv2.projectPoints directly with a large synthetic
    skew value: OpenCV's own reference implementation ignores it too, so
    matching that (rather than the more "complete" textbook formula) is
    the correct thing to match. Real sensors have orthogonal pixel grids,
    so skew is a vestigial slot in the classic camera-matrix formulation
    that OpenCV's own calibration pipeline doesn't populate in practice.
    """

    def __init__(self, K: np.ndarray, dist: np.ndarray, image_size: tuple[int, int]) -> None:
        if K.shape != (3, 3):
            raise ValueError(f"Expected a 3x3 intrinsic matrix, got shape {K.shape}")
        if dist.shape != (5,):
            raise ValueError(
                f"Expected 5 distortion coefficients (k1, k2, p1, p2, k3), got shape {dist.shape}"
            )
        if len(image_size) != 2:
            raise ValueError(f"Expected image_size=(width, height), got {image_size}")

        # float64, and copies rather than references, for the same reason
        # as Transform: composing/iterating this math repeatedly (the
        # undistort iteration below in particular) needs the precision,
        # and the arrays are tiny so there's no memory argument against it.
        self.K = np.array(K, dtype=np.float64)
        self.dist = np.array(dist, dtype=np.float64)
        self.image_size = (int(image_size[0]), int(image_size[1]))

    def _distort(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Apply the Brown-Conrady distortion model to normalized (pre-K)
        image coordinates. Shared by project() (forward direction) and
        undistort_points() (called repeatedly inside its inversion loop)
        so the two can't silently drift apart if one is ever edited.

        k1, k2, k3 are radial distortion terms (barrel/pincushion --
        symmetric around the optical axis, growing with r^2 = x^2 + y^2).
        p1, p2 are tangential terms (from the lens not being perfectly
        parallel to the image sensor).
        """
        k1, k2, p1, p2, k3 = self.dist
        r2 = x**2 + y**2
        radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        x_distorted = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x**2)
        y_distorted = y * radial + p1 * (r2 + 2 * y**2) + 2 * p2 * x * y
        return x_distorted, y_distorted

    def project(self, points_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """points_cam: (N,3), camera frame, metres.
        Returns (pixels: (N,2), valid: (N,) bool).
        valid=False for points behind the camera (Z <= 0) and for pixels
        landing outside [0, width) x [0, height).
        """
        if points_cam.ndim != 2 or points_cam.shape[1] != 3:
            raise ValueError(f"points_cam must be (N,3), got {points_cam.shape}")
        points_cam = np.asarray(points_cam, dtype=np.float64)

        # Perspective divide: (X, Y, Z) -> normalized image-plane
        # coordinates (x, y) = (X/Z, Y/Z). Points with Z <= 0 are behind
        # the camera and this division can produce inf/nan for them --
        # that's fine, they're marked invalid below rather than raising.
        # The inf/nan then propagates through _distort()'s arithmetic too
        # (squaring, multiplying), so the warning suppression has to cover
        # that call as well, not just the division itself.
        with np.errstate(divide="ignore", invalid="ignore"):
            x = points_cam[:, 0] / points_cam[:, 2]
            y = points_cam[:, 1] / points_cam[:, 2]
            x_distorted, y_distorted = self._distort(x, y)

        # s*[u, v, 1] = K @ [x'', y'', 1] with s folded away -- since the
        # third row of K is [0, 0, 1], this is just an affine map per axis.
        pixels = np.empty((points_cam.shape[0], 2), dtype=np.float64)
        pixels[:, 0] = self.K[0, 0] * x_distorted + self.K[0, 2]
        pixels[:, 1] = self.K[1, 1] * y_distorted + self.K[1, 2]

        valid = (
            (points_cam[:, 2] > 0)
            & (pixels[:, 0] >= 0) & (pixels[:, 0] < self.image_size[0])
            & (pixels[:, 1] >= 0) & (pixels[:, 1] < self.image_size[1])
        )
        return pixels, valid

    def unproject(self, pixels: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """pixels: (N,2). depth: (N,) Z values, metres, camera frame.
        Returns (N,3) points in the camera frame.
        """
        if pixels.ndim != 2 or pixels.shape[1] != 2:
            raise ValueError(f"pixels must be (N,2), got {pixels.shape}")
        if depth.ndim != 1 or depth.shape[0] != pixels.shape[0]:
            raise ValueError(f"depth must be (N,) matching pixels, got {depth.shape}")

        # Undo distortion first -- project()'s pixels are in distorted
        # (real-lens) coordinates, but the K^-1 step below assumes ideal
        # pinhole coordinates.
        undistorted_pixels = self.undistort_points(pixels)

        # Invert u = fx*x + cx  ->  x = (u - cx) / fx  (same for y, fy, cy).
        x = (undistorted_pixels[:, 0] - self.K[0, 2]) / self.K[0, 0]
        y = (undistorted_pixels[:, 1] - self.K[1, 2]) / self.K[1, 1]

        # Undo the perspective divide: multiplying the normalized ray
        # direction (x, y, 1) by the known depth Z recovers the 3D point.
        points_cam = np.empty((pixels.shape[0], 3), dtype=np.float64)
        points_cam[:, 0] = x * depth
        points_cam[:, 1] = y * depth
        points_cam[:, 2] = depth
        return points_cam

    def undistort_image(self, image: np.ndarray) -> np.ndarray:
        """image: (H,W,C) or (H,W). Returns an undistorted image of the
        same shape.

        Deliberately uses self.K as both the source AND the target camera
        matrix, rather than OpenCV's getOptimalNewCameraMatrix (which
        computes a *different* matrix to maximize retained field of
        view). Using a different output matrix without telling the
        caller means project()/unproject() -- which always assume
        self.K -- would silently describe the undistorted image
        incorrectly. Keeping self.K fixed costs some black border / lost
        pixels at the edges where the undistortion mapping falls outside
        the original image, but keeps the whole class internally
        consistent: self.K is *the* camera model, always.
        """
        import cv2

        return cv2.undistort(image, self.K, self.dist)

    def undistort_points(self, pixels: np.ndarray) -> np.ndarray:
        """pixels: (N,2). Returns undistorted pixels (N,2).

        The distortion model has no closed-form inverse, so this solves
        for it iteratively: starting from the distorted coordinates as a
        first guess, repeatedly distort the current guess, compare it to
        the real (target) distorted input, and nudge the guess by the
        difference. This converges for any real camera (mild-to-moderate
        distortion), but HOW MANY iterations that takes depends on how
        strong the distortion is at that specific point -- points near
        the image edges (larger normalized radius) need more iterations
        than points near the centre.

        This used to be a fixed 5 iterations, picked without checking it
        against this class's own accuracy target. That looked fine near
        the image centre and left a 0.43 mm error (400x over the 1e-6 m
        round-trip target) for points near the corners, where 5
        iterations wasn't enough to converge. Iterating until the step
        size is actually small fixes that regardless of how strong a
        given camera's distortion coefficients are.
        """
        if pixels.ndim != 2 or pixels.shape[1] != 2:
            raise ValueError(f"pixels must be (N,2), got {pixels.shape}")
        pixels = np.asarray(pixels, dtype=np.float64)

        x0 = (pixels[:, 0] - self.K[0, 2]) / self.K[0, 0]
        y0 = (pixels[:, 1] - self.K[1, 2]) / self.K[1, 1]

        x, y = x0.copy(), y0.copy()
        max_iters = 50  # safety cap; converges in ~10-20 for realistic distortion
        tol = 1e-9  # normalized-coordinate units -- far tighter than the 0.1 px target needs
        for _ in range(max_iters):
            x_distorted, y_distorted = self._distort(x, y)
            x_new = x0 - (x_distorted - x)
            y_new = y0 - (y_distorted - y)
            step = np.maximum(np.abs(x_new - x), np.abs(y_new - y))
            x, y = x_new, y_new
            if np.all(step < tol):
                break

        undistorted_pixels = np.empty((pixels.shape[0], 2), dtype=np.float64)
        undistorted_pixels[:, 0] = self.K[0, 0] * x + self.K[0, 2]
        undistorted_pixels[:, 1] = self.K[1, 1] * y + self.K[1, 2]
        return undistorted_pixels
