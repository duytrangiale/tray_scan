"""SE(3) rigid transforms.

Convention: T_a_b is the transform that takes a point expressed in frame
b and returns it expressed in frame a:  p_a = T_a_b.apply(p_b)
Composition: T_a_c = T_a_b @ T_b_c

Units: metres for translation, radians for angles.
"""

import numpy as np


class Transform:
    """A rigid transform in SE(3), stored as a 4x4 homogeneous matrix.

    self.matrix[:3, :3] is R (must stay in SO(3)).
    self.matrix[:3, 3] is t, in metres.
    self.matrix[3, :] is always [0, 0, 0, 1].
    """

    def __init__(self, matrix: np.ndarray) -> None:
        # check the shape of matrix and the bottom row
        if matrix.shape != (4, 4):
            raise ValueError(f"Expected a 4x4 matrix, got shape {matrix.shape}")
    
        if not np.allclose(matrix[3, :], [0, 0, 0, 1], atol=1e-9):
            raise ValueError(f"Expected the bottom row to be [0, 0, 0, 1], got {matrix[3, :]}")
        self.matrix = np.array(matrix, dtype=np.float64)
        

    # ---- constructors ----

    @classmethod
    def identity(cls) -> "Transform":
        """Return the identity transform."""
        return cls(np.eye(4))

    @classmethod
    def from_rotation_translation(cls, R: np.ndarray, t: np.ndarray) -> "Transform":
        """R: (3,3) rotation matrix. t: (3,) translation, metres."""
        if R.shape != (3, 3):
            raise ValueError(f"Expected a 3x3 rotation matrix, got shape {R.shape}")
        if t.shape != (3,):
            raise ValueError(f"Expected a 3-element translation vector, got shape {t.shape}")
        matrix = np.eye(4)
        matrix[:3, :3] = R
        matrix[:3, 3] = t
        return cls(matrix)

    @classmethod
    def from_quaternion(cls, q: np.ndarray, t: np.ndarray) -> "Transform":
        """q: (4,) in (w, x, y, z) order, must be unit norm. t: (3,) translation, metres."""
        if q.shape != (4,):
            raise ValueError(f"Expected a 4-element quaternion, got shape {q.shape}")
        if not np.isclose(np.linalg.norm(q), 1.0, atol=1e-9):
            raise ValueError("Quaternion must be a unit quaternion.")
        w, x, y, z = q
        R = np.array([
            [1 - 2 * (y**2 + z**2), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x**2 + z**2), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x**2 + y**2)]])
        return cls.from_rotation_translation(R, t)

    @classmethod
    def from_axis_angle(cls, axis: np.ndarray, angle: float, t: np.ndarray) -> "Transform":
        """axis: (3,) unit vector. angle: radians. Use Rodrigues' formula."""
        if axis.shape != (3,):
            raise ValueError(f"Expected a 3-element axis vector, got shape {axis.shape}")
        if not np.isclose(np.linalg.norm(axis), 1.0, atol=1e-9):
            raise ValueError("Axis must be a unit vector.")
        K = np.array([[0, -axis[2], axis[1]],
                      [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
        R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
        return cls.from_rotation_translation(R, t)

    @classmethod
    def from_vector6(cls, v: np.ndarray) -> "Transform":
        """v: (6,) = [tx, ty, tz, rx, ry, rz]. The rotation half is a single
        3-vector whose direction is the axis and magnitude is the angle
        (the Rodrigues / se(3)-tangent-space form)."""
        if v.shape != (6,):
            raise ValueError(f"Expected a 6-element vector, got shape {v.shape}")
        t = v[:3]
        r = v[3:]
        angle = np.linalg.norm(r)
        if angle < 1e-9:
            return cls.from_rotation_translation(np.eye(3), t)
        axis = r / angle
        return cls.from_axis_angle(axis, angle, t)

    # ---- core operations ----

    def inverse(self) -> "Transform":
        """T^-1 = [R.T, -R.T @ t; 0, 1]. Do not use np.linalg.inv."""
        R = self.matrix[:3, :3]
        t = self.matrix[:3, 3]
        R_inv = R.T
        t_inv = -R_inv @ t
        matrix_inv = np.eye(4)
        matrix_inv[:3, :3] = R_inv
        matrix_inv[:3, 3] = t_inv
        return Transform(matrix_inv)

    def __matmul__(self, other: "Transform") -> "Transform":
        """Compose: if self = T_a_b and other = T_b_c, this returns T_a_c."""
        if not isinstance(other, Transform):
            raise ValueError("Can only compose with another Transform.")
        return Transform(self.matrix @ other.matrix)

    def apply(self, points: np.ndarray) -> np.ndarray:
        """points: (N, 3) in this transform's source frame.
        Returns: (N, 3) in the target frame."""
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"Expected points of shape (N, 3), got {points.shape}")
        N = points.shape[0]
        homogeneous_points = np.hstack((points, np.ones((N, 1))))
        transformed_points = (self.matrix @ homogeneous_points.T).T
        return transformed_points[:, :3]

    def interpolate(self, other: "Transform", alpha: float) -> "Transform":
        """alpha in [0, 1]. Lerp translation, SLERP rotation.
        alpha=0 must return exactly self; alpha=1 must return exactly other.
        Handle the quaternion sign flip before slerping."""
        if not isinstance(other, Transform):
            raise ValueError("Can only interpolate with another Transform.")
        if not (0 <= alpha <= 1):
            raise ValueError(f"Alpha must be in [0, 1], got {alpha}")
        # Interpolate translation linearly
        t1 = self.matrix[:3, 3]
        t2 = other.matrix[:3, 3]
        t_interp = (1 - alpha) * t1 + alpha * t2
        # Interpolate rotation using quaternions
        R1 = self.matrix[:3, :3]
        R2 = other.matrix[:3, :3]
        q1 = self.rotation_matrix_to_quaternion(R1)
        q2 = self.rotation_matrix_to_quaternion(R2)
        # Ensure the shortest path (quaternion sign flip)
        if np.dot(q1, q2) < 0:
            q2 = -q2
        q_interp = self.slerp(q1, q2, alpha)
        R_interp = self.quaternion_to_rotation_matrix(q_interp)
        return Transform.from_rotation_translation(R_interp, t_interp)

    def slerp(self, q1: np.ndarray, q2: np.ndarray, alpha: float) -> np.ndarray:
        """Spherical linear interpolation between two quaternions."""
        dot = np.clip(np.dot(q1, q2), -1.0, 1.0)
        theta_0 = np.arccos(dot)  # angle between q1 and q2
        sin_theta_0 = np.sin(theta_0)
        if sin_theta_0 < 1e-9:
            q_lerp = (1 - alpha) * q1 + alpha * q2  # linear interpolation
            return q_lerp / np.linalg.norm(q_lerp)  # lerp of unit quats isn't unit-norm in general
        theta = theta_0 * alpha
        sin_theta = np.sin(theta)
        s1 = np.sin(theta_0 - theta) / sin_theta_0
        s2 = sin_theta / sin_theta_0
        return s1 * q1 + s2 * q2

    def quaternion_to_rotation_matrix(self, q: np.ndarray) -> np.ndarray:
        """Convert a quaternion (w, x, y, z) to a rotation matrix."""
        w, x, y, z = q
        R = np.array([
            [1 - 2 * (y**2 + z**2), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x**2 + z**2), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x**2 + y**2)]])
        return R

    def rotation_matrix_to_quaternion(self, R: np.ndarray) -> np.ndarray:
        """Convert a rotation matrix to a quaternion (w, x, y, z)."""
        # This is a standard algorithm; implement it here.
        q = np.empty(4)
        trace = np.trace(R)
        if trace > 0:
            s = 0.5 / np.sqrt(trace + 1.0)
            q[0] = 0.25 / s
            q[1] = (R[2, 1] - R[1, 2]) * s
            q[2] = (R[0, 2] - R[2, 0]) * s
            q[3] = (R[1, 0] - R[0, 1]) * s
        else:
            if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
                s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
                q[0] = (R[2, 1] - R[1, 2]) / s
                q[1] = 0.25 * s
                q[2] = (R[0, 1] + R[1, 0]) / s
                q[3] = (R[0, 2] + R[2, 0]) / s
            elif R[1, 1] > R[2, 2]:
                s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
                q[0] = (R[0, 2] - R[2, 0]) / s
                q[1] = (R[0, 1] + R[1, 0]) / s
                q[2] = 0.25 * s
                q[3] = (R[1, 2] + R[2, 1]) / s
            else:
                s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
                q[0] = (R[1, 0] - R[0, 1]) / s
                q[1] = (R[0, 2] + R[2, 0]) / s
                q[2] = (R[1, 2] + R[2, 1]) / s
                q[3] = 0.25 * s
        return q

    # ---- invariants ----

    def is_orthonormal(self, tol: float = 1e-9) -> bool:
        """Check R.T @ R == I and det(R) == +1, both within tol."""
        R = self.matrix[:3, :3]
        orthonormal = np.allclose(R.T @ R, np.eye(3), atol=tol)
        det_plus_one = np.isclose(np.linalg.det(R), 1.0, atol=tol)
        return orthonormal and det_plus_one

    def renormalize(self) -> "Transform":
        """Project R back onto SO(3): SVD, R_fixed = U @ V.T, flip a sign
        if det(U @ V.T) < 0 to avoid landing on a reflection."""
        R = self.matrix[:3, :3]
        U, _, Vt = np.linalg.svd(R)
        R_fixed = U @ Vt
        if np.linalg.det(R_fixed) < 0:
            U[:, -1] *= -1
            R_fixed = U @ Vt
        return Transform.from_rotation_translation(R_fixed, self.matrix[:3, 3])
