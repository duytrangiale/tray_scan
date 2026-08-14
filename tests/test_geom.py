"""Tests for trayscan.geom.transform.Transform.

Each test's docstring states which specific bug it is designed to catch.
Expected values are computed independently in the test itself (not by
calling the method under test twice), so a systematically wrong
implementation can't accidentally pass by being "consistent with itself."
"""

import numpy as np
import pytest

from trayscan.geom.transform import Transform


def rotation_about_z(theta: float) -> np.ndarray:
    """Hand-derived rotation matrix about z, independent of Transform's
    own axis-angle code -- used as ground truth in several tests below."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# ---- construction and basic invariants ----


def test_identity_is_identity_matrix():
    T = Transform.identity()
    assert np.allclose(T.matrix, np.eye(4))


def test_constructor_rejects_wrong_shape():
    with pytest.raises(ValueError):
        Transform(np.eye(3))


def test_constructor_rejects_corrupted_bottom_row():
    matrix = np.eye(4)
    matrix[3, 0] = 0.5
    with pytest.raises(ValueError):
        Transform(matrix)


def test_is_orthonormal_rejects_reflection():
    """det(R) = -1 is a reflection, not a rotation -- orthonormal columns
    alone (R.T @ R == I) are not enough to guarantee a valid rotation."""
    matrix = np.eye(4)
    matrix[0, 0] = -1.0
    T = Transform(matrix)
    assert not T.is_orthonormal()


def test_renormalize_projects_back_onto_so3():
    T = Transform.from_axis_angle(np.array([0.0, 0.0, 1.0]), np.radians(30), np.array([1.0, 0.0, 0.0]))
    drifted_R = T.matrix[:3, :3] + 1e-3 * np.random.default_rng(0).standard_normal((3, 3))
    matrix = T.matrix.copy()
    matrix[:3, :3] = drifted_R
    T_drifted = Transform(matrix)
    assert not T_drifted.is_orthonormal()

    T_fixed = T_drifted.renormalize()
    assert T_fixed.is_orthonormal()
    # Should land back near the original rotation, not just some rotation.
    assert np.allclose(T_fixed.matrix[:3, :3], T.matrix[:3, :3], atol=1e-2)


# ---- catches a transposed rotation matrix ----


def test_90deg_about_z_maps_x_to_y():
    """The acceptance-criterion test. R.T for this exact rotation would
    map (1,0,0) -> (0,-1,0) instead -- and R.T is still perfectly
    orthonormal, so no structural check would ever catch that. Only a
    hand-computed numeric answer catches it.
    """
    T = Transform.from_axis_angle(np.array([0.0, 0.0, 1.0]), np.pi / 2, np.zeros(3))
    result = T.apply(np.array([[1.0, 0.0, 0.0]]))
    assert np.allclose(result, [[0.0, 1.0, 0.0]], atol=1e-9)


def test_apply_on_a_batch_of_points():
    """A second, independent hand-computation (rotation about z, formula
    (x,y,z) -> (-y,x,z), plus a translation) at a different angle and a
    non-zero translation, on more than one point at once."""
    T = Transform.from_axis_angle(np.array([0.0, 0.0, 1.0]), np.pi / 2, np.array([1.0, 0.0, 0.0]))
    points = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    expected = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    assert np.allclose(T.apply(points), expected, atol=1e-9)


# ---- catches an inverted / wrongly-composed transform ----


def test_compose_with_inverse_is_identity():
    """T @ T.inverse() and T.inverse() @ T must both be the identity to
    1e-12. Uses a non-trivial rotation and translation -- an identity
    transform would pass even with a broken inverse().
    """
    T = Transform.from_axis_angle(np.array([1.0, 2.0, 3.0]) / np.linalg.norm([1.0, 2.0, 3.0]),
                                   np.radians(37), np.array([1.0, -2.0, 0.5]))
    assert np.allclose((T @ T.inverse()).matrix, np.eye(4), atol=1e-12)
    assert np.allclose((T.inverse() @ T).matrix, np.eye(4), atol=1e-12)


def test_inverse_matches_hand_derived_formula():
    """Compares against T^-1 = [R.T, -R.T @ t; 0, 1] computed independently
    in this test, with a non-trivial R -- catches the classic wrong
    formula T^-1 = [R.T, -t] (forgetting to rotate the translation), which
    only differs from the correct answer when R != I.
    """
    R = rotation_about_z(np.pi / 2)
    t = np.array([1.0, 2.0, 3.0])
    T = Transform.from_rotation_translation(R, t)

    expected_R_inv = R.T
    expected_t_inv = -R.T @ t
    T_inv = T.inverse()

    assert np.allclose(T_inv.matrix[:3, :3], expected_R_inv, atol=1e-12)
    assert np.allclose(T_inv.matrix[:3, 3], expected_t_inv, atol=1e-12)
    # Sanity: the correct answer and the classic wrong answer actually
    # differ here -- otherwise this test wouldn't prove anything.
    assert not np.allclose(expected_t_inv, -t)


def test_composition_order_and_direction():
    """T_a_c = T_a_b @ T_b_c, checked against the SE(3) composition
    formula (R_ac = R_ab @ R_bc, t_ac = R_ab @ t_bc + t_ab) computed
    independently here. Catches composing in the wrong order or mixing up
    which transform is a_b vs b_a -- both produce a valid-looking SE(3)
    matrix, just the wrong one.
    """
    R_ab = rotation_about_z(np.pi / 2)
    t_ab = np.array([1.0, 0.0, 0.0])
    R_bc = rotation_about_z(np.pi / 4)
    t_bc = np.array([0.0, 1.0, 0.0])

    T_ab = Transform.from_rotation_translation(R_ab, t_ab)
    T_bc = Transform.from_rotation_translation(R_bc, t_bc)
    T_ac = T_ab @ T_bc

    expected_R_ac = R_ab @ R_bc
    expected_t_ac = R_ab @ t_bc + t_ab
    assert np.allclose(T_ac.matrix[:3, :3], expected_R_ac, atol=1e-12)
    assert np.allclose(T_ac.matrix[:3, 3], expected_t_ac, atol=1e-12)


# ---- catches a quaternion sign ambiguity ----


def test_quaternion_formula_is_sign_invariant():
    """q and -q represent the identical rotation, and the standard
    quaternion-to-matrix formula is sign-invariant by construction (every
    term is a product of exactly two components, so negating all four
    cancels out). This won't catch a subtle sign bug on its own -- a
    correct implementation passes this "for free" -- but it's a cheap,
    always-true property worth asserting explicitly, and it would catch a
    gross arithmetic slip that broke that symmetry.
    """
    half_angle = np.pi / 4  # 90 degree rotation about x
    q = np.array([np.cos(half_angle), np.sin(half_angle), 0.0, 0.0])
    t = np.array([1.0, 2.0, 3.0])
    T_pos = Transform.from_quaternion(q, t)
    T_neg = Transform.from_quaternion(-q, t)
    assert np.allclose(T_pos.matrix, T_neg.matrix, atol=1e-12)


def test_slerp_endpoints():
    T1 = Transform.identity()
    T2 = Transform.from_axis_angle(np.array([0.0, 0.0, 1.0]), np.pi / 2, np.array([1.0, 2.0, 3.0]))
    assert np.allclose(T1.interpolate(T2, 0.0).matrix, T1.matrix, atol=1e-9)
    assert np.allclose(T1.interpolate(T2, 1.0).matrix, T2.matrix, atol=1e-9)


def test_slerp_takes_the_shortest_path():
    """This is the test that actually catches a missing sign-flip guard
    in interpolate() -- and it took a numerical search to find a case
    that does, so it's worth explaining why the obvious approach
    (build the same rotation via q and via -q, interpolate towards both,
    expect the same midpoint) does NOT work here: Transform stores
    rotations as matrices, and interpolate() re-derives a canonical-sign
    quaternion from the matrix every time via rotation_matrix_to_quaternion.
    Since R(q) == R(-q) always, that canonical re-derivation erases
    whatever sign you originally built the Transform with, before
    interpolate() ever sees it -- so that construction can never actually
    exercise the guard.

    What DOES exercise it: two genuinely different rotations (not a
    rotation and its resign) that happen to be angularly close (~49
    degrees apart here) but whose canonically-extracted quaternions have
    a negative dot product anyway -- found by random search, not
    intuition, which is itself the point: this is exactly the kind of
    case that's easy to miss by hand. Without the sign-flip guard, SLERP
    interpolates the 311-degree way around instead of the 49-degree way,
    landing the midpoint 155 degrees from each endpoint instead of ~25.
    """
    axis1 = np.array([-0.80858574, -0.12523515, -0.57489586])
    axis1 = axis1 / np.linalg.norm(axis1)
    axis2 = np.array([0.83732894, 0.36338602, 0.40844931])
    axis2 = axis2 / np.linalg.norm(axis2)
    T1 = Transform.from_axis_angle(axis1, 1.451253848848855, np.zeros(3))
    T2 = Transform.from_axis_angle(axis2, 4.105660838822177, np.zeros(3))

    def angle_between_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
        cos_angle = np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1.0, 1.0)
        return np.degrees(np.arccos(cos_angle))

    total = angle_between_deg(T1.matrix[:3, :3], T2.matrix[:3, :3])
    assert total < 60.0  # confirms these two really are "close" rotations

    mid = T1.interpolate(T2, 0.5)
    to_mid = angle_between_deg(T1.matrix[:3, :3], mid.matrix[:3, :3])
    from_mid = angle_between_deg(mid.matrix[:3, :3], T2.matrix[:3, :3])

    assert np.isclose(to_mid, total / 2, atol=1e-6)
    assert np.isclose(from_mid, total / 2, atol=1e-6)


# ---- from_quaternion input validation (mirrors from_axis_angle's) ----


def test_from_quaternion_rejects_non_unit_quaternion():
    with pytest.raises(ValueError):
        Transform.from_quaternion(np.array([2.0, 0.0, 0.0, 0.0]), np.zeros(3))


def test_from_axis_angle_rejects_non_unit_axis():
    with pytest.raises(ValueError):
        Transform.from_axis_angle(np.array([1.0, 1.0, 0.0]), np.pi / 2, np.zeros(3))
