"""Tests for trayscan.geom.frames.TransformTree.

Expected values for multi-hop resolves are computed independently here by
composing the registered Transforms directly with @, not by calling
resolve() a second time -- that's what actually caught the
composition-order bug during review (a single-hop test alone couldn't).
"""

import numpy as np
import pytest

from trayscan.geom.frames import TransformTree
from trayscan.geom.transform import Transform


def build_tree():
    """A 4-frame tree: world -- lidar -- cam -- tray, with distinct
    rotations and translations on every edge so a mixed-up composition
    order or a wrong edge lookup can't accidentally cancel out.
    """
    tree = TransformTree()
    T_world_lidar = Transform.from_axis_angle(
        np.array([0.0, 0.0, 1.0]), np.radians(30), np.array([1.0, 0.0, 0.0])
    )
    T_lidar_cam = Transform.from_axis_angle(
        np.array([0.0, 0.0, 1.0]), np.radians(20), np.array([0.0, 1.0, 0.0])
    )
    T_cam_tray = Transform.from_axis_angle(
        np.array([1.0, 0.0, 0.0]), np.radians(15), np.array([0.0, 0.0, 0.5])
    )
    tree.add_edge("world", "lidar", T_world_lidar)
    tree.add_edge("lidar", "cam", T_lidar_cam)
    tree.add_edge("cam", "tray", T_cam_tray)
    return tree, T_world_lidar, T_lidar_cam, T_cam_tray


def test_resolve_same_frame_returns_identity():
    tree, *_ = build_tree()
    assert np.allclose(tree.resolve("cam", "cam").matrix, np.eye(4))


def test_resolve_single_hop_forward_matches_registered_transform():
    tree, T_world_lidar, _, _ = build_tree()
    assert np.allclose(tree.resolve("world", "lidar").matrix, T_world_lidar.matrix)


def test_resolve_single_hop_reverse_is_the_inverse():
    """The reverse direction was never passed to add_edge directly -- it
    must be the auto-computed inverse of what was registered.
    """
    tree, T_world_lidar, _, _ = build_tree()
    assert np.allclose(tree.resolve("lidar", "world").matrix, T_world_lidar.inverse().matrix)


def test_resolve_two_hop_matches_independent_composition():
    """This is the test that caught the composition-order bug: with the
    loop multiplying hops on the wrong side, this passes for a single hop
    but fails from the second hop onward.
    """
    tree, T_world_lidar, T_lidar_cam, _ = build_tree()
    T_cam_lidar = T_lidar_cam.inverse()
    T_lidar_world = T_world_lidar.inverse()
    expected_cam_world = T_cam_lidar @ T_lidar_world
    assert np.allclose(tree.resolve("cam", "world").matrix, expected_cam_world.matrix)


def test_resolve_two_hop_other_direction():
    tree, T_world_lidar, T_lidar_cam, _ = build_tree()
    expected_world_cam = T_world_lidar @ T_lidar_cam
    assert np.allclose(tree.resolve("world", "cam").matrix, expected_world_cam.matrix)


def test_resolve_three_hop_matches_independent_composition():
    """One hop further than what exposed the bug, as a safety margin."""
    tree, T_world_lidar, T_lidar_cam, T_cam_tray = build_tree()
    expected_world_tray = T_world_lidar @ T_lidar_cam @ T_cam_tray
    assert np.allclose(tree.resolve("world", "tray").matrix, expected_world_tray.matrix)


def test_resolve_a_b_and_b_a_are_exact_inverses():
    tree, *_ = build_tree()
    T_world_tray = tree.resolve("world", "tray")
    T_tray_world = tree.resolve("tray", "world")
    assert np.allclose(T_world_tray.matrix, T_tray_world.inverse().matrix, atol=1e-12)


def test_resolve_raises_on_disconnected_frame():
    tree, *_ = build_tree()
    with pytest.raises(ValueError):
        tree.resolve("cam", "mars")


def test_resolve_raises_on_never_registered_frame():
    tree, *_ = build_tree()
    with pytest.raises(ValueError):
        tree.resolve("mars", "venus")
