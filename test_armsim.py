"""
Tests for the arm's math. They don't open a window. Run with: python -m unittest
"""
import unittest
from types import SimpleNamespace

import numpy as np

from app import ArmApp
from arm import Arm, Link
from solver import IKSolver


def make_arm(lengths, angles=None):
    arm = Arm([Link(length) for length in lengths])
    if angles is not None:
        arm.set_angles(angles)
    return arm


def point_at(distance, direction):
    """
    The point at a distance from the base, in a direction given in radians
    """
    return distance * np.array([np.cos(direction), np.sin(direction)])


class ArmTests(unittest.TestCase):
    def test_known_pose(self):
        # link 1 straight up, then link 2 bent 90 degrees back to the right
        arm = make_arm([2, 1], np.radians([90, -90]))
        np.testing.assert_allclose(arm.end_effector(), [1, 2], atol=1e-12)

    def test_reach(self):
        for lengths, longest, shortest in (([1, 1], 2, 0), ([1, 0.5], 1.5, 0.5), ([1, 1, 1], 3, 0), ([3, 1, 0.5], 4.5, 1.5)):
            arm = make_arm(lengths)
            self.assertAlmostEqual(arm.reach(), longest)
            self.assertAlmostEqual(arm.min_reach(), shortest)

    def test_mirrored_pose_keeps_the_hand(self):
        arm = make_arm([1, 0.6], np.radians([20, 70]))
        hand = arm.end_effector()
        mirrored = arm.mirrored_angles()
        np.testing.assert_allclose(arm.positions_for(mirrored)[-1], hand, atol=1e-12)
        self.assertAlmostEqual(mirrored[1], -np.radians(70))


class SolverTests(unittest.TestCase):
    def assert_lands(self, arm, target, solver):
        angles = solver.solve(arm, target)
        self.assertIsNotNone(angles, f"no solution for {target}")
        np.testing.assert_allclose(arm.positions_for(angles)[-1], target, atol=1e-7)
        return angles

    def test_two_links_land_on_target(self):
        rng = np.random.default_rng(0)
        for elbow in (1, -1):
            solver = IKSolver(elbow_choice=elbow)
            for _ in range(200):
                arm = make_arm(rng.uniform(0.1, 3, 2))
                target = point_at(rng.uniform(arm.min_reach(), arm.reach()), rng.uniform(-np.pi, np.pi))
                angles = self.assert_lands(arm, target, solver)
                self.assertGreaterEqual(angles[1] * elbow, 0)       # bent to the side asked for

    def test_more_links_land_on_target(self):
        rng = np.random.default_rng(0)
        for count in (3, 4, 5, 6):
            for _ in range(50):
                arm = make_arm(rng.uniform(0.1, 3, count), rng.uniform(-3, 3, count))
                target = point_at(rng.uniform(arm.min_reach(), arm.reach()), rng.uniform(-np.pi, np.pi))
                self.assert_lands(arm, target, IKSolver())

    def test_edge_of_reach(self):
        for lengths in ([1, 1], [1, 0.5], [1, 1, 1], [3, 1, 0.5]):
            arm = make_arm(lengths, [0.0] * len(lengths))
            self.assert_lands(arm, point_at(arm.reach(), 0.7), IKSolver())
            self.assert_lands(arm, point_at(arm.min_reach(), 0.7), IKSolver())

    def test_out_of_reach_gives_none(self):
        for lengths in ([1, 0.5], [3, 1, 0.5]):
            arm = make_arm(lengths)
            self.assertIsNone(IKSolver().solve(arm, point_at(arm.reach() + 0.01, 0.7)))
            self.assertIsNone(IKSolver().solve(arm, point_at(arm.min_reach() - 0.01, 0.7)))

    def test_straight_arm_can_move_inward(self):
        # a straight arm is singular: no joint turn moves the hand directly toward the base at first
        self.assert_lands(make_arm([1, 1, 1], [0, 0, 0]), (2.9, 0), IKSolver())


class StraightLineTests(unittest.TestCase):
    def reachable(self, lengths, a, b):
        # cartesian_reachable only needs the arm and solver, so no window has to open
        parts = SimpleNamespace(arm=make_arm(lengths), solver=IKSolver())
        return ArmApp.cartesian_reachable(parts, a, b)

    def test_line_clipping_the_hole_is_refused(self):
        # the hole's radius is 0.5. This used to pass the check, then crash during playback
        self.assertFalse(self.reachable([1, 0.5], (-0.7, 0.4999), (0.8, 0.4999)))

    def test_line_just_missing_the_hole_is_allowed(self):
        self.assertTrue(self.reachable([1, 0.5], (-0.7, 0.5001), (0.8, 0.5001)))

    def test_same_point_twice(self):
        self.assertTrue(self.reachable([1, 0.5], (1, 0), (1, 0)))


if __name__ == "__main__":
    unittest.main()
