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


class JacobianTests(unittest.TestCase):
    def test_known_pose(self):
        # straight along x: joint 1 swings the hand up at 1.5 m/s per rad/s, joint 2 at 0.5
        np.testing.assert_allclose(make_arm([1, 0.5], [0, 0]).jacobian(), [[0, 0], [1.5, 0.5]], atol=1e-12)

    def test_matches_small_turns(self):
        # J * joint speeds should equal how far the hand really moves in a tiny time, divided by that time
        rng = np.random.default_rng(0)
        dt = 1e-6
        for count in (2, 3, 4, 5, 6):
            for _ in range(20):
                angles = rng.uniform(-np.pi, np.pi, count)
                speeds = rng.uniform(-3, 3, count)
                arm = make_arm(rng.uniform(0.1, 3, count), angles)
                before = arm.positions_for(angles - speeds * dt / 2)[-1]
                after = arm.positions_for(angles + speeds * dt / 2)[-1]
                np.testing.assert_allclose(arm.hand_velocity(speeds), (after - before) / dt, atol=1e-6)

    def test_inverse_gives_the_hand_velocity_asked_for(self):
        rng = np.random.default_rng(0)
        for count in (2, 3, 4, 5, 6):
            for _ in range(20):
                arm = make_arm(rng.uniform(0.1, 3, count), rng.uniform(0.3, 2.8, count))
                inverse = arm.inverse_jacobian()
                np.testing.assert_allclose(arm.jacobian() @ inverse, np.eye(2), atol=1e-9)
                np.testing.assert_allclose(inverse, np.linalg.pinv(arm.jacobian()), atol=1e-9)     # smallest speeds

    def test_no_inverse_when_singular(self):
        for angles in ([0.7, 0], [0.7, np.pi], [0.7, 0, 0], [0.7, 0, np.pi, 0]):
            self.assertIsNone(make_arm([1, 0.6, 0.8, 0.5][:len(angles)], angles).inverse_jacobian())
        self.assertIsNotNone(make_arm([1, 0.6], [0.7, np.radians(0.1)]).inverse_jacobian())     # one slider step away

    def test_direction_ratio(self):
        # joint 2 swings the hand up at 1 m/s, joint 1 up and left at 1 m/s each: a known 2x2 matrix
        self.assertAlmostEqual(make_arm([1, 1], np.radians([-90, 90])).direction_ratio(), (3 - 5 ** 0.5) / 2)
        for angles in ([0.7, 0, 0], [0.7, 0, np.pi], [0.7, np.pi, np.pi, 0, 0, 0]):      # all in one line
            self.assertAlmostEqual(make_arm([1, 0.6, 0.7, 0.5, 0.9, 0.4][:len(angles)], angles).direction_ratio(), 0)
        # straight except for one joint isn't singular, and bending further from straight raises it
        bends = [make_arm([1, 1, 1], np.radians([20, 0, bend])).direction_ratio() for bend in (1, 5, 20)]
        self.assertGreater(bends[0], 0)
        self.assertEqual(bends, sorted(bends))

    def test_direction_ratio_ignores_size_and_heading(self):
        small = make_arm([1, 0.5, 0.8], [0.2, 0.9, -0.4]).direction_ratio()
        self.assertAlmostEqual(make_arm([3, 1.5, 2.4], [2.0, 0.9, -0.4]).direction_ratio(), small)

    def test_given_angles_leave_the_arm_alone(self):
        arm = make_arm([1, 1], [0.3, 0.4])
        arm.jacobian([1.0, 2.0])
        self.assertEqual(arm.get_angles(), [0.3, 0.4])


class HoldingTorqueTests(unittest.TestCase):
    def test_arm_straight_out(self):
        # two 1 m, 1 kg links level with the ground: weights 0.5 and 1.5 m out from joint 1, and 0.5 m from joint 2
        arm = make_arm([1, 1], [0, 0])
        np.testing.assert_allclose(arm.holding_torques(), [9.81 * 2.0, 9.81 * 0.5])
        arm.payload = 3                         # 2 m from joint 1, 1 m from joint 2
        np.testing.assert_allclose(arm.holding_torques(), [9.81 * (2.0 + 6), 9.81 * (0.5 + 3)])

    def test_straight_up_or_no_gravity_needs_none(self):
        np.testing.assert_allclose(make_arm([1, 1, 1], [np.pi / 2, 0, 0]).holding_torques(), 0, atol=1e-12)
        np.testing.assert_allclose(make_arm([1, 1], [0.3, 0.4]).holding_torques(gravity=0), 0)

    def test_matches_energy(self):
        # holding torque = how much the arm's height energy (m*g*h) rises per radian a joint turns
        rng = np.random.default_rng(0)

        def energy(arm, angles):
            heights = arm.positions_for(angles)[:, 1]
            middles = (heights[:-1] + heights[1:]) / 2
            return 9.81 * (sum(link.mass * h for link, h in zip(arm.links, middles)) + arm.payload * heights[-1])

        step = 1e-5
        for count in (2, 3, 4, 5, 6):
            for _ in range(20):
                angles = rng.uniform(-np.pi, np.pi, count)
                arm = make_arm(rng.uniform(0.1, 3, count), angles)
                arm.payload = rng.uniform(0, 20)
                for link in arm.links:
                    link.mass = rng.uniform(0, 20)
                expected = [(energy(arm, angles + turn) - energy(arm, angles - turn)) / (2 * step)
                            for turn in step * np.eye(count)]
                np.testing.assert_allclose(arm.holding_torques(), expected, atol=1e-4)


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
