import numpy as np

class IKSolver:
    """
    Inverse Kinematics Solver
    Solve arm configuration for a target destination of a 2-link arm in ArmApp
    Or, if more than 2 links detected, use an iterative method
    """
    def __init__(self, method="auto", elbow_choice=+1):
        self.elbow_choice = elbow_choice
        self.method = method

    def solve(self, arm, target, start=None):
        """
        IK solver method dispatcher
        Use the two link solver if only two links are used, else solve iteratively.
        start: angles the iterative solver begins from (the arm's current ones if None). It lands on a pose close
        to them, which matters because 3+ links can reach a point in infinitely many ways
        """
        if len(arm.links) == 2:
            return self._solve_two_link(arm, target)
        else:
            return self._solve_iterative(arm, target, start)

    def can_reach(self, arm, target):
        """
        True if the arm can put its hand on target, without working out a pose
        """
        if len(arm.links) == 2:
            return self._solve_two_link(arm, target) is not None
        distance = np.hypot(target[0], target[1])
        tol = 1e-9
        return arm.min_reach() - tol <= distance <= arm.reach() + tol

    def _solve_two_link(self, arm, target):
        """
        Solve inverse kinematics for a 2 link arm, default +1 elbow
        """
        if len(arm.links) != 2:
            raise ValueError(f"Arm does not have exactly 2 links, got {len(arm.links)}")
        
        l1, l2 = arm.get_lengths()
        x, y = target
        d_sq = x**2 + y**2                            # squared distance to target

        cos_t2 = (d_sq - l1**2 - l2**2)/(2*l1*l2)     # law of cosines
        tol = 1e-9
        # check if target is too far or too close to reach within tol for floating point math
        if cos_t2 > 1 + tol or cos_t2 < -1 - tol:
            return None

        # clamp to [-1, 1] for np.acos and protect against floating point drift
        cos_t2 = np.clip(cos_t2, -1.0, 1.0)
        t2 = self.elbow_choice * np.acos(cos_t2)      # theta 2 of link 2 relative to link 1, default elbow +1
        sin_t2 = np.sin(t2)

        # find shoulder angle t1 from the angle to target plus or minus angle alpha caused by elbow
        phi = np.atan2(y, x)                                # angle ray from shoulder to target
        alpha = np.atan2(l2*sin_t2, l1 + l2*cos_t2)         # interior angle between ray to target and link 1
        t1 = phi - alpha                                    # shoulder angle

        return [t1, t2]

    def _solve_iterative(self, arm, target, start=None):
        """
        Solve inverse kinematics for 3 or more links: start from a pose and improve it until the hand is on target.
        Returns None if the target is out of reach
        """
        if not self.can_reach(arm, target):
            return None
        lengths = np.array(arm.get_lengths())
        target = np.array(target, dtype=float)
        start = np.array(arm.get_angles() if start is None else start, dtype=float)

        angles = self._descend(lengths, target, start)
        if angles is not None:
            return list(angles)

        # Stuck. A pose with every link in one line is singular: it can't start moving along that line.
        # So retry with the joints bent a little, then more and more. Two ways to bend: all one way, or zigzag
        curl = np.ones(len(lengths))
        zigzag = np.where(np.arange(len(lengths)) % 2 == 0, -1.0, 1.0)
        curl[0] = zigzag[0] = 0.0                               # the shoulder only aims the arm, it isn't a bend
        # At the very edge of reach only one pose exists: fully stretched or fully folded towards the target
        edges = self._edge_poses(lengths, target)
        attempts = [(start, 0.02), (start, 0.1)]
        attempts += [(pose, size) for size in (0, 0.0005, 0.02) for pose in edges]
        attempts += [(start, size) for size in (0.4, 1.0, 2.0)]
        for pose, size in attempts:
            for bend in (curl, -curl, zigzag, -zigzag):
                angles = self._descend(lengths, target, pose + size * bend)
                if angles is not None:
                    return list(angles)
        return None

    def _edge_poses(self, lengths, target):
        """
        The poses that reach farthest and least far, aimed at target: every link stretched out in one line,
        and the longest link pointing one way with all the others folded back against it
        """
        aim = np.arctan2(target[1], target[0])
        stretched = np.zeros(len(lengths))
        stretched[0] = aim
        ground = np.full(len(lengths), aim + np.pi)             # each link's angle from the ground
        ground[np.argmax(lengths)] = aim
        folded = np.diff(ground, prepend=0)                     # back to angles relative to the previous link
        return stretched, folded

    def _descend(self, lengths, target, angles, tol=1e-9, max_steps=100):
        """
        Damped least squares. The Jacobian J says how the hand moves when each joint turns, so each step solves
            change = J^T (J J^T + damping * I)^-1 * error
        which is the smallest set of joint turns that moves the hand by about the error.
        Damping keeps the turns small near singular poses. It drops when a step helps and grows when it doesn't.
        Returns None if it gets stuck before the hand is on target
        """
        def hand_and_joints(angles):
            total = np.cumsum(angles)                           # each link's angle from the ground
            links = np.column_stack((lengths * np.cos(total), lengths * np.sin(total)))
            ends = np.cumsum(links, axis=0)
            return ends[-1], ends - links                       # hand, and where each link starts (its joint)

        hand, joints = hand_and_joints(angles)
        error = target - hand
        miss = np.hypot(*error)
        damping = 1e-3
        for _ in range(max_steps):
            if miss < tol:
                return angles
            arms = hand - joints                                # from each joint to the hand
            J = np.array([-arms[:, 1], arms[:, 0]])             # turning a joint moves the hand at a right angle to that
            a, b, d = J[0] @ J[0] + damping, J[0] @ J[1], J[1] @ J[1] + damping
            push = np.array([d * error[0] - b * error[1], a * error[1] - b * error[0]]) / (a * d - b * b)
            change = J.T @ push
            biggest = np.abs(change).max()
            if biggest < 1e-13:
                return None                                     # singular: no turn helps
            if biggest > 0.5:
                change *= 0.5 / biggest                         # at most about 30 degrees a step

            new_hand, new_joints = hand_and_joints(angles + change)
            new_miss = np.hypot(*(target - new_hand))
            if new_miss < miss:
                angles = angles + change
                hand, joints, miss = new_hand, new_joints, new_miss
                error = target - hand
                damping = max(damping * 0.1, 1e-15)
            else:
                damping = max(damping * 10, 1e-12)
                if damping > 1e6:
                    return None
        return None
