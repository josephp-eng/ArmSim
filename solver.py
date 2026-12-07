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

    def solve(self, arm, target):
        """
        IK solver method dispatcher
        Use the two link solver if only two links are used, else solve iteratively
        """
        if len(arm.links) == 2:
            return self._solve_two_link(arm, target)
        else:
            return self._solve_iterative(arm, target)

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

    def _solve_iterative(self, arm, target):
        raise NotImplementedError("Hasn't been implemented yet")
