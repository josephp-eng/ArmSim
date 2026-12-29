import numpy as np

class Link:
    """
    A link and the link's revolute joint at its start
    """
    def __init__(self,length=1.0,angle=0.0,mass=1.0):
        self.length = length    # distance from joint N to N+1
        self.angle = angle      # radian angle relative to previous link
        self.mass = mass        # kg, balanced at the link's middle

    def transform(self):
        """
        Homogenous transformation matrix for rotation and translation. 
        Based on the a Denavit-Hartenberg (DH) transformation matrix.
        Rotate by self.angle and translate self.length along link's relative x-axis

        Uses:
        self.angle = float joint angle (radians)
        self.length = float link length
        """
        c = np.cos(self.angle)
        s = np.sin(self.angle)
        # 3x3 DH matrix (alpha = 0, d = 0)
        T = np.array([[c, -s, self.length * c],
                      [s, c, self.length * s],
                      [0, 0, 1]])
        return T

class Arm:
    """
    A planar chain of Links connected one after another's joints
    """

    def __init__(self,links,base=(0.0,0.0)):
        self.links = links      # list of link objects
        self.base = base        # where joint 0 is
        self.payload = 0.0      # kg carried at the hand

    def set_angles(self, angles):
        """
        Sets each link angle to a new angle from a list of angles from the base angle out to the end effector angle
        """
        if len(angles) != len(self.links):
            raise ValueError(f"Mismatched Quantity of Angles For Number of Links. {len(angles)} =/= {len(self.links)}.")

        for link, in_angle in zip(self.links, angles):
            link.angle = in_angle

    def get_angles(self):
        """
        Returns every link's angle (internally radians) as one list or array
        """
        return [link.angle for link in self.links]

    def set_lengths(self, lengths):
        """
        Sets each link length to a new length from a list of lengths from the first link to the last
        """
        if len(lengths) != len(self.links):
            raise ValueError(f"Mismatched Quantity of Lengths For Number of Links. {len(lengths)} =/= {len(self.links)}.")

        for link, in_length in zip(self.links, lengths):
            link.length = in_length

    def get_lengths(self):
        """
        Return each link length in a list
        """
        return [link.length for link in self.links]

    def joint_transforms(self):
        """
        The cumulation of transformations starting from the base outward each joint
        Returns a list of N+1 matrices
        """
        frames = []
        current = np.eye(3)     # base joint (identity matrix)
        frames.append(current)  # append base (0,0)
        # chain multiply each link's transformation matrix and append into frames list
        for link in self.links:
            current = current @ link.transform()
            frames.append(current)
        return frames
    
    def joint_positions(self):
        """
        Returns an array of N+1 (x,y) points for each joint starting from the base out to the end-effector
        Pulls the translation part out of each transform
        """
        positions = []
        transforms = self.joint_transforms()
        for T in transforms:
            position = T[:2,2]    # slice the (x,y) from the 3x3 matrix from top right and middle right values
            positions.append(position)
        positions = np.array(positions)
        return positions
    
    def end_effector(self):
        """
        Returns the last joint position from the list of joint_positions with negative indexing
        """
        return self.joint_positions()[-1]
    
    def reach(self):
        """
        Returns the maximum reach length of a robot arm by summing each link's length
        """
        return sum(self.get_lengths())

    def min_reach(self):
        """
        Returns the minimum reach length for two or more links
        For a 2 link arm, if link 2 is longer than link 1 then it will never be able to reach the base origin
        """
        shortest = 0
        largest_link_len = max(self.get_lengths())
        fold = self.reach() - largest_link_len
        if fold < largest_link_len:
            shortest = largest_link_len - fold

        return shortest

    def positions_for(self, angles):
        """
        Return positions for given angles without moving the arm
        """
        saved_angles = self.get_angles()
        self.set_angles(angles)
        current_pos = self.joint_positions()
        self.set_angles(saved_angles)
        return current_pos

    def jacobian(self, angles=None):
        """
        The 2xN matrix that turns joint speeds into hand velocity: column i is how fast the hand moves in (x, y)
        when joint i turns at 1 rad/s and the others hold still.
        Turning a joint swings the hand in a circle around it, so the hand moves at a right angle to the line
        from joint to hand: (rx, ry) becomes (-ry, rx). Uses the arm's current angles, or the given ones
        """
        positions = self.joint_positions() if angles is None else self.positions_for(angles)
        return self.point_jacobian(positions[-1], positions[:-1])

    def point_jacobian(self, point, joints):
        """
        The same matrix for any point on the arm, given the positions of the joints that move it
        """
        to_point = point - joints                               # from each joint to the point
        return np.array([-to_point[:, 1], to_point[:, 0]])

    def hand_velocity(self, joint_speeds, angles=None):
        """
        Hand velocity (vx, vy) = J * joint speeds. Joint speeds in rad/s, signed (counterclockwise is positive)
        """
        return self.jacobian(angles) @ np.asarray(joint_speeds, dtype=float)

    def holding_torques(self, gravity=9.81, angles=None):
        """
        Torque (N*m) each joint needs to hold the pose still against gravity, counterclockwise positive.
        J^T turns a force at a point into the joint torques it causes, so holding against it takes -J^T * force.
        Every weight adds its share: each link's at its middle, and the payload's at the hand.
        Holding still only: speeding up and slowing down would take more
        """
        positions = self.joint_positions() if angles is None else self.positions_for(angles)
        joints = positions[:-1]
        middles = (positions[:-1] + positions[1:]) / 2
        torques = -self.point_jacobian(positions[-1], joints).T @ [0, -self.payload * gravity]
        for k, link in enumerate(self.links):
            # link k is only carried by the joints up to its own; the ones after it don't feel its weight
            carriers = joints[:k + 1]
            torques[:k + 1] -= self.point_jacobian(middles[k], carriers).T @ [0, -link.mass * gravity]
        return torques

    def direction_ratio(self, angles=None):
        """
        How far any arm is from a singularity, as a share from 0 to 1: how fast the hand can go in its slowest
        direction compared with its fastest, for the same amount of joint speed.
        These are the Jacobian's two singular values. 1 = equally easy every way, 0 = singular: every link lies along
        one line, and no joint can move the hand along it
        """
        fastest, slowest = np.linalg.svd(self.jacobian(angles), compute_uv=False)
        return slowest / fastest

    def inverse_jacobian(self, angles=None):
        """
        The Nx2 matrix that goes the other way: joint speeds = inverse * hand velocity.
        Column 1 is how fast each joint must turn (rad/s) to move the hand at 1 m/s in x, column 2 the same for y.
        J^T (J J^T)^-1 is the true inverse with 2 links. With more, J isn't square and many joint speeds give
        the same hand velocity: this picks the smallest set (the pseudoinverse).
        None if the arm is singular, when some hand velocities are impossible
        """
        if self.direction_ratio(angles) < 1e-4:
            return None
        J = self.jacobian(angles)
        return J.T @ np.linalg.inv(J @ J.T)

    def mirrored_angles(self):
        """
        The other elbow solution for a 2-link arm's current pose: same hand position, elbow bent the opposite way.
        alpha is the angle from link 1 to the line base -> hand. Mirroring the arm across that line
        turns the shoulder by 2*alpha and flips the elbow's sign. None if the arm isn't 2-link
        """
        if len(self.links) != 2:
            return None
        l1, l2 = self.get_lengths()
        t1, t2 = self.get_angles()
        alpha = np.arctan2(l2 * np.sin(t2), l1 + l2 * np.cos(t2))
        return [t1 + 2 * alpha, -t2]

    def singularity_margin(self, angles=None):
        """
        How far a 2-link arm is from a singularity, in degrees (0 = singular, 90 = as far away as possible).
        The arm is singular when the elbow is straight (0) or fully folded (180), where the Jacobian's
        determinant L1*L2*sin(theta2) is zero and the hand can't move along the arm's line.
        Uses the arm's current angles, or the given ones. None if the arm isn't 2-link
        """
        if len(self.links) != 2:
            return None
        if angles is None:
            angles = self.get_angles()
        elbow = (np.degrees(angles[1]) + 180) % 360 - 180      # wrap to [-180, 180)
        elbow = abs(elbow)                                      # bend either way counts the same
        return min(elbow, 180 - elbow)

    def caution_radii(self, margin):
        """
        Hand distances from the base where a 2-link arm's singularity margin equals margin (degrees):
        returns (inner, outer). Closer to the base than inner, or farther than outer, is inside the caution zone.
        Law of cosines: d^2 = L1^2 + L2^2 + 2*L1*L2*cos(theta2). None if the arm isn't 2-link
        """
        if len(self.links) != 2:
            return None
        l1, l2 = self.get_lengths()
        def distance(elbow_deg):
            return np.sqrt(l1**2 + l2**2 + 2 * l1 * l2 * np.cos(np.radians(elbow_deg)))
        return distance(180 - margin), distance(margin)
