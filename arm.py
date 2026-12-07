import numpy as np

class Link:
    """
    A link and the link's revolute joint at its start
    """
    def __init__(self,length=1.0,angle=0.0):
        self.length = length    # distance from joint N to N+1
        self.angle = angle      # radian angle relative to previous link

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
