import numpy as np
import tkinter as tk

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.animation import FuncAnimation

class Arm_App:

    def __init__(self):
        self.fig = None
        self.main_window = tk.Tk()

        tk.mainloop()


class Link:
    """
    A link and the link's revolute joint at its start
    """
    def __init__(self,length,angle=0.0):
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
            raise ValueError(f"Mismatched Quantity of Angles For Number of Links. {len(angles)} =/= {len(self.links)}")

        for link, in_angle in zip(self.links, angles):
            link.angle = in_angle

    def get_angles(self):
        """
        Returns every link's angle (internally radians) as one list or array
        """
        return [link.angle for link in self.links]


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
        return sum(link.length for link in self.links)
        
class ArmView:
    """
    Handles the drawing an Arm on Matplotlib figure
    """
    def __init__(self,arm):
        self.arm = arm
        self.fig = Figure()
        self.ax = Figure.add_subplot()
        self.line = self.ax.plot([], [], 'o-')[0]
        
    def setup_axes(self):
        pass
    def update(self):
        pass


if __name__ == '__main__':
    np.set_printoptions(suppress=True)
    link1 = Link(1, np.radians(90))
    link2 = Link(1)
    arm = Arm([link1, link2])
    frames = arm.joint_transforms()
    positions = arm.joint_positions()
    for i, T in enumerate(frames):
        print("frame", i)
        print(T)

    print("number of links:", len(arm.links))
    print(positions)
    #simulation = Arm_App()