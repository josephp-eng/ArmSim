import numpy as np
import tkinter as tk

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle

class ArmApp:
    """
    TK window embeds ArmView and controls for the Arm simulation
    """
    # Made with support from Claude for building the GUI elements
    def __init__(self, arm):
        # load arm and solvers
        self.arm = arm
        self.view = ArmView(arm)
        self.solver = IKSolver()
        self.ghost_solver = IKSolver(elbow_choice=-1)   # elbow position, opposite current 2-link IK elbow
        # IK move A to B
        self.last_target = None
        self.start_target = None
        self.end_target = None
        # animation playing
        self.playing = False                            # playing status
        self.anim = None                                # holds FuncAnimation for player
        self.n_frames = 60
        # setup Tk app
        self.root = tk.Tk()
        self.root.title("ArmSim")
        self.build_canvas(self.root)
        self.build_controls(self.root)

    def build_canvas(self, parent):
        """
        Wrap self.view.fig in FigureCanvasTkAgg
        """
        self.canvas = FigureCanvasTkAgg(self.view.fig, master=parent)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect('button_press_event', self.on_click)

    def build_controls(self, parent):
        """
        Create one tk.Scale row per link ordered in a list with angle and length sliders
        """
        self.controls_frame = tk.Frame(master=parent)
        self.controls_frame.pack(side=tk.BOTTOM,fill=tk.X)
        self.angle_sliders = []
        self.length_sliders = []

        for i, link in enumerate(self.arm.links):
            # column 0: name
            tk.Label(self.controls_frame,text=f"Link {i+1}").grid(row=i, column=0, padx=5)

            # column 1: angle (degrees externally, radians internally)
            angle = tk.Scale(
                self.controls_frame,
                from_=-180.0,
                to=180.0,
                resolution=0.1,
                orient=tk.HORIZONTAL,
                label="angle (deg)",
                command=self.update_plot
            )

            angle.set(np.degrees(link.angle))
            angle.grid(row=i, column=1, padx=5)
            self.angle_sliders.append(angle)

            # column 2: length
            length = tk.Scale(
                self.controls_frame,
                from_=0.1,
                to=3.0,
                resolution=0.1,
                orient=tk.HORIZONTAL,
                label="length",
                command=self.on_length_change
            )

            length.set(link.length)
            length.grid(row=i, column=2, padx=5)
            self.length_sliders.append(length)

        if len(self.arm.links) == 2:
            self.elbow_var = tk.BooleanVar(value=False)
            elbow_box = tk.Checkbutton(
                self.controls_frame,
                text="Flip elbow",
                variable=self.elbow_var,
                command=self.on_elbow_toggle
            )
            elbow_box.grid(row=len(self.arm.links), column=0, columnspan=1, sticky="w", padx=5)
            self.ghost_var = tk.BooleanVar(value=False)
            ghost_box = tk.Checkbutton(
                self.controls_frame,
                text="Show ghost",
                variable=self.ghost_var,
                command=self.on_ghost_toggle
            )
            ghost_box.grid(row=len(self.arm.links), column=1, columnspan=1, sticky="w", padx=5)

        # clear start and end points button
        clear_button = tk.Button(self.controls_frame, text="Clear points", command=self.on_clear)
        clear_button.grid(row=len(self.arm.links), column=2, padx=5, pady=5)

        # play animation from start and end points button
        play_button = tk.Button(self.controls_frame, text="Play", command=self.on_play)
        play_button.grid(row=len(self.arm.links), column=3, padx=5, pady=5)

    def on_click(self, event):
        """
        Mouse click on the plot: store target and pass to solve_and_apply, on success shift move end point to start point
        """
        # clicked outside the plot area
        if event.inaxes != self.view.ax:
            return

        # escape if animation already playing
        if self.playing:
            print(f"Animation playing, can't store target locations")
            return

        target = (float(event.xdata), float(event.ydata))
        self.last_target = target
        reachable = self.solve_and_apply(target)

        if reachable:
            self.start_target = self.end_target
            self.end_target = target

            self.view.set_start(self.start_target)  
            self.refresh_path()
            self.canvas.draw_idle()

    def on_clear(self):
        """
        Clear button: forget all points and hide their markers
        """
        self.last_target = None
        self.start_target = None
        self.end_target = None
        self.view.clear_points()
        self.canvas.draw_idle()

    def on_length_change(self, _):
        """
        After clicking, dragging a length slider keeps the end effector on the marker
        """
        self.update_plot(_)
        self.refresh_path()

        if self.last_target is not None:
            self.solve_and_apply(self.last_target)

    def on_elbow_toggle(self):
        """
        Checkbox clicked: flip the elbow solution and resolve the last target
        """
        if self.elbow_var.get():
            elbow = -1
        else:
            elbow = +1

        self.solver.elbow_choice = elbow
        self.ghost_solver.elbow_choice = -elbow
        self.refresh_path()

        if self.last_target is not None:
            self.solve_and_apply(self.last_target)

    def on_ghost_toggle(self):
        """
        Checkbox clicked: show or hide last target with ghost of opposite elbow configuration
        """
        if self.last_target is not None:
            self.solve_and_apply(self.last_target)

    def on_play(self):
        """
        Plays an animation derived from IK on start to end point from joint sweep plan
        """
        if self.playing:
            print(f"Failed to play: already playing animation")
            return

        plan = self.plan_joint_sweep()
        if plan is None:
            print(f"Can't play: missing points or unreachable")
            return

        self.start_array, self.delta = plan

        self.playing = True
        # set up library FuncAnimation API
        self.anim = FuncAnimation(
            self.view.fig,
            self.animate_frame,
            frames=self.n_frames,
            interval=25,
            repeat=False,
        )

        self.redraw_from_arm()

    def plan_joint_sweep(self):
        """
        Solve IK at start and end targets and return sweep
        """
        if self.start_target is None or self.end_target is None:
            return None

        start_angles = self.solver.solve(self.arm, self.start_target)
        end_angles = self.solver.solve(self.arm, self.end_target)

        if start_angles is None or end_angles is None:
            # Animation player only works if lengths are consistent
            return None
        
        start_array = np.array(start_angles)
        end_array = np.array(end_angles)
        # solve for how much each joint has to turn to travel from start to end
        delta = end_array - start_array
        delta = (delta + np.pi) % (2 * np.pi) - np.pi   # wrap radians [-pi, pi)
        return start_array, delta

    def path_points(self):
        """
        Build path points for solver and arm
        """
        
        plan = self.plan_joint_sweep()

        if plan is None:
            return None
        
        start_array, delta = plan

        point_list = []
        for t in np.linspace(0,1, self.n_frames):
            angles = start_array + t * delta
            hand = self.arm.positions_for(angles)[-1]
            point_list.append(hand)

        return np.array(point_list)

    def animate_frame(self, i):
        """
        Once per frame pass the frame number and count up to frames - 1, syncing the sliders on the last frame by blending angles
        Joint-space interpolation: move evenly between angles at a steady rate.
        """
        t = i / (self.n_frames - 1)
        angles = self.start_array + t * self.delta
        self.arm.set_angles(angles)
        self.redraw_from_arm()

        if i == (self.n_frames - 1):
            self.playing = False
            self.sync_sliders_from_arm()

    def solve_and_apply(self, target):
        """
        Solve target and update angle sliders, report whether or not it was successful
        """
        angles = self.solver.solve(self.arm, target)
        
        if angles is None:
            print(f"Target unreachable at ({target[0]:.3f},{target[1]:.3f})")
            self.view.set_target(target,reachable=False)
            self.view.set_ghost(None)
            self.canvas.draw_idle()
            return False

        self.view.set_target(target,reachable=True)
        if len(self.arm.links) == 2 and self.ghost_var.get():
            ghost_angles = self.ghost_solver.solve(self.arm, target)
            self.view.set_ghost(self.arm.positions_for(ghost_angles))
        else:
            self.view.set_ghost(None)

        self.arm.set_angles(angles)
        self.sync_sliders_from_arm()
        self.redraw_from_arm()
        return True

    def redraw_from_arm(self):
        """
        Draw the current arm pose, not reading from sliders
        """
        self.view.update()
        self.canvas.draw_idle()

    def refresh_path(self):
        """
        Updates IK path for changing targets, lengths, or elbow
        """
        self.view.set_path(self.path_points())

    def sync_sliders_from_arm(self):
        """
        Map the arm angles onto the angle sliders
        """
        angles = self.arm.get_angles()
        for slider, angle in zip(self.angle_sliders, angles):
            deg = np.degrees(angle)
            deg = (deg + 180) % 360 - 180   # wrap radians to degrees [-180, 180)
            slider.set(deg)
        
    def update_plot(self, _):
        """
        Read every slider, set angles and lengths, redraw
        """
        angle_list = []
        length_list = []
        # grab every angle from all angle sliders
        for angle_slider in self.angle_sliders:
            angle_value = angle_slider.get()
            angle_list.append(angle_value)
        # convert angle list to radians
        angle_list = np.radians(angle_list)
        # grab every length from all length sliders
        for length_slider in self.length_sliders:
            length_value = length_slider.get()
            length_list.append(length_value)

        # set lists
        self.arm.set_angles(angle_list)
        self.arm.set_lengths(length_list)
        self.view.setup_axes()
        self.redraw_from_arm()

    def run(self):
        """
        Start main loop
        """
        self.root.mainloop()

class ArmView:
    """
    Handles the drawing an Arm on Matplotlib figure
    """
    def __init__(self,arm):
        self.arm = arm
        self.fig = Figure()
        self.ax = self.fig.add_subplot()
        self.line = self.ax.plot([], [], 'o-')[0]
        self.ghost = self.ax.plot([], [], 'C0o-', alpha=0.3)[0]
        self.target_marker = self.ax.plot([], [], 'rx', markersize=10)[0]
        self.start_marker = self.ax.plot([], [], 'ko', markerfacecolor='none', markersize=10)[0]
        self.outer_reach = self.ax.add_patch(Circle(self.arm.base, self.arm.reach(), fill=False, edgecolor='lightgray', linestyle='--'))
        self.inner_reach = self.ax.add_patch(Circle(self.arm.base, self.arm.min_reach(), fill=False, edgecolor='lightgray', linestyle='--'))
        self.path_line = self.ax.plot([], [], ':', color='gray')[0]
        self.setup_axes()
        self.update()

    def setup_axes(self):
        """
        Fix figure axes limits from arm reach and enable aspect, grid, labels
        Prevents the arm from rescaling the figure each time pose moves
        """
        r = self.arm.reach() * 1.2      # work out figure view from reach plus margin of 20%
        self.ax.set_xlim(-r,r)          # set x limits range from -r to r
        self.ax.set_ylim(-r,r)          # set y limits range from -r to r
        self.ax.set_aspect('equal')     # equal unit grid lengths
        self.ax.grid(True)              # show grid
        self.ax.set_title('Arm View')

    def set_target(self, point, reachable):
        """
        Move the target marker to point (x,y) and color by whether arm can reach it
        """
        x, y = point
        self.target_marker.set_data([x],[y])
        if reachable:
            self.target_marker.set_color('green')
        else:
            self.target_marker.set_color('red')

    def set_ghost(self, points):
        """
        Draw the ghost pose from joint positions, or hide it if points is None
        """
        if points is None:
            self.ghost.set_data([], [])
        else:
            xs = points[:,0]
            ys = points[:,1]
            self.ghost.set_data(xs,ys)

    def set_start(self, point):
        """
        Set start point to sweep IK from
        """
        if point is None:
            self.start_marker.set_data([],[])
        else:
            x, y = point
            self.start_marker.set_data([x],[y])

    def set_path(self, points):
        """
        Draws through a list of points
        """
        if points is None:
            self.path_line.set_data([], [])
        else:
            xs = points[:,0]
            ys = points[:,1]
            self.path_line.set_data(xs,ys)

    def clear_points(self):
        """
        Hide the target, start marker, path line and ghost
        """
        self.target_marker.set_data([], [])
        self.set_start(None)
        self.set_path(None)
        self.set_ghost(None)
        
    def update(self):
        """
        Read arm joint positions and update new data into figure
        """
        pts = self.arm.joint_positions()    # array (N+1, 2) for links
        xs = pts[:,0]
        ys = pts[:,1]
        self.line.set_data(xs, ys)     # redraw Arm with Line2D each pose update
        self.outer_reach.set_radius(self.arm.reach())
        self.inner_reach.set_radius(self.arm.min_reach())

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

if __name__ == '__main__':
    arm = Arm([Link(1), Link(1)])
    arm.set_angles([np.radians(45), np.radians(45)])

    app = ArmApp(arm)
    app.run()