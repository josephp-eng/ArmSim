import numpy as np
import tkinter as tk
from datetime import datetime
from pathlib import Path

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.animation import FuncAnimation, PillowWriter

from arm import Arm, Link
from solver import IKSolver
from view import ArmView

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
        self.last_arc = None                            # last good arc
        # animation playing
        self.playing = False                            # playing status
        self.anim = None                                # holds FuncAnimation for player
        self.n_frames = 60                              # number of frames to divide one sweep
        # export settings
        self.pingpong_mode = False                      # ping pong (gif) status
        self.total_frames = self.n_frames               # total frames (will be doubled with ping pong)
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

        # cartesian mode button
        self.cartesian_var = tk.BooleanVar(value=False)
        cart_button = tk.Checkbutton(self.controls_frame, text="Cartesian Mode", variable=self.cartesian_var, command=self.on_cartesian_toggle)
        cart_button.grid(row=len(self.arm.links), column=4, padx=5, pady=5)

        # export gif button
        export_button = tk.Button(self.controls_frame, text="Export", command=self.on_export)
        export_button.grid(row=len(self.arm.links), column=5, padx=5, pady=5)

        # status text, on its own row under the buttons (export progress and save location)
        self.status_var = tk.StringVar(value="Click the plot to set a target, or use the sliders and jog buttons!")
        status_label = tk.Label(self.controls_frame, textvariable=self.status_var, anchor="w")
        status_label.grid(row=len(self.arm.links) + 1, column=0, columnspan=6, sticky="w", padx=5)

        # manual move frame
        self.jog_frame = tk.Frame(master=self.controls_frame)
        self.jog_frame.grid(row=0, rowspan=len(self.arm.links), column=3, columnspan=3, padx=20)
        # hand position read out
        self.hand_readout = tk.StringVar(value="")
        hand_label = tk.Label(self.jog_frame, textvariable=self.hand_readout, anchor="w")
        hand_label.grid(row=3, column=0, columnspan=3, sticky="w", padx=5)
        # jog buttons
        jog_x_r = tk.Button(self.jog_frame, text="+X", command=lambda: self.jog(1, 0))
        jog_x_r.grid(row=1, column=2)
        jog_x_l = tk.Button(self.jog_frame, text="-X", command=lambda: self.jog(-1, 0))
        jog_x_l.grid(row=1, column=0)
        jog_y_up = tk.Button(self.jog_frame, text="+Y", command=lambda: self.jog(0, 1))
        jog_y_up.grid(row=0, column=1)
        jog_y_down = tk.Button(self.jog_frame, text="-Y", command=lambda: self.jog(0, -1))
        jog_y_down.grid(row=2, column=1)
        # step size
        self.jog_step = tk.Spinbox(self.jog_frame, values=(0.1, 0.01, 0.05, 0.25), width=5, state="readonly")
        self.jog_step.grid(row=4, column=0, columnspan=3, sticky="w", padx=5)
        # setpoints
        set_start_btn = tk.Button(self.jog_frame, text="Set Start", command=lambda: self.set_point("start"))
        set_start_btn.grid(row=5, column=0, sticky="w", padx=5)
        set_end_btn = tk.Button(self.jog_frame, text="Set End", command=lambda: self.set_point("end"))
        set_end_btn.grid(row=5, column=2, sticky="w", padx=5)

    def on_click(self, event):
        """
        Mouse click on the plot: store target and pass to solve_and_apply, on success shift move end point to start point
        """
        # clicked outside the plot area
        if event.inaxes != self.view.ax:
            return

        # escape if animation already playing
        if self.playing:
            self.show_status("Animation playing, can't store target locations")
            return

        target = (float(event.xdata), float(event.ydata))
        self.last_target = target
        reachable = self.solve_and_apply(target)

        if reachable:
            self.start_target = self.end_target
            self.end_target = target
            self.view.set_end(self.end_target)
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
        self.last_arc = None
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

    def on_cartesian_toggle(self):
        """
        Checkbox clicked: enable/disable cartesian IK motion mode (move linearly instead of an arc)
        """
        self.refresh_path()
        self.canvas.draw_idle()

    def jog(self, dx, dy):
        """
        Allow for manual jog move of end effector position in X,Y. Designed for direction +1, -1, 0
        """
        if self.playing:
            self.show_status("Can't jog: already playing animation")
            return None
        current_step = float(self.jog_step.get())   # set jog step size
        hand_pos = self.arm.end_effector()          # hand position
        target = hand_pos + np.array([current_step*dx,current_step*dy])
        if self.solve_and_apply(target):
            self.last_target = target

    def set_point(self, which):
        """
        Allow manual placement of IK travel points with button press. Which = point type
        """
        if self.playing:
            self.show_status("Can't set: already playing animation")
            return None

        hand = self.arm.end_effector()
        hand_x = float(hand[0])
        hand_y = float(hand[1])

        if which == "start":
            self.start_target = hand_x, hand_y
            self.show_status(f"Start set at ({hand_x:.2f},{hand_y:.2f})")
            self.view.set_start(self.start_target)
        else:
            self.end_target = hand_x, hand_y
            self.show_status(f"End set at ({hand_x:.2f},{hand_y:.2f})")
            self.view.set_end(self.end_target)
            self.last_target = self.end_target

        self.refresh_path()
        self.canvas.draw_idle()

    def prepare_sweep(self):
        """
        Checks if sweep is possible. False if already playing, cartesian set and out of reach, or is missing points
        """
        if self.playing:
            self.show_status("Can't run sweep: already playing animation")
            return False
        
        if self.cartesian_var.get() and not self.cartesian_reachable():
            self.show_status("Cartesian sweep impossible: crosses min-reach or max-reach")
            return False
        self.play_cartesian = self.cartesian_var.get()

        plan = self.plan_joint_sweep(self.solver)
        if plan is None:
            self.show_status("Can't run sweep: missing points or unreachable")
            return False

        self.start_array, self.delta = plan
        self.ghost_start, self.ghost_delta = self.plan_joint_sweep(self.ghost_solver)
        # turn the ghost the same way round as the arm: near 180 degrees the two plans could
        # otherwise pick opposite directions and the ghost would sweep across the far side
        diff = self.ghost_delta - self.delta
        diff = (diff + np.pi) % (2 * np.pi) - np.pi     # wrap the difference, not the delta
        self.ghost_delta = self.delta + diff
        
        self.start_point = np.array(self.start_target)
        self.end_point = np.array(self.end_target)

        self.last_target = self.end_target

        return True

    def on_play(self):
        """
        Plays an animation derived from IK on start to end point from joint sweep plan
        """
        if not self.prepare_sweep():
            return

        self.playing = True
        # set up library FuncAnimation API
        self.total_frames = self.n_frames
        self.anim = FuncAnimation(
            self.view.fig,
            self.animate_frame,
            frames=self.total_frames,
            interval=25,
            repeat=False,
        )

        self.redraw_from_arm()

    def plan_joint_sweep(self, solver):
        """
        Solve IK at start and end targets and return sweep
        """
        if self.start_target is None or self.end_target is None:
            return None

        start_angles = solver.solve(self.arm, self.start_target)
        end_angles = solver.solve(self.arm, self.end_target)

        if start_angles is None or end_angles is None:
            # Animation player only works if lengths are consistent
            return None
        
        start_array = np.array(start_angles)
        end_array = np.array(end_angles)
        # solve for how much each joint has to turn to travel from start to end
        delta = end_array - start_array
        delta = (delta + np.pi) % (2 * np.pi) - np.pi   # wrap radians [-pi, pi)
        return start_array, delta

    def cartesian_reachable(self):
        """
        Returns true or false if the path between two points is possible with linear motion
        Will return false if passes through min-reach zone or is out of reach
        """
        if self.start_target is None or self.end_target is None:
            return False
        start_point = np.array(self.start_target)
        end_point = np.array(self.end_target)
        for t in np.linspace(0, 1, self.n_frames):
            point = start_point + t * (end_point- start_point)
            if self.solver.solve(self.arm, point) is None:
                return False
        
        return True

    def path_points(self):
        """
        Build path points for solver and arm
        """
        # Check if the points are missing
        if self.start_target is None or self.end_target is None:
            return None
        # Check if Cartesian is ticked
        if self.cartesian_var.get():
            return np.array([self.start_target, self.end_target])
        
        plan = self.plan_joint_sweep(self.solver)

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
        i is the loop counter passed by FuncAnimation
        """
        # if not in ping pong mode or less than upper frame limit, run through frames (0-1)
        if not self.pingpong_mode or i < self.n_frames:
            t = i / (self.n_frames - 1)     # i goes 0 to 59

        # second half of ping-pong: count frame numbers back down to reverse trip
        else:
            mirrored = (2*self.n_frames - 1) - i   # i goes 59-0 for return trip
            t = mirrored / (self.n_frames - 1)
        
        t = self.ease(t)

        if self.play_cartesian:
            point = self.start_point + t * (self.end_point - self.start_point)
            angles = self.solver.solve(self.arm, point)
            ghost_angles = self.ghost_solver.solve(self.arm, point)
            self.arm.set_angles(angles)
        else:
            angles = self.start_array + t * self.delta
            ghost_angles = self.ghost_start + t * self.ghost_delta
            self.arm.set_angles(angles)
            
        if len(self.arm.links) == 2 and self.ghost_var.get():
            self.view.set_ghost(self.arm.positions_for(ghost_angles))
        else:
            self.view.set_ghost(None)

        self.redraw_from_arm()

        if i == self.total_frames - 1:
            self.playing = False                        # end playing
            self.pingpong_mode = False                  # make sure ping-pong mode ends false
            self.sync_sliders_from_arm()

    def ease(self, t):
        """
        Apply cubic smoothstep ease-in-out
        """
        return 3 * t**2 - 2 * t**3

    def on_export(self):
        """
        Click event for export to GIF: write a ping-pong sweep to Pictures/ArmSim
        """
        if not self.prepare_sweep():
            return

        self.pingpong_mode = True
        self.total_frames = 2 * self.n_frames

        # save in the user's Pictures folder, not wherever the app was started from
        # (a packaged .exe may run from a temp folder that is deleted on exit)
        export_dir = Path.home() / "Pictures" / "ArmSim"
        export_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")   # no colons: not allowed in Windows filenames
        path = export_dir / f"sweep_{stamp}.gif"

        # the loop below blocks Tk, so force the status text to paint before it starts
        self.show_status("Writing GIF...")
        self.root.update_idletasks()

        # plain loop instead of FuncAnimation: no timer, so nothing replays after saving
        writer = PillowWriter(fps=40)
        with writer.saving(self.view.fig, str(path), dpi=100):
            for i in range(self.total_frames):
                self.animate_frame(i)
                writer.grab_frame()

        self.canvas.draw_idle()
        self.show_status(f"Saved to {path}")

    def solve_and_apply(self, target):
        """
        Solve target and update angle sliders, report whether or not it was successful
        """
        angles = self.solver.solve(self.arm, target)
        
        if angles is None:
            self.show_status(f"Target unreachable at ({target[0]:.3f},{target[1]:.3f})")
            self.view.set_target(target,reachable=False)
            self.view.set_ghost(None)
            self.canvas.draw_idle()
            return False
        self.show_status("")

        if len(self.arm.links) == 2 and self.ghost_var.get():
            ghost_angles = self.ghost_solver.solve(self.arm, target)
            self.view.set_ghost(self.arm.positions_for(ghost_angles))
        else:
            self.view.set_ghost(None)

        self.arm.set_angles(angles)
        self.view.set_target(None)
        self.sync_sliders_from_arm()
        self.redraw_from_arm()
        return True

    def redraw_from_arm(self):
        """
        Draw the current arm pose, not reading from sliders
        """
        # hand readout
        hand = self.arm.end_effector()
        self.hand_readout.set(f"X: {hand[0]:.2f} Y: {hand[1]:.2f}")
        # update
        self.view.update()
        self.canvas.draw_idle()

    def refresh_path(self):
        """
        Updates IK path for changing targets, lengths, or elbow
        """
        points = self.path_points()

        # check if Cartesian
        if self.cartesian_var.get():
            self.view.set_path(points, self.cartesian_reachable())
        else:
            if points is not None:                                                      # arc worked
                self.last_arc = points      # save last good arc
                self.view.set_path(points)
            elif self.last_arc is not None:                                             # arc failed but there was a good one before
                self.view.set_path(self.last_arc,reachable=False)
            elif self.start_target is not None and self.end_target is not None:         # arc failed and never had a good one
                self.view.set_path(np.array([self.start_target, self.end_target]),reachable=False)
            else:
                self.view.set_path(None)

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

    def show_status(self, message):
        """
        Helper to display status for errors, warnings, other information
        """
        self.status_var.set(f"{message}")
        print(f"{message}")

    def run(self):
        """
        Start main loop
        """
        self.root.mainloop()

if __name__ == '__main__':
    arm = Arm([Link(1), Link(1)])
    arm.set_angles([np.radians(45), np.radians(45)])

    app = ArmApp(arm)
    app.run()
