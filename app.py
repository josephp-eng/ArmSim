import sys
import numpy as np
import tkinter as tk
from datetime import datetime
from pathlib import Path

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.animation import FuncAnimation, PillowWriter

from arm import Arm, Link
from solver import IKSolver
from view import ArmView


def resource_path(relative):
    """
    Path to a file bundled with the app (like the icon).
    Running as a script: relative to this file. Packaged with PyInstaller: relative to the
    temporary folder it unpacks into (sys._MEIPASS), since __file__ isn't next to the files there.
    """
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
    return base / relative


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
        self.set_icon()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)   # run on_close when the window's X is clicked
        self.build_canvas(self.root)
        self.build_controls(self.root)
        self.root.resizable(False, False)   # fixed size: no dragging the edges, maximize button greyed out

    def set_icon(self):
        """
        Window and taskbar icon. Skipped quietly if the icon file is missing
        """
        if sys.platform == "win32":
            # without this, Windows groups the window under python.exe and shows Python's icon in the taskbar
            try:
                import ctypes
                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ArmSim")
            except (AttributeError, OSError):
                pass
        try:
            self.icon_image = tk.PhotoImage(file=str(resource_path("assets/icon.png")))   # keep a reference or Tk drops it
            self.root.iconphoto(True, self.icon_image)
        except tk.TclError:
            pass

    def on_close(self):
        """
        Window closed: stop a running sweep's timer before tearing down Tk, so it doesn't fire into a destroyed window
        """
        if self.anim is not None and self.anim.event_source is not None:
            self.anim.event_source.stop()
        self.playing = False
        self.root.quit()        # leave mainloop
        self.root.destroy()     # then free the window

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
        self.controls_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(12, 8))   # (top, bottom) gap; top keeps +Y off the plot
        # share spare width evenly between the 6 columns instead of leaving it all on the right
        for column in range(6):
            self.controls_frame.columnconfigure(column, weight=1)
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

        self.motion_widgets = []    # checkboxes that change the sweep, locked while it plays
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
            self.motion_widgets += [elbow_box, ghost_box]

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
        self.motion_widgets.append(cart_button)

        # export gif button
        export_button = tk.Button(self.controls_frame, text="Export", command=self.on_export)
        export_button.grid(row=len(self.arm.links), column=5, padx=5, pady=5)

        # mode: Manual (move the arm, set points) or Animate (play and export), on its own row under the buttons
        self.mode_var = tk.StringVar(value="manual")
        mode_frame = tk.Frame(self.controls_frame)
        mode_frame.grid(row=len(self.arm.links) + 1, column=0, columnspan=6, sticky="w", padx=5)
        tk.Label(mode_frame, text="Mode:").pack(side=tk.LEFT)
        for text, value in (("Manual", "manual"), ("Animate", "animate")):
            tk.Radiobutton(mode_frame, text=text, variable=self.mode_var, value=value,
                           command=self.on_mode_change).pack(side=tk.LEFT)

        # status text, on its own row under the mode (export progress and save location)
        self.status_var = tk.StringVar(value="Manual mode: click the plot or jog to set Start and End, then switch to Animate to play or export")
        # width=1 + sticky="ew": the label always fills the whole row, whatever the text length.
        # A label that shrinks to fit short text leaves the old longer text unerased while the export
        # loop blocks Tk, and one that grows to fit long text would push the fixed-size window wider
        status_label = tk.Label(self.controls_frame, textvariable=self.status_var, anchor="w", width=1)
        status_label.grid(row=len(self.arm.links) + 2, column=0, columnspan=6, sticky="ew", padx=5)

        # manual move frame
        self.jog_frame = tk.Frame(master=self.controls_frame)
        self.jog_frame.grid(row=0, rowspan=len(self.arm.links), column=3, columnspan=3, padx=20)
        # hand position read out
        self.hand_readout = tk.StringVar(value="")
        hand_label = tk.Label(self.jog_frame, textvariable=self.hand_readout, anchor="w")
        hand_label.grid(row=3, column=0, columnspan=3, padx=5)      # no sticky: centred under the pad
        # jog buttons
        jog_x_r = tk.Button(self.jog_frame, text="+X", command=lambda: self.jog(1, 0))
        jog_x_r.grid(row=1, column=2)
        jog_x_l = tk.Button(self.jog_frame, text="-X", command=lambda: self.jog(-1, 0))
        jog_x_l.grid(row=1, column=0)
        jog_y_up = tk.Button(self.jog_frame, text="+Y", command=lambda: self.jog(0, 1))
        jog_y_up.grid(row=0, column=1)
        jog_y_down = tk.Button(self.jog_frame, text="-Y", command=lambda: self.jog(0, -1))
        jog_y_down.grid(row=2, column=1)
        # step size, to the right of +X with a small label above it
        tk.Label(self.jog_frame, text="Step").grid(row=0, column=3, sticky="s", padx=(10, 0))
        self.jog_step = tk.Spinbox(self.jog_frame, values=(0.1, 0.01, 0.05, 0.25), width=5, state="readonly")
        self.jog_step.grid(row=1, column=3, padx=(10, 0))
        # setpoints
        set_start_btn = tk.Button(self.jog_frame, text="Set Start", command=lambda: self.set_point("start"))
        set_start_btn.grid(row=5, column=0, sticky="w", padx=5)
        set_end_btn = tk.Button(self.jog_frame, text="Set End", command=lambda: self.set_point("end"))
        set_end_btn.grid(row=5, column=2, sticky="w", padx=5)

        # which widgets each mode turns on (the other mode greys them out)
        self.manual_widgets = (self.angle_sliders + self.length_sliders
                               + [clear_button, jog_x_r, jog_x_l, jog_y_up, jog_y_down,
                                  self.jog_step, set_start_btn, set_end_btn])
        self.animate_widgets = [play_button, export_button]

        # colours a slider goes back to when it's unlocked (locked ones are drawn grey)
        self.slider_fg = self.angle_sliders[0].cget("fg")
        self.slider_trough = self.angle_sliders[0].cget("troughcolor")

        # a greyed-out widget ignores clicks silently, so listen for the click itself and explain why
        for slider in self.angle_sliders + self.length_sliders:
            slider.bind("<Button-1>", lambda e: self.on_locked_click(
                e, "Animate mode: sliders are locked. Switch to Manual to move the arm"), add="+")
        for widget in (jog_x_r, jog_x_l, jog_y_up, jog_y_down, self.jog_step):
            widget.bind("<Button-1>", lambda e: self.on_locked_click(
                e, "Animate mode: jog is locked. Switch to Manual to move the arm"), add="+")
        for widget in (set_start_btn, set_end_btn, clear_button):
            widget.bind("<Button-1>", lambda e: self.on_locked_click(
                e, "Animate mode: can't change Start/End points. Switch to Manual to change them"), add="+")
        for widget in self.animate_widgets:
            widget.bind("<Button-1>", lambda e: self.on_locked_click(
                e, "Manual mode: switch to Animate to Play or Export"), add="+")
        for widget in self.motion_widgets:
            widget.bind("<Button-1>", lambda e: self.on_locked_click(
                e, "Sweep playing: wait for it to finish before changing elbow, ghost or Cartesian"), add="+")

        self.apply_mode()

    def on_locked_click(self, event, message):
        """
        Click on any control: if it's greyed out by the current mode, say why in the status line
        """
        if str(event.widget.cget("state")) == "disabled":
            self.show_status(message)

    def on_mode_change(self):
        """
        Mode radio button clicked. Not allowed mid-sweep: the sliders would fight the animation
        """
        if self.playing:
            self.mode_var.set("animate")
            self.show_status("Can't switch mode while a sweep is playing")
            return
        self.apply_mode()
        if self.mode_var.get() == "manual":
            self.show_status("Manual mode: click the plot or jog to set Start and End")
        else:
            self.show_status("Animate mode: sliders, jog and points are locked. Play or Export the sweep")

    def apply_mode(self):
        """
        Grey out the widgets that don't belong to the current mode
        """
        manual = self.mode_var.get() == "manual"
        for widget in self.manual_widgets:
            self.set_enabled(widget, manual)
        for widget in self.animate_widgets:
            self.set_enabled(widget, not manual)

    def set_enabled(self, widget, enabled):
        """
        Enable or grey out one widget. The step Spinbox goes back to readonly (arrows only) rather than typeable
        """
        if not enabled:
            widget.config(state="disabled")
        elif widget is self.jog_step:
            widget.config(state="readonly")
        else:
            widget.config(state="normal")

        # a disabled Scale looks almost the same as a live one, so grey its text and trough too
        if isinstance(widget, tk.Scale):
            if enabled:
                widget.config(fg=self.slider_fg, troughcolor=self.slider_trough)
            else:
                widget.config(fg="gray60", troughcolor=widget.cget("bg"))

    def on_click(self, event):
        """
        Mouse click on the plot: store target and pass to solve_and_apply, on success shift move end point to start point
        """
        # clicked outside the plot area
        if event.inaxes != self.view.ax:
            return

        # escape if animation already playing
        if self.playing:
            self.show_status("Sweep playing: can't change Start/End points until it finishes")
            return

        if self.mode_var.get() != "manual":
            self.show_status("Animate mode: can't change Start/End points. Switch to Manual to change them")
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
        self.refresh_path()             # shows or hides the ghost's route
        self.canvas.draw_idle()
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
        self.ghost_start, self.ghost_delta = self.plan_ghost_sweep(self.delta)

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
        for widget in self.motion_widgets:      # toggling these mid-sweep makes the arm jump
            self.set_enabled(widget, False)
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

    def plan_ghost_sweep(self, delta):
        """
        Joint sweep for the opposite elbow, turning the same way round as the arm's sweep (delta)
        """
        ghost_start, ghost_delta = self.plan_joint_sweep(self.ghost_solver)
        # near 180 degrees the two plans could otherwise pick opposite directions
        # and the ghost would sweep across the far side
        diff = ghost_delta - delta
        diff = (diff + np.pi) % (2 * np.pi) - np.pi     # wrap the difference, not the delta
        return ghost_start, delta + diff

    def sweep_points(self, start_array, delta):
        """
        Hand positions along a joint sweep, one per frame
        """
        point_list = []
        for t in np.linspace(0, 1, self.n_frames):
            angles = start_array + t * delta
            point_list.append(self.arm.positions_for(angles)[-1])
        return np.array(point_list)

    def ghost_path_points(self):
        """
        Hand route of the ghost's joint sweep, or None if there's nothing to show
        (no ghost, Cartesian mode where the ghost follows the same line, or no valid sweep)
        """
        if len(self.arm.links) != 2 or not self.ghost_var.get() or self.cartesian_var.get():
            return None
        plan = self.plan_joint_sweep(self.solver)
        if plan is None:
            return None
        _, delta = plan
        ghost_start, ghost_delta = self.plan_ghost_sweep(delta)
        return self.sweep_points(ghost_start, ghost_delta)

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
        return self.sweep_points(start_array, delta)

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
            for widget in self.motion_widgets:          # sweep over: unlock elbow, ghost, Cartesian
                self.set_enabled(widget, True)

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
        self.show_status(f"Saved {path.name} to Pictures\\ArmSim")   # short enough to fit the status line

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

        self.view.set_ghost_path(self.ghost_path_points())

    def sync_sliders_from_arm(self):
        """
        Map the arm angles onto the angle sliders
        """
        angles = self.arm.get_angles()
        for slider, angle in zip(self.angle_sliders, angles):
            deg = np.degrees(angle)
            deg = (deg + 180) % 360 - 180   # wrap radians to degrees [-180, 180)
            # a greyed-out (Animate mode) slider ignores set(), so enable it just long enough to move it
            state = slider.cget("state")
            slider.config(state="normal")
            slider.set(deg)
            slider.config(state=state)
        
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
