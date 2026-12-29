import sys
import numpy as np
import tkinter as tk
from datetime import datetime
from pathlib import Path

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.animation import FuncAnimation, PillowWriter

from arm import Arm, Link
from solver import IKSolver
from view import ArmView
from tooltip import Tooltip


SINGULARITY_HELP = (
    "A singularity is a pose where the elbow is straight or fully folded. There, the hand can't "
    "move in one direction (along the arm), however fast the joints turn.\n\n"
    "Nearby, a straight-line move needs the joints to spin very fast, so real robots stop with an alarm. "
    "Joint moves are fine: each joint just turns smoothly to its next angle.\n\n"
    "Check to shade the zones amber, mark risky straight-line stretches orange, "
    "and stop Cartesian sweeps that enter them (unless Smart solver is on)."
)
SMART_HELP = (
    "Gets straight-line (Cartesian) sweeps through singularities instead of stopping there.\n\n"
    "Wherever a joint would have to turn faster than 200°/s, the sweep slows down so it doesn't. "
    "The hand still follows the same line, it just takes longer.\n\n"
    "Joint sweeps never need it: even a half turn peaks below 200°/s."
)
SPEED_HELP = (
    "How fast each joint is turning during a sweep, and the fastest it has turned so far in that sweep.\n"
    "Red is over 200°/s, the speed Smart solver keeps straight-line sweeps under."
)
HAND_SPEED_HELP = (
    "How fast the hand is moving during a sweep, and the fastest it has moved so far in that sweep. "
    "A length of 1.0 counts as 1 meter.\n\n"
    "It comes from the Jacobian: hand velocity = J x joint speeds. The purple arrow on the plot points the way "
    "the hand is moving. It is longest at the sweep's top speed."
)
JACOBIAN_HELP = (
    "Shows the arm's Jacobian, live for its current pose.\n\n"
    "J (above the plot) turns joint speeds into hand velocity. One column per joint: how fast the hand moves "
    "in x (top) and y (bottom) when only that joint turns, in m/s for each rad/s.\n\n"
    "The inverse (beside the plot) goes the other way. One row per joint: how fast it must turn, in rad/s, to move "
    "the hand at 1 m/s in x (left) or y (right). Red is over 200°/s (3.49 rad/s). The numbers blow up near a "
    "singularity, and at one there is no inverse.\n\n"
    "With 3+ links many joint speeds give the same hand velocity. J⁺, the pseudoinverse, picks the smallest set."
)
PHYSICS_HELP = (
    "Gives the links mass and shows the torque each joint needs to hold the arm still against gravity, "
    "in place of the joint speeds.\n\n"
    "Set each link's mass next to its sliders. A length of 1.0 counts as 1 meter."
)
GRAVITY_HELP = (
    "Checked: gravity pulls down on the plot (9.81 m/s²).\n"
    "Unchecked: no pull along the plot, like an arm lying flat on a table, so holding still takes no torque."
)
TORQUE_HELP = (
    "The torque each joint's motor needs to hold the arm still in this pose. Positive is counterclockwise.\n\n"
    "Peak is the largest since the last sweep started, or since a mass, the payload, gravity or a length changed.\n\n"
    "It counts only weight. Speeding up and slowing down in a sweep would take extra torque, which isn't included."
)
MASS_HELP = "This link's mass, 0 to 20 kg. Its weight pulls at the link's middle."
PAYLOAD_HELP = "Mass the hand is carrying, 0 to 20 kg. Its weight pulls at the hand."
ELBOW_HELP = (
    "A 2-link arm can reach most points two ways: with the elbow bent one way or the other, "
    "like mirror images. Check to switch which one the arm uses.\n\n"
    "Both put the hand in the same place, but the arcs between points (joint sweeps) can differ."
)
GHOST_HELP = (
    "Shows the other elbow solution as a faint arm: what the arm would look like with Flip elbow toggled.\n\n"
    "In joint sweeps its route is drawn as a faint blue dotted line. It can differ from the arm's "
    "when the links have different lengths."
)
MODE_HELP = {
    "manual": "Manual: move the arm with the sliders, the jog pad or by clicking the plot, and build the path "
              "of points. Play and Export are locked.",
    "animate": "Animate: play the path or export it as a GIF. The sliders, jog pad and point editing are locked "
               "so they can't fight the animation.",
}
CARTESIAN_HELP = (
    "How the arm travels between points.\n\n"
    "Unchecked (joint sweep): all the joints turn together from one pose to the next, easing in and out. "
    "The hand follows a curve (the dotted arc), and it never trips over singularities.\n\n"
    "Checked (Cartesian): the hand moves in a straight line, with IK solved on every frame. "
    "The joints speed up and slow down to keep it straight, so a line through the hole near the base "
    "or past full reach is impossible (drawn red)."
)
METER_HELP = (
    "How far the elbow is from straight or fully folded: 90° is as far as possible, 0° is singular.\n"
    "Green is clear, amber is inside the caution zone (under 15°), red is very close (under 5°)."
)
LINKS_HELP = (
    "Add a link to the end of the arm, or take the last one off. 2 to 6 links.\n\n"
    "Scroll the slider area to reach the links that don't fit."
)
# why some tools are grayed out with 3+ links: shown when hovering over them or clicking them
MANY_ELBOWS = (
    "Grayed out with 3+ links.\n\n"
    "A 2-link arm has exactly two ways to reach a point, so there is one other elbow to flip to or show. "
    "With 3 or more links there are infinitely many ways, so there is no single \"other\" one."
)
MANY_METER_HELP = (
    "How close the arm is to a singularity, where every link lies along one line.\n\n"
    "It compares the hand's slowest direction with its fastest, for the same joint speeds, using the Jacobian. "
    "At 0% there is a direction the hand can't move in at all.\n\n"
    "Green is clear, amber is close (under 5%), red is very close (under 2%). The bar is full at 50%."
)
MANY_SINGULARITIES = (
    "Grayed out with 3+ links.\n\n"
    "The zones and the alarm judge the arm by its one elbow angle, and each angle matches one distance from the "
    "base. That's what the zones on the plot are.\n\n"
    "Longer arms can still be singular, but only when every link lies along one line. That depends on all the "
    "joints together, so there is no fixed zone to draw. The Singularity meter still works, and so does Smart solver."
)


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
        # singularity zones, as the elbow's distance in degrees from straight (0) or fully folded (180)
        self.caution_margin = 15                        # inside this: amber band, orange path, alarm on straight-line moves
        self.danger_margin = 5                          # inside this: the meter turns red
        # the same limits for the meter with 3+ links, as Arm.direction_ratio. A 2-link arm close to straight has
        # about these ratios at 15 and 5 degrees
        self.caution_ratio = 0.05
        self.danger_ratio = 0.02
        self.full_ratio = 0.5                           # full bar: most poses are below this
        self.view.caution_margin = None                 # zone hidden until Singularity warnings is checked
        # taught path: P1 -> P2 -> P3 ...
        self.last_target = None                         # point the hand is held on when a length changes, or None
        self.points = []                                # taught (x, y) points, in path order
        self.poses = []                                 # joint angles each point was taught with (used with 3+ links)
        self.selected = None                            # index of the point picked in the list, or None
        self.last_arcs = {}                             # last good joint arc per segment, keyed by its two points
        self.frames = []                                # every frame of the sweep, built by prepare_sweep
        # animation playing
        self.playing = False                            # playing status
        self.anim = None                                # holds FuncAnimation for player
        self.n_frames = 60                              # number of frames to divide one segment (Smart solver can add more)
        self.frame_ms = 25                              # milliseconds each frame is shown for
        self.speed_limit = 200                          # degrees/s: Smart solver keeps every joint under this
        self.view.inverse_limit = np.radians(self.speed_limit)      # inverse Jacobian entries over this are red
        self.peak_speeds = np.zeros(len(arm.links))     # fastest each joint has turned in the current sweep, degrees/s
        self.peak_hand_speed = 0.0                      # fastest the hand has moved in the current sweep, m/s
        self.peak_torques = np.zeros(len(arm.links))    # each joint's largest holding torque so far, N*m, signed
        self.gravity = 9.81                             # m/s^2, when Gravity is checked
        self.max_mass = 20                              # kg: most a link or the payload can be
        self.top_hand_speed = 0.0                       # fastest it will move in the whole sweep: sizes the arrow
        # export settings
        self.total_frames = self.n_frames               # frames in the current sweep (doubled for export's return trip)
        # links that can be added or removed while running
        self.min_links = 2
        self.max_links = 6
        # setup Tk app
        self.root = tk.Tk()
        self.root.title("ArmSim")
        self.set_icon()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)   # run on_close when the window's X is clicked
        self.build_canvas(self.root)
        self.build_controls(self.root)
        self.root.resizable(False, False)   # fixed size: no dragging the edges, maximize button grayed out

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
        # plot on the left, taught-points panel on the right
        self.top_frame = tk.Frame(master=parent)
        self.top_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.canvas = FigureCanvasTkAgg(self.view.fig, master=self.top_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect('button_press_event', self.on_click)
        self.build_points_panel(self.top_frame)

    def build_points_panel(self, parent):
        """
        List of taught points with buttons to reorder and delete them
        """
        panel = tk.Frame(master=parent)
        panel.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 12), pady=12)
        tk.Label(panel, text="Points", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        # exportselection=False: clicking elsewhere (e.g. the Step box) doesn't clear the list's selection
        self.point_list = tk.Listbox(panel, width=18, height=4, exportselection=False,
                                     activestyle="none", font=("Consolas", 10))
        self.point_list.pack(fill=tk.Y, expand=True)       # starts small and stretches: the speed rows below need room
        self.point_list.bind("<<ListboxSelect>>", self.on_point_select)

        buttons = tk.Frame(panel)
        buttons.pack(fill=tk.X, pady=(6, 0))
        self.up_btn = tk.Button(buttons, text="Up", width=5, command=lambda: self.move_point(-1))
        self.up_btn.pack(side=tk.LEFT)
        self.down_btn = tk.Button(buttons, text="Down", width=5, command=lambda: self.move_point(1))
        self.down_btn.pack(side=tk.LEFT, padx=4)
        self.delete_btn = tk.Button(buttons, text="Delete", width=6, command=self.delete_point)
        self.delete_btn.pack(side=tk.LEFT)
        self.panel_widgets = [self.point_list, self.up_btn, self.down_btn, self.delete_btn]

        # Physics swaps the speed table for the torque table, and brings up Gravity and the mass boxes
        options = tk.Frame(panel)
        options.pack(fill=tk.X, pady=(8, 0))
        self.physics_var = tk.BooleanVar(value=False)
        physics_box = tk.Checkbutton(options, text="Physics", variable=self.physics_var, command=self.on_physics_toggle)
        physics_box.pack(side=tk.LEFT)
        self.gravity_var = tk.BooleanVar(value=True)
        self.gravity_box = tk.Checkbutton(options, text="Gravity", variable=self.gravity_var, command=self.on_load_change)
        self.panel_tips = [Tooltip(physics_box, PHYSICS_HELP), Tooltip(self.gravity_box, GRAVITY_HELP)]
        self.build_speed_readout(panel)
        self.build_torque_readout(panel)

    def build_speed_readout(self, parent):
        """
        Table under the points list: one row per joint with its speed now and its peak in the current sweep
        """
        table = tk.Frame(parent)
        table.pack(fill=tk.X)
        title = tk.Label(table, text="Joint speed (°/s)", font=("TkDefaultFont", 10, "bold"))
        title.grid(row=0, column=0, columnspan=3, sticky="w")
        tk.Label(table, text="now").grid(row=1, column=1, sticky="e")
        tk.Label(table, text="peak").grid(row=1, column=2, sticky="e")
        self.speed_table = table
        self.speed_rows = []        # every widget in the joint rows, so they can be replaced
        self.speed_labels = []      # (now, peak) labels per joint
        self.speed_fg = title.cget("fg")
        self.speed_tooltip = Tooltip(title, SPEED_HELP)
        # the hand's row sits below the last joint, however many there are
        hand_row = self.max_links + 2
        hand_title = tk.Label(table, text="Hand (m/s)")
        hand_title.grid(row=hand_row, column=0, sticky="w")
        table.columnconfigure(0, minsize=hand_title.winfo_reqwidth())   # same width when the row is hidden
        self.hand_speed_tooltip = Tooltip(hand_title, HAND_SPEED_HELP)
        self.hand_speed_labels = []     # (now, peak)
        for column in (1, 2):
            label = tk.Label(table, text="0.00", width=6, anchor="e", font=("Consolas", 10))
            label.grid(row=hand_row, column=column, sticky="e")
            self.hand_speed_labels.append(label)
        self.hand_row_widgets = [hand_title] + self.hand_speed_labels
        for widget in self.hand_row_widgets:
            widget.grid_remove()        # hidden until Hand velocity is checked; grid() brings it back in place
        self.build_speed_rows()

    def build_speed_rows(self):
        """
        One row per joint in the speed table. Called again when a link is added or removed
        """
        for widget in self.speed_rows:
            widget.destroy()
        self.speed_rows = []
        self.speed_labels = []
        self.add_joint_rows(self.speed_table, self.speed_rows, self.speed_labels)

    def build_torque_readout(self, parent):
        """
        The table that takes the speed table's place while Physics is checked: each joint's holding torque, and the payload
        """
        self.torque_table = tk.Frame(parent)        # not packed yet: on_physics_toggle does that
        title = tk.Label(self.torque_table, text="Holding torque (N·m)", font=("TkDefaultFont", 10, "bold"))
        title.grid(row=0, column=0, columnspan=3, sticky="w")
        tk.Label(self.torque_table, text="now").grid(row=1, column=1, sticky="e")
        tk.Label(self.torque_table, text="peak").grid(row=1, column=2, sticky="e")
        # same width as the speed table, so swapping them doesn't resize the window
        self.torque_table.columnconfigure(0, weight=1, minsize=self.speed_table.columnconfigure(0)["minsize"])
        # the payload's row sits below the last joint, however many there are
        payload_row = self.max_links + 2
        payload_title = tk.Label(self.torque_table, text="Payload (kg)")
        payload_title.grid(row=payload_row, column=0, columnspan=2, sticky="w")
        payload_box = self.mass_box(self.torque_table, self.arm, "payload")
        payload_box.grid(row=payload_row, column=2, sticky="e")
        self.panel_tips += [Tooltip(title, TORQUE_HELP), Tooltip(payload_title, PAYLOAD_HELP),
                            Tooltip(payload_box, PAYLOAD_HELP)]
        self.torque_rows = []
        self.torque_labels = []
        self.build_torque_rows()

    def build_torque_rows(self):
        """
        One row per joint in the torque table. Called again when a link is added or removed
        """
        for widget in self.torque_rows:
            widget.destroy()
        self.torque_rows = []
        self.torque_labels = []
        self.add_joint_rows(self.torque_table, self.torque_rows, self.torque_labels)
        self.peak_torques = np.zeros(len(self.arm.links))

    def add_joint_rows(self, table, widgets, labels):
        """
        Add a "Joint N" row with now and peak numbers per joint to a table.
        Every widget goes in the widgets list, and each joint's (now, peak) labels in the labels list
        """
        for i in range(len(self.arm.links)):
            name = tk.Label(table, text=f"Joint {i + 1}")
            name.grid(row=i + 2, column=0, sticky="w")
            row = []
            for column in (1, 2):
                label = tk.Label(table, text="0", width=6, anchor="e", font=("Consolas", 10))
                label.grid(row=i + 2, column=column, sticky="e")
                row.append(label)
            labels.append(row)
            widgets += [name] + row

    def mass_box(self, parent, owner, name):
        """
        A box for a mass in kg: arrows step by 0.5, or type a number. It sets owner's attribute called name
        (a link's mass, or the arm's payload) as soon as the number makes sense
        """
        box = tk.Spinbox(parent, from_=0, to=self.max_mass, increment=0.5, format="%.1f", width=5)

        def show_value():
            box.delete(0, tk.END)
            box.insert(0, f"{getattr(owner, name):g}")

        def read(_=None):
            try:
                value = float(box.get())
            except ValueError:
                return                      # half-typed or not a number: keep the last good mass
            if 0 <= value <= self.max_mass and value != getattr(owner, name):
                setattr(owner, name, value)
                self.on_load_change()

        def finish(_=None):
            read()
            show_value()                    # anything that wasn't accepted goes back to the mass in use

        show_value()
        box.config(command=read)
        box.bind("<KeyRelease>", read)
        box.bind("<Return>", finish)
        box.bind("<FocusOut>", finish)
        return box

    def build_controls(self, parent):
        """
        Everything under the plot: link sliders, jog pad, buttons, mode row and status line
        """
        self.controls_frame = tk.Frame(master=parent)
        self.controls_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(12, 8))   # (top, bottom) gap; top keeps +Y off the plot
        # share spare width evenly between the 6 columns instead of leaving it all on the right
        for column in range(6):
            self.controls_frame.columnconfigure(column, weight=1)
        self.build_link_area(self.controls_frame)

        self.motion_widgets = []    # checkboxes that change the sweep, locked while it plays
        self.tooltips = []          # hover info boxes (kept so they aren't garbage-collected)
        self.two_link_tips = []     # (tooltip, normal text, text with 3+ links) for tools that need exactly 2 links
        self.elbow_var = tk.BooleanVar(value=False)
        elbow_box = tk.Checkbutton(
            self.controls_frame,
            text="Flip elbow",
            variable=self.elbow_var,
            command=self.on_elbow_toggle
        )
        elbow_box.grid(row=1, column=0, columnspan=1, sticky="w", padx=5)
        self.add_two_link_tip(elbow_box, ELBOW_HELP, MANY_ELBOWS)
        self.ghost_var = tk.BooleanVar(value=False)
        ghost_box = tk.Checkbutton(
            self.controls_frame,
            text="Show ghost",
            variable=self.ghost_var,
            command=self.on_ghost_toggle
        )
        ghost_box.grid(row=1, column=1, columnspan=1, sticky="w", padx=5)
        self.add_two_link_tip(ghost_box, GHOST_HELP, MANY_ELBOWS)
        self.motion_widgets += [elbow_box, ghost_box]

        # clear start and end points button
        clear_button = tk.Button(self.controls_frame, text="Clear points", command=self.on_clear)
        clear_button.grid(row=1, column=2, padx=5, pady=5)

        # play animation from start and end points button
        play_button = tk.Button(self.controls_frame, text="Play", command=self.on_play)
        play_button.grid(row=1, column=3, padx=5, pady=5)

        # cartesian mode button
        self.cartesian_var = tk.BooleanVar(value=False)
        cart_button = tk.Checkbutton(self.controls_frame, text="Cartesian Mode", variable=self.cartesian_var, command=self.on_cartesian_toggle)
        cart_button.grid(row=1, column=4, padx=5, pady=5)
        self.motion_widgets.append(cart_button)
        self.tooltips.append(Tooltip(cart_button, CARTESIAN_HELP))

        # export gif button
        export_button = tk.Button(self.controls_frame, text="Export", command=self.on_export)
        export_button.grid(row=1, column=5, padx=5, pady=5)

        # mode: Manual (move the arm, set points) or Animate (play and export), on its own row under the buttons
        self.mode_var = tk.StringVar(value="manual")
        mode_frame = tk.Frame(self.controls_frame)
        mode_frame.grid(row=2, column=0, columnspan=6, sticky="ew", padx=5)
        tk.Label(mode_frame, text="Mode:").pack(side=tk.LEFT)
        for text, value in (("Manual", "manual"), ("Animate", "animate")):
            radio = tk.Radiobutton(mode_frame, text=text, variable=self.mode_var, value=value,
                                   command=self.on_mode_change)
            radio.pack(side=tk.LEFT)
            self.tooltips.append(Tooltip(radio, MODE_HELP[value]))

        # singularity warnings on/off: the amber bands, orange path stretches, Play warning and alarm-stop.
        # The meter stays either way, as a plain readout. Locked while a sweep plays, like the other motion settings
        self.sing_var = tk.BooleanVar(value=False)
        sing_box = tk.Checkbutton(mode_frame, text="Singularity warnings", variable=self.sing_var,
                                  command=self.on_sing_toggle)
        sing_box.pack(side=tk.LEFT, padx=(15, 0))
        self.motion_widgets.append(sing_box)
        self.add_two_link_tip(sing_box, SINGULARITY_HELP, MANY_SINGULARITIES)   # hover to learn what a singularity is

        # smart solver on/off: slow straight-line sweeps down near singularities instead of alarm-stopping
        self.smart_var = tk.BooleanVar(value=False)
        smart_box = tk.Checkbutton(mode_frame, text="Smart solver", variable=self.smart_var,
                                   command=self.on_smart_toggle)
        smart_box.pack(side=tk.LEFT, padx=(8, 0))
        self.motion_widgets.append(smart_box)
        self.tooltips.append(Tooltip(smart_box, SMART_HELP))

        # add or remove links, at the right end of the mode row
        self.add_link_btn = tk.Button(mode_frame, text="+", width=2, command=self.add_link)
        self.links_label = tk.Label(mode_frame, text="", width=8)
        self.remove_link_btn = tk.Button(mode_frame, text="-", width=2, command=self.remove_link)
        self.remove_link_btn.pack(side=tk.LEFT, padx=(12, 0))
        self.links_label.pack(side=tk.LEFT)
        self.add_link_btn.pack(side=tk.LEFT)
        self.tooltips += [Tooltip(w, LINKS_HELP) for w in (self.remove_link_btn, self.links_label, self.add_link_btn)]

        # optional readouts. They only change what's drawn, not the motion, so they stay unlocked during a sweep
        self.hand_var = tk.BooleanVar(value=False)
        hand_box = tk.Checkbutton(mode_frame, text="Hand velocity", variable=self.hand_var, command=self.on_hand_toggle)
        hand_box.pack(side=tk.LEFT, padx=(12, 0))
        self.tooltips.append(Tooltip(hand_box, HAND_SPEED_HELP))
        self.jacobian_var = tk.StringVar(value="off")
        jacobian_button = tk.Menubutton(mode_frame, text="Jacobian", indicatoron=True, relief=tk.RAISED)
        jacobian_menu = tk.Menu(jacobian_button, tearoff=False)
        for text, value in (("Off", "off"), ("J", "j"), ("J and inverse", "both")):
            jacobian_menu.add_radiobutton(label=text, variable=self.jacobian_var, value=value,
                                          command=self.on_jacobian_change)
        jacobian_button.config(menu=jacobian_menu)
        jacobian_button.pack(side=tk.LEFT, padx=(6, 0))
        self.tooltips.append(Tooltip(jacobian_button, JACOBIAN_HELP))
        # this row is long. Fill the window's width without asking for more, or the grid stretches the whole window
        mode_frame.config(width=1, height=max(widget.winfo_reqheight() for widget in mode_frame.winfo_children()))
        mode_frame.pack_propagate(False)

        # status text, on its own row under the mode (export progress and save location)
        self.status_var = tk.StringVar(value="Manual mode: click the plot, or jog and Add point, to build a path. Then switch to Animate to play it")
        # width=1 + sticky="ew": the label always fills the whole row, whatever the text length.
        # A label that shrinks to fit short text leaves the old longer text unerased while the export
        # loop blocks Tk, and one that grows to fit long text would push the fixed-size window wider
        status_label = tk.Label(self.controls_frame, textvariable=self.status_var, anchor="w", width=1)
        status_label.grid(row=3, column=0, columnspan=6, sticky="ew", padx=5)

        # manual move frame
        self.jog_frame = tk.Frame(master=self.controls_frame)
        self.jog_frame.grid(row=0, column=3, columnspan=3, padx=20)
        # hand position read out
        self.hand_readout = tk.StringVar(value="")
        hand_label = tk.Label(self.jog_frame, textvariable=self.hand_readout, anchor="w")
        hand_label.grid(row=3, column=0, columnspan=3, padx=5)      # no sticky: centered under the pad
        # singularity meter: a bar that shrinks and changes color as the elbow nears straight or fully folded
        meter_frame = tk.Frame(self.jog_frame)
        meter_frame.grid(row=4, column=0, columnspan=4, pady=(2, 4))
        self.meter_label = tk.Label(meter_frame, text="Singularity")
        self.meter_label.pack(side=tk.LEFT)
        self.meter = tk.Canvas(meter_frame, width=90, height=10, highlightthickness=1,
                               highlightbackground="gray60", bg="white")
        self.meter.pack(side=tk.LEFT, padx=4)
        self.add_two_link_tip(self.meter_label, METER_HELP, MANY_METER_HELP)
        self.add_two_link_tip(self.meter, METER_HELP, MANY_METER_HELP)
        self.meter_bar = self.meter.create_rectangle(0, 0, 0, 10, width=0)
        self.meter_text = tk.StringVar(value="")
        tk.Label(meter_frame, textvariable=self.meter_text, width=4, anchor="w").pack(side=tk.LEFT)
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
        # record points at the hand: append a new one, or overwrite the one selected in the list
        add_point_btn = tk.Button(self.jog_frame, text="Add point", command=self.add_point)
        add_point_btn.grid(row=5, column=0, columnspan=2, sticky="w", padx=5)
        update_point_btn = tk.Button(self.jog_frame, text="Update point", command=self.update_point)
        update_point_btn.grid(row=5, column=2, columnspan=2, sticky="w", padx=5)

        # tools that only make sense with exactly 2 links
        self.two_link_widgets = [elbow_box, ghost_box, sing_box]
        self.remembered_checks = None        # Show ghost and Singularity warnings as they were before the 3rd link

        # which widgets each mode turns on (the other mode grays them out). Manual also has the link sliders
        self.manual_widgets = ([clear_button, jog_x_r, jog_x_l, jog_y_up, jog_y_down,
                                self.jog_step, add_point_btn, update_point_btn]
                               + self.panel_widgets)
        self.animate_widgets = [play_button, export_button]

        # a grayed-out widget ignores clicks silently, so listen for the click itself and explain why
        for widget in (jog_x_r, jog_x_l, jog_y_up, jog_y_down, self.jog_step):
            widget.bind("<Button-1>", lambda e: self.on_locked_click(
                e, "Animate mode: jog is locked. Switch to Manual to move the arm"), add="+")
        for widget in [add_point_btn, update_point_btn, clear_button] + self.panel_widgets:
            widget.bind("<Button-1>", lambda e: self.on_locked_click(
                e, "Animate mode: can't change points. Switch to Manual to change them"), add="+")
        for widget in self.animate_widgets:
            widget.bind("<Button-1>", lambda e: self.on_locked_click(
                e, "Manual mode: switch to Animate to Play or Export"), add="+")
        for widget in self.motion_widgets:
            widget.bind("<Button-1>", lambda e: self.on_locked_click(e, self.why_locked(e.widget)), add="+")
        for widget in (self.remove_link_btn, self.add_link_btn):
            widget.bind("<Button-1>", lambda e: self.on_locked_click(e, self.why_locked(e.widget)), add="+")

        self.update_link_tools()
        self.apply_mode()

    def build_link_area(self, parent):
        """
        Scrollable area for the link sliders. Its height is fixed, so the window keeps its size however many links
        """
        area = tk.Frame(parent)
        area.grid(row=0, column=0, columnspan=3, sticky="nsew")
        self.link_canvas = tk.Canvas(area, highlightthickness=0)
        scrollbar = tk.Scrollbar(area, orient=tk.VERTICAL, command=self.link_canvas.yview)
        self.link_canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.link_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        # Tk can't scroll a Frame directly, so the rows live in a Frame shown inside a Canvas, which can
        self.link_rows = tk.Frame(self.link_canvas)
        rows_id = self.link_canvas.create_window(0, 0, window=self.link_rows, anchor="nw")
        self.link_canvas.bind("<Configure>", lambda e: self.link_canvas.itemconfigure(rows_id, width=e.width))
        for column in range(3):
            self.link_rows.columnconfigure(column, weight=1)

        self.angle_sliders = []
        self.length_sliders = []
        self.slider_degrees = []    # last known value of each angle slider, to tell a user's drag from our own set()
        self.build_link_rows()
        # colors a slider goes back to when it's unlocked (locked ones are drawn gray)
        self.slider_fg = self.angle_sliders[0].cget("fg")
        self.slider_trough = self.angle_sliders[0].cget("troughcolor")

        self.link_rows.update_idletasks()       # measure the rows, then make room for at least two
        row_height = self.link_rows.winfo_reqheight() / len(self.arm.links)
        self.link_canvas.configure(width=self.link_rows.winfo_reqwidth(), height=round(2 * row_height))

    def build_link_rows(self):
        """
        One row of angle and length sliders per link. Called again when a link is added or removed
        """
        for widget in self.link_rows.winfo_children():
            widget.destroy()
        self.angle_sliders = []
        self.length_sliders = []
        self.mass_frames = []       # one per link, shown while Physics is checked
        self.mass_tips = []
        for i, link in enumerate(self.arm.links):
            # column 0: name, with the mass under it
            name_frame = tk.Frame(self.link_rows)
            name_frame.grid(row=i, column=0, padx=5)
            tk.Label(name_frame, text=f"Link {i+1}").pack()
            mass_frame = tk.Frame(name_frame)
            mass_box = self.mass_box(mass_frame, link, "mass")
            mass_box.pack(side=tk.LEFT)
            tk.Label(mass_frame, text="kg").pack(side=tk.LEFT)
            self.mass_tips.append(Tooltip(mass_box, MASS_HELP))
            self.mass_frames.append(mass_frame)
            if self.physics_var.get():
                mass_frame.pack()

            # column 1: angle (degrees externally, radians internally)
            angle = tk.Scale(
                self.link_rows,
                from_=-180.0,
                to=180.0,
                resolution=0.1,
                orient=tk.HORIZONTAL,
                label="angle (deg)",
                command=self.update_plot
            )
            angle.grid(row=i, column=1, padx=5)
            self.angle_sliders.append(angle)

            # column 2: length
            length = tk.Scale(
                self.link_rows,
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

            for slider in (angle, length):
                slider.bind("<Button-1>", lambda e: self.on_locked_click(
                    e, "Animate mode: sliders are locked. Switch to Manual to move the arm"), add="+")
        self.slider_degrees = [0.0] * len(self.arm.links)
        self.sync_sliders_from_arm()            # sets the angle sliders and slider_degrees

        widgets = [self.link_canvas, self.link_rows]
        for widget in widgets:                  # the list grows as it goes, so this reaches every widget inside
            widget.bind("<MouseWheel>", self.on_link_scroll)
            if widget is not self.link_canvas:
                widgets += widget.winfo_children()
        self.link_rows.update_idletasks()
        self.link_canvas.configure(scrollregion=(0, 0, 0, self.link_rows.winfo_reqheight()))

    def on_link_scroll(self, event):
        """
        Mouse wheel over the link sliders: scroll them, if there are more than fit
        """
        if len(self.arm.links) > 2:
            self.link_canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")
        return "break"

    def add_two_link_tip(self, widget, text, many_links_text):
        """
        Tooltip for a tool that needs exactly 2 links: it explains itself, or why it's grayed out with 3+
        """
        self.two_link_tips.append((Tooltip(widget, text), text, many_links_text))

    def why_locked(self, widget):
        """
        Status line text for a grayed-out motion setting or link button
        """
        if self.playing:
            return "Sweep playing: wait for it to finish before changing these settings"
        if widget is self.add_link_btn:
            return f"{self.max_links} links is the most this arm can have"
        if widget is self.remove_link_btn:
            return f"The arm needs at least {self.min_links} links"
        return "Grayed out with 3+ links: this tool needs exactly one elbow. Hover over it to see why"

    def update_locks(self):
        """
        Lock the motion settings and link buttons while a sweep plays, and the 2-link tools when there are more links
        """
        count = len(self.arm.links)
        for widget in self.motion_widgets:
            self.set_enabled(widget, not self.playing and (count == 2 or widget not in self.two_link_widgets))
        self.set_enabled(self.add_link_btn, not self.playing and count < self.max_links)
        self.set_enabled(self.remove_link_btn, not self.playing and count > self.min_links)

    def update_link_tools(self):
        """
        Fit the 2-link tools to the number of links: with 3+ they are unchecked, grayed out and their hover text
        says why. Back at 2 links they return as they were
        """
        two_links = len(self.arm.links) == 2
        if not two_links and self.remembered_checks is None:
            self.remembered_checks = (self.ghost_var.get(), self.sing_var.get())
            self.ghost_var.set(False)
            self.sing_var.set(False)
            self.elbow_var.set(False)
        elif two_links and self.remembered_checks is not None:
            ghost, warnings = self.remembered_checks
            self.remembered_checks = None
            self.ghost_var.set(ghost)
            self.sing_var.set(warnings)
        self.view.caution_margin = self.caution_margin if self.sing_var.get() else None
        for tip, text, many_links_text in self.two_link_tips:
            tip.text = text if two_links else many_links_text
        self.links_label.config(text=f"{len(self.arm.links)} links")
        self.update_locks()

    def add_link(self):
        """
        + button: put a new link on the end of the arm, in line with the last one
        """
        if self.playing or len(self.arm.links) >= self.max_links:
            return
        # start each point's pose from how the arm reaches it now, with the new joint straight
        poses = []
        for k in range(len(self.points)):
            pose = self.pose_for(k)
            poses.append(np.append(self.poses[k] if pose is None else pose, 0.0))
        self.poses = poses
        self.arm.links.append(Link(1.0, 0.0))
        self.links_changed()
        self.link_canvas.yview_moveto(1)        # show the new link's sliders
        if len(self.arm.links) == 3:
            self.show_status("3 links: Flip elbow, Show ghost and Singularity warnings need exactly 2. Hover to see why")
        else:
            self.show_status(f"Link {len(self.arm.links)} added")

    def remove_link(self):
        """
        - button: take the last link off the arm
        """
        if self.playing or len(self.arm.links) <= self.min_links:
            return
        self.arm.links.pop()
        self.poses = [pose[:-1] for pose in self.poses]
        if len(self.arm.links) == 2:
            # carry on with the side the elbow is bent to now, whatever Flip elbow was before
            side = -1 if np.sin(self.arm.get_angles()[1]) < 0 else +1
            self.solver.elbow_choice = side
            self.ghost_solver.elbow_choice = -side
            self.elbow_var.set(side == -1)
        self.links_changed()
        self.show_status(f"Link {len(self.arm.links) + 1} removed"
                         + (": all tools are available again" if len(self.arm.links) == 2 else ""))

    def links_changed(self):
        """
        After adding or removing a link: rebuild the per-link rows and redraw everything for the new arm
        """
        self.last_target = None         # the hand has moved off the last clicked point
        self.last_arcs = {}             # arcs of the old arm
        self.build_torque_rows()        # before the sliders: making those redraws the arm, which fills this table in
        self.build_link_rows()
        self.build_speed_rows()
        self.reset_speeds()
        self.update_link_tools()
        self.view.set_target(None)
        self.view.setup_axes()
        self.points_changed()
        self.redraw_from_arm()
        self.apply_mode()               # the new sliders start unlocked, whatever the mode

    def on_locked_click(self, event, message):
        """
        Click on any control: if it's grayed out by the current mode, say why in the status line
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
            self.show_status("Manual mode: click the plot, or jog and Add point, to build a path")
        else:
            self.show_status("Animate mode: sliders, jog and points are locked. Play or Export the sweep")

    def apply_mode(self):
        """
        Gray out the widgets that don't belong to the current mode
        """
        manual = self.mode_var.get() == "manual"
        for widget in self.angle_sliders + self.length_sliders + self.manual_widgets:
            self.set_enabled(widget, manual)
        for widget in self.animate_widgets:
            self.set_enabled(widget, not manual)
        if manual and self.selected is not None:
            self.point_list.selection_set(self.selected)    # bring back the highlight cleared when locking

    def set_enabled(self, widget, enabled):
        """
        Enable or gray out one widget. The step Spinbox goes back to readonly (arrows only) rather than typeable
        """
        if not enabled:
            if widget is self.point_list:
                widget.selection_clear(0, tk.END)   # selection highlight would hide the grayed-out text
            widget.config(state="disabled")
        elif widget is self.jog_step:
            widget.config(state="readonly")
        else:
            widget.config(state="normal")

        # a disabled Scale looks almost the same as a live one, so gray its text and trough too
        if isinstance(widget, tk.Scale):
            if enabled:
                widget.config(fg=self.slider_fg, troughcolor=self.slider_trough)
            else:
                widget.config(fg="gray60", troughcolor=widget.cget("bg"))

    def on_click(self, event):
        """
        Mouse click on the plot: move the arm there and, if it's reachable, add it as the next point
        """
        # clicked outside the plot area
        if event.inaxes != self.view.ax:
            return

        # escape if animation already playing
        if self.playing:
            self.show_status("Sweep playing: can't change points until it finishes")
            return

        if self.mode_var.get() != "manual":
            self.show_status("Animate mode: can't change points. Switch to Manual to change them")
            return

        target = (float(event.xdata), float(event.ydata))
        self.last_target = target
        if self.solve_and_apply(target):
            self.append_point(target)

    def on_clear(self):
        """
        Clear button: forget all points and hide their markers
        """
        self.last_target = None
        self.points = []
        self.poses = []
        self.selected = None
        self.last_arcs = {}
        self.view.clear_points()
        self.refresh_point_list()
        self.canvas.draw_idle()

    def append_point(self, point):
        """
        Add a point to the end of the path and select it
        """
        self.points.append((float(point[0]), float(point[1])))
        self.poses.append(np.array(self.arm.get_angles()))
        self.selected = len(self.points) - 1
        self.points_changed()
        self.show_status(f"P{self.selected + 1} added at ({point[0]:.2f}, {point[1]:.2f})")

    def add_point(self):
        """
        Add point button: record the hand's current position as the next point
        """
        hand = self.arm.end_effector()
        self.last_target = (float(hand[0]), float(hand[1]))
        self.append_point(hand)

    def update_point(self):
        """
        Update point button: move the selected point to the hand's current position
        """
        if self.selected is None:
            self.show_status("Select a point in the list first, then Update point moves it to the hand")
            return
        hand = self.arm.end_effector()
        self.points[self.selected] = (float(hand[0]), float(hand[1]))
        self.poses[self.selected] = np.array(self.arm.get_angles())
        self.last_target = self.points[self.selected]
        self.points_changed()
        self.show_status(f"P{self.selected + 1} moved to ({hand[0]:.2f}, {hand[1]:.2f})")

    def delete_point(self):
        """
        Delete button: remove the selected point; the next one down becomes selected
        """
        if self.selected is None:
            self.show_status("Select a point in the list first")
            return
        removed = self.selected + 1
        self.points.pop(self.selected)
        self.poses.pop(self.selected)
        if not self.points:
            self.selected = None
        else:
            self.selected = min(self.selected, len(self.points) - 1)
        self.points_changed()
        self.show_status(f"P{removed} deleted, later points renumbered")

    def move_point(self, step):
        """
        Up (-1) / Down (+1) buttons: swap the selected point with its neighbor in the path order
        """
        if self.selected is None:
            self.show_status("Select a point in the list first")
            return
        other = self.selected + step
        if not 0 <= other < len(self.points):
            return      # already at the top or bottom
        for items in (self.points, self.poses):
            items[self.selected], items[other] = items[other], items[self.selected]
        self.selected = other
        self.points_changed()

    def on_point_select(self, _):
        """
        Point clicked in the list: select it and move the arm there
        """
        picked = self.point_list.curselection()
        if not picked:
            return
        self.selected = picked[0]
        point = self.points[self.selected]
        self.last_target = point
        if self.solve_and_apply(point, start=self.poses[self.selected]):
            self.show_status(f"P{self.selected + 1} selected: Update point moves it to the hand, Delete removes it")
        self.view.set_points(self.points, self.selected)
        self.canvas.draw_idle()

    def points_changed(self):
        """
        After any edit to the points: refresh the list, the markers and the path preview
        """
        self.refresh_point_list()
        self.view.set_points(self.points, self.selected)
        self.view.set_alarm(None)           # an old alarm spot no longer applies to the edited path
        self.refresh_path()
        self.canvas.draw_idle()

    def refresh_point_list(self):
        """
        Rewrite the list box from self.points and re-highlight the selected point
        """
        self.point_list.delete(0, tk.END)
        for k, (x, y) in enumerate(self.points):
            self.point_list.insert(tk.END, f"P{k + 1:<3}{x:6.2f},{y:6.2f}")
        if self.selected is not None:
            self.point_list.selection_set(self.selected)
            self.point_list.see(self.selected)

    def on_length_change(self, _):
        """
        After clicking, dragging a length slider keeps the end effector on the marker.
        Once an angle slider has moved the arm away, there is nothing to hold: the angles stay and the hand moves
        """
        self.update_plot(_)
        self.refresh_path()

        if self.last_target is not None:
            self.solve_and_apply(self.last_target)
        self.on_load_change()       # torque peaks start over, now that the arm has settled

    def on_elbow_toggle(self):
        """
        Checkbox clicked: switch the elbow solution, bending the arm the other way with the hand staying where it is
        """
        elbow = -1 if self.elbow_var.get() else +1
        self.set_elbow_choice(elbow)

        # straight or fully folded, there is no other side to flip to
        if np.sin(self.arm.get_angles()[1]) * elbow < 0:
            self.arm.set_angles(self.arm.mirrored_angles())
            self.sync_sliders_from_arm()
        self.redraw_from_arm()

    def set_elbow_choice(self, elbow):
        """
        Use elbow side +1 or -1 from now on: both solvers, the Flip elbow checkbox and the path preview
        """
        self.solver.elbow_choice = elbow
        self.ghost_solver.elbow_choice = -elbow
        self.elbow_var.set(elbow == -1)     # setting it from code doesn't trigger on_elbow_toggle
        self.refresh_path()

    def on_ghost_toggle(self):
        """
        Checkbox clicked: show or hide the ghost of the opposite elbow configuration. The arm doesn't move
        """
        self.refresh_path()             # shows or hides the ghost's route
        self.redraw_from_arm()          # shows or hides the ghost itself

    def on_sing_toggle(self):
        """
        Checkbox clicked: show or hide the singularity caution zone and turn the alarm on or off
        """
        on = self.sing_var.get()
        self.view.caution_margin = self.caution_margin if on else None
        self.view.update_caution_bands()
        if not on:
            self.view.set_alarm(None)
        self.refresh_path()             # adds or removes the orange stretches
        self.canvas.draw_idle()
        if on:
            if self.smart_var.get():
                self.show_status("Singularity warnings on: zones shown, but Smart solver slows down instead of stopping")
            else:
                self.show_status("Singularity warnings on: straight-line moves stop with an alarm in the amber zone")
        else:
            self.show_status("Singularity warnings off: straight-line moves play through the zone (watch the meter)")

    def on_smart_toggle(self):
        """
        Checkbox clicked: slow Cartesian sweeps down near singularities, or not. Takes effect on the next sweep
        """
        if self.smart_var.get():
            self.show_status(f"Smart solver on: straight-line moves slow down to keep joints under {self.speed_limit}°/s")
        else:
            self.show_status("Smart solver off: straight-line moves play at normal speed")

    def on_physics_toggle(self):
        """
        Checkbox clicked: swap the joint speed and holding torque tables, and show or hide Gravity and the mass boxes.
        Works mid-sweep too
        """
        if self.physics_var.get():
            self.speed_table.pack_forget()
            self.torque_table.pack(fill=tk.X)
            self.gravity_box.pack(side=tk.LEFT)
            for frame in self.mass_frames:
                frame.pack()
            self.show_status("Physics on: set the masses and see the torque each joint needs to hold the arm still")
        else:
            self.torque_table.pack_forget()
            self.speed_table.pack(fill=tk.X)
            self.gravity_box.pack_forget()
            for frame in self.mass_frames:
                frame.pack_forget()
            self.show_status("Physics off")

    def on_load_change(self):
        """
        A mass, the payload or Gravity changed: the old peaks no longer mean anything, so start them over
        """
        self.reset_peak_torques()
        self.show_torques()

    def on_hand_toggle(self):
        """
        Checkbox clicked: show or hide the hand's row in the speed table and its arrow. Works mid-sweep too
        """
        shown = self.hand_var.get()
        for widget in self.hand_row_widgets:
            if shown:
                widget.grid()
            else:
                widget.grid_remove()
        if not shown:
            self.view.set_velocity((0.0, 0.0), self.top_hand_speed)
        self.canvas.draw_idle()
        self.show_status("Hand velocity on: play a sweep to see the hand's speed and direction" if shown
                         else "Hand velocity off")

    def on_jacobian_change(self):
        """
        Jacobian menu: show nothing, J above the plot, or its inverse beside the plot too. Works mid-sweep too
        """
        mode = self.jacobian_var.get()
        self.view.show_jacobian(mode)
        self.canvas.draw_idle()
        self.show_status({
            "off": "Jacobian off",
            "j": "Jacobian: one column per joint, top row x, bottom row y",
            "both": "Inverse Jacobian: joint speeds (rad/s) that move the hand at 1 m/s in x (left) or y (right)",
        }[mode])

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

    def prepare_sweep(self):
        """
        Check the taught path can be swept and plan every segment.
        False if already playing, fewer than 2 points, a point is out of reach, or (Cartesian) a line can't be followed
        """
        if self.playing:
            self.show_status("Can't run sweep: already playing animation")
            return False

        if len(self.points) < 2:
            self.show_status("Add at least 2 points to play a path")
            return False

        bad = self.first_unreachable_point()
        if bad is not None:
            self.show_status(f"Can't run sweep: P{bad + 1} is out of reach")
            return False

        if self.cartesian_var.get():
            for k in range(len(self.points) - 1):
                if not self.cartesian_reachable(self.points[k], self.points[k + 1]):
                    self.show_status(f"Cartesian sweep impossible: P{k + 1} to P{k + 2} crosses min-reach or max-reach")
                    return False
        self.play_cartesian = self.cartesian_var.get()

        self.play_smart = self.play_cartesian and self.smart_var.get()

        # straight-line segments that pass near a singularity: allowed, but the arm will alarm-stop there
        # (Smart solver slows down instead, so it never stops)
        self.caution_segments = []
        if self.play_cartesian and not self.play_smart:
            self.caution_segments = [k for k in range(len(self.points) - 1)
                                     if self.cartesian_caution_runs(self.points[k], self.points[k + 1])]

        self.frames = self.build_frames()
        self.top_hand_speed = max(np.hypot(*frame["hand_velocity"]) for frame in self.frames)

        self.last_target = self.points[-1]
        if self.caution_segments:
            k = self.caution_segments[0]
            self.show_status(f"Warning: P{k + 1} to P{k + 2} passes near a singularity. "
                             "The arm will stop there with an alarm")
        elif self.play_smart:
            normal = (len(self.points) - 1) * self.n_frames
            if len(self.frames) > normal:
                self.show_status(f"Smart solver: slowed to {len(self.frames) * self.frame_ms / 1000:.1f} s "
                                 f"(normally {normal * self.frame_ms / 1000:.1f} s)")
            else:
                self.show_status("Smart solver: no slowing needed on this path")
        return True

    def build_frames(self):
        """
        Work out every frame of the sweep ahead of time, as a list of dicts:
        segment (index), angles, ghost (its angles, or None to mirror the arm), speeds (degrees/s per joint),
        hand_velocity (vx, vy in m/s) and moving (False on a segment's first and last frame, where the arm stands at a point)
        """
        eased = self.eased_times()
        segments = []                       # per segment: (arm poses, ghost poses)
        if self.play_cartesian:
            start = self.pose_for(0)
            for a, b in zip(self.points, self.points[1:]):
                if self.play_smart:
                    poses = self.slowed_line(a, b, start)
                else:
                    poses = self.follow(self.line_points(a, b), start)
                start = poses[-1]           # the next line carries on from here
                segments.append((poses, [None] * len(poses)))
        else:
            arm_plan = self.plan_path(self.solver)
            ghost_plan = None
            if len(self.arm.links) == 2:
                ghost_plan = self.plan_path(self.ghost_solver, [delta for _, delta in arm_plan])
            for k, (start, delta) in enumerate(arm_plan):
                poses = [start + t * delta for t in eased]
                ghosts = [None] * len(poses)
                if ghost_plan:
                    ghost_start, ghost_delta = ghost_plan[k]
                    ghosts = [ghost_start + t * ghost_delta for t in eased]
                segments.append((poses, ghosts))

        frames = []
        previous = segments[0][0][0]
        for k, (poses, ghosts) in enumerate(segments):
            for n, (angles, ghost) in enumerate(zip(poses, ghosts)):
                # speed = how far each joint turned since the last frame / how long a frame lasts
                turned = self.wrap(angles - previous)
                joint_speeds = turned / (self.frame_ms / 1000)      # rad/s, signed
                frames.append({
                    "segment": k, "angles": angles, "ghost": ghost,
                    "speeds": np.degrees(np.abs(joint_speeds)),
                    # J changes with the pose, so use the one halfway between the two frames
                    "hand_velocity": self.arm.hand_velocity(joint_speeds, previous + turned / 2),
                    "moving": 0 < n < len(poses) - 1,
                })
                previous = angles
        return frames

    def pose_for(self, k, solver=None):
        """
        Joint angles that put the hand on taught point k, or None if it's out of reach.
        With 3+ links there are infinitely many, so this gives the one closest to the pose the point was taught with
        """
        return (solver or self.solver).solve(self.arm, self.points[k], self.poses[k])

    def follow(self, points, start):
        """
        Joint angles for the hand to go through a list of points, beginning from the pose start.
        Each solve starts from the pose before it, so with 3+ links the arm flows along instead of hopping between poses
        """
        poses = []
        for point in points:
            start = np.array(self.solver.solve(self.arm, point, start))
            poses.append(start)
        return poses

    def slowed_line(self, a, b, start):
        """
        Smart solver: joint angles for each frame of the straight line a -> b, slowed so no joint passes speed_limit.
        1. Cut the normal eased motion into small steps (20 per frame) and solve IK at each.
        2. Each step takes its normal time, or longer if a joint needs it: time = angle turned / speed limit.
        3. Add the times up, then read the joint angles off at every frame.
        Slows only where it has to. Crossing the base itself, the shoulder must turn half a circle on the spot:
        step 3 turns it there at the limit instead of jumping
        """
        steps_per_frame = 20
        points = self.line_points(a, b, (self.n_frames - 1) * steps_per_frame + 1)
        angles = np.array(self.follow(points, start))
        angles = np.unwrap(angles, axis=0)                          # no jumps of a full turn between steps
        frame_time = self.frame_ms / 1000
        turned = np.abs(np.diff(angles, axis=0)).max(axis=1)        # per step, the joint that turns the most
        step_times = np.maximum(frame_time / steps_per_frame, turned / np.radians(self.speed_limit))
        clock = np.concatenate([[0], np.cumsum(step_times)])        # the time each step is reached
        count = int(np.ceil(clock[-1] / frame_time - 1e-6)) + 1     # -1e-6: rounding mustn't add a frame
        times = np.arange(count) * frame_time
        joints = [np.interp(times, clock, angles[:, i]) for i in range(angles.shape[1])]
        return list(np.array(joints).T)

    def on_play(self):
        """
        Plays the taught path P1 -> P2 -> ... once, stopping briefly at each point
        """
        if not self.prepare_sweep():
            return

        self.view.set_alarm(None)
        self.reset_speeds()
        self.playing = True
        self.update_locks()                     # changing the motion settings or links mid-sweep makes the arm jump
        # set up library FuncAnimation API
        self.total_frames = len(self.frames)
        self.anim = FuncAnimation(
            self.view.fig,
            self.animate_frame,
            frames=self.total_frames,
            interval=self.frame_ms,
            repeat=False,
        )

        self.redraw_from_arm()

    def first_unreachable_point(self):
        """
        Index of the first taught point the arm can't reach (e.g. after a length change), or None
        """
        for k, point in enumerate(self.points):
            if not self.solver.can_reach(self.arm, point):
                return k
        return None

    def wrap(self, angles):
        """
        Wrap radians into [-pi, pi): the short way round
        """
        return (angles + np.pi) % (2 * np.pi) - np.pi

    def plan_joint_sweep(self, k):
        """
        Solve IK at points k and k + 1 and return (start angles, how far each joint turns), or None if either is unreachable
        """
        start_angles = self.pose_for(k)
        end_angles = self.pose_for(k + 1)
        if start_angles is None or end_angles is None:
            return None
        start_array = np.array(start_angles)
        delta = self.wrap(np.array(end_angles) - start_array)   # turn the short way round
        return start_array, delta

    def plan_path(self, solver, ref_deltas=None):
        """
        Joint plan for every segment of the path as a list of (start, delta). Each segment starts exactly where
        the last one ended, so the joints never jump a full turn at a point.
        ref_deltas: the arm's deltas, given when planning the ghost, so the ghost turns the same way round as the arm
        (near 180 degrees the two could otherwise pick opposite directions and the ghost would sweep the far side).
        Assumes every point is reachable (checked first)
        """
        angles = [np.array(self.pose_for(k, solver)) for k in range(len(self.points))]
        plan = []
        current = angles[0]
        for k in range(len(angles) - 1):
            delta = self.wrap(angles[k + 1] - current)
            if ref_deltas is not None:
                delta = ref_deltas[k] + self.wrap(delta - ref_deltas[k])   # wrap the difference, not the delta
            plan.append((current, delta))
            current = current + delta
        return plan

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
        Hand route of the ghost's joint sweep along the whole path (segments split by NaN gaps), or None if there's
        nothing to show (no ghost, Cartesian mode where the ghost follows the same lines, or an unreachable point)
        """
        if len(self.arm.links) != 2 or not self.ghost_var.get() or self.cartesian_var.get():
            return None
        if len(self.points) < 2 or self.first_unreachable_point() is not None:
            return None
        arm_plan = self.plan_path(self.solver)
        ghost_plan = self.plan_path(self.ghost_solver, [delta for _, delta in arm_plan])
        parts = []
        for start_array, delta in ghost_plan:
            parts.append(self.sweep_points(start_array, delta))
            parts.append(np.array([[np.nan, np.nan]]))
        return np.vstack(parts)

    def cartesian_reachable(self, a, b):
        """
        Returns true or false if the straight line from a to b is possible with linear motion
        Will return false if it passes through the min-reach zone or is out of reach.
        Exact, no sampling: the farthest point of a line from the base is always one of its ends, and the closest
        is where the base projects onto it. If the arm reaches those three points, it reaches everything between
        """
        start_point = np.array(a)
        line = np.array(b) - start_point
        length_sq = line @ line
        t = 0.0                                                     # both points the same: no line to project onto
        if length_sq > 0:
            t = np.clip(-(start_point @ line) / length_sq, 0, 1)    # clip: the closest point must be on the segment
        closest = start_point + t * line
        return all(self.solver.can_reach(self.arm, point) for point in (a, b, closest))

    def path_segments(self):
        """
        Path preview for view.set_path: (points, kind) pieces, kind "ok" (gray), "bad" (red: can't be done)
        or "caution" (amber: the stretch of a straight line that passes near a singularity)
        """
        segments = []
        for k in range(len(self.points) - 1):
            a, b = self.points[k], self.points[k + 1]
            if self.cartesian_var.get():
                if not self.cartesian_reachable(a, b):
                    segments.append((np.array([a, b]), "bad"))
                    continue
                segments.append((np.array([a, b]), "ok"))
                for run in self.cartesian_caution_runs(a, b):       # drawn over the gray line
                    segments.append((run, "caution"))
                continue

            # joint moves pass through singular poses without trouble: each joint just turns to its next angle
            plan = self.plan_joint_sweep(k)
            if plan is not None:                                    # arc worked: draw it and remember it
                arc = self.sweep_points(*plan)
                self.last_arcs[(a, b)] = arc
                segments.append((arc, "ok"))
            elif (a, b) in self.last_arcs:                          # arc failed but there was a good one before
                segments.append((self.last_arcs[(a, b)], "bad"))
            else:                                                   # arc failed and never had a good one
                segments.append((np.array([a, b]), "bad"))
        return segments

    def cartesian_caution_runs(self, a, b):
        """
        Stretches of the straight line a -> b where the arm would be inside the singularity caution zone,
        as a list of point arrays (empty if the line stays clear). Samples the same eased points playback uses,
        so a sweep never alarms without the preview and the warning showing it first.
        Both elbow solutions have the same margin, so the elbow choice doesn't matter here
        """
        if len(self.arm.links) != 2 or not self.sing_var.get():
            return []
        samples = self.line_points(a, b)
        inside = []
        for point in samples:
            angles = self.solver.solve(self.arm, point)
            inside.append(angles is not None and self.arm.singularity_margin(angles) < self.caution_margin)

        runs = []
        k = 0
        while k < len(samples):
            if not inside[k]:
                k += 1
                continue
            first = k
            while k < len(samples) and inside[k]:
                k += 1
            # widen by one sample each side so even a single in-zone sample draws as a visible stretch
            lo, hi = max(first - 1, 0), min(k, len(samples) - 1)
            runs.append(np.array(samples[lo:hi + 1]))
        return runs

    def animate_frame(self, i):
        """
        Draw frame i of the sweep, worked out ahead by build_frames.
        In ping-pong (export) the second half counts back down, retracing the path to P1.
        i is the loop counter passed by FuncAnimation
        """
        path_frames = len(self.frames)
        if i < path_frames:
            j = i                               # going out: P1 -> last point
            direction = 1
        else:
            j = (2 * path_frames - 1) - i       # coming back: count the frame numbers back down
            direction = -1                      # same speeds, but the hand moves the other way

        frame = self.frames[j]
        self.arm.set_angles(frame["angles"])
        if i == 0:
            self.reset_peak_torques()           # new sweep, starting from this pose

        # like a real robot: a straight-line move that reaches the caution zone stops with an alarm.
        # Not checked on the segment's own end frames, so the alarm comes from moving, not from standing at a point
        if self.play_cartesian and not self.play_smart and self.sing_var.get() and frame["moving"]:
            margin = self.arm.singularity_margin()
            if margin is not None and margin < self.caution_margin:
                self.singularity_alarm(frame["segment"], margin)
                return

        self.show_speeds(frame["speeds"], direction * frame["hand_velocity"])
        self.redraw_from_arm(frame["ghost"])

        if i == self.total_frames - 1:
            self.playing = False                        # end playing
            self.show_speeds(np.zeros(len(self.arm.links)))     # standing still again; the peaks stay
            self.sync_sliders_from_arm()
            self.update_locks()                         # sweep over: unlock elbow, ghost, Cartesian, links

    def reset_speeds(self):
        """
        New sweep: forget the last one's peak speeds
        """
        self.peak_hand_speed = 0.0
        self.peak_speeds = np.zeros(len(self.arm.links))
        self.show_speeds(np.zeros(len(self.arm.links)))

    def show_speeds(self, speeds, hand_velocity=(0.0, 0.0)):
        """
        Show each joint's speed (degrees/s) and raise its peak if this beats it. Red = over the speed limit.
        Same for the hand's speed (m/s), and point its arrow along hand_velocity (hidden when standing still
        or when Hand velocity is unchecked)
        """
        hand_speed = np.hypot(*hand_velocity)
        self.peak_hand_speed = max(self.peak_hand_speed, hand_speed)
        for label, value in zip(self.hand_speed_labels, (hand_speed, self.peak_hand_speed)):
            label.config(text=f"{value:.2f}")
        self.view.set_velocity(hand_velocity if self.hand_var.get() else (0.0, 0.0), self.top_hand_speed)

        self.peak_speeds = np.maximum(self.peak_speeds, speeds)
        for labels, now, peak in zip(self.speed_labels, speeds, self.peak_speeds):
            for label, value in zip(labels, (now, peak)):
                over = value > self.speed_limit + 0.5       # half a degree of slack for rounding
                label.config(text=f"{value:.0f}", fg="#d62728" if over else self.speed_fg)

    def reset_peak_torques(self):
        """
        Forget the largest holding torques so far
        """
        self.peak_torques = np.zeros(len(self.arm.links))

    def show_torques(self):
        """
        Show the torque each joint needs to hold the current pose, and keep the largest in either direction as its peak
        """
        torques = self.arm.holding_torques(self.gravity if self.gravity_var.get() else 0.0)
        self.peak_torques = np.where(np.abs(torques) > np.abs(self.peak_torques), torques, self.peak_torques)
        for labels, now, peak in zip(self.torque_labels, torques, self.peak_torques):
            for label, value in zip(labels, (now, peak)):
                # fewer decimals for bigger numbers, so they always fit
                decimals = 2 if abs(value) < 99.995 else 1 if abs(value) < 999.95 else 0
                label.config(text=f"{round(value, decimals) + 0.0:.{decimals}f}")     # + 0.0 turns -0.00 into 0.00

    def singularity_alarm(self, k, margin):
        """
        Stop a straight-line sweep where the arm is now, just inside the caution zone, mark the spot and explain
        """
        point = self.arm.end_effector()
        self.show_speeds(np.zeros(len(self.arm.links)))
        if self.anim is not None and self.anim.event_source is not None:
            self.anim.event_source.stop()
        self.view.set_alarm(point)
        self.last_target = (float(point[0]), float(point[1]))
        self.playing = False
        self.sync_sliders_from_arm()
        self.update_locks()
        self.redraw_from_arm()
        self.show_status(f"SINGULARITY ALARM between P{k + 1} and P{k + 2}: elbow {margin:.0f}° from straight/folded. "
                         "Use Smart solver or joint moves")

    def eased_times(self, count=None):
        """
        Progress along a segment (0 to 1, eased) at count evenly spaced moments, by default one per frame
        """
        return self.ease(np.linspace(0, 1, count or self.n_frames))

    def line_points(self, a, b, count=None):
        """
        Where the hand is along the straight line a -> b at each of those moments
        """
        a, b = np.array(a), np.array(b)
        return [a + t * (b - a) for t in self.eased_times(count)]

    def ease(self, t):
        """
        Apply cubic smoothstep ease-in-out
        """
        return 3 * t**2 - 2 * t**3

    def on_export(self):
        """
        Click event for export to GIF: write the path out and back (P1 -> last -> P1) to Pictures/ArmSim
        """
        if not self.prepare_sweep():
            return
        if self.caution_segments:
            k = self.caution_segments[0]
            self.show_status(f"Can't export: P{k + 1} to P{k + 2} would stop with a singularity alarm. "
                             "Use Smart solver or joint moves")
            return

        self.reset_speeds()
        self.total_frames = 2 * len(self.frames)        # twice the path: out and back
        self.last_target = self.points[0]       # the return trip ends back at P1

        export_dir = Path.home() / "Pictures" / "ArmSim"
        export_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        path = export_dir / f"sweep_{stamp}.gif"

        # the loop below blocks Tk, so force the status text to paint before it starts
        self.show_status("Writing GIF...")
        self.root.update_idletasks()

        # plain loop instead of FuncAnimation: no timer, so nothing replays after saving
        writer = PillowWriter(fps=1000 / self.frame_ms)
        with writer.saving(self.view.fig, str(path), dpi=100):
            for i in range(self.total_frames):
                self.animate_frame(i)
                writer.grab_frame()

        self.canvas.draw_idle()
        self.show_status(f"Saved {path.name} to Pictures\\ArmSim")   # short enough to fit the status line

    def solve_and_apply(self, target, start=None):
        """
        Solve target and update angle sliders, report whether or not it was successful.
        start: with 3+ links, the pose to stay close to (the arm's current one if None)
        """
        angles = self.solver.solve(self.arm, target, start)
        
        if angles is None:
            self.show_status(f"Target unreachable at ({target[0]:.3f},{target[1]:.3f})")
            self.view.set_target(target,reachable=False)
            self.canvas.draw_idle()
            return False
        self.show_status("")

        self.arm.set_angles(angles)
        self.view.set_target(None)
        self.sync_sliders_from_arm()
        self.redraw_from_arm()
        return True

    def redraw_from_arm(self, ghost_angles=None):
        """
        Draw the current arm pose, not reading from sliders, and the ghost if it's on.
        ghost_angles: the ghost's own pose during a sweep. Without it, the ghost mirrors the arm
        """
        if len(self.arm.links) == 2 and self.ghost_var.get():
            if ghost_angles is None:
                ghost_angles = self.arm.mirrored_angles()
            self.view.set_ghost(self.arm.positions_for(ghost_angles))
        else:
            self.view.set_ghost(None)
        # hand readout
        hand = self.arm.end_effector()
        self.hand_readout.set(f"X: {hand[0]:.2f} Y: {hand[1]:.2f}")
        self.update_meter()
        self.show_torques()
        # update
        self.view.update()
        self.canvas.draw_idle()

    def update_meter(self):
        """
        Singularity meter: green when clear, amber when close to singular, red when very close.
        2 links: the elbow's margin in degrees. 3+ links: how the hand's slowest direction compares with its fastest
        """
        if len(self.arm.links) == 2:
            value, full = self.arm.singularity_margin(), 90
            danger, caution = self.danger_margin, self.caution_margin
            self.meter_text.set(f"{value:.0f}°")
        else:
            value, full = self.arm.direction_ratio(), self.full_ratio
            danger, caution = self.danger_ratio, self.caution_ratio
            percent = 100 * value
            self.meter_text.set(f"{percent:.1f}%" if percent < 9.95 else f"{percent:.0f}%")
        if value < danger:
            color = "#d62728"
        elif value < caution:
            color = "#ff9f1c"
        else:
            color = "#2ca02c"
        width = int(self.meter.cget("width"))
        self.meter.coords(self.meter_bar, 0, 0, max(2, width * min(value / full, 1)), 11)   # keep a sliver visible at 0
        self.meter.itemconfig(self.meter_bar, fill=color)

    def refresh_path(self):
        """
        Updates the path preview for changed points, lengths, elbow or motion type
        """
        self.view.set_path(self.path_segments())
        self.view.set_ghost_path(self.ghost_path_points())

    def sync_sliders_from_arm(self):
        """
        Map the arm angles onto the angle sliders. The sliders show them rounded to 0.1 degrees; the arm keeps
        the exact angles, because update_plot skips sliders still at the value recorded here
        """
        angles = self.arm.get_angles()
        for i, (slider, angle) in enumerate(zip(self.angle_sliders, angles)):
            deg = np.degrees(angle)
            deg = (deg + 180) % 360 - 180   # wrap radians to degrees [-180, 180)

            state = slider.cget("state")
            slider.config(state="normal")
            slider.set(deg)
            slider.config(state=state)
            self.slider_degrees[i] = slider.get()

    def update_plot(self, _):
        """
        Read every slider, set angles and lengths, redraw.
        Tk also calls this after our own slider.set(), so only angle sliders the user actually moved change the arm:
        reading the others back would round the arm's exact angles to the slider's 0.1 degrees
        """
        angle_list = self.arm.get_angles()
        length_list = []
        for i, angle_slider in enumerate(self.angle_sliders):
            angle_value = angle_slider.get()
            if angle_value != self.slider_degrees[i]:
                self.slider_degrees[i] = angle_value
                angle_list[i] = np.radians(angle_value)
                self.last_target = None         # moved by hand: let go of the last clicked point
                if i == 1 and len(self.arm.links) == 2:
                    # elbow dragged past straight (or fully folded): Flip elbow follows, so jogging
                    # and sweeps carry on with the side the arm is really on
                    side = np.sign(np.sin(angle_list[1]))
                    if side == -self.solver.elbow_choice:
                        self.set_elbow_choice(int(side))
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
