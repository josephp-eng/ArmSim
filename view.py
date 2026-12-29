import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrowPatch, Wedge
from matplotlib.lines import Line2D
from matplotlib.text import Annotation

CAUTION_COLOR = '#ff9f1c'      # amber: near a singularity
VELOCITY_COLOR = '#9467bd'     # purple: which way the hand is moving

class ArmView:
    """
    Handles the drawing an Arm on Matplotlib figure
    """
    def __init__(self,arm):
        self.arm = arm
        # shorter than matplotlib's default 6.4 x 4.8 inches, with tighter top/bottom margins,
        # so the fixed-size window still fits on screens with display scaling
        self.fig = Figure(figsize=(6.4, 4.0))
        self.fig.subplots_adjust(top=0.92, bottom=0.08)
        self.ax = self.fig.add_subplot()
        # links: thick line with rounded ends; joints drawn on top as separate markers
        # (zorder sets drawing order: higher numbers are drawn over lower ones)
        self.line = self.ax.plot([], [], '-', color='C0', linewidth=9, solid_capstyle='round', zorder=3)[0]
        self.joints = self.ax.plot([], [], 'o', markersize=7, markerfacecolor='white', markeredgecolor='#1a3d5c', markeredgewidth=2, zorder=4)[0]
        self.ghost = self.ax.plot([], [], '-', color='C0', linewidth=9, solid_capstyle='round', alpha=0.25, zorder=2)[0]
        self.target_marker = self.ax.plot([], [], 'rx', markersize=10, markeredgewidth=2, zorder=5)[0]
        # taught points: hollow black circles numbered 1, 2, 3...; the selected one is filled in blue
        self.point_markers = self.ax.plot([], [], 'ko', markerfacecolor='none', markersize=10, markeredgewidth=2, zorder=5)[0]
        self.selected_marker = self.ax.plot([], [], 'o', markerfacecolor='C0', markeredgecolor='k', markersize=10, markeredgewidth=2, zorder=6)[0]
        self.point_labels = []          # one text number per point, rebuilt whenever the points change
        self.outer_reach = self.ax.add_patch(Circle(self.arm.base, self.arm.reach(), fill=False, edgecolor='lightgray', linestyle='--'))
        self.inner_reach = self.ax.add_patch(Circle(self.arm.base, self.arm.min_reach(), fill=False, edgecolor='lightgray', linestyle='--'))
        # path preview: good segments in gray, impossible ones in red (two lines, segments split by NaN gaps)
        self.path_line = self.ax.plot([], [], ':', color='gray', zorder=1)[0]
        self.bad_path_line = self.ax.plot([], [], ':', color='red', zorder=1)[0]
        # stretches of a straight-line path that pass near a singularity, drawn over the gray path
        self.caution_path_line = self.ax.plot([], [], '-', color=CAUTION_COLOR, linewidth=2.5, zorder=1.5)[0]
        # caution zone near singularities: a faint amber band inside the outer ring and one outside the inner ring.
        # caution_margin (degrees) is set by the app; None hides the bands
        self.caution_margin = None
        self.outer_band = self.ax.add_patch(Wedge(self.arm.base, 0, 0, 360, width=0, color=CAUTION_COLOR, alpha=0.25, linewidth=0, zorder=0))
        self.inner_band = self.ax.add_patch(Wedge(self.arm.base, 0, 0, 360, width=0, color=CAUTION_COLOR, alpha=0.25, linewidth=0, zorder=0))
        # where a straight-line move stopped with a singularity alarm
        self.alarm_marker = self.ax.plot([], [], '^', markersize=13, markerfacecolor=CAUTION_COLOR, markeredgecolor='k', markeredgewidth=1.5, zorder=7)[0]
        # arrow at the hand during a sweep, pointing the way it's moving
        self.velocity_arrow = self.ax.add_patch(FancyArrowPatch((0, 0), (0, 0), arrowstyle='-|>', mutation_scale=14,
                                                                color=VELOCITY_COLOR, linewidth=2.5, shrinkA=0, shrinkB=0,
                                                                zorder=8, visible=False))
        # faint dotted line: the route the ghost's hand takes in a joint sweep (differs from the arm's when lengths differ)
        self.ghost_path_line = self.ax.plot([], [], ':', color='C0', alpha=0.5, zorder=1)[0]
        # the Jacobian, in the strip above the plot where the title goes. Hidden until show_jacobian(True)
        self.matrix_text = self.fig.text(0.5125, 0.93, "", family='monospace', fontsize=10, linespacing=1.3,
                                         ha='center', va='center', visible=False)
        # "J =" sticks to the matrix's left edge, wherever that is for this many columns
        self.matrix_name = self.fig.add_artist(Annotation("J =", xy=(0, 0.5), xycoords=self.matrix_text, xytext=(-5, 0),
                                                          textcoords='offset points', family='monospace', fontsize=10,
                                                          ha='right', va='center', visible=False))
        # its inverse, in the empty margin right of the plot: one row per link, each number its own text so it can turn red
        self.jacobian_mode = "off"      # "off", "j" or "both"
        self.inverse_limit = np.inf     # entries beyond this (rad/s per m/s) are red. Set by the app
        self.inverse_name = self.fig.text(0.89, 0, "", family='monospace', fontsize=10, ha='center', va='center')
        self.inverse_note = self.fig.text(0.89, 0.42, "singular:\nno inverse", fontsize=9, color='#d62728',
                                          ha='center', va='center')
        self.inverse_cells = []         # rows of two texts, rebuilt when the number of links changes
        self.inverse_brackets = [self.fig.add_artist(Line2D([], [], color='k', linewidth=1)) for _ in range(2)]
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

    def set_target(self, point, reachable=True):
        """
        Move the target marker to point (x,y) and color by whether arm can reach it, or hide it if point is None
        """
        if point is None:
            self.target_marker.set_data([], [])
            return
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

    def set_points(self, points, selected=None):
        """
        Mark the taught points with their numbers, filling in the selected one (an index, or None)
        """
        for label in self.point_labels:
            label.remove()
        self.point_labels = []

        if not points:
            self.point_markers.set_data([], [])
            self.selected_marker.set_data([], [])
            return

        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        self.point_markers.set_data(xs, ys)
        offset = 0.04 * self.arm.reach()        # number sits just up and right of its circle
        for k, (x, y) in enumerate(points):
            self.point_labels.append(self.ax.text(x + offset, y + offset, str(k + 1),
                                                  fontsize=9, fontweight='bold', zorder=6))
        if selected is None:
            self.selected_marker.set_data([], [])
        else:
            self.selected_marker.set_data([xs[selected]], [ys[selected]])

    def set_path(self, segments):
        """
        Draw the path preview from a list of (points, kind) pieces, kind being "ok" (gray), "bad" (red: can't be done)
        or "caution" (amber: passes near a singularity). None or an empty list hides it
        """
        parts_by_kind = {"ok": [], "bad": [], "caution": []}
        for points, kind in (segments or []):
            parts_by_kind[kind].append(np.asarray(points, dtype=float))
            parts_by_kind[kind].append(np.array([[np.nan, np.nan]]))     # NaN = gap, so pieces aren't joined
        for line, parts in ((self.path_line, parts_by_kind["ok"]), (self.bad_path_line, parts_by_kind["bad"]),
                            (self.caution_path_line, parts_by_kind["caution"])):
            if parts:
                pts = np.vstack(parts)
                line.set_data(pts[:, 0], pts[:, 1])
            else:
                line.set_data([], [])

    def set_ghost_path(self, points):
        """
        Draw the ghost's hand route through a list of points, or hide it if points is None
        """
        if points is None:
            self.ghost_path_line.set_data([], [])
        else:
            self.ghost_path_line.set_data(points[:,0], points[:,1])

    def set_alarm(self, point):
        """
        Mark where a move stopped with a singularity alarm, or hide the mark if point is None
        """
        if point is None:
            self.alarm_marker.set_data([], [])
        else:
            self.alarm_marker.set_data([point[0]], [point[1]])

    def set_velocity(self, velocity, top_speed):
        """
        Draw an arrow from the hand along its velocity (vx, vy), or hide it if the hand is (almost) still.
        Its length is the speed as a share of top_speed, the sweep's fastest: at top speed it is 30% of the reach
        """
        speed = np.hypot(*velocity)
        if top_speed <= 0 or speed < 0.05 * top_speed:
            self.velocity_arrow.set_visible(False)
            return
        hand = self.arm.end_effector()
        tip = hand + np.asarray(velocity) / top_speed * 0.3 * self.arm.reach()
        self.velocity_arrow.set_positions(tuple(hand), tuple(tip))
        self.velocity_arrow.set_visible(True)

    def show_jacobian(self, mode):
        """
        "off", "j" (the matrix above the plot) or "both" (its inverse beside the plot too).
        J takes the title's place, and the plot shrinks a little to make room
        """
        self.jacobian_mode = mode
        shown = mode != "off"
        self.matrix_text.set_visible(shown)
        self.matrix_name.set_visible(shown)
        self.ax.title.set_visible(not shown)
        self.fig.subplots_adjust(top=0.86 if shown else 0.92)
        self.update_inverse()

    def update_matrix(self):
        """
        Write out the arm's Jacobian: 2 rows (x, y) and one column per link
        """
        x_row, y_row = [" ".join(f"{value:6.2f}" for value in np.round(row, 2) + 0.0)     # + 0.0 turns -0.00 into 0.00
                        for row in self.arm.jacobian()]
        self.matrix_text.set_text(f"⎡{x_row} ⎤\n⎣{y_row} ⎦")

    def update_inverse(self):
        """
        Write out the inverse Jacobian: one row per link, columns x and y. Red entries are over inverse_limit.
        At a singular pose there is no inverse, so say that instead
        """
        shown = self.jacobian_mode == "both"
        inverse = self.arm.inverse_jacobian() if shown else None
        self.inverse_name.set_visible(shown)
        self.inverse_note.set_visible(shown and inverse is None)
        for artist in self.inverse_brackets + [cell for row in self.inverse_cells for cell in row]:
            artist.set_visible(inverse is not None)
        if not shown:
            return

        count = len(self.arm.links)
        middle, spacing = 0.42, 0.05                            # rows centered beside the plot, as shares of the figure
        top = middle + spacing * count / 2
        self.inverse_name.set_text("J⁻¹ =" if count == 2 else "J⁺ =")      # with 3+ links it's the pseudoinverse
        self.inverse_name.set_y(top + 0.05)
        if inverse is None:
            return

        if len(self.inverse_cells) != count:
            for row in self.inverse_cells:
                for cell in row:
                    cell.remove()
            self.inverse_cells = [[self.fig.text(x, top - spacing * (i + 0.5), "", family='monospace', fontsize=9,
                                                 ha='right', va='center_baseline') for x in (0.885, 0.975)]
                                  for i in range(count)]
        for cells, values in zip(self.inverse_cells, inverse):
            for cell, value in zip(cells, values):
                # fewer decimals as the numbers blow up, so they always fit
                decimals = 2 if abs(value) < 99.995 else 1 if abs(value) < 999.95 else 0
                cell.set_text(f"{round(value, decimals) + 0.0:.{decimals}f}")
                cell.set_color('#d62728' if abs(value) > self.inverse_limit else 'k')
        bottom = top - spacing * count
        for bracket, side, tick in zip(self.inverse_brackets, (0.795, 0.985), (0.008, -0.008)):
            bracket.set_data([side + tick, side, side, side + tick], [top, top, bottom, bottom])

    def update_caution_bands(self):
        """
        Size the amber bands from the arm's lengths: from each reach ring in to where the margin reaches caution_margin
        """
        radii = None if self.caution_margin is None else self.arm.caution_radii(self.caution_margin)
        if radii is None:
            for band in (self.outer_band, self.inner_band):
                band.set_radius(0)
                band.set_width(0)
            return
        inner, outer = radii
        self.outer_band.set_radius(self.arm.reach())
        self.outer_band.set_width(self.arm.reach() - outer)
        self.inner_band.set_radius(inner)
        self.inner_band.set_width(inner - self.arm.min_reach())

    def clear_points(self):
        """
        Hide the target, the taught points and the path lines (the ghost stays: it belongs to the arm, not the points)
        """
        self.target_marker.set_data([], [])
        self.set_points([])
        self.set_path(None)
        self.set_alarm(None)
        self.set_ghost_path(None)
        
    def update(self):
        """
        Read arm joint positions and update new data into figure
        """
        pts = self.arm.joint_positions()    # array (N+1, 2) for links
        xs = pts[:,0]
        ys = pts[:,1]
        self.line.set_data(xs, ys)     # redraw Arm with Line2D each pose update
        self.joints.set_data(xs, ys)   # joint circles sit on the same points
        self.outer_reach.set_radius(self.arm.reach())
        self.inner_reach.set_radius(self.arm.min_reach())
        self.update_caution_bands()
        self.update_matrix()
        self.update_inverse()
