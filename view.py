from matplotlib.figure import Figure
from matplotlib.patches import Circle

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
        self.start_marker = self.ax.plot([], [], 'ko', markerfacecolor='none', markersize=10, markeredgewidth=2, zorder=5)[0]
        self.outer_reach = self.ax.add_patch(Circle(self.arm.base, self.arm.reach(), fill=False, edgecolor='lightgray', linestyle='--'))
        self.inner_reach = self.ax.add_patch(Circle(self.arm.base, self.arm.min_reach(), fill=False, edgecolor='lightgray', linestyle='--'))
        self.path_line = self.ax.plot([], [], ':', color='gray', zorder=1)[0]
        self.end_marker = self.ax.plot([], [], 'kx', markersize=10, markeredgewidth=2, zorder=5)[0]
        # faint dotted line: the route the ghost's hand takes in a joint sweep (differs from the arm's when lengths differ)
        self.ghost_path_line = self.ax.plot([], [], ':', color='C0', alpha=0.5, zorder=1)[0]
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

    def set_start(self, point):
        """
        Set start point to sweep IK from
        """
        if point is None:
            self.start_marker.set_data([],[])
        else:
            x, y = point
            self.start_marker.set_data([x],[y])

    def set_end(self, point):
        """
        Set end point to sweep IK to, or hide it if point is None
        """
        if point is None:
            self.end_marker.set_data([],[])
        else:
            x, y = point
            self.end_marker.set_data([x],[y])

    def set_path(self, points, reachable=True):
        """
        Draws through a list of points, gray if reachable and red if unreachable
        """
        if points is None:
            self.path_line.set_data([], [])
        else:
            xs = points[:,0]
            ys = points[:,1]
            self.path_line.set_data(xs,ys)

        if reachable:
            self.path_line.set_color('gray')
        else:
            self.path_line.set_color('red')

    def set_ghost_path(self, points):
        """
        Draw the ghost's hand route through a list of points, or hide it if points is None
        """
        if points is None:
            self.ghost_path_line.set_data([], [])
        else:
            self.ghost_path_line.set_data(points[:,0], points[:,1])

    def clear_points(self):
        """
        Hide the target, start marker, path line and ghost
        """
        self.target_marker.set_data([], [])
        self.set_start(None)
        self.set_end(None)
        self.set_path(None)
        self.set_ghost(None)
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
