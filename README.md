# ArmSim

A 2-link planar robot arm simulator. Move the arm by hand, click a target and let inverse kinematics (IK) solve the joint angles, then teach a path of points and play it back or export it as a looping GIF.

![Sweep example](sweep.gif)

## Features

- **Forward kinematics:** angle and length sliders for each link, drawn live with matplotlib.
- **Inverse kinematics:** click anywhere on the plot and the arm reaches for it. Unreachable targets show a red X.
- **Elbow flip and ghost:** switch between the two elbow solutions, and optionally show the other one as a faint "ghost" arm.
- **Jog pad:** nudge the hand in X/Y by a chosen step size, with a live X/Y readout.
- **Teach a path:** build a list of points (P1 → P2 → P3 → …) by clicking the plot, or by jogging and pressing **Add point**. The Points panel lets you select a point (the arm moves to it), move it to the hand with **Update point**, reorder it with **Up**/**Down**, or **Delete** it. The arm stops briefly at each point, like a real robot's exact-stop moves.
- **Two sweep types:**
  - *Joint space* (default): every joint turns at a steady rate. The hand follows a curve.
  - *Cartesian*: the hand moves in a straight line, solving IK on every frame.
- **Path preview:** a dotted line shows the route before you play it. It turns red when the sweep can't be done (for example, a straight line that crosses the unreachable zone near the base).
- **Smooth motion:** sweeps ease in and out instead of starting and stopping abruptly.
- **Singularity warnings:** a live meter shows how close the elbow is to straight or fully folded, and the zones near them are shaded amber on the plot. A straight-line segment that passes through a zone is drawn orange. If you play it anyway, the arm stops there with a singularity alarm, like an industrial robot. Joint moves pass through without trouble. The zones and alarm are off by default: tick **Singularity warnings** to turn them on, or hover over it for an explanation of singularities. The meter is always shown.
- **GIF export:** writes the path out and back (P1 → … → last → … → P1) as a loop to `Pictures/ArmSim/`.

## Download (Windows)

**[Download ArmSim.exe](https://github.com/josephp-eng/ArmSim/releases/latest/download/ArmSim.exe)**: no Python needed, just run it. You can also browse all versions on the [Releases page](https://github.com/josephp-eng/ArmSim/releases).

The .exe isn't code-signed, so the first time you run it Windows may show "Windows protected your PC". Click **More info**, then **Run anyway**. The first launch takes a few seconds while it unpacks.

## Running from source

Needs Python 3 with Tkinter (included with the standard Windows/macOS installers), plus:

```
pip install numpy matplotlib pillow
```

Then:

```
python app.py
```

## Using it

The app has two modes, picked at the bottom of the window:

| Mode | What you can do |
|---|---|
| **Manual** (default) | Move the sliders, jog the hand, click the plot, add and edit points, clear points |
| **Animate** | Play the sweep, export a GIF. The manual controls are locked so they can't fight the animation |

Flip elbow, Show ghost and Cartesian Mode work in both modes, but they are locked while a sweep is playing. The status line at the bottom explains anything that is refused.

## How the math works

Angles are in radians inside the code and in degrees on the sliders. $L_1, L_2$ are the link lengths, and $\theta_1, \theta_2$ are the joint angles. $\theta_2$ is measured relative to link 1, not to the ground.

### Forward kinematics: angles → hand position

Each link is a 3×3 transform that rotates by its angle and then moves along itself by its length (a planar Denavit–Hartenberg matrix):

```math
T_i = \begin{bmatrix} \cos\theta_i & -\sin\theta_i & L_i\cos\theta_i \\ \sin\theta_i & \cos\theta_i & L_i\sin\theta_i \\ 0 & 0 & 1 \end{bmatrix}
```

Multiplying them from the base outward ($T_1$, then $T_1 T_2$, …) gives each joint's frame. The joint's position is the top two numbers of the last column. For two links, that works out to:

```math
x = L_1\cos\theta_1 + L_2\cos(\theta_1+\theta_2) \qquad y = L_1\sin\theta_1 + L_2\sin(\theta_1+\theta_2)
```

The chained-matrix approach works for any number of links, which is why `Arm` isn't limited to two.

### Reach

- **Maximum reach** is the arm stretched straight: $L_1 + L_2$.
- **Minimum reach** is the arm folded back on itself: $|L_1 - L_2|$. When the links are equal, it can reach the base. When they're not, there's a hole in the middle it can never reach.

Both are drawn as dashed circles.

### Inverse kinematics: hand position → angles

For a target $(x, y)$, the base, the elbow and the hand form a triangle with sides $L_1$, $L_2$ and the distance $d = \sqrt{x^2+y^2}$. The law of cosines gives the elbow angle:

```math
\cos\theta_2 = \frac{x^2 + y^2 - L_1^2 - L_2^2}{2 L_1 L_2}
```

If that value is outside $[-1, 1]$, the target is too far or too close and the solver returns `None`. Otherwise:

```math
\theta_2 = \pm\arccos(\cos\theta_2)
```

The $\pm$ is the elbow choice: one sign bends the elbow one way, the other sign mirrors it. **Flip elbow** switches the sign, and the **ghost** is the arm drawn with the other sign.

The shoulder angle is the direction to the target, corrected for how far the bent elbow pulls the hand off that line:

```math
\theta_1 = \mathrm{atan2}(y, x) - \mathrm{atan2}(L_2\sin\theta_2,\; L_1 + L_2\cos\theta_2)
```

`atan2` is used instead of `atan` because it handles all four quadrants.

### Joint-space sweep

A path is played one segment at a time (P1 to P2, then P2 to P3, …). For each segment, solve IK at both ends, then find how far each joint has to turn:

```math
\Delta = \theta_{end} - \theta_{start}
```

$\Delta$ is wrapped into $[-\pi, \pi)$, so each joint takes the short way around instead of spinning almost a full turn. Each frame, with $t$ going from 0 to 1:

```math
\theta(t) = \theta_{start} + t\,\Delta
```

Each segment starts exactly where the previous one ended, so the joints never jump a full turn at a point. The joints move at a steady rate, so the hand traces a curve, not a straight line. The ghost's turn is wrapped relative to the arm's, so near 180° the two don't go opposite ways. Its curve can differ from the arm's when the links have different lengths, and it is shown as a faint blue dotted line.

### Cartesian sweep

For each segment, the hand moves along the straight line from point $A$ to point $B$:

```math
p(t) = A + t\,(B - A)
```

IK is solved again at every frame for $p(t)$. Before playing, the app checks three points: both ends and the point on the line closest to the base. A line's farthest point from the base is always one of its ends, so if the arm reaches all three, it reaches everything between. If not, the sweep is refused and the segment is named. That segment is drawn red in the preview.

### Singularities

The arm is *singular* when the elbow is straight ($\theta_2 = 0°$) or fully folded ($\theta_2 = 180°$). The Jacobian, the matrix that turns joint speeds into hand speed, then has determinant

```math
\det J = L_1 L_2 \sin\theta_2 = 0
```

so there is a direction the hand can't move in, however fast the joints turn. Near those poses, a straight-line move needs very fast joint motion.

The app measures closeness as the elbow's distance in degrees from 0° or 180° (the meter, 0–90°). Inside 15° counts as the caution zone. The zone's edges on the plot come from the law of cosines,

```math
d = \sqrt{L_1^2 + L_2^2 + 2 L_1 L_2 \cos\theta_2}
```

evaluated at $\theta_2 = 15°$ (outer edge) and $165°$ (inner edge). The outer band is much thinner than the inner one: near full stretch, $\cos\theta_2$ is almost flat, so the hand's distance barely changes even as the elbow bends noticeably.

### Easing

A plain $t$ starts and stops abruptly. Each frame's $t$ is passed through a cubic smoothstep first:

```math
s(t) = 3t^2 - 2t^3
```

It still runs from 0 to 1, but its slope is zero at both ends. The arm speeds up gently and slows down into the target.

### Ping-pong export

A sweep is $N$ frames (60). The GIF uses $2N$: frames $0 \dots N-1$ go forward, and for frames $i \ge N$ the app uses $2N - 1 - i$, which counts back down. The GIF then loops seamlessly.

## How the code is organized

| File | Job |
|---|---|
| `arm.py` | `Link` and `Arm`: the arm's shape, angles and forward kinematics (where each joint is). Knows nothing about the screen. |
| `solver.py` | `IKSolver`: turns a target point into joint angles. Returns `None` if the point can't be reached. |
| `view.py` | `ArmView`: draws the arm, ghost, markers and paths with matplotlib. Only draws, never decides. |
| `app.py` | `ArmApp`: the Tk window, the buttons and all the decisions. Connects the other three. |

```mermaid
flowchart LR
    User([User]) -->|clicks, sliders, buttons| App[app.py<br/>ArmApp]
    App -->|target point| Solver[solver.py<br/>IKSolver]
    Solver -->|joint angles or None| App
    App -->|set angles / lengths| Arm[arm.py<br/>Arm + Link]
    Arm -->|joint positions| View[view.py<br/>ArmView]
    App -->|what to draw| View
    View -->|matplotlib figure| Screen([Window])
```

### What happens when you click the plot

```mermaid
flowchart TD
    A[Click on plot] --> B{Inside the axes?}
    B -- no --> X[Ignore]
    B -- yes --> C{Sweep playing?}
    C -- yes --> M1[Status: wait for the sweep to finish]
    C -- no --> D{Manual mode?}
    D -- no --> M2[Status: switch to Manual]
    D -- yes --> E[Solve IK for the point]
    E --> F{Reachable?}
    F -- no --> R[Red X at the point, arm stays put]
    F -- yes --> G[Move arm, sync sliders]
    G --> H[Add the click as the next point]
    H --> I[Redraw the point list and path preview]
```

### What happens when you press Play

```mermaid
flowchart TD
    P[Play] --> Q{At least 2 points,<br/>all reachable?}
    Q -- no --> S1[Status: too few points, or which one is unreachable]
    Q -- yes --> K{Cartesian Mode?}
    K -- yes --> L{Every straight<br/>segment reachable?}
    L -- no --> S2[Status: which segment crosses min or max reach]
    L -- yes --> Plan
    K -- no --> Plan[Plan each segment: start angles + how far<br/>each joint turns, shortest way around]
    Plan --> Lock[Lock elbow / ghost / Cartesian]
    Lock --> Loop[Each frame: pick the segment,<br/>t goes 0 to 1 within it, eased]
    Loop --> Branch{Cartesian?}
    Branch -- yes --> CP[Point on the line at t, then IK]
    Branch -- no --> JP[Angles = start + t × change]
    CP --> Draw[Set arm, draw arm and ghost]
    JP --> Draw
    Draw --> Last{Last frame?}
    Last -- no --> Loop
    Last -- yes --> Done[Sync sliders, unlock controls]
```

Export runs the same frames forward and then backward, retracing the path to P1, and writes each one into the GIF instead of showing it live.

## Future plans

- **Smart solver (optional toggle):** get through singularities smoothly instead of alarming, by slowing the sweep down near them or using a damped least squares solver.
- **Physics monitoring:** joint velocities, the Jacobian, forces and torques, and link masses.
- **3+ links:** an iterative IK solver (such as CCD) for arms with more than two links. The 2-link math stays as the fast exact path. This will also need a scrollable control panel, since each link adds a row of sliders. The elbow flip and ghost only make sense for 2 links.
