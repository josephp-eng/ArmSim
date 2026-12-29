# ArmSim

A planar robot arm simulator with 2 to 6 links. Move the arm by hand, click a target and let inverse kinematics (IK) solve the joint angles, then teach a path of points and play it back or export it as a looping GIF. Optional tools show the physics behind the motion: the Jacobian, hand velocity, singularities and the torque each joint needs.

![Sweep example](sweep.gif)

With **Hand velocity** and **Jacobian** on, the arrow shows which way the hand is moving and the matrix updates live:

![Sweep with the hand velocity arrow and live Jacobian matrix](jacobian.gif)

## Features

### Moving the arm

- **2 to 6 links:** add or remove links with **+** and **-** at any time, except while a sweep is playing. The slider area scrolls when they don't all fit.
- **Forward kinematics:** angle and length sliders for each link, drawn live with matplotlib.
- **Inverse kinematics:** click anywhere on the plot and the arm reaches for it. Unreachable targets show a red X.
- **Elbow flip and ghost:** switch between the two elbow solutions, and optionally show the other one as a faint "ghost" arm. Dragging the elbow slider past straight switches **Flip elbow** to match. 2 links only.
- **Jog pad:** nudge the hand in X/Y by a chosen step size, with a live X/Y readout.

### Paths and sweeps

- **Teach a path:** build a list of points (P1 → P2 → P3 → …) by clicking the plot, or by jogging and pressing **Add point**. The Points panel lets you select a point (the arm moves to it), move it to the hand with **Update point**, reorder it with **Up**/**Down**, or **Delete** it. The arm stops briefly at each point, like a real robot's exact-stop moves.
- **Two sweep types:**
  - *Joint space* (default): all the joints turn together, starting and stopping at the same time. The hand follows a curve.
  - *Cartesian*: the hand moves in a straight line, solving IK on every frame.
- **Path preview:** a dotted line shows the route before you play it. It turns red when the sweep can't be done (for example, a straight line that crosses the unreachable zone near the base).
- **Smooth motion:** sweeps ease in and out instead of starting and stopping abruptly.
- **Smart solver:** check it and straight-line sweeps slow down near singularities instead of stopping, so no joint turns faster than 200°/s. Off by default.
- **GIF export:** writes the path out and back (P1 → … → last → … → P1) as a loop to `Pictures/ArmSim/`.

### Readouts and physics

- **Joint speed readout:** each joint's speed during a sweep and its peak, in degrees per second. Over 200°/s shows in red.
- **Hand velocity:** check it to see the hand's speed during a sweep and its peak, in meters per second (a length of 1.0 counts as 1 m). A purple arrow at the hand points the way it's moving and grows with its speed. Off by default.
- **Jacobian:** a dropdown that shows the Jacobian matrix above the plot, live for the current pose, with one column per link. **J and inverse** adds the inverse beside the plot: the joint speeds needed to move the hand at 1 m/s in x or y. Entries over 200°/s are red. Off by default.
- **Physics:** check it to give the links mass and swap the joint speeds for the torque each joint needs to hold the arm still. Set each link's mass and a payload at the hand (up to 20 kg each), and turn gravity off for an arm lying flat. Off by default.
- **Singularity meter:** shows live how close the arm is to a singularity, a pose where the hand loses a direction it can move in. In degrees with 2 links, and as a percentage with 3 or more.
- **Singularity warnings:** the zones where the elbow is close to straight or fully folded are shaded amber on the plot. A straight-line segment that passes through a zone is drawn orange. If you play it anyway, the arm stops there with a singularity alarm, like an industrial robot. Joint moves pass through without trouble. The zones and alarm are off by default: check **Singularity warnings** to turn them on. 2 links only.

Rest the mouse on a setting for a short explanation of it.

## Download (Windows)

**[Download ArmSim.exe](https://github.com/josephp-eng/ArmSim/releases/latest/download/ArmSim.exe)**: no Python needed, just run it. You can also browse all versions on the [Releases page](https://github.com/josephp-eng/ArmSim/releases).

The .exe isn't code-signed, so the first time you run it Windows may show "Windows protected your PC". Click **More info**, then **Run anyway**. The first launch takes a few seconds while it unpacks.

## Running from source

Needs Python 3 with Tkinter (included with the standard Windows/macOS installers), plus NumPy 2 or newer, matplotlib and Pillow:

```
pip install -r requirements.txt
```

Then:

```
python app.py
```

To run the tests, which check the math without opening a window:

```
python -m unittest
```

## Using it

The app has two modes, picked at the bottom of the window:

| Mode | What you can do |
|---|---|
| **Manual** (default) | Move the sliders, jog the hand, click the plot, add and edit points, clear points |
| **Animate** | Play the sweep, export a GIF. The manual controls are locked so they can't fight the animation |

Flip elbow, Show ghost, Cartesian Mode, Singularity warnings, Smart solver and the **+**/**-** link buttons work in both modes, but they are locked while a sweep is playing. Hand velocity, Jacobian and Physics, with its masses, only change what is shown, so they are never locked.

Physics swaps the joint speed table for the torque table, which also hides the hand's speed. The arrow stays. An exported GIF includes everything on the plot, like the arrow and the matrices, but not the tables beside it.

The status line at the bottom explains anything that is refused.

### With 3 or more links

Some tools need exactly 2 links and are grayed out otherwise. Hover over one to see why.

| Tool | Why it needs 2 links |
|---|---|
| Flip elbow, Show ghost | A 2-link arm can reach a point in exactly two ways, so there is one "other" elbow. With 3+ links there are infinitely many ways. |
| Singularity warnings | The zones and the alarm judge the arm by its one elbow angle, which matches one distance from the base. A longer arm is singular only when all its links lie along one line, which depends on every joint together, so there is no fixed zone to draw. The Singularity meter still works. |

Everything else works with any number of links, including Cartesian Mode and Smart solver, which watches joint speed rather than the elbow.

## How the math works

Angles are in radians inside the code and in degrees on the sliders. $L_1, L_2, \dots$ are the link lengths, and $\theta_1, \theta_2, \dots$ are the joint angles. Each angle after the first is measured relative to the link before it, not to the ground.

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

- **Maximum reach** is the arm stretched straight: all the lengths added up.
- **Minimum reach** is the arm folded back on itself: $|L_1 - L_2|$. When the links are equal, it can reach the base. When they're not, there's a hole in the middle it can never reach. With 3+ links, there's a hole only if the longest link is longer than all the others together, and its radius is the difference.

Both are drawn as dashed circles.

### Inverse kinematics with 2 links: hand position → angles

For a target $(x, y)$, the base, the elbow and the hand form a triangle with sides $L_1$, $L_2$ and the distance $d = \sqrt{x^2+y^2}$. The law of cosines gives the elbow angle:

```math
\cos\theta_2 = \frac{x^2 + y^2 - L_1^2 - L_2^2}{2 L_1 L_2}
```

If that value is outside $[-1, 1]$, the target is too far or too close and the solver returns `None`. Otherwise:

```math
\theta_2 = \pm\arccos(\cos\theta_2)
```

The $\pm$ is the elbow choice: one sign bends the elbow one way, the other sign mirrors it. **Flip elbow** switches the sign, and the **ghost** is the arm drawn with the other sign.

The app gets that other pose straight from the current angles, without solving IK again. With $\alpha$ the angle from link 1 to the line from the base to the hand, mirroring the arm across that line gives:

```math
\alpha = \mathrm{atan2}(L_2\sin\theta_2,\; L_1 + L_2\cos\theta_2) \qquad \theta_1' = \theta_1 + 2\alpha \qquad \theta_2' = -\theta_2
```

The shoulder angle is the direction to the target, corrected for how far the bent elbow pulls the hand off that line:

```math
\theta_1 = \mathrm{atan2}(y, x) - \mathrm{atan2}(L_2\sin\theta_2,\; L_1 + L_2\cos\theta_2)
```

`atan2` is used instead of `atan` because it handles all four quadrants.

### Inverse kinematics with 3 or more links

There is no formula here, because infinitely many poses reach the same point. The solver starts from a pose and improves it until the hand is on the target (within $10^{-9}$), using damped least squares. The Jacobian $J$ says how the hand moves when each joint turns. With $e$ the vector from the hand to the target, each step turns the joints by:

```math
\Delta\theta = J^T (J J^T + \lambda I)^{-1} e
```

That is about the smallest set of turns that moves the hand by $e$. The damping $\lambda$ keeps the turns from blowing up near singular poses. It shrinks when a step helps and grows when it doesn't. If the arm is stuck in a straight line, the solver bends the joints slightly and tries again.

Because it starts from a pose and changes it as little as possible:

- Clicking and jogging move the arm to a nearby pose instead of a completely different one.
- Along a straight line, each frame starts from the one before, so the arm flows.
- Each taught point remembers the pose it was taught with, so a joint sweep plays the same way every time. A Cartesian sweep starts from P1's pose and carries on from there, so it can arrive at later points in a different pose.

### Joint-space sweep

A path is played one segment at a time (P1 to P2, then P2 to P3, …). For each segment, solve IK at both ends, then find how far each joint has to turn:

```math
\Delta = \theta_{end} - \theta_{start}
```

$\Delta$ is wrapped into $[-\pi, \pi)$, so each joint takes the short way around instead of spinning almost a full turn. Each frame, with $t$ going from 0 to 1:

```math
\theta(t) = \theta_{start} + t\,\Delta
```

Each segment starts exactly where the previous one ended, so the joints never jump a full turn at a point. The hand is only aimed at the two ends, so between them it traces a curve, not a straight line. The ghost's turn is wrapped relative to the arm's, so near 180° the two don't go opposite ways. Its curve can differ from the arm's when the links have different lengths, and it is shown as a faint blue dotted line.

### Cartesian sweep

For each segment, the hand moves along the straight line from point $A$ to point $B$:

```math
p(t) = A + t\,(B - A)
```

IK is solved for $p(t)$ at every frame. Before playing, the app checks three points: both ends and the point on the line closest to the base. A line's farthest point from the base is always one of its ends, so if the arm reaches all three, it reaches everything between. If not, the sweep is refused and the segment is named. That segment is drawn red in the preview.

### Singularities

With 2 links, the arm is *singular* when the elbow is straight ($\theta_2 = 0°$) or fully folded ($\theta_2 = 180°$). The Jacobian, the matrix that turns joint speeds into hand speed, then has determinant

```math
\det J = L_1 L_2 \sin\theta_2 = 0
```

so there is a direction the hand can't move in, however fast the joints turn. Near those poses, a straight-line move needs very fast joint motion.

With 2 links, the meter shows the elbow's distance in degrees from 0° or 180°, so it runs from 0° to 90°. Inside 15° counts as the caution zone. The zone's edges on the plot come from the law of cosines,

```math
d = \sqrt{L_1^2 + L_2^2 + 2 L_1 L_2 \cos\theta_2}
```

evaluated at $\theta_2 = 15°$ (outer edge) and $165°$ (inner edge). The outer band is much thinner than the inner one: near full stretch, $\cos\theta_2$ is almost flat, so the hand's distance barely changes even as the elbow bends noticeably.

With 3 or more links there is no single elbow to measure. The arm is singular when every link lies along one line, straight or folded, because then no joint can move the hand along that line. The meter uses the Jacobian's two singular values instead, which are the hand's speeds in its fastest and slowest directions for the same amount of joint speed:

```math
\text{ratio} = \frac{\sigma_{min}(J)}{\sigma_{max}(J)}
```

It is 0% at a singularity and would be 100% if every direction were equally easy. It doesn't depend on the arm's size or which way it points. Amber starts at 5% and red at 2%, which is about what a 2-link arm with equal links has at 15° and 5° from straight. Most poses are below 50%, so that is a full bar.

### Joint speed

A joint's speed is how far it turned since the last frame, divided by how long a frame lasts (25 ms):

```math
\omega_i = \frac{|\Delta\theta_i|}{\Delta t}
```

These are the sweep's planned speeds. If the computer draws frames more slowly than that, the arm on screen moves slower than the numbers say.

### Hand velocity

The Jacobian $J$ turns joint speeds into the hand's velocity, for any number of links:

```math
\begin{bmatrix} v_x \\ v_y \end{bmatrix} = J\,\dot\theta \qquad J_i = \begin{bmatrix} -(y_{hand} - y_i) \\ x_{hand} - x_i \end{bmatrix}
```

$J_i$ is column $i$ and $(x_i, y_i)$ is where joint $i$ sits. Turning one joint swings the hand in a circle around it, so the hand moves at a right angle to the line from that joint to the hand, faster the farther away it is. $J$ adds up what every joint contributes.

$J$ changes with the pose, so each frame uses the pose halfway between it and the frame before. The readout is the length of $(v_x, v_y)$. The arrow is scaled to the sweep's top speed, so compare two sweeps by their numbers, not their arrows.

### Inverse Jacobian

The inverse answers the opposite question: which joint speeds give the hand velocity you want?

```math
\dot\theta = J^{-1} \begin{bmatrix} v_x \\ v_y \end{bmatrix} \qquad J^{+} = J^T (J J^T)^{-1}
```

The first column is the joint speeds (rad/s) that move the hand at 1 m/s in x, and the second is the same for y. With 2 links, $J$ is square and $J^{+}$ is its true inverse $J^{-1}$. With 3+ links, infinitely many joint speeds give the same hand velocity, and the pseudoinverse $J^{+}$ picks the smallest set (the least sum of squares).

Near a singularity the numbers blow up, because the inverse divides by $\det J$ (or $\det JJ^T$ with 3+ links), which is close to zero. At one, there is no inverse, and the app says so.

### Holding torque

The Jacobian's transpose turns a force at the hand into the torques it causes at the joints. To hold still, the joints push back with the opposite. A payload $m_p$ pulls down with $F = (0, -m_p g)$, so holding it takes:

```math
\tau = -J^T F
```

Each link's weight works the same way, pulling at the link's middle and using the Jacobian of that point. A joint carries only the links after it, so the weights add up toward the base. Written out for one joint, that is every weight it carries times its horizontal distance from the joint:

```math
\tau_i = g \sum_{k \ge i} m_k (x_k - x_i) + g\, m_p (x_{hand} - x_i)
```

Lengths count as meters and masses as kilograms, so torques are in N·m, and positive is counterclockwise. An arm pointing straight up needs none, and one stretched out level needs the most.

This is the torque for standing still. During a sweep, speeding up and slowing down would take more, and that isn't included.

### Smart solver

Near a singularity, a small step of the hand needs a large turn of the joints. The path can't change, because the hand has to stay on the line, so the timing does:

1. Cut the segment's normal eased motion into small steps, 20 per frame, and solve IK at each.
2. Give each step its normal time, or longer if a joint needs it to stay under the limit $\omega_{max}$ = 200°/s:

```math
\Delta t = \max\left(\Delta t_{normal},\; \frac{\max_i |\Delta\theta_i|}{\omega_{max}}\right)
```

3. Add the times up, then read the joint angles off once per frame.

The sweep only slows where it has to, and gets extra frames to do it. If the line crosses the base itself (possible when the links are equal), the shoulder has to turn half a circle while the hand stays put. The arm does that turn at the limit instead of jumping.

Joint-space sweeps don't need this: even a half turn peaks at about 183°/s.

### Easing

A plain $t$ starts and stops abruptly. Each frame's $t$ is passed through a cubic smoothstep first:

```math
s(t) = 3t^2 - 2t^3
```

It still runs from 0 to 1, but its slope is zero at both ends. The arm speeds up gently and slows down into the target.

### Ping-pong export

A sweep of $N$ frames has 60 per segment, plus any that Smart solver adds. The GIF uses $2N$: frames $0 \dots N-1$ go forward, and for frames $i \ge N$ the app uses $2N - 1 - i$, which counts back down. The GIF then loops seamlessly.

## How the code is organized

| File | Job |
|---|---|
| `arm.py` | `Link` and `Arm`: the arm's shape, angles and masses, and the math on them: forward kinematics, the Jacobian and its inverse, holding torques and closeness to singularities. Knows nothing about the screen. |
| `solver.py` | `IKSolver`: turns a target point into joint angles, with a formula for 2 links and damped least squares for more. Returns `None` if the point can't be reached. |
| `view.py` | `ArmView`: draws the arm, ghost, markers, paths, velocity arrow and Jacobian matrices with matplotlib. Only draws, never decides. |
| `app.py` | `ArmApp`: the Tk window, the buttons, the speed and torque tables, planning the sweeps and all the decisions. Connects the others. |
| `tooltip.py` | `Tooltip`: the small help box that appears when the mouse rests on a control. |
| `test_armsim.py` | Tests for the arm, the Jacobian, holding torques, the solver and the straight-line check. |

```mermaid
flowchart LR
    User([User]) -->|clicks, sliders, buttons| App[app.py<br/>ArmApp]
    App -->|target point| Solver[solver.py<br/>IKSolver]
    Solver -->|joint angles or None| App
    App -->|set angles, lengths, masses| Arm[arm.py<br/>Arm + Link]
    Arm -->|hand velocity, torques, singularity meter| App
    Arm -->|joint positions, Jacobian| View[view.py<br/>ArmView]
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
    K -- no --> JP[Joint frames: start + eased t × change,<br/>shortest way around]
    K -- yes --> L{Every straight<br/>segment reachable?}
    L -- no --> S2[Status: which segment crosses min or max reach]
    L -- yes --> SM{Smart solver?}
    SM -- no --> CP[Line frames: point on the line<br/>at eased t, then IK]
    SM -- yes --> SP[Line frames, slowed where a joint<br/>would pass 200°/s]
    JP --> Lock[Work out joint speeds and hand velocity,<br/>lock the motion checkboxes]
    CP --> Lock
    SP --> Lock
    Lock --> Loop[Next frame: set the arm]
    Loop --> Alarm{Cartesian, warnings on, Smart solver off,<br/>and inside the caution zone?}
    Alarm -- yes --> Stop[Singularity alarm: stop here, unlock controls]
    Alarm -- no --> Draw[Draw arm, ghost and arrow,<br/>update speeds, torques and meter]
    Draw --> Last{Last frame?}
    Last -- no --> Loop
    Last -- yes --> Done[Sync sliders, unlock controls]
```

Export runs the same frames forward and then backward, retracing the path to P1, and writes each one into the GIF instead of showing it live. A path that would stop with an alarm can't be exported.

## License

[MIT](LICENSE)
