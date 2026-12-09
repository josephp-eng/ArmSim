# ArmSim

A 2-link planar robot arm simulator. Move the arm by hand, click a target and let inverse kinematics (IK) solve the joint angles, then sweep between two points and export the motion as a looping GIF.

![Sweep example](sweep.gif)

## Features

- **Forward kinematics:** angle and length sliders for each link, drawn live with matplotlib.
- **Inverse kinematics:** click anywhere on the plot and the arm reaches for it. Unreachable targets show a red X.
- **Elbow flip and ghost:** switch between the two elbow solutions, and optionally show the other one as a faint "ghost" arm.
- **Jog pad:** nudge the hand in X/Y by a chosen step size, with a live X/Y readout.
- **Start/End points:** set them by clicking the plot or with Set Start / Set End at the hand's current position.
- **Two sweep types:**
  - *Joint space* (default): every joint turns at a steady rate. The hand follows a curve.
  - *Cartesian*: the hand moves in a straight line, solving IK on every frame.
- **Path preview:** a dotted line shows the route before you play it. It turns red when the sweep can't be done (for example, a straight line that crosses the unreachable zone near the base).
- **Smooth motion:** sweeps ease in and out instead of starting and stopping abruptly.
- **GIF export:** writes a back-and-forth (ping-pong) loop to `Pictures/ArmSim/`.

## Running it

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
| **Manual** (default) | Move the sliders, jog the hand, click the plot, set Start/End, clear points |
| **Animate** | Play the sweep, export a GIF. The manual controls are locked so they can't fight the animation |

Flip elbow, Show ghost and Cartesian Mode work in both modes, but they are locked while a sweep is playing. The status line at the bottom explains anything that is refused.

## How the code is organised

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
    G --> H[Old End becomes Start, click becomes End]
    H --> I[Redraw the path preview]
```

### What happens when you press Play

```mermaid
flowchart TD
    P[Play] --> Q{Start and End set,<br/>and both reachable?}
    Q -- no --> S1[Status: missing points or unreachable]
    Q -- yes --> K{Cartesian Mode?}
    K -- yes --> L{Every point on the<br/>straight line reachable?}
    L -- no --> S2[Status: crosses min or max reach]
    L -- yes --> Plan
    K -- no --> Plan[Plan: start angles + how far each joint turns<br/>shortest way round]
    Plan --> Lock[Lock elbow / ghost / Cartesian]
    Lock --> Loop[Each frame: t goes 0 to 1, eased]
    Loop --> Branch{Cartesian?}
    Branch -- yes --> CP[Point on the line at t, then IK]
    Branch -- no --> JP[Angles = start + t × change]
    CP --> Draw[Set arm, draw arm and ghost]
    JP --> Draw
    Draw --> Last{Last frame?}
    Last -- no --> Loop
    Last -- yes --> Done[Sync sliders, unlock controls]
```

Export runs the same frames forward and then backward (ping-pong) and writes each one into the GIF instead of showing it live.

## Future plans

- **Package as a Windows .exe** (PyInstaller, using `assets/icon.ico`).
- **Teach mode:** a list of points (A → B → C → …) instead of only Start and End.
- **3+ links:** an iterative IK solver (such as CCD) for arms with more than two links. The 2-link maths stays as the fast exact path. This will also need a scrollable control panel, since each link adds a row of sliders. The elbow flip and ghost only make sense for 2 links.
