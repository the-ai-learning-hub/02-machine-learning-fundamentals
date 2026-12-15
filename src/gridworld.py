"""The gridworld of Lesson 02 (notebook 04): the world, drawings, animations and the gamepad.

The world is the same as in the interactive demo in the slides::

    . . . . . ★      S  robot start         ★  goal (+20, ends the episode)
    . # # . L .      #  wall                L  lava (−20, ends the episode)
    . . . . L .      C  coin (+5 for every step on it; only on the «with coin» map)
    . # . # . .      every other step costs −1; into a wall or the edge, it stays put
    S . . . . .      episode = 1 attempt: from S to the ★, the lava or 100 steps

Actions: 0 = ↑, 1 = →, 2 = ↓, 3 = ←.

The *machine learning* logic (Q-learning, imitation) stays visible in the notebook; here there is
only the «board» (the rules of the game) and the drawing code, which is long and not very interesting.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Rectangle

LAYOUT = (
    ".....G",
    ".##.L.",
    "....L.",
    ".#.#..",
    "S.....",
)
#: The same world with a coin (+5) on the path, for the *reward hacking* experiment.
COIN_LAYOUT = (
    ".....G",
    ".##.L.",
    "....L.",
    ".#.#..",
    "S.C...",
)
MOVES = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}
ARROWS = ["↑", "→", "↓", "←"]
ARROW_TO_ACTION = {a: i for i, a in enumerate(ARROWS)}

# colours (the same as the palette in src/style.py)
_GREEN, _RED, _YELLOW, _INK, _GREY = "#22a06b", "#e5484d", "#f5a524", "#1f2937", "#6b7280"
_WALL, _FREE = "#4b5563", "#f3f4f6"
_NOTE_CMAP = LinearSegmentedColormap.from_list("scores", ["#e5484d", "#fde7a9", "#22a06b"])


def epsilon(episode: int, n_episodes: int = 400) -> float:
    """The ε schedule from the slides: goes down in a straight line from 1 to 0.05 over 60 % of training and stays there.

    With 400 episodes: ε = 1 − 0.95 · min(1, episode / 240).
    """
    return 1.0 - 0.95 * min(1.0, episode / (0.6 * n_episodes))


@dataclass
class GridWorld:
    """The board: knows where the walls, the ★ and the lava are, and hands out the rewards."""

    layout: tuple[str, ...] = LAYOUT
    step_reward: float = -1.0
    goal_reward: float = 20.0
    lava_reward: float = -20.0
    coin_reward: float = 5.0
    max_steps: int = 100
    grid: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.grid = np.array([list(row) for row in self.layout])
        self.n_rows, self.n_cols = self.grid.shape
        self.n_states = self.n_rows * self.n_cols
        r, c = np.argwhere(self.grid == "S")[0]
        self.start = int(r * self.n_cols + c)
        self.reset()

    # ---- coordinates ------------------------------------------------------------------
    def rc(self, state: int) -> tuple[int, int]:
        return divmod(int(state), self.n_cols)

    def cell(self, state: int) -> str:
        r, c = self.rc(state)
        return str(self.grid[r, c])

    def free_cells(self) -> list[int]:
        """Cells where the robot can be and still decide (no walls, ★ or lava)."""
        return [s for s in range(self.n_states) if self.cell(s) not in "#GL"]

    # ---- rules -------------------------------------------------------------------------
    def reset(self, start: int | None = None) -> int:
        self.state = self.start if start is None else int(start)
        self.t = 0
        return self.state

    def peek(self, state: int, action: int) -> int:
        """Where the robot would go (without playing)."""
        r, c = self.rc(state)
        dr, dc = MOVES[int(action)]
        nr, nc = r + dr, c + dc
        if 0 <= nr < self.n_rows and 0 <= nc < self.n_cols and self.grid[nr, nc] != "#":
            return nr * self.n_cols + nc
        return int(state)

    def step(self, action: int) -> tuple[int, float, bool, str]:
        """Make one move. Returns ``(new_cell, reward, done, outcome)``.

        ``outcome`` is ``"goal"`` (★), ``"lava"``, ``"timeout"`` (100 steps) or ``""``.
        """
        self.state = self.peek(self.state, action)
        self.t += 1
        kind = self.cell(self.state)
        if kind == "G":
            return self.state, self.goal_reward, True, "goal"
        if kind == "L":
            return self.state, self.lava_reward, True, "lava"
        reward = self.coin_reward if kind == "C" else self.step_reward
        if self.t >= self.max_steps:
            return self.state, reward, True, "timeout"
        return self.state, reward, False, ""


def play(world: GridWorld, policy, start: int | None = None, rng=None, max_steps: int | None = None):
    """Play one episode with ``policy(cell) -> action`` (or ``None`` = random move).

    Returns ``(path, points, outcome)``.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    s = world.reset(start)
    path, total, done, outcome = [s], 0.0, False, ""
    limit = max_steps or world.max_steps
    while not done and world.t < limit:
        a = policy(s)
        if a is None:
            a = int(rng.integers(4))
        s, r, done, outcome = world.step(int(a))
        path.append(s)
        total += r
    return path, total, outcome or "timeout"


def moving_average(x, window: int = 20) -> np.ndarray:
    """Average of the last ``window`` values (like the yellow line in the slides)."""
    x = np.asarray(x, dtype=float)
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty_like(x)
    for i in range(len(x)):
        lo = max(0, i + 1 - window)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


# ======================================================================== drawings
def draw_world(ax, world: GridWorld, Q=None, policy=None, path=None, robot=None, title=None,
               show_values: bool = True, highlight=None, visits=None, fontsize: int = 15):
    """Draw the grid.

    - ``Q``: the notebook (cells × 4); colours each cell by its best score and writes it.
    - ``policy``: dictionary ``cell -> action`` (or an array with −1 = no idea) for the arrows.
    - ``path``: list of cells the robot went through (yellow line).
    - ``robot``: cell where the robot is drawn (yellow circle).
    - ``highlight``: set of cells to outline (e.g. those visited by the teacher).
    - ``visits``: count per cell; cells with 0 are light grey with «?».
    """
    nr, nc = world.n_rows, world.n_cols
    ax.set_xlim(0, nc)
    ax.set_ylim(nr, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    best = None
    if Q is not None:
        Q = np.asarray(Q)
        seen = np.abs(Q).sum(axis=1) > 0
        best = Q.max(axis=1)
        vals = best[[s for s in world.free_cells() if seen[s]]]
        vmax = max(1.0, float(np.abs(vals).max())) if len(vals) else 1.0
    for s in range(world.n_states):
        r, c = world.rc(s)
        k = world.cell(s)
        face = _FREE
        if k == "#":
            face = _WALL
        elif k == "G":
            face = _GREEN
        elif k == "L":
            face = _RED
        elif best is not None and seen[s]:
            face = _NOTE_CMAP(0.5 + 0.5 * best[s] / vmax)
        elif visits is not None and visits[s] == 0:
            face = "#e5e7eb"
        ax.add_patch(Rectangle((c, r), 1, 1, facecolor=face, edgecolor="white", lw=2.5,
                               hatch="//" if k == "#" else None))
        cx, cy = c + 0.5, r + 0.5
        if k == "G":
            ax.plot(cx, cy, marker="*", ms=fontsize * 2.4, color="white", mec="white")
            continue
        if k == "L":
            ax.text(cx, cy, "L", ha="center", va="center", fontsize=fontsize + 4, color="white",
                    weight="bold")
            continue
        if k == "#":
            continue
        if k == "S":
            ax.text(c + 0.08, r + 0.1, "S", ha="left", va="top", fontsize=fontsize - 2,
                    color=_INK, weight="bold")
        if k == "C":
            ax.add_patch(Circle((c + 0.8, r + 0.2), 0.15, color="#ffd43b", ec=_INK, lw=1, zorder=3))
            ax.text(c + 0.8, r + 0.2, "+5", ha="center", va="center", fontsize=fontsize - 7,
                    weight="bold", color=_INK, zorder=4)
        a = None
        if policy is not None:
            a = policy.get(s) if isinstance(policy, dict) else int(policy[s])
            a = None if a is None or a < 0 else a
        if a is not None:
            ax.text(cx, cy - (0.08 if show_values and best is not None else 0), ARROWS[a],
                    ha="center", va="center", fontsize=fontsize + 6, color=_INK, weight="bold")
        elif policy is not None:
            ax.text(cx, cy, "?", ha="center", va="center", fontsize=fontsize + 2, color=_GREY)
        if best is not None and show_values and seen[s]:
            ax.text(cx, r + 0.85, f"{best[s]:.1f}", ha="center", va="center",
                    fontsize=fontsize - 5, color=_INK)
    if highlight is not None:
        for s in highlight:
            r, c = world.rc(s)
            ax.add_patch(Rectangle((c + 0.04, r + 0.04), 0.92, 0.92, fill=False, ec="#3b82f6",
                                   lw=3, zorder=5))
    if path is not None:
        draw_path(ax, world, path)
    if robot is not None:
        r, c = world.rc(robot)
        ax.add_patch(Circle((c + 0.5, r + 0.5), 0.27, color="#ffd43b", ec=_INK, lw=2.5, zorder=7))
        ax.text(c + 0.5, r + 0.5, "R", ha="center", va="center", fontsize=fontsize - 3,
                weight="bold", color=_INK, zorder=8)
    if title:
        ax.set_title(title, fontsize=13)
    return ax


def draw_path(ax, world: GridWorld, path, color: str = _YELLOW):
    """Draw a path (list of cells) as a line on top of the grid."""
    if len(path) < 2:
        return
    xs = np.array([world.rc(s)[1] + 0.5 for s in path])
    ys = np.array([world.rc(s)[0] + 0.5 for s in path])
    jit = np.linspace(-0.12, 0.12, len(path))  # small offset so the loops are visible
    ax.plot(xs + jit, ys + jit, color=color, lw=3, alpha=0.85, zorder=6)


def plot_returns(ax, returns, eps=None, window: int = 20, title="Points per episode"):
    """Points of each episode (dots) + average of the last ``window`` (line) + ε (optional)."""
    ep = np.arange(1, len(returns) + 1)
    ax.scatter(ep, returns, s=8, color="#3b82f6", alpha=0.45, label="each episode")
    ax.plot(ep, moving_average(returns, window), color=_YELLOW, lw=3,
            label=f"average of the last {window}")
    ax.axhline(0, color=_GREY, lw=1)
    ax.set_xlabel("episode")
    ax.set_ylabel("points (return)")
    ax.set_title(title)
    if eps is not None:
        ax2 = ax.twinx()
        ax2.plot(ep, eps, color=_RED, lw=2, ls="--", label="ε (random moves)")
        ax2.set_ylim(0, 1.05)
        ax2.set_ylabel("ε", color=_RED, rotation=0, labelpad=12)
        ax2.grid(False)
        ax2.spines["right"].set_visible(True)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="center right")
    else:
        ax.legend(loc="lower right")
    return ax


def animate_paths(world: GridWorld, paths, titles, interval: int = 350, max_frames: int = 40,
                  dpi: int = 70):
    """Animate several episodes side by side (one robot per panel). Returns HTML for the notebook."""
    from IPython.display import HTML

    n = len(paths)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.9), dpi=dpi)
    axes = np.atleast_1d(axes)
    n_frames = min(max_frames, max(len(p) for p in paths))

    def frame(i):
        for ax, p, t in zip(axes, paths, titles):
            ax.clear()
            k = min(i, len(p) - 1)
            draw_world(ax, world, path=p[: k + 1], robot=p[k], fontsize=12)
            end = ""
            if k == len(p) - 1:
                last = world.cell(p[-1])
                end = {"G": " · made it!", "L": " · lava!"}.get(last, "")
            ax.set_title(f"{t}\nstep {k}{end}", fontsize=11)
        return []

    anim = animation.FuncAnimation(fig, frame, frames=n_frames, interval=interval, blit=False)
    html = HTML(anim.to_jshtml(default_mode="once"))
    plt.close(fig)
    return html


# ======================================================================== interactivity
def live(render, controls: dict):
    """Show the controls and the result of ``render(**values)`` (a figure).

    The initial result is saved as a normal cell output (visible on GitHub, even without
    interaction); when a control changes, that same output is replaced.
    """
    import ipywidgets as w
    from IPython.display import display

    display(w.HBox(list(controls.values()), layout=w.Layout(flex_flow="row wrap")))
    handle = display(render(**{k: c.value for k, c in controls.items()}), display_id=True)

    def on_change(_change):
        handle.update(render(**{k: c.value for k, c in controls.items()}))

    for c in controls.values():
        c.observe(on_change, names="value")


class PlayGrid:
    """Gamepad with ←↑↓→ buttons for the class to play. Every move is recorded as a
    demonstration ``(cell, action)``. The demonstrations are kept in ``self.demos``
    (one list per attempt)."""

    def __init__(self, world: GridWorld | None = None):
        self.world = world or GridWorld()
        self.demos: list[list[tuple[int, int]]] = []
        self.current: list[tuple[int, int]] = []
        self.path = [self.world.reset()]
        self.total, self.done = 0.0, False
        self.msg = "Play with the arrows. Reach the star without falling into the lava!"
        self.handle = None

    def show(self) -> None:
        import ipywidgets as w
        from IPython.display import display

        btn = {}
        for a, sym in enumerate(ARROWS):
            btn[a] = w.Button(description=sym, layout=w.Layout(width="60px", height="40px"))
            btn[a].on_click(lambda _b, a=a: self.move(a))
        reset = w.Button(description="↺ new attempt", button_style="warning")
        reset.on_click(lambda _b: self.restart())
        clear = w.Button(description="🗑 delete all", button_style="danger")
        clear.on_click(lambda _b: self.clear())
        blank = w.Label(layout=w.Layout(width="60px"))
        pad = w.VBox([w.HBox([blank, btn[0], blank]), w.HBox([btn[3], btn[2], btn[1]])])
        display(w.HBox([pad, w.VBox([reset, clear])]))
        self.handle = display(self.figure(), display_id=True)

    def move(self, a: int) -> None:
        if self.done:
            self.msg = "This attempt is over: press «new attempt»."
            return self.render()
        s = self.world.state
        self.current.append((s, int(a)))
        s2, r, self.done, outcome = self.world.step(a)
        self.path.append(s2)
        self.total += r
        if self.done:
            self.demos.append(self.current)
            self.msg = {"goal": "You reached the goal!", "lava": "You fell into the lava…",
                        "timeout": "Out of time (100 steps)."}[outcome]
            self.msg += f" Demonstration no. {len(self.demos)} recorded."
        else:
            self.msg = f"{ARROWS[a]}  reward {r:+.0f}"
        self.render()

    def restart(self) -> None:
        if self.current and not self.done:  # an unfinished attempt also counts
            self.demos.append(self.current)
        self.current, self.path = [], [self.world.reset()]
        self.total, self.done = 0.0, False
        self.msg = "New attempt."
        self.render()

    def clear(self) -> None:
        self.current, self.done = [], True
        self.demos = []
        self.restart()
        self.msg = "All demonstrations deleted."
        self.render()

    def figure(self):
        fig, ax = plt.subplots(figsize=(4.6, 3.9), dpi=80)
        draw_world(ax, self.world, path=self.path, robot=self.world.state, fontsize=12)
        n_moves = sum(len(d) for d in self.demos) + (0 if self.done else len(self.current))
        ax.set_title(f"points: {self.total:+.0f} · attempts recorded: {len(self.demos)}"
                     f" · moves: {n_moves}\n{self.msg}", fontsize=10)
        plt.close(fig)
        return fig

    def render(self) -> None:
        if self.handle is not None:
            self.handle.update(self.figure())
