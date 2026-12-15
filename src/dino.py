"""An original «endless runner» game (in the style of a dinosaur jumping over cacti), written in NumPy.

Used in the notebook ``03_reinforcement_learning/05_Dino_Game.ipynb``. It is not a copy of any
existing game: the rules, the physics and the drawing (simple Matplotlib shapes) are our own.

Rules
-----
* The dinosaur stays at ``x = DINO_X``; the world (ground and obstacles) moves to the left.
* The speed starts at ``SPEED_START`` and goes up a little every *frame* until ``SPEED_MAX``.
* Obstacles: small cactus, big cactus, group of cacti (on the ground) and bird (in the air, at head
  height: pass it by ducking or with a well-timed jump).
* Actions: ``0`` = do nothing, ``1`` = jump (only on the ground), ``2`` = duck (only on the ground).
* The game can run with several dinosaurs at the same time (``n_dinos``) on the **same** course:
  that is what neuroevolution uses (a whole population playing at once).

Everything is deterministic given the ``seed`` (which only controls the course of obstacles).
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.patches import Polygon, Rectangle

# ---------------------------------------------------------------- game constants
WIDTH = 600              # width of the visible screen (px)
DINO_X = 50              # fixed horizontal position of the dinosaur
DINO_W, DINO_H = 22, 44  # collision box when standing
DUCK_W, DUCK_H = 30, 26  # collision box when ducking
JUMP_V0 = 11.0           # initial vertical speed of a jump
GRAVITY = 0.8
SPEED_START, SPEED_MAX, ACCELERATION = 6.0, 13.0, 0.0035
MARGIN = 2               # slightly «forgiving» collisions (boxes shrunk by 2 px)

ACTIONS = {0: "nothing", 1: "jump", 2: "duck"}

#: type -> (name, width, height, base). ``base`` = height where it starts (0 = on the ground).
OBSTACLES = {
    0: ("small cactus", 14, 28, 0),
    1: ("big cactus", 20, 44, 0),
    2: ("group of cacti", 40, 30, 0),
    3: ("bird", 26, 14, 30),
}
OBS_W = np.array([OBSTACLES[t][1] for t in range(4)], dtype=float)
OBS_H = np.array([OBSTACLES[t][2] for t in range(4)], dtype=float)
OBS_B = np.array([OBSTACLES[t][3] for t in range(4)], dtype=float)

#: Default rewards (can be swapped for the *reward hacking* experiment).
REWARDS = {"obstacle": 1.0, "death": -100.0, "jump": 0.0, "alive": 0.0}

ACTION_COLOR = {0: "#d1d5db", 1: "#22a06b", 2: "#8b5cf6"}


class DinoGame:
    """The environment. ``reset()`` returns the observation; ``step(actions)`` advances one *frame*.

    Parameters
    ----------
    n_dinos : how many dinosaurs play at the same time on the same course.
    seed : controls the course (obstacle types and the distances between them).
    birds : if ``False``, there are only cacti.
    max_frames : the episode ends here even if someone is still alive.
    rewards : dictionary with ``obstacle``, ``death``, ``jump`` and ``alive``.
    record : keep a snapshot of every *frame* in ``self.history`` (to animate).
    """

    def __init__(self, n_dinos: int = 1, seed: int = 0, birds: bool = True,
                 max_frames: int = 2000, rewards: dict | None = None, record: bool = False):
        self.n = n_dinos
        self.seed = seed
        self.birds = birds
        self.max_frames = max_frames
        self.rewards = {**REWARDS, **(rewards or {})}
        self.record = record
        self.reset()

    # ------------------------------------------------------------ world
    def _new_obstacle(self) -> None:
        types = [0, 1, 2, 3] if self.birds else [0, 1, 2]
        probs = [0.3, 0.25, 0.25, 0.2] if self.birds else [0.4, 0.3, 0.3]
        kind = int(self.rng.choice(types, p=probs))
        last = self.obst[-1][0] if self.obst else WIDTH * 0.75
        gap = self.rng.uniform(1.0, 1.9) * (self.speed * 30 + 60)
        self.obst.append([max(last + gap, WIDTH * 0.75), kind, False])  # [x, type, already passed?]

    def reset(self) -> dict:
        self.rng = np.random.default_rng(self.seed)
        self.frame = 0
        self.speed = SPEED_START
        self.y = np.zeros(self.n)          # height of the feet
        self.vy = np.zeros(self.n)
        self.ducking = np.zeros(self.n, dtype=bool)
        self.alive = np.ones(self.n, dtype=bool)
        self.points = np.zeros(self.n, dtype=int)   # obstacles cleared
        self.jumps = np.zeros(self.n, dtype=int)
        self.frames_alive = np.zeros(self.n, dtype=int)
        self.obst: list[list] = []
        while len(self.obst) < 3:
            self._new_obstacle()
        self.history: list[dict] = []
        if self.record:
            self._snapshot()
        return self.observe()

    def next_obstacle(self) -> tuple[float, int]:
        """Distance (px) from the dino's nose to the next obstacle not yet cleared, and its type."""
        for x, kind, _ in self.obst:
            if x + OBS_W[kind] > DINO_X:
                return x - (DINO_X + DINO_W), kind
        return float(WIDTH), 0  # never happens in practice

    def observe(self) -> dict:
        dist, kind = self.next_obstacle()
        return {"dist": dist, "type": kind, "speed": self.speed, "y": self.y.copy(), "vy": self.vy.copy(),
                "on_ground": self.y <= 0, "alive": self.alive.copy()}

    def step(self, actions) -> tuple[dict, np.ndarray, bool]:
        actions = np.broadcast_to(np.asarray(actions), (self.n,))
        r = np.zeros(self.n)
        rew = self.rewards
        on_ground = self.y <= 0
        # 1) actions (only work on the ground)
        jumps = self.alive & on_ground & (actions == 1)
        self.vy[jumps] = JUMP_V0
        self.jumps += jumps
        r += rew["jump"] * jumps
        self.ducking = self.alive & on_ground & (actions == 2)
        # 2) physics: gravity
        in_air = self.alive & ((self.y > 0) | jumps)
        self.y[in_air] += self.vy[in_air]
        self.vy[in_air] -= GRAVITY
        landed = self.y <= 0
        self.y[landed] = 0.0
        self.vy[landed] = 0.0
        # 3) the world moves
        for o in self.obst:
            o[0] -= self.speed
        while self.obst and self.obst[0][0] + OBS_W[self.obst[0][1]] < -20:
            self.obst.pop(0)
        while len(self.obst) < 3:
            self._new_obstacle()
        # 4) collisions
        w = np.where(self.ducking, DUCK_W, DINO_W)
        h = np.where(self.ducking, DUCK_H, DINO_H)
        hit = np.zeros(self.n, dtype=bool)
        for o in self.obst:
            x, kind, _ = o
            if x > DINO_X + DUCK_W or x + OBS_W[kind] < DINO_X:
                continue
            ox0, ox1 = x + MARGIN, x + OBS_W[kind] - MARGIN
            oy0, oy1 = OBS_B[kind] + MARGIN, OBS_B[kind] + OBS_H[kind] - MARGIN
            overlap_x = (DINO_X + MARGIN < ox1) & (DINO_X + w - MARGIN > ox0)
            overlap_y = (self.y + MARGIN < oy1) & (self.y + h - MARGIN > oy0)
            hit |= overlap_x & overlap_y
        dies = hit & self.alive
        r += rew["death"] * dies
        self.alive &= ~dies
        # 5) points: an obstacle that has just been left behind
        for o in self.obst:
            if not o[2] and o[0] + OBS_W[o[1]] < DINO_X:
                o[2] = True
                self.points += self.alive
                r += rew["obstacle"] * self.alive
        r += rew["alive"] * self.alive
        self.frames_alive += self.alive
        self.frame += 1
        self.speed = min(SPEED_MAX, self.speed + ACCELERATION)
        if self.record:
            self._snapshot()
        done = (not self.alive.any()) or self.frame >= self.max_frames
        return self.observe(), r, done

    def _snapshot(self) -> None:
        self.history.append({
            "frame": self.frame, "speed": self.speed, "obst": [(o[0], o[1]) for o in self.obst],
            "y": self.y.copy(), "ducking": self.ducking.copy(), "alive": self.alive.copy(),
            "points": self.points.copy(),
        })


@dataclass
class Result:
    points: np.ndarray     # obstacles cleared by each dino
    frames: np.ndarray     # frames each dino survived
    jumps: np.ndarray
    history: list


def play(policy, seed: int = 0, n_dinos: int = 1, max_frames: int = 2000, birds: bool = True,
         record: bool = False) -> Result:
    """Play one episode. ``policy(obs, game)`` returns the action (or a vector of actions, one per dino)."""
    game = DinoGame(n_dinos=n_dinos, seed=seed, birds=birds, max_frames=max_frames, record=record)
    obs, done = game.reset(), False
    while not done:
        obs, _, done = game.step(policy(obs, game))
    return Result(game.points.copy(), game.frames_alive.copy(), game.jumps.copy(), game.history)


# ---------------------------------------------------------------- drawing
def _draw_dino(ax, y, ducking, color, alpha=1.0, z=3):
    x = DINO_X
    parts = []
    if ducking:
        parts += [Rectangle((x, y + 6), 22, 12), Rectangle((x + 18, y + 10), 14, 14),
                  Rectangle((x + 3, y), 4, 7), Rectangle((x + 14, y), 4, 7), Rectangle((x - 6, y + 12), 7, 4)]
        eye = (x + 27, y + 19)
    else:
        parts += [Rectangle((x, y + 9), 16, 22), Rectangle((x + 8, y + 28), 16, 15),
                  Rectangle((x + 3, y), 4, 10), Rectangle((x + 10, y), 4, 10),
                  Rectangle((x + 15, y + 18), 6, 3), Rectangle((x - 7, y + 16), 8, 5)]
        eye = (x + 19, y + 37)
    for p in parts:
        p.set(facecolor=color, edgecolor="none", alpha=alpha, zorder=z, antialiased=False)
        ax.add_patch(p)
    if alpha > 0.6:
        ax.add_patch(Rectangle(eye, 3, 3, facecolor="white", edgecolor="none", zorder=z + 0.1))


def _draw_obstacle(ax, x, kind, frame):
    _, w, h, b = OBSTACLES[kind]
    green = "#22a06b"
    if kind == 3:  # bird: body + beak + flapping wing
        ax.add_patch(Polygon([(x, b + 7), (x + 8, b + 11), (x + 26, b + 8), (x + 22, b + 3), (x + 8, b + 3)],
                             closed=True, facecolor="#6b7280", edgecolor="none", zorder=2, antialiased=False))
        ax.add_patch(Polygon([(x - 4, b + 8), (x, b + 6), (x, b + 9)], closed=True, facecolor="#f5a524", zorder=2, antialiased=False))
        wing_y = b + 20 if (frame // 6) % 2 == 0 else b - 6
        ax.add_patch(Polygon([(x + 10, b + 8), (x + 18, b + 8), (x + 13, wing_y)], closed=True,
                             facecolor="#6b7280", edgecolor="none", zorder=2, antialiased=False))
        return
    trunks = [(x, w, h)] if kind != 2 else [(x, 11, h), (x + 14, 12, h - 6), (x + 29, 11, h - 2)]
    for tx, tw, th in trunks:
        ax.add_patch(Rectangle((tx + tw * 0.25, 0), tw * 0.5, th, facecolor=green, edgecolor="none", zorder=2, antialiased=False))
        ax.add_patch(Rectangle((tx, th * 0.4), tw * 0.25, th * 0.35, facecolor=green, edgecolor="none", zorder=2, antialiased=False))
        ax.add_patch(Rectangle((tx + tw * 0.75, th * 0.5), tw * 0.25, th * 0.3, facecolor=green, edgecolor="none", zorder=2, antialiased=False))


def draw_scene(ax, snap: dict, title: str | None = None, colors=None, alpha_alive=1.0,
               show_dead: bool = True, extra_text: str = "") -> None:
    """Draw one snapshot of the game on an axis (ground, obstacles, dino(s), score)."""
    ax.clear()
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(-14, 132)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.axhline(0, color="#1f2937", lw=1.2, zorder=1)
    rng = np.random.default_rng(1)  # little pebbles sliding along the ground
    off = (snap["frame"] * snap["speed"]) % 60
    for px in np.arange(0, WIDTH + 60, 60):
        xx = px - off + rng.uniform(0, 30)
        ax.plot([xx, xx + 6], [-5, -5], color="#9ca3af", lw=1, zorder=1)
    for x, kind in snap["obst"]:
        if -40 < x < WIDTH + 10:
            _draw_obstacle(ax, x, kind, snap["frame"])
    n = len(snap["y"])
    if colors is None:
        colors = ["#1f2937"] * n
    for i in range(n):
        if snap["alive"][i]:
            _draw_dino(ax, snap["y"][i], snap["ducking"][i], colors[i], alpha=alpha_alive)
        elif show_dead and n == 1:
            _draw_dino(ax, snap["y"][i], False, "#e5484d", alpha=0.9)
            ax.text(DINO_X + 40, 60, "CRASHED!", color="#e5484d", fontsize=12, fontweight="bold")
    n_alive = int(np.sum(snap["alive"]))
    if n == 1:
        info = f"points {int(snap['points'][0])}   speed {snap['speed']:.1f}"
    else:
        info = f"alive {n_alive}/{n}   best {int(np.max(snap['points']))} points"
    ax.text(WIDTH - 5, 130, info + extra_text, ha="right", va="top", fontsize=9, family="monospace",
            color="#1f2937")
    if title:
        ax.text(5, 130, title, ha="left", va="top", fontsize=10, fontweight="bold", color="#1f2937")


def show_scene(snap: dict, title: str | None = None, figsize=(9, 2.4)):
    fig, ax = plt.subplots(figsize=figsize)
    draw_scene(ax, snap, title)
    plt.tight_layout()
    return fig


def animate(histories: list[list[dict]], titles: list | None = None, step: int = 4,
            max_images: int = 90, dpi: int = 62, width: float = 7.0, colors=None, interval: int = 70):
    """Animate one or more recorded episodes, stacked on top of each other (one panel per episode).

    Returns the ``FuncAnimation`` object; in the notebook use ``HTML(anim.to_jshtml())``.
    """
    titles = titles or [None] * len(histories)
    n_panels = len(histories)
    length = max(len(h) for h in histories)
    idx = list(range(0, length, step))[:max_images]
    fig, axes = plt.subplots(n_panels, 1, figsize=(width, 1.8 * n_panels + 0.1), dpi=dpi, squeeze=False)
    axes = axes[:, 0]

    def image(k):
        for ax, hist, tit in zip(axes, histories, titles):
            snap = hist[min(idx[k], len(hist) - 1)]
            draw_scene(ax, snap, tit, colors=colors, alpha_alive=1.0 if len(snap["y"]) == 1 else 0.45)
        return []

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01, hspace=0.05)
    anim = animation.FuncAnimation(fig, image, frames=len(idx), interval=interval, blit=False)
    plt.close(fig)
    return anim


# ---------------------------------------------------------------- charts
def moving_average(x, window: int = 20) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty_like(x)
    for i in range(len(x)):
        a = max(0, i + 1 - window)
        out[i] = (c[i + 1] - c[a]) / (i + 1 - a)
    return out


def training_plot(points, epsilons=None, window: int = 20, title: str = "Score per episode",
                  color: str = "#3b82f6", ylabel: str = "points (obstacles)"):
    """Score per episode (points + moving average) and, if given, ε over the training."""
    points = np.asarray(points)
    ep = np.arange(1, len(points) + 1)
    if epsilons is None:
        fig, ax1 = plt.subplots(figsize=(9, 3.6))
        axes = [ax1]
    else:
        fig, axes = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
        ax1 = axes[0]
    ax1.scatter(ep, points, s=8, color=color, alpha=0.35, label="one episode")
    ax1.plot(ep, moving_average(points, window), color="#1f2937", lw=2.2, label=f"average of the last {window}")
    ax1.set_ylabel(ylabel)
    ax1.set_title(title)
    ax1.legend(loc="upper left")
    if epsilons is not None:
        axes[1].plot(ep, epsilons, color="#f5a524", lw=2)
        axes[1].set_ylabel("ε (explore)")
        axes[1].set_ylim(-0.05, 1.05)
        axes[1].set_xlabel("episode")
    else:
        ax1.set_xlabel("episode")
    plt.tight_layout()
    return fig


def notebook_map(best_action: np.ndarray, visited: np.ndarray, dist_labels, speed_labels, title: str, ax=None):
    """Distance × speed heatmap with the best action in the notebook (grey = nothing, green = jump,
    purple = duck, white = situation never seen in training)."""
    from matplotlib.colors import ListedColormap

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3))
    img = np.where(visited, best_action, 3).T  # rows = speed
    cmap = ListedColormap([ACTION_COLOR[0], ACTION_COLOR[1], ACTION_COLOR[2], "#ffffff"])
    ax.imshow(img, cmap=cmap, vmin=-0.5, vmax=3.5, aspect="auto", origin="lower")
    ax.set_xticks(range(len(dist_labels)), dist_labels, rotation=60, fontsize=8)
    ax.set_yticks(range(len(speed_labels)), speed_labels, fontsize=9)
    ax.set_title(title, fontsize=11)
    ax.grid(False)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            if img[i, j] == 1:
                ax.text(j, i, "↑", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
            elif img[i, j] == 2:
                ax.text(j, i, "↓", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
    return ax


# ---------------------------------------------------------------- interactivity
def panel(func, controls: dict, text: str = "▶ Train") -> None:
    """Show controls (ipywidgets) and a button; when clicked, run ``func(**values)`` in its own area.

    It runs nothing by itself: in the notebook ``func()`` is called right after, so there is always a
    result with the default values (visible even without a kernel, e.g. on GitHub).
    """
    import ipywidgets as widgets
    from IPython.display import display

    button = widgets.Button(description=text, button_style="warning", layout=widgets.Layout(width="160px"))
    out = widgets.Output()

    def click(_):
        with out:
            out.clear_output(wait=True)
            func(**{name: c.value for name, c in controls.items()})

    button.on_click(click)
    display(widgets.VBox([*controls.values(), button, out]))
