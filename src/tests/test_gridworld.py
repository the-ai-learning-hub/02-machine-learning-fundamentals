"""Small tests for the gridworld (notebook 04). Run from the root: ``uv run pytest -q src/tests/test_gridworld.py``."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from src.gridworld import (ARROW_TO_ACTION, COIN_LAYOUT, GridWorld, draw_world, epsilon,  # noqa: E402
                           moving_average, play)


def run(world: GridWorld, arrows: str):
    s, total = world.reset(), 0.0
    for ch in arrows:
        s, r, done, outcome = world.step(ARROW_TO_ACTION[ch])
        total += r
        if done:
            return total, outcome
    return total, ""


def test_world_shape_and_start() -> None:
    w = GridWorld()
    assert (w.n_rows, w.n_cols) == (5, 6)
    assert w.start == 24 and len(w.free_cells()) == 23


def test_shortest_path_gives_12_points() -> None:
    assert run(GridWorld(), "↑↑↑↑→→→→→") == (12.0, "goal")


def test_lava_and_walls() -> None:
    w = GridWorld()
    assert run(w, "→→→→↑↑") == (-1.0 * 5 - 20, "lava")
    w.reset()
    assert w.peek(w.start, ARROW_TO_ACTION["↓"]) == w.start  # edge: stays put
    assert w.peek(25, ARROW_TO_ACTION["↑"]) == 25  # wall above: stays put


def test_coin_pays_every_step_and_timeout() -> None:
    w = GridWorld(COIN_LAYOUT)
    total, outcome = run(w, "→→" + "↓" * 98)
    assert outcome == "timeout" and total == pytest.approx(-1 + 99 * 5)


def test_epsilon_schedule_matches_slides() -> None:
    assert epsilon(0) == 1.0
    assert epsilon(120) == pytest.approx(0.525)
    assert epsilon(240) == pytest.approx(0.05) and epsilon(399) == pytest.approx(0.05)


def test_play_and_helpers() -> None:
    w = GridWorld()
    up_then_right = lambda s: ARROW_TO_ACTION["↑"] if w.rc(s)[0] > 0 else ARROW_TO_ACTION["→"]
    path, pts, outcome = play(w, up_then_right)
    assert outcome == "goal" and pts == 12 and len(path) == 10
    assert np.allclose(moving_average([0, 2, 4], window=2), [0, 1, 3])
    fig, ax = plt.subplots()
    draw_world(ax, w, Q=np.random.default_rng(0).normal(size=(30, 4)), policy={24: 0}, path=path, robot=5)
    plt.close(fig)
