"""Small tests for the dinosaur game (src/dino.py)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np

from src.dino import DinoGame, animate, play


def _nothing(obs, game):
    return 0


def _heuristic(obs, game):
    """Hand-written rule: duck for nearby birds, jump cacti about 6 frames away."""
    if obs["type"] == 3:
        return 2 if obs["dist"] < 3 * obs["speed"] else 0
    return 1 if obs["dist"] < 6 * obs["speed"] else 0


def test_deterministic_with_seed() -> None:
    a = play(_heuristic, seed=5, max_frames=800)
    b = play(_heuristic, seed=5, max_frames=800)
    assert a.points[0] == b.points[0] and a.frames[0] == b.frames[0]


def test_doing_nothing_crashes_into_first_obstacle() -> None:
    r = play(_nothing, seed=0)
    assert r.points[0] == 0 and r.frames[0] < 300


def test_game_is_playable() -> None:
    r = play(_heuristic, seed=1, max_frames=2000)
    assert r.frames[0] == 2000 and r.points[0] > 30


def test_jump_has_simple_physics() -> None:
    game = DinoGame(seed=0)
    game.reset()
    game.step(1)
    heights = [game.y[0]]
    while game.y[0] > 0:
        game.step(0)
        heights.append(game.y[0])
    assert 25 <= len(heights) <= 32 and 70 < max(heights) < 90
    assert game.jumps[0] == 1


def test_rewards_and_several_dinos() -> None:
    game = DinoGame(n_dinos=3, seed=2, rewards={"jump": 1.0, "death": -5.0})
    game.reset()
    _, r, _ = game.step(np.array([1, 0, 2]))
    assert r.tolist() == [1.0, 0.0, 0.0]
    done = False
    while not done:
        _, r, done = game.step(0)
    assert not game.alive.any() and game.rewards["death"] == -5.0


def test_animation_has_frames() -> None:
    r = play(_nothing, seed=0, record=True)
    anim = animate([r.history], ["test"], step=10, max_images=5)
    assert anim.to_jshtml().count("data:image/png;base64") == 5
