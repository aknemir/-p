"""A* ile (harita, en kısa yol) veri seti üretimi ve okunması.

Her örnek:
  X: (3, 64, 64) uint8  -> kanal 0 harita, kanal 1 başlangıç, kanal 2 hedef
  Y: (1, 64, 64) uint8  -> A* yolunun geçtiği hücreler (yol maskesi)
Başlangıç/hedef kanallarında tek piksel yerine küçük bir disk (yarıçap 2)
işaretlenir; CNN'in bu noktaları "görmesi" kolaylaşır.
"""
from __future__ import annotations

import numpy as np

from .astar import path_length_cells, path_mask
from .maps import random_problem

MARK_RADIUS = 2


def point_channel(cell, size: int = 64, radius: int = MARK_RADIUS) -> np.ndarray:
    rows, cols = np.mgrid[0:size, 0:size]
    return ((rows - cell[0]) ** 2 + (cols - cell[1]) ** 2 <= radius ** 2).astype(np.uint8)


def make_input(grid: np.ndarray, start, goal) -> np.ndarray:
    """(3, H, W) uint8 CNN girdisi."""
    size = grid.shape[0]
    return np.stack([grid.astype(np.uint8), point_channel(start, size), point_channel(goal, size)])


def generate(n: int, seed: int):
    """n örnek üretir. Sözlük döndürür (np.savez ile kaydedilebilir)."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 3, 64, 64), np.uint8)
    Y = np.zeros((n, 1, 64, 64), np.uint8)
    starts = np.zeros((n, 2), np.int16)
    goals = np.zeros((n, 2), np.int16)
    lengths = np.zeros(n, np.float32)
    for i in range(n):
        prob, path = random_problem(rng)
        X[i] = make_input(prob.grid, prob.start, prob.goal)
        Y[i, 0] = path_mask(path, prob.grid.shape)
        starts[i], goals[i] = prob.start, prob.goal
        lengths[i] = path_length_cells(path)
    return dict(X=X, Y=Y, starts=starts, goals=goals, astar_len=lengths)


def load(path: str) -> dict:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}
