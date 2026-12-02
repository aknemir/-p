"""Rastgele harita (occupancy grid) ve başlangıç-hedef üretimi."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAP_SIZE = 64


@dataclass
class Problem:
    """Bir planlama problemi: harita + başlangıç/hedef hücreleri (satır, sütun)."""
    grid: np.ndarray          # (64, 64) uint8, 1 = engel
    start: tuple[int, int]    # (satır, sütun)
    goal: tuple[int, int]


def random_map(rng: np.random.Generator, size: int = MAP_SIZE,
               n_rects: tuple[int, int] = (7, 13),
               n_circles: tuple[int, int] = (4, 9),
               rect_side: tuple[int, int] = (4, 16),
               circle_radius: tuple[int, int] = (3, 7)) -> np.ndarray:
    """Rastgele dikdörtgen ve dairelerden oluşan bir harita üretir.

    Aralıklar (a, b) şeklindedir ve rng.integers(a, b + 1) ile seçilir.
    """
    grid = np.zeros((size, size), dtype=np.uint8)

    for _ in range(rng.integers(n_rects[0], n_rects[1] + 1)):
        h = rng.integers(rect_side[0], rect_side[1] + 1)
        w = rng.integers(rect_side[0], rect_side[1] + 1)
        r0 = rng.integers(0, size - h + 1)
        c0 = rng.integers(0, size - w + 1)
        grid[r0:r0 + h, c0:c0 + w] = 1

    rows, cols = np.mgrid[0:size, 0:size]
    for _ in range(rng.integers(n_circles[0], n_circles[1] + 1)):
        rad = rng.integers(circle_radius[0], circle_radius[1] + 1)
        cr = rng.integers(0, size)
        cc = rng.integers(0, size)
        grid[(rows - cr) ** 2 + (cols - cc) ** 2 <= rad ** 2] = 1

    return grid


def random_free_cell(grid: np.ndarray, rng: np.random.Generator) -> tuple[int, int]:
    free = np.argwhere(grid == 0)
    r, c = free[rng.integers(len(free))]
    return int(r), int(c)


def random_problem(rng: np.random.Generator, size: int = MAP_SIZE,
                   min_dist: float = 30.0, max_tries: int = 200) -> tuple[Problem, list]:
    """Çözümü olan rastgele bir problem üretir.

    Başlangıç ve hedef birbirinden en az `min_dist` hücre uzakta olur ve A* ile
    aralarında yol bulunduğu kontrol edilir. (Problem, A* yolu) döndürür.
    """
    from .astar import astar  # döngüsel import olmasın diye burada

    for _ in range(max_tries):
        grid = random_map(rng, size)
        if grid.mean() > 0.45:          # çok dolu haritaları atla
            continue
        for _ in range(20):
            s = random_free_cell(grid, rng)
            g = random_free_cell(grid, rng)
            if np.hypot(s[0] - g[0], s[1] - g[1]) < min_dist:
                continue
            path = astar(grid, s, g)
            if path is not None:
                return Problem(grid, s, g), path
            break                         # bağlantısız bölgeler: yeni harita dene
    raise RuntimeError("Uygun problem üretilemedi; parametreleri gevşetin.")


def cell_center(cell: tuple[int, int]) -> np.ndarray:
    """Hücre (satır, sütun) -> sürekli nokta (x, y), hücrenin ortası."""
    return np.array([cell[1] + 0.5, cell[0] + 0.5])
