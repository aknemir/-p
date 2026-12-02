"""8 yönlü A* (öğretmen / en kısa yol referansı)."""
from __future__ import annotations

import heapq
import math

import numpy as np

SQRT2 = math.sqrt(2.0)
# (satır farkı, sütun farkı, adım maliyeti)
MOVES = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
         (-1, -1, SQRT2), (-1, 1, SQRT2), (1, -1, SQRT2), (1, 1, SQRT2)]


def astar(grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int]):
    """Hücre listesi olarak en kısa yolu döndürür; yol yoksa None.

    - 8 yönlü hareket, düz adım 1, çapraz adım sqrt(2).
    - Sezgi: Öklid mesafesi (kabul edilebilir, yani en kısa yolu garanti eder).
    - Köşe kesme yok: çapraz adım için iki yandaki düz komşu da boş olmalı.
      Böylece yol bir engelin köşesinden "sızmaz".
    """
    H, W = grid.shape
    if grid[start] or grid[goal]:
        return None

    def h(cell):
        return math.hypot(cell[0] - goal[0], cell[1] - goal[1])

    g_cost = {start: 0.0}
    parent = {start: None}
    open_heap = [(h(start), 0.0, start)]
    closed = set()

    while open_heap:
        _, g, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue                      # aynı hücrenin eski (pahalı) kaydı
        if cur == goal:
            path = []
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            return path[::-1]
        closed.add(cur)

        r, c = cur
        for dr, dc, step in MOVES:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < H and 0 <= nc < W) or grid[nr, nc]:
                continue
            if dr and dc and (grid[r + dr, c] or grid[r, c + dc]):
                continue                  # köşe kesme yasak
            nxt = (nr, nc)
            ng = g + step
            if ng < g_cost.get(nxt, math.inf):
                g_cost[nxt] = ng
                parent[nxt] = cur
                heapq.heappush(open_heap, (ng + h(nxt), ng, nxt))
    return None


def path_length_cells(path) -> float:
    """Hücre yolunun uzunluğu (düz = 1, çapraz = sqrt(2))."""
    return float(sum(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(path, path[1:])))


def path_mask(path, shape) -> np.ndarray:
    """Yolun geçtiği hücreler 1, diğerleri 0 olan maske (CNN hedefi)."""
    mask = np.zeros(shape, dtype=np.uint8)
    for r, c in path:
        mask[r, c] = 1
    return mask
