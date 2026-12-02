"""Çarpışma kontrolü (Bresenham) ve en yakın düğüm araması (KD-tree)."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree


def bresenham(r0: int, c0: int, r1: int, c1: int):
    """İki hücre arasındaki doğrunun geçtiği hücreleri sırayla üretir."""
    dr, dc = abs(r1 - r0), abs(c1 - c0)
    sr = 1 if r1 > r0 else -1
    sc = 1 if c1 > c0 else -1
    err = dc - dr
    r, c = r0, c0
    while True:
        yield r, c
        if r == r1 and c == c1:
            return
        e2 = 2 * err
        if e2 > -dr:
            err -= dr
            c += sc
        if e2 < dc:
            err += dc
            r += sr


def point_free(grid: np.ndarray, p) -> bool:
    """Nokta (x, y) harita içinde ve boş bir hücrede mi?"""
    x, y = p
    H, W = grid.shape
    return 0 <= x < W and 0 <= y < H and grid[int(y), int(x)] == 0


def segment_free(grid: np.ndarray, p, q) -> bool:
    """p=(x, y) ile q=(x, y) arasındaki doğru parçası engele değiyor mu?

    Noktaların hücreleri bulunur, aralarındaki hücreler Bresenham ile tek tek
    kontrol edilir. Bir tanesi bile engelse parça geçersizdir.
    """
    if not (point_free(grid, p) and point_free(grid, q)):
        return False
    for r, c in bresenham(int(p[1]), int(p[0]), int(q[1]), int(q[0])):
        if grid[r, c]:
            return False
    return True


def path_length(points) -> float:
    """Sürekli noktalardan oluşan yolun uzunluğu."""
    return float(sum(math.dist(a, b) for a, b in zip(points, points[1:])))


class NearestIndex:
    """Büyüyen bir nokta kümesi için en yakın komşu araması.

    scipy'nin cKDTree'si sonradan nokta eklemeye izin vermez. Bu yüzden:
      - eski noktalar bir cKDTree'de durur,
      - yeni eklenenler küçük bir "tampon" listede bekler (doğrudan taranır),
      - tampon dolunca ağaç tüm noktalarla yeniden kurulur.
    Böylece her sorgu O(log n + tampon) sürer ve ağaç büyüdükçe yavaşlamaz.
    """

    def __init__(self, dim: int = 2, rebuild_every: int = 64):
        self.points = np.empty((1024, dim))
        self.n = 0
        self.tree = None
        self.n_in_tree = 0
        self.rebuild_every = rebuild_every

    def add(self, p) -> None:
        if self.n == len(self.points):
            self.points = np.concatenate([self.points, np.empty_like(self.points)])
        self.points[self.n] = p
        self.n += 1
        if self.n - self.n_in_tree >= self.rebuild_every:
            self.tree = cKDTree(self.points[:self.n])
            self.n_in_tree = self.n

    def nearest(self, p) -> int:
        best_i, best_d = -1, math.inf
        if self.tree is not None:
            best_d, best_i = self.tree.query(p)
        buf = self.points[self.n_in_tree:self.n]
        if len(buf):
            d = np.hypot(buf[:, 0] - p[0], buf[:, 1] - p[1])
            j = int(np.argmin(d))
            if d[j] < best_d:
                best_i, best_d = self.n_in_tree + j, d[j]
        return int(best_i)

    def within(self, p, radius: float) -> list[int]:
        idx = self.tree.query_ball_point(p, radius) if self.tree is not None else []
        buf = self.points[self.n_in_tree:self.n]
        if len(buf):
            d = np.hypot(buf[:, 0] - p[0], buf[:, 1] - p[1])
            idx = list(idx) + [self.n_in_tree + int(j) for j in np.flatnonzero(d <= radius)]
        return list(idx)
