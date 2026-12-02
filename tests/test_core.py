"""Hızlı kontroller:  python -m pytest -q"""
import math

import numpy as np

from nrrt.astar import astar, path_length_cells
from nrrt.geometry import NearestIndex, bresenham, segment_free
from nrrt.maps import cell_center, random_problem
from nrrt.planners import plan_rrt, plan_rrt_star
from nrrt.samplers import HeatmapSampler, InformedSampler, UniformSampler


def test_bresenham_endpoints_and_continuity():
    cells = list(bresenham(0, 0, 5, 12))
    assert cells[0] == (0, 0) and cells[-1] == (5, 12)
    for (r0, c0), (r1, c1) in zip(cells, cells[1:]):
        assert max(abs(r1 - r0), abs(c1 - c0)) == 1


def test_segment_blocked_by_wall():
    grid = np.zeros((10, 10), np.uint8)
    grid[:, 5] = 1
    assert not segment_free(grid, (1.5, 1.5), (8.5, 1.5))
    assert segment_free(grid, (1.5, 1.5), (3.5, 8.5))


def test_astar_straight_and_wall():
    grid = np.zeros((10, 10), np.uint8)
    p = astar(grid, (0, 0), (0, 9))
    assert path_length_cells(p) == 9
    grid[0:9, 5] = 1                       # alttan dolaşmak zorunda
    p = astar(grid, (0, 0), (0, 9))
    assert p is not None and all(grid[c] == 0 for c in p)
    grid[9, 5] = 1                         # tamamen kapalı
    assert astar(grid, (0, 0), (0, 9)) is None


def test_nearest_index_matches_bruteforce():
    rng = np.random.default_rng(0)
    pts = rng.random((500, 2)) * 64
    idx = NearestIndex(rebuild_every=50)
    for p in pts:
        idx.add(p)
    for q in rng.random((50, 2)) * 64:
        d = np.hypot(*(pts - q).T)
        assert idx.nearest(q) == int(np.argmin(d))
        assert sorted(idx.within(q, 5.0)) == sorted(np.flatnonzero(d <= 5.0).tolist())


def _check_path(grid, res, s, g):
    assert res.success
    assert np.allclose(res.path[0], s) and np.allclose(res.path[-1], g)
    for a, b in zip(res.path, res.path[1:]):
        assert segment_free(grid, a, b)


def test_planners_find_valid_paths():
    rng = np.random.default_rng(3)
    prob, cells = random_problem(rng)
    s, g = cell_center(prob.start), cell_center(prob.goal)
    _check_path(prob.grid, plan_rrt(prob.grid, s, g, max_iter=20000, rng=rng), s, g)
    res = plan_rrt_star(prob.grid, s, g, max_iter=4000, rng=rng)
    _check_path(prob.grid, res, s, g)
    # yol uzunluğu tarihçesi hiç artmamalı
    h = res.cost_history[np.isfinite(res.cost_history)]
    assert np.all(np.diff(h) <= 1e-9)
    # A* 8 yönlü olduğundan RRT* ondan biraz kısa olabilir ama çok kısa olamaz
    assert res.cost >= path_length_cells(cells) * 0.75


def test_samplers_stay_in_map():
    rng = np.random.default_rng(0)
    heat = np.zeros((64, 64))
    heat[10, 20] = 1.0
    hs = HeatmapSampler(heat, ratio=1.0)
    pts = np.array([hs.sample(rng) for _ in range(200)])
    assert np.all((pts[:, 0] >= 20) & (pts[:, 0] < 21) & (pts[:, 1] >= 10) & (pts[:, 1] < 11))
    inf = InformedSampler((5, 5), (50, 40))
    c = 70.0
    for _ in range(200):
        p = inf.sample(rng, c)
        assert 0 <= p[0] < 64 and 0 <= p[1] < 64
        assert math.dist(p, (5, 5)) + math.dist(p, (50, 40)) <= c + 1e-6
    u = UniformSampler()
    assert all(0 <= v < 64 for v in u.sample(rng))
