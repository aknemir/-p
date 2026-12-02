"""RRT ve RRT* planlayıcıları.

Neural RRT* ve Informed RRT* ayrı algoritmalar olarak yazılmadı: hepsi aynı
RRT* kodunu kullanır, sadece örnekleyici (sampler) değişir:

    plan_rrt_star(grid, s, g, sampler=UniformSampler())          # RRT*
    plan_rrt_star(grid, s, g, sampler=HeatmapSampler(heat, grid))  # Neural RRT*
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .geometry import NearestIndex, point_free, segment_free
from .samplers import UniformSampler


@dataclass
class PlanResult:
    path: list | None               # [(x, y), ...] başlangıçtan hedefe, yoksa None
    cost: float                     # yol uzunluğu (yoksa inf)
    nodes: np.ndarray               # (n, 2) ağaçtaki noktalar
    parents: np.ndarray             # (n,) her düğümün ebeveyni (kök için -1)
    iterations: int                 # kullanılan örnek sayısı
    time: float                     # toplam süre (sn)
    first_iter: int | None = None   # ilk yolun bulunduğu iterasyon (örnek sayısı)
    first_time: float | None = None
    first_cost: float | None = None
    cost_history: np.ndarray = field(default_factory=lambda: np.empty(0))  # her iterasyonda en iyi uzunluk
    snapshots: list = field(default_factory=list)  # animasyon için (iter, n_nodes, parents kopyası, yol)

    @property
    def success(self) -> bool:
        return self.path is not None


def plan_rrt_star(grid: np.ndarray, start, goal, sampler=None, *,
                  max_iter: int = 3000, step: float = 3.0, goal_radius: float = 2.0,
                  goal_bias: float = 0.05, gamma: float = 80.0,
                  rewire: bool = True, stop_at_first: bool = False,
                  rng: np.random.Generator | None = None,
                  snapshot_every: int = 0) -> PlanResult:
    """RRT* (rewire=True) veya düz RRT (rewire=False).

    start, goal: sürekli noktalar (x, y).
    step:        bir adımda en fazla ne kadar ilerlenir (steer).
    goal_radius: hedefe bu kadar yaklaşan ve hedefe çarpışmasız bağlanabilen
                 düğüm "hedefe ulaştı" sayılır.
    goal_bias:   örneklerin bu kadarı doğrudan hedef noktası olur.
    gamma:       komşuluk yarıçapı r(n) = min(gamma * sqrt(log n / n), 2*step).
    """
    rng = rng if rng is not None else np.random.default_rng()
    sampler = sampler if sampler is not None else UniformSampler(grid.shape[0])
    start = np.asarray(start, float)
    goal = np.asarray(goal, float)
    t0 = time.perf_counter()

    nodes = [start]
    parent = [-1]
    cost = [0.0]
    children = [[]]
    index = NearestIndex()
    index.add(start)
    goal_nodes = []          # hedefe bağlanabilen düğümler

    best_cost, best_node = math.inf, -1
    first_iter = first_time = first_cost = None
    history = np.full(max_iter, np.inf)
    snapshots = []

    def update_best():
        nonlocal best_cost, best_node
        for i in goal_nodes:
            c = cost[i] + math.dist(nodes[i], goal)
            if c < best_cost:
                best_cost, best_node = c, i

    def propagate(i):
        """i'nin maliyeti değişti: torunlarının maliyetini de güncelle."""
        stack = [i]
        while stack:
            j = stack.pop()
            for k in children[j]:
                cost[k] = cost[j] + math.dist(nodes[j], nodes[k])
                stack.append(k)

    it = 0
    for it in range(1, max_iter + 1):
        # 1) Örnekle
        x_rand = goal.copy() if rng.random() < goal_bias else sampler.sample(rng, best_cost)

        # 2) En yakın düğüm ve steer
        i_near = index.nearest(x_rand)
        x_near = nodes[i_near]
        d = math.dist(x_near, x_rand)
        x_new = x_rand if d <= step else x_near + (x_rand - x_near) * (step / d)

        if point_free(grid, x_new) and segment_free(grid, x_near, x_new):
            # 3) En iyi ebeveyni seç (RRT*'da); RRT'de en yakın düğüm ebeveyndir
            p_best, c_best_new = i_near, cost[i_near] + math.dist(x_near, x_new)
            near = []
            if rewire:
                n = len(nodes) + 1
                radius = min(gamma * math.sqrt(math.log(n) / n), 2 * step)
                near = index.within(x_new, radius)
                for j in near:
                    c = cost[j] + math.dist(nodes[j], x_new)
                    if c < c_best_new and j != i_near and segment_free(grid, nodes[j], x_new):
                        p_best, c_best_new = j, c

            new = len(nodes)
            nodes.append(x_new)
            parent.append(p_best)
            cost.append(c_best_new)
            children.append([])
            children[p_best].append(new)
            index.add(x_new)

            # 4) Yeniden bağla (rewire): komşulara yeni düğüm üzerinden daha kısa yol var mı?
            for j in near:
                if j == p_best:
                    continue
                c = c_best_new + math.dist(x_new, nodes[j])
                if c < cost[j] - 1e-9 and segment_free(grid, x_new, nodes[j]):
                    children[parent[j]].remove(j)
                    parent[j] = new
                    children[new].append(j)
                    cost[j] = c
                    propagate(j)

            # 5) Hedef kontrolü
            if math.dist(x_new, goal) <= goal_radius and segment_free(grid, x_new, goal):
                goal_nodes.append(new)
            if goal_nodes:
                update_best()
                if first_iter is None and best_node >= 0:
                    first_iter, first_time, first_cost = it, time.perf_counter() - t0, best_cost

        history[it - 1] = best_cost
        if snapshot_every and (it % snapshot_every == 0 or it == max_iter):
            snapshots.append((it, len(nodes), np.array(parent),
                              _extract_path(nodes, parent, best_node, goal)))
        if stop_at_first and first_iter is not None:
            break

    path = _extract_path(nodes, parent, best_node, goal)
    return PlanResult(path=path, cost=best_cost, nodes=np.array(nodes), parents=np.array(parent),
                      iterations=it, time=time.perf_counter() - t0,
                      first_iter=first_iter, first_time=first_time, first_cost=first_cost,
                      cost_history=history[:it], snapshots=snapshots)


def plan_rrt(grid, start, goal, sampler=None, **kw) -> PlanResult:
    """Düz RRT: ebeveyn seçimi ve rewire yok, ilk yolda durur."""
    kw.setdefault("stop_at_first", True)
    return plan_rrt_star(grid, start, goal, sampler, rewire=False, **kw)


def _extract_path(nodes, parent, node, goal):
    if node < 0:
        return None
    path = [tuple(goal)]
    while node != -1:
        path.append(tuple(nodes[node]))
        node = parent[node]
    return path[::-1]
