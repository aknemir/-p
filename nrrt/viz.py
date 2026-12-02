"""Ortak çizim fonksiyonları: harita, ağaç, yol, ısı haritası, animasyon."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

START_C, GOAL_C = "#1a9850", "#d73027"


def draw_map(ax, grid, start=None, goal=None, title=None):
    """start/goal: sürekli nokta (x, y)."""
    size = grid.shape[0]
    ax.imshow(grid, cmap="Greys", origin="upper", extent=(0, size, size, 0),
              vmin=0, vmax=1.4, interpolation="nearest")
    if start is not None:
        ax.plot(*start, "o", color=START_C, ms=8, zorder=5)
    if goal is not None:
        ax.plot(*goal, "*", color=GOAL_C, ms=13, zorder=5)
    ax.set_xlim(0, size)
    ax.set_ylim(size, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10)


def draw_tree(ax, nodes, parents, n=None, color="#4575b4", lw=0.5, alpha=0.7):
    n = len(nodes) if n is None else n
    idx = np.arange(1, n)
    idx = idx[parents[idx] >= 0]
    segs = np.stack([nodes[parents[idx]], nodes[idx]], axis=1)
    ax.add_collection(LineCollection(segs, colors=color, linewidths=lw, alpha=alpha))


def draw_path(ax, path, color="#f46d43", lw=2.2, label=None):
    if path is None:
        return
    p = np.asarray(path)
    ax.plot(p[:, 0], p[:, 1], "-", color=color, lw=lw, zorder=4, label=label)


def draw_astar(ax, cells, color="#fdae61", lw=1.5, label="A*"):
    """A* hücre yolunu hücre merkezlerinden geçen çizgi olarak çizer."""
    p = np.array([(c + 0.5, r + 0.5) for r, c in cells])
    ax.plot(p[:, 0], p[:, 1], "--", color=color, lw=lw, zorder=3, label=label)


def draw_heatmap(ax, heat, alpha=0.6):
    size = heat.shape[0]
    ax.imshow(np.ma.masked_less(heat, 0.02), cmap="magma_r", alpha=alpha, origin="upper",
              extent=(0, size, size, 0), vmin=0, vmax=1, interpolation="nearest")


def plot_result(grid, start, goal, result, astar_cells=None, title=None, ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(4, 4))
    draw_map(ax, grid, start, goal, title)
    draw_tree(ax, result.nodes, result.parents)
    if astar_cells is not None:
        draw_astar(ax, astar_cells)
    draw_path(ax, result.path)
    return ax


def tree_growth_gif(grid, start, goal, results: dict, path: str, heatmaps: dict | None = None,
                    fps: int = 8):
    """Birden fazla planlayıcının ağaç büyümesini yan yana GIF olarak kaydeder.

    results: {"RRT*": PlanResult, "Neural RRT*": PlanResult}  (snapshot_every > 0 ile çalıştırılmış)
    """
    from matplotlib.animation import FuncAnimation, PillowWriter

    names = list(results)
    fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 4.4))
    axes = np.atleast_1d(axes)
    n_frames = max(len(results[k].snapshots) for k in names)

    def frame(f):
        for ax, k in zip(axes, names):
            ax.clear()
            res = results[k]
            snap = res.snapshots[min(f, len(res.snapshots) - 1)]
            it, n, parents, pth = snap
            draw_map(ax, grid, start, goal)
            if heatmaps and k in heatmaps:
                draw_heatmap(ax, heatmaps[k], alpha=0.35)
            draw_tree(ax, res.nodes, parents, n=n)
            draw_path(ax, pth)
            cost = f"{res.cost_history[it - 1]:.1f}" if np.isfinite(res.cost_history[it - 1]) else "—"
            ax.set_title(f"{k}\niterasyon {it}  ·  düğüm {n}  ·  yol {cost}", fontsize=9)
        return []

    anim = FuncAnimation(fig, frame, frames=n_frames + fps, blit=False)  # sonda biraz bekle
    fig.tight_layout()
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
