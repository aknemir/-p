"""Aşama 1 kontrolü: RRT* 10 haritada yol buluyor mu, uzunluk A*'a yaklaşıyor mu?

Çalıştırma (repo kökünden):
    python -m scripts.demo_classic
Çıktılar: figures/classic_demo.png, figures/classic_convergence.png
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from nrrt.astar import path_length_cells
from nrrt.maps import cell_center, random_problem
from nrrt.planners import plan_rrt, plan_rrt_star
from nrrt.viz import draw_astar, draw_map, draw_path, draw_tree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", type=int, default=10)
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    fig, axes = plt.subplots(2, 5, figsize=(16, 7))
    checkpoints = [250, 500, 1000, 2000, args.iters]
    ratios = []

    print(f"{'harita':>6} {'A*':>6} {'RRT':>6} " + " ".join(f"{'it' + str(c):>8}" for c in checkpoints))
    for k in range(args.maps):
        prob, cells = random_problem(rng)
        s, g = cell_center(prob.start), cell_center(prob.goal)
        a_len = path_length_cells(cells)
        rrt = plan_rrt(prob.grid, s, g, max_iter=args.iters, rng=rng)
        res = plan_rrt_star(prob.grid, s, g, max_iter=args.iters, rng=rng)
        at = [res.cost_history[c - 1] for c in checkpoints]
        ratios.append(np.array(at) / a_len)
        print(f"{k:>6} {a_len:6.1f} {rrt.cost:6.1f} " + " ".join(f"{v:8.1f}" for v in at))

        if k < 10:
            ax = axes.flat[k]
            draw_map(ax, prob.grid, s, g, title=f"A* {a_len:.1f} · RRT* {res.cost:.1f}")
            draw_tree(ax, res.nodes, res.parents, lw=0.3, alpha=0.5)
            draw_astar(ax, cells)
            draw_path(ax, res.path)

    fig.tight_layout()
    fig.savefig("figures/classic_demo.png", dpi=110)

    r = np.array(ratios)
    print("\nRRT* / A* uzunluk oranı (ortalama, sadece yol bulunanlar):")
    for c, col in zip(checkpoints, r.T):
        ok = np.isfinite(col)
        print(f"  iterasyon {c:>5}: başarı {ok.mean():.0%}, oran {col[ok].mean():.3f}")

    fig2, ax2 = plt.subplots(figsize=(5, 3.5))
    ax2.plot(checkpoints, [np.nanmean(np.where(np.isfinite(c), c, np.nan)) for c in r.T], "o-")
    ax2.axhline(1.0, ls="--", c="gray", label="A* uzunluğu")
    ax2.set_xlabel("iterasyon")
    ax2.set_ylabel("RRT* / A* yol uzunluğu")
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig("figures/classic_convergence.png", dpi=110)


if __name__ == "__main__":
    main()
