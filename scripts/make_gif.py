"""Yan yana ağaç büyüme animasyonu: RRT* vs Neural RRT* (aynı harita).

    python -m scripts.make_gif                 # test setinden birkaç harita
    python -m scripts.make_gif --map 7 --iters 1500

Çıktı: figures/tree_growth_<harita>.gif
"""
import argparse

import numpy as np

from nrrt.dataset import load
from nrrt.model import HeatmapPredictor
from nrrt.planners import plan_rrt_star
from nrrt.samplers import HeatmapSampler, UniformSampler
from nrrt.viz import tree_growth_gif


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=int, nargs="*", default=[0, 3, 11])
    ap.add_argument("--iters", type=int, default=1200)
    ap.add_argument("--every", type=int, default=20, help="kaç iterasyonda bir kare")
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    te = load("data/test.npz")
    pred = HeatmapPredictor()
    for i in args.map:
        grid = te["X"][i, 0]
        sc, gc = te["starts"][i], te["goals"][i]
        s, g = np.array([sc[1] + .5, sc[0] + .5]), np.array([gc[1] + .5, gc[0] + .5])
        heat = pred(grid, sc, gc)
        kw = dict(max_iter=args.iters, snapshot_every=args.every)
        res = {
            "RRT*": plan_rrt_star(grid, s, g, UniformSampler(), rng=np.random.default_rng(args.seed), **kw),
            "Neural RRT*": plan_rrt_star(grid, s, g, HeatmapSampler(heat, grid, args.ratio),
                                         rng=np.random.default_rng(args.seed), **kw),
        }
        out = f"figures/tree_growth_{i}.gif"
        tree_growth_gif(grid, s, g, res, out, heatmaps={"Neural RRT*": heat})
        print(f"{out}: RRT* ilk yol it={res['RRT*'].first_iter}, "
              f"Neural RRT* ilk yol it={res['Neural RRT*'].first_iter}")


if __name__ == "__main__":
    main()
