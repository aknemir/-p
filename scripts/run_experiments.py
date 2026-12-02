"""Aşama 5: planlayıcıları test haritalarında karşılaştırır.

    python -m scripts.run_experiments                   # ana deney: 100 harita x 3 tekrar
    python -m scripts.run_experiments --maps 20 --reps 1  # hızlı deneme
    python -m scripts.run_experiments --ratio_sweep     # rehberli örnek oranı deneyi

Çıktılar:
    results/runs.csv               her çalıştırmanın metrikleri
    results/cost_histories.npz     iterasyona göre yol uzunluğu (grafik için)
    results/ratio_sweep.csv        (--ratio_sweep ile)
Grafik ve tablolar için:  python -m scripts.make_figures
"""
import argparse
import os
import time
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

from nrrt.dataset import load
from nrrt.model import HeatmapPredictor
from nrrt.planners import plan_rrt, plan_rrt_star
from nrrt.samplers import HeatmapSampler, InformedSampler, UniformSampler

CHECKPOINTS = [100, 250, 500, 1000, 2000, 3000]
HIST_STRIDE = 10   # tarihçeyi her 10 iterasyonda bir sakla (dosya küçük kalsın)


def run_one(job):
    """Tek bir (harita, planlayıcı, tekrar) çalıştırması. Pool işçilerinde çalışır."""
    i, planner, rep, grid, s_cell, g_cell, heat, ratio, infer_time, max_iter, astar_len = job
    s = np.array([s_cell[1] + .5, s_cell[0] + .5])
    g = np.array([g_cell[1] + .5, g_cell[0] + .5])
    # Tekrarlanabilir tohum (Python'un hash()'i her çalıştırmada değişir, o yüzden crc32)
    rng = np.random.default_rng(zlib.crc32(f"{i}|{planner}|{rep}|{ratio}".encode()))

    extra = 0.0
    if planner == "RRT":
        res = plan_rrt(grid, s, g, UniformSampler(), max_iter=max_iter, rng=rng)
    elif planner == "RRT*":
        res = plan_rrt_star(grid, s, g, UniformSampler(), max_iter=max_iter, rng=rng)
    elif planner == "Informed RRT*":
        res = plan_rrt_star(grid, s, g, InformedSampler(s, g), max_iter=max_iter, rng=rng)
    elif planner == "Neural RRT*":
        extra = infer_time          # CNN çıkarım süresi de hesaba katılır (adil karşılaştırma)
        res = plan_rrt_star(grid, s, g, HeatmapSampler(heat, grid, ratio), max_iter=max_iter, rng=rng)
    else:
        raise ValueError(planner)

    row = dict(map=i, planner=planner, rep=rep, ratio=ratio, astar_len=astar_len,
               success=res.success, iterations=res.iterations, nodes=len(res.nodes),
               first_iter=res.first_iter, first_time=None if res.first_time is None else res.first_time + extra,
               first_cost=res.first_cost, final_cost=res.cost if res.success else None,
               total_time=res.time + extra, infer_time=extra)
    hist = np.full(max_iter, np.inf, np.float32)
    hist[:len(res.cost_history)] = res.cost_history
    if planner == "RRT" and res.success:
        hist[len(res.cost_history):] = res.cost   # RRT ilk yolda durur, yol sabit kalır
    for c in CHECKPOINTS:
        if c <= max_iter:
            row[f"cost@{c}"] = float(hist[c - 1]) if np.isfinite(hist[c - 1]) else None
    return row, hist[HIST_STRIDE - 1::HIST_STRIDE] / astar_len


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", type=int, default=100)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--model", default="models/unet_best.pt")
    ap.add_argument("--planners", default="RRT,RRT*,Informed RRT*,Neural RRT*")
    ap.add_argument("--ratio_sweep", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    te = load("data/test.npz")
    n = min(args.maps, len(te["X"]))
    pred = HeatmapPredictor(args.model)
    pred.batch(te["X"][:2], bs=1)                # ısınma: ilk çağrı yavaştır, süreye katma
    t0 = time.perf_counter()
    heats = pred.batch(te["X"][:n], bs=1)        # tek tek: gerçek kullanımdaki gibi
    infer = (time.perf_counter() - t0) / n
    print(f"CNN çıkarım süresi: {infer * 1000:.1f} ms/harita (CPU)")

    def job(i, planner, rep, ratio, iters):
        return (i, planner, rep, te["X"][i, 0], te["starts"][i], te["goals"][i], heats[i],
                ratio, infer, iters, float(te["astar_len"][i]))

    os.makedirs("results", exist_ok=True)
    if args.ratio_sweep:
        ratios = [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]
        jobs = [job(i, "Neural RRT*", r, ratio, args.iters)
                for i in range(n) for r in range(args.reps) for ratio in ratios]
        out, path = "results/ratio_sweep.csv", None
    else:
        planners = args.planners.split(",")
        jobs = [job(i, p, r, args.ratio, args.iters) for i in range(n) for p in planners for r in range(args.reps)]
        out, path = "results/runs.csv", "results/cost_histories.npz"

    print(f"{len(jobs)} çalıştırma, {args.workers} işçi ...", flush=True)
    t = time.time()
    with Pool(args.workers) as pool:
        results = pool.map(run_one, jobs, chunksize=4)
    print(f"bitti ({time.time() - t:.0f} sn)")

    df = pd.DataFrame([r for r, _ in results])
    df.to_csv(out, index=False)
    print(f"-> {out}")
    if path:
        np.savez_compressed(path, hist=np.stack([h for _, h in results]),
                            planner=df.planner.values, stride=HIST_STRIDE)
        print(f"-> {path}")

    key = "ratio" if args.ratio_sweep else "planner"
    summary = df.groupby(key).agg(success=("success", "mean"), first_iter=("first_iter", "median"),
                                  first_time_ms=("first_time", lambda x: 1000 * x.median()),
                                  nodes=("nodes", "mean"))
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
