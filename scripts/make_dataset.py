"""Aşama 2: veri setini üretir ve %80/%10/%10 böler.

    python -m scripts.make_dataset            # 30.000 örnek (4 çekirdekte ~30 sn)
    python -m scripts.make_dataset --n 10000  # daha küçük

Çıktılar: data/train.npz, data/val.npz, data/test.npz, figures/dataset_samples.png
"""
import argparse
import os
import time
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np

from nrrt.dataset import generate
from nrrt.viz import draw_map


def _work(args):
    n, seed = args
    return generate(n, seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    t = time.time()
    chunk = 250
    jobs = [(min(chunk, args.n - i), args.seed * 100_000 + k)
            for k, i in enumerate(range(0, args.n, chunk))]
    with Pool(args.workers) as pool:
        parts = pool.map(_work, jobs)
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    print(f"{args.n} örnek üretildi ({time.time() - t:.0f} sn)")

    n_tr, n_va = int(args.n * 0.8), int(args.n * 0.1)
    splits = {"train": slice(0, n_tr), "val": slice(n_tr, n_tr + n_va), "test": slice(n_tr + n_va, args.n)}
    os.makedirs(args.out, exist_ok=True)
    for name, sl in splits.items():
        path = os.path.join(args.out, f"{name}.npz")
        np.savez_compressed(path, **{k: v[sl] for k, v in data.items()})
        print(f"  {path}: {sl.stop - sl.start} örnek, {os.path.getsize(path) / 1e6:.1f} MB")

    print(f"  ortalama doluluk {data['X'][:, 0].mean():.2f}, "
          f"yol piksellerinin oranı {data['Y'].mean():.3%}, ortalama A* uzunluğu {data['astar_len'].mean():.1f}")

    # Gözle kontrol: rastgele 20 örnek
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(4, 5, figsize=(12, 10))
    for ax, i in zip(axes.flat, rng.choice(args.n, 20, replace=False)):
        X, Y = data["X"][i], data["Y"][i, 0]
        s, g = data["starts"][i], data["goals"][i]
        draw_map(ax, X[0], (s[1] + .5, s[0] + .5), (g[1] + .5, g[0] + .5), f"#{i}  A* {data['astar_len'][i]:.1f}")
        ax.imshow(np.ma.masked_equal(Y, 0), cmap="autumn", extent=(0, 64, 64, 0), interpolation="nearest")
    fig.tight_layout()
    fig.savefig("figures/dataset_samples.png", dpi=90)


if __name__ == "__main__":
    main()
