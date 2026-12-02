"""Aşama 3: U-Net eğitimi (CPU'da da, Colab GPU'sunda da çalışır).

    python -m scripts.train                     # varsayılanlar
    python -m scripts.train --epochs 40 --base 32

Çıktılar:
    models/unet_best.pt          en düşük doğrulama kaybındaki model
    results/train_history.csv    her epoch'un kayıp ve metrikleri
    figures/train_curves.png, figures/heatmaps_test.png
"""
import argparse
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from nrrt.dataset import load
from nrrt.model import UNet, bce_dice_loss, dilate, to_tensor
from nrrt.viz import draw_heatmap, draw_map


def augment(x, y):
    """Rastgele 90° döndürme + yansıtma (haritanın 8 simetrisi). Bedava veri çoğaltma."""
    k = int(torch.randint(4, (1,)))
    x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (2, 3))
    if torch.rand(1) < 0.5:
        x, y = x.flip(3), y.flip(3)
    return x, y


@torch.no_grad()
def evaluate(model, X, Y, args, device):
    model.eval()
    tot, n, cover, dice_num, dice_den = 0.0, 0, 0.0, 0.0, 0.0
    for i in range(0, len(X), 512):
        x = to_tensor(X[i:i + 512]).to(device)
        y_raw = to_tensor(Y[i:i + 512]).to(device)
        y = dilate(y_raw, args.dilate)
        logits = model(x)
        tot += bce_dice_loss(logits, y, args.pos_weight).item() * len(x)
        n += len(x)
        pred = (torch.sigmoid(logits) > 0.5).float()
        # Kapsama: A* yolunun piksellerinin ne kadarı tahmin edilen bölgede?
        cover += ((pred * y_raw).sum((1, 2, 3)) / y_raw.sum((1, 2, 3))).sum().item()
        dice_num += 2 * (pred * y).sum().item()
        dice_den += (pred.sum() + y.sum()).item()
    return tot / n, cover / n, dice_num / max(dice_den, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--base", type=int, default=32, help="U-Net ilk katmandaki kanal sayısı")
    ap.add_argument("--pos_weight", type=float, default=10.0)
    ap.add_argument("--dilate", type=int, default=1, help="yol maskesini kaç piksel kalınlaştır")
    ap.add_argument("--out", default="models/unet_best.pt")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va = load(f"{args.data}/train.npz"), load(f"{args.data}/val.npz")
    print(f"cihaz: {device}, eğitim {len(tr['X'])}, doğrulama {len(va['X'])}")

    model = UNet(base=args.base).to(device)
    print(f"parametre sayısı: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(tr["X"]) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)

    Xtr, Ytr = tr["X"], tr["Y"]
    history, best = [], float("inf")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, run = time.time(), 0.0
        perm = np.random.permutation(len(Xtr))
        nb = len(Xtr) // args.bs
        for b in range(nb):
            idx = np.sort(perm[b * args.bs:(b + 1) * args.bs])
            x = to_tensor(Xtr[idx]).to(device)
            y = dilate(to_tensor(Ytr[idx]).to(device), args.dilate)
            x, y = augment(x, y)
            loss = bce_dice_loss(model(x), y, args.pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item()

        vl, cover, dice = evaluate(model, va["X"], va["Y"], args, device)
        history.append(dict(epoch=ep, train_loss=run / nb, val_loss=vl, val_coverage=cover, val_dice=dice))
        mark = ""
        if vl < best:
            best = vl
            torch.save({"state_dict": model.state_dict(), "base": args.base, "args": vars(args),
                        "epoch": ep, "val_loss": vl}, args.out)
            mark = "  * kaydedildi"
        print(f"epoch {ep:3d}  train {run / nb:.4f}  val {vl:.4f}  kapsama {cover:.3f}  "
              f"dice {dice:.3f}  ({time.time() - t0:.0f} sn){mark}", flush=True)

    os.makedirs("results", exist_ok=True)
    h = pd.DataFrame(history)
    h.to_csv("results/train_history.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    ax[0].plot(h.epoch, h.train_loss, label="eğitim")
    ax[0].plot(h.epoch, h.val_loss, label="doğrulama")
    ax[0].set_xlabel("epoch"), ax[0].set_ylabel("BCE + Dice"), ax[0].legend()
    ax[1].plot(h.epoch, h.val_coverage, label="A* yolu kapsama")
    ax[1].plot(h.epoch, h.val_dice, label="Dice")
    ax[1].set_xlabel("epoch"), ax[1].set_ylim(0, 1), ax[1].legend()
    fig.tight_layout()
    fig.savefig("figures/train_curves.png", dpi=110)

    # Test haritalarında ısı haritası + A* yolu
    from nrrt.model import HeatmapPredictor
    te = load(f"{args.data}/test.npz")
    pred = HeatmapPredictor(args.out, device)
    heat = pred.batch(te["X"][:12])
    fig, axes = plt.subplots(2, 6, figsize=(15, 5.4))
    for i, ax in enumerate(axes.flat):
        s, g = te["starts"][i], te["goals"][i]
        draw_map(ax, te["X"][i, 0], (s[1] + .5, s[0] + .5), (g[1] + .5, g[0] + .5))
        draw_heatmap(ax, heat[i], alpha=0.75)
        ax.imshow(np.ma.masked_equal(te["Y"][i, 0], 0), cmap="cool", alpha=0.9,
                  extent=(0, 64, 64, 0), interpolation="nearest")
    fig.suptitle("Test haritaları: CNN ısı haritası (turuncu-mor) ve A* yolu (mavi)")
    fig.tight_layout()
    fig.savefig("figures/heatmaps_test.png", dpi=100)


if __name__ == "__main__":
    main()
