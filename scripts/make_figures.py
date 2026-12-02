"""Deney sonuçlarından rapor grafikleri ve özet tablo üretir.

    python -m scripts.make_figures

Girdi:  results/runs.csv, results/cost_histories.npz, (varsa) results/ratio_sweep.csv
Çıktı:  figures/cost_vs_iter.png, figures/first_solution.png, figures/ratio_sweep.png,
        results/summary.md
"""
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ORDER = ["RRT", "RRT*", "Informed RRT*", "Neural RRT*"]
COLORS = {"RRT": "#999999", "RRT*": "#4575b4", "Informed RRT*": "#91bfdb", "Neural RRT*": "#d73027"}


def main():
    warnings.filterwarnings("ignore", "Mean of empty slice")
    df = pd.read_csv("results/runs.csv")
    planners = [p for p in ORDER if p in set(df.planner)]

    # --- Özet tablo -------------------------------------------------------
    df["first_ratio"] = df.first_cost / df.astar_len
    df["final_ratio"] = df.final_cost / df.astar_len
    rows = []
    for p in planners:
        d = df[df.planner == p]
        ok = d[d.success]
        rows.append({
            "Planlayıcı": p,
            "Başarı": f"{d.success.mean():.0%}",
            "İlk yol: örnek (medyan)": f"{ok.first_iter.median():.0f}",
            "İlk yol: süre ms (medyan)": f"{1000 * ok.first_time.median():.1f}",
            "İlk yol / A*": f"{ok.first_ratio.mean():.3f}",
            "Son yol / A*": f"{ok.final_ratio.mean():.3f}" if p != "RRT" else "—",
            "Düğüm sayısı": f"{d.nodes.mean():.0f}",
        })
    table = pd.DataFrame(rows)
    n_maps, n_reps = df["map"].nunique(), df.rep.nunique()
    iters = int(df.iterations.max())
    md = [f"# Deney özeti\n",
          f"{n_maps} test haritası × {n_reps} tekrar, en fazla {iters} iterasyon. "
          f"Yol uzunlukları A* (8 yönlü) uzunluğuna bölünmüştür; RRT* her açıda hareket "
          f"edebildiği için 1'in altına inebilir.\n",
          _to_markdown(table), ""]
    cost_cols = [c for c in df.columns if c.startswith("cost@")]
    if cost_cols:
        md.append("\n## Belirli iterasyonlarda ortalama yol / A* (parantez içinde yol bulma oranı)\n")
        rows = []
        for p in planners:
            if p == "RRT":
                continue
            d = df[df.planner == p]
            r = {"Planlayıcı": p}
            for c in cost_cols:
                v = d[c] / d.astar_len
                r[c.replace("cost@", "it ")] = f"{v.mean():.3f} ({v.notna().mean():.0%})"
            rows.append(r)
        md.append(_to_markdown(pd.DataFrame(rows)))
    with open("results/summary.md", "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))

    # --- İterasyona göre yol uzunluğu -------------------------------------
    h = np.load("results/cost_histories.npz", allow_pickle=True)
    hist, hp, stride = h["hist"], h["planner"], int(h["stride"])
    x = np.arange(1, hist.shape[1] + 1) * stride
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for p in planners:
        if p == "RRT":
            continue
        H = hist[hp == p]
        found = np.isfinite(H)
        ax[1].plot(x, found.mean(0), color=COLORS[p], label=p)
        # Ortalama sadece o ana kadar yol bulunmuş çalıştırmalar üzerinden;
        # çoğunluk yol bulmadan önceki kısım çizilmez.
        m = np.where(found, H, np.nan)
        mean = np.nanmean(m, 0) if found.any() else np.full(len(x), np.nan)
        mean[found.mean(0) < 0.5] = np.nan
        ax[0].plot(x, mean, color=COLORS[p], label=p)
    ax[0].axhline(1.0, ls="--", c="gray", lw=1, label="A*")
    ax[0].set_xlabel("iterasyon (örnek sayısı)")
    ax[0].set_ylabel("yol uzunluğu / A* uzunluğu")
    ax[0].set_title("Yol kalitesi (yol bulunan çalıştırmalar)")
    ax[0].legend()
    ax[1].set_xlabel("iterasyon (örnek sayısı)")
    ax[1].set_ylabel("yol bulunmuş çalıştırma oranı")
    ax[1].set_title("Yol bulma oranı")
    ax[1].set_ylim(0, 1.02)
    ax[1].legend()
    for a in ax:
        a.set_xscale("log")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("figures/cost_vs_iter.png", dpi=120)

    # --- İlk yol için gereken örnek sayısı ---------------------------------
    fig, ax = plt.subplots(figsize=(6, 3.6))
    data = [df[(df.planner == p) & df.success].first_iter for p in planners]
    bp = ax.boxplot(data, tick_labels=planners, showfliers=False, patch_artist=True)
    for patch, p in zip(bp["boxes"], planners):
        patch.set_facecolor(COLORS[p])
        patch.set_alpha(0.7)
    ax.set_ylabel("ilk yol için örnek sayısı")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig("figures/first_solution.png", dpi=120)

    # --- Rehberli örnek oranı deneyi --------------------------------------
    if os.path.exists("results/ratio_sweep.csv"):
        rs = pd.read_csv("results/ratio_sweep.csv")
        rs["final_ratio"] = rs.final_cost / rs.astar_len
        g = rs.groupby("ratio").agg(success=("success", "mean"), first_iter=("first_iter", "median"),
                                    final_ratio=("final_ratio", "mean"))
        print("\nRehberli örnek oranı:\n", g.round(3).to_string())
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
        ax[0].plot(g.index, g.first_iter, "o-", c=COLORS["Neural RRT*"])
        ax[0].set_ylabel("ilk yol: örnek (medyan)")
        ax[1].plot(g.index, g.final_ratio, "o-", c=COLORS["Neural RRT*"])
        ax[1].set_ylabel("son yol / A*")
        ax[2].plot(g.index, g.success, "o-", c=COLORS["Neural RRT*"])
        ax[2].set_ylabel("başarı oranı")
        ax[2].set_ylim(0, 1.02)
        for a in ax:
            a.set_xlabel("ısı haritasından gelen örnek oranı")
            a.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig("figures/ratio_sweep.png", dpi=120)
        with open("results/summary.md", "a") as f:
            f.write("\n## Rehberli örnek oranının etkisi (Neural RRT*)\n\n")
            f.write(_to_markdown(g.reset_index().round(3)) + "\n")


def _to_markdown(df: pd.DataFrame) -> str:
    """pandas.to_markdown 'tabulate' ister; bağımlılık eklememek için basit sürüm."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
