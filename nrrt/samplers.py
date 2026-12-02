"""Örnekleyiciler: RRT* ile Neural RRT* arasındaki TEK fark buradadır.

Hepsinin arayüzü aynı:  sample(rng, c_best) -> np.array([x, y])
  c_best: şimdiye kadar bulunan en iyi yolun uzunluğu (yol yoksa math.inf).
"""
from __future__ import annotations

import math

import numpy as np


class UniformSampler:
    """Klasik RRT / RRT*: haritanın her yerinden eşit olasılıkla."""

    name = "uniform"

    def __init__(self, size: int = 64):
        self.size = size

    def sample(self, rng: np.random.Generator, c_best: float = math.inf) -> np.ndarray:
        return rng.random(2) * self.size


class HeatmapSampler:
    """Neural RRT*: örneklerin `ratio` kadarı CNN ısı haritasından, kalanı rastgele.

    Isı haritasından örnekleme: her hücre, tahmin edilen olasılığı oranında
    seçilir (engel hücreleri hariç), sonra hücre içinde rastgele bir nokta alınır.
    Rastgele kısım, ısı haritası yanılsa bile algoritmanın yolu bulabilmesini
    (olasılıksal tamlık) korur.
    """

    name = "heatmap"

    def __init__(self, heatmap: np.ndarray, grid: np.ndarray | None = None,
                 ratio: float = 0.5):
        self.size = heatmap.shape[0]
        self.ratio = ratio
        p = np.clip(heatmap.astype(np.float64), 0, None)
        if grid is not None:
            p = p * (grid == 0)
        if p.sum() <= 0:
            p = np.ones_like(p)
        # Birikimli dağılım: rng.random() ile searchsorted -> hızlı seçim
        self.cdf = np.cumsum(p.ravel())
        self.cdf /= self.cdf[-1]
        self.uniform = UniformSampler(self.size)

    def sample(self, rng: np.random.Generator, c_best: float = math.inf) -> np.ndarray:
        if rng.random() >= self.ratio:
            return self.uniform.sample(rng)
        k = int(np.searchsorted(self.cdf, rng.random()))
        r, c = divmod(min(k, len(self.cdf) - 1), self.size)
        return np.array([c + rng.random(), r + rng.random()])


class InformedSampler:
    """Informed RRT* (ekstra): yol bulununca sadece işe yarayabilecek elipsten örnekle.

    Başlangıç ve hedef elipsin odaklarıdır. Uzunluğu c_best'ten kısa olabilecek
    her yol bu elipsin içinde kalır; dışarıdan örnek almak boşa zaman kaybıdır.
    """

    name = "informed"

    def __init__(self, start, goal, size: int = 64):
        self.size = size
        self.start = np.asarray(start, float)
        self.goal = np.asarray(goal, float)
        self.c_min = float(np.linalg.norm(self.goal - self.start))
        self.center = (self.start + self.goal) / 2
        a = (self.goal - self.start) / self.c_min
        self.rot = np.array([[a[0], -a[1]], [a[1], a[0]]])   # x eksenini start->goal'e çevirir
        self.uniform = UniformSampler(size)

    def sample(self, rng: np.random.Generator, c_best: float = math.inf) -> np.ndarray:
        if not math.isfinite(c_best):
            return self.uniform.sample(rng)
        r1 = c_best / 2
        r2 = math.sqrt(max(c_best ** 2 - self.c_min ** 2, 0.0)) / 2
        for _ in range(100):                 # harita dışına düşerse tekrar dene
            # birim daireden düzgün örnek
            ang = rng.random() * 2 * math.pi
            rad = math.sqrt(rng.random())
            unit = np.array([rad * math.cos(ang), rad * math.sin(ang)])
            p = self.rot @ (unit * [r1, r2]) + self.center
            if 0 <= p[0] < self.size and 0 <= p[1] < self.size:
                return p
        return self.uniform.sample(rng)
