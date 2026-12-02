# Neural RRT*: Öğrenme Destekli Yol Planlama

64×64 kareli haritalarda **RRT\*** ile **Neural RRT\***'ın karşılaştırması.
Bir U-Net, (harita, başlangıç, hedef) girdisinden en kısa yolun geçeceği bölgenin
ısı haritasını tahmin eder; Neural RRT\* örneklerinin bir kısmını bu ısı haritasından alır.

> Wang ve ark., *Neural RRT\*: Learning-Based Optimal Path Planning*, IEEE T-ASE 2020.

![Ağaç büyümesi: RRT* vs Neural RRT*](figures/tree_growth_0.gif)

## Sonuçlar

100 test haritası (eğitimde görülmemiş) × 3 tekrar, en fazla 3000 iterasyon.
Neural RRT\*: örneklerin %50'si ısı haritasından. Tam tablo: [`results/summary.md`](results/summary.md).

| Planlayıcı | Başarı | İlk yol: örnek (medyan) | İlk yol: süre ms (medyan) | İlk yol / A\* | Son yol / A\* |
|---|---|---|---|---|---|
| RRT | 100% | 188 | 5.1 | 1.337 | — |
| RRT\* | 99% | 198 | 8.8 | 1.143 | 0.960 |
| Informed RRT\* | 100% | 172 | 7.3 | 1.125 | 0.939 |
| **Neural RRT\*** | **100%** | **112** | 9.7 | **0.988** | **0.930** |

- Neural RRT\* ilk yolu RRT\*'a göre **%44 daha az örnekle** buluyor ve bu ilk yol
  çok daha kaliteli (A\*'ın 1,14 katı yerine 0,99 katı).
- 100 iterasyonda Neural RRT\* çalıştırmaların %47'sinde yol bulmuşken RRT\* %22'sinde.
- **Dürüst not:** ilk yol *süresinde* (ms) kazanç yok. CNN çıkarımı CPU'da ~3,7 ms
  sürüyor ve 64×64 haritada RRT\* zaten ~9 ms'de yol buluyor. Örnek sayısındaki kazanç,
  çarpışma kontrolünün pahalı olduğu büyük haritalarda / gerçek robotlarda süreye dönüşür.
- Rehberli örnek oranı: 0 (=RRT\*) → 0,25 bile büyük fark yaratıyor; 0,5–0,9 arası
  benzer. Oran 1,0'da da başarı %100 çünkü hedef yanlılığı (goal bias) hâlâ var, ama
  ısı haritası yanılırsa tamlık garantisi kaybolur; bu yüzden 0,5 seçildi.
- Eğitim: U-Net (0,48 M parametre, CPU'da 20 epoch ≈ 40 dk). Doğrulama setinde A\* yol
  piksellerinin %97'si tahmin edilen bölgenin içinde, Dice 0,83.

| İterasyona göre yol uzunluğu ve yol bulma oranı | Test haritalarında ısı haritası |
|---|---|
| ![](figures/cost_vs_iter.png) | ![](figures/heatmaps_test.png) |
| ![](figures/ratio_sweep.png) | ![](figures/first_solution.png) |

## Kurulum

Python 3.10+ gerekir.

```bash
git clone https://github.com/aknemir/neural-rrt-star.git
cd neural-rrt-star
pip install -r requirements.txt
python -m pytest -q          # 6 test geçmeli
```

## Çalıştırma (sırasıyla)

Tüm komutlar repo kök klasöründen çalıştırılır.

| Adım | Komut | Süre (4 çekirdek CPU) | Çıktı |
|---|---|---|---|
| 1. Klasik kontrol | `python -m scripts.demo_classic` | ~15 sn | `figures/classic_demo.png` |
| 2. Veri seti | `python -m scripts.make_dataset` | ~30 sn | `data/*.npz` |
| 3. CNN eğitimi | `python -m scripts.train --base 16 --epochs 20` | ~40 dk (GPU'da birkaç dk) | `models/unet_best.pt` |
| 4. Deneyler | `python -m scripts.run_experiments` | ~10 dk | `results/runs.csv` |
| 4b. Oran deneyi | `python -m scripts.run_experiments --ratio_sweep --maps 50 --reps 2 --iters 1500` | ~5 dk | `results/ratio_sweep.csv` |
| 5. Grafikler | `python -m scripts.make_figures` | saniyeler | `figures/*.png`, `results/summary.md` |
| 6. GIF | `python -m scripts.make_gif` | ~1 dk | `figures/tree_growth_*.gif` |

Eğitilmiş model (`models/unet_best.pt`) repoda olduğu için 3. adımı atlayıp doğrudan
deneylere geçebilirsiniz. Veri seti repoda **yoktur** (`.gitignore`), 2. adım her
seferinde aynı tohumla aynı veriyi üretir.

**Colab'da GPU ile eğitim:** [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aknemir/neural-rrt-star/blob/main/notebooks/train_colab.ipynb)

### Kendi kodunuzda kullanmak

```python
import numpy as np
from nrrt.maps import random_problem, cell_center
from nrrt.planners import plan_rrt_star
from nrrt.samplers import UniformSampler, HeatmapSampler
from nrrt.model import HeatmapPredictor

prob, astar_path = random_problem(np.random.default_rng(0))
s, g = cell_center(prob.start), cell_center(prob.goal)

res = plan_rrt_star(prob.grid, s, g, UniformSampler())                       # RRT*
heat = HeatmapPredictor()(prob.grid, prob.start, prob.goal)
res = plan_rrt_star(prob.grid, s, g, HeatmapSampler(heat, prob.grid, 0.5))   # Neural RRT*
print(res.success, res.cost, res.first_iter)
```

RRT\* ile Neural RRT\* arasındaki tek fark örnekleyicidir (tek satır).

## Proje yapısı

```
nrrt/
  maps.py       rastgele harita (dikdörtgen + daire engeller), başlangıç-hedef seçimi
  astar.py      8 yönlü A* (Öklid sezgisi, heapq), yol maskesi
  geometry.py   Bresenham çarpışma kontrolü, büyüyen KD-tree (cKDTree + tampon)
  samplers.py   Uniform / Heatmap (Neural) / Informed örnekleyiciler
  planners.py   RRT, RRT* (choose-parent + rewire)
  dataset.py    A* ile veri seti üretimi (3 kanal girdi + 1 kanal yol maskesi)
  model.py      U-Net, ağırlıklı BCE + Dice kaybı, ısı haritası tahmincisi
  viz.py        harita / ağaç / yol / ısı haritası çizimi, GIF
scripts/        her aşamanın çalıştırılabilir script'i (yukarıdaki tablo)
tests/          pytest ile hızlı doğruluk kontrolleri
notebooks/      Colab eğitim notebook'u
models/         eğitilmiş model
results/        deney CSV'leri ve özet tablo
figures/        rapora girecek görseller
```

## Tasarım kararları (raporda işe yarar)

- **Koordinatlar:** harita `grid[satır, sütun]`; A* hücrelerle, RRT ailesi sürekli
  `(x, y)` noktalarla çalışır. Başlangıç/hedef hücre merkezleridir.
- **A\*:** 8 yönlü, köşe kesme yasak (çapraz adımda iki yandaki hücre de boş olmalı).
  Öklid sezgisi kabul edilebilir olduğu için bulunan yol en kısa 8 yönlü yoldur.
- **RRT\* neden A\*'dan kısa olabiliyor?** A\* sadece 8 yönde hareket eder; RRT\*
  her açıda gidebilir. Bu yüzden "yol / A\*" oranı 1'in altına inebilir (~0,94).
  A\* burada mutlak alt sınır değil, ortak bir referanstır.
- **Çarpışma kontrolü:** iki noktanın hücreleri arasında Bresenham ile hücre hücre
  kontrol. Not: Bresenham, çapraz komşu iki engelin tam köşe noktasından "sızabilir";
  64×64 ve kalın engellerde pratikte sorun olmuyor.
- **KD-tree:** `cKDTree` sonradan eleman eklemeye izin vermediği için yeni düğümler
  küçük bir tamponda tutulur, tampon 64'e ulaşınca ağaç yeniden kurulur.
- **Rewire yarıçapı:** `r(n) = min(γ·√(log n / n), 2·adım)`, γ = 80. γ'nın teorik alt
  sınırı 64×64 harita için ≈ 70 (Karaman & Frazzoli 2011). γ = 25 ile denediğimizde
  yarıçap adım boyunun altına düştü ve yol neredeyse hiç kısalmadı.
- **Kayıp:** yol pikselleri haritanın ~%1,2'si. Ağırlıklı BCE (`pos_weight=10`) + Dice.
- **Etiket kalınlaştırma:** aynı uzunlukta birçok en kısa yol olabilir; A\* bunlardan
  birini verir. Yol maskesi eğitimde 1 piksel kalınlaştırılır (3 piksel genişlikte koridor).
- **Veri çoğaltma:** haritanın 8 simetrisi (90° döndürme + yansıtma).
- **Neural RRT\* süresine CNN çıkarım süresi de eklenir** (adil karşılaştırma).
- **Rastgelelik:** her çalıştırmanın tohumu (harita, planlayıcı, tekrar)'dan türetilir,
  deneyler birebir tekrarlanabilir.

## Kaynaklar

1. J. Wang, W. Chi, C. Li, C. Wang, M. Q.-H. Meng, "Neural RRT\*: Learning-Based Optimal Path Planning," IEEE T-ASE, 17(4):1748–1758, 2020.
2. S. Karaman, E. Frazzoli, "Sampling-based algorithms for optimal motion planning," IJRR, 30(7):846–894, 2011.
3. J. D. Gammell, S. S. Srinivasa, T. D. Barfoot, "Informed RRT\*," IROS 2014.
4. O. Ronneberger, P. Fischer, T. Brox, "U-Net," MICCAI 2015.
5. A. Sakai ve ark., PythonRobotics — mantığına bakmak için referans alındı, kod kopyalanmadı.
