"""Neural RRT* projesi: 64x64 kareli haritalarda öğrenme destekli yol planlama.

Koordinat kuralı (bütün projede aynı):
  - Harita `grid[satır, sütun]` = `grid[y, x]`, 0 = boş, 1 = engel.
  - A* hücrelerle çalışır: hücre = (satır, sütun).
  - RRT ailesi sürekli noktalarla çalışır: nokta = (x, y), 0 <= x, y < 64.
    Bir noktanın hücresi (int(y), int(x)); hücre merkezi (sütun + 0.5, satır + 0.5).
"""
