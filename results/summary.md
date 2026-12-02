# Deney özeti

100 test haritası × 3 tekrar, en fazla 3000 iterasyon. Yol uzunlukları A* (8 yönlü) uzunluğuna bölünmüştür; RRT* her açıda hareket edebildiği için 1'in altına inebilir.

| Planlayıcı | Başarı | İlk yol: örnek (medyan) | İlk yol: süre ms (medyan) | İlk yol / A* | Son yol / A* | Düğüm sayısı |
|---|---|---|---|---|---|---|
| RRT | 100% | 188 | 5.1 | 1.337 | — | 146 |
| RRT* | 99% | 198 | 8.8 | 1.143 | 0.960 | 2002 |
| Informed RRT* | 100% | 172 | 7.3 | 1.125 | 0.939 | 2131 |
| Neural RRT* | 100% | 112 | 9.7 | 0.988 | 0.930 | 2482 |


## Belirli iterasyonlarda ortalama yol / A* (parantez içinde yol bulma oranı)

| Planlayıcı | it 100 | it 250 | it 500 | it 1000 | it 2000 | it 3000 |
|---|---|---|---|---|---|---|
| RRT* | 1.076 (22%) | 1.062 (58%) | 1.050 (80%) | 1.004 (93%) | 0.967 (98%) | 0.960 (99%) |
| Informed RRT* | 1.060 (26%) | 1.024 (63%) | 0.985 (84%) | 0.960 (95%) | 0.942 (99%) | 0.939 (100%) |
| Neural RRT* | 0.966 (47%) | 0.953 (78%) | 0.944 (94%) | 0.939 (99%) | 0.932 (100%) | 0.930 (100%) |

## Rehberli örnek oranının etkisi (Neural RRT*)

| ratio | success | first_iter | final_ratio |
|---|---|---|---|
| 0.0 | 0.93 | 173.0 | 0.968 |
| 0.25 | 1.0 | 132.0 | 0.93 |
| 0.5 | 0.99 | 100.0 | 0.935 |
| 0.75 | 1.0 | 108.0 | 0.933 |
| 0.9 | 1.0 | 98.5 | 0.936 |
| 1.0 | 1.0 | 98.0 | 0.939 |
