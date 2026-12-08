# Text vs image queries

Knowledge base: 2599 train images (PLIP, pad), d=512, cosine via inner product. Image queries: 1690 validation + test images. Text queries: 5162 unique validation + test questions (from 12978 QA rows), PLIP text embeddings. Each query set has its own ground truth: exact flat top-10.

recall@k = mean |approx top-k & flat top-k| / k. within top-N = share of the 10 returned slots holding an item whose exact rank is <= N (empty slots count as misses); beyond top-100 = share with exact rank > 100. Latency: one query at a time, k=10, 1 FAISS thread, 50 warm-up queries, mean over all queries. HNSW ndis = distance computations per query (faiss hnsw_stats).

faiss 1.16.0, Intel64 Family 6 Model 183 Stepping 1, GenuineIntel, Windows-10-10.0.26300-SP0

## Recall and search cost

| kind | build params | search | R@10 image | R@10 text | within top-20 image | within top-20 text | beyond top-100 image | beyond top-100 text | latency image (ms) | latency text (ms) | HNSW ndis image | HNSW ndis text |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flat | {} | exact | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.1328 | 0.1232 | - | - |
| hnsw | {"M": 32, "efConstruction": 200} | efSearch=8 | 0.940 | 0.567 | 1.000 | 0.854 | 0.000 | 0.002 | 0.0138 | 0.0233 | 190 | 187 |
| hnsw | {"M": 32, "efConstruction": 200} | efSearch=16 | 0.986 | 0.725 | 1.000 | 0.962 | 0.000 | 0.000 | 0.0189 | 0.0322 | 262 | 271 |
| hnsw | {"M": 32, "efConstruction": 200} | efSearch=32 | 0.998 | 0.853 | 1.000 | 0.995 | 0.000 | 0.000 | 0.0313 | 0.0405 | 383 | 406 |
| hnsw | {"M": 32, "efConstruction": 200} | efSearch=64 | 1.000 | 0.936 | 1.000 | 1.000 | 0.000 | 0.000 | 0.0500 | 0.0577 | 571 | 634 |
| hnsw | {"M": 32, "efConstruction": 200} | efSearch=128 | 1.000 | 0.978 | 1.000 | 1.000 | 0.000 | 0.000 | 0.1140 | 0.1157 | 841 | 987 |
| hnsw | {"M": 32, "efConstruction": 200} | efSearch=256 | 1.000 | 0.994 | 1.000 | 1.000 | 0.000 | 0.000 | 0.1831 | 0.2165 | 1198 | 1453 |
| ivf_flat | {"nlist": 50} | nprobe=1 | 0.595 | 0.311 | 0.821 | 0.522 | 0.004 | 0.046 | 0.0106 | 0.0085 | - | - |
| ivf_flat | {"nlist": 50} | nprobe=2 | 0.785 | 0.471 | 0.964 | 0.755 | 0.000 | 0.005 | 0.0114 | 0.0120 | - | - |
| ivf_flat | {"nlist": 50} | nprobe=4 | 0.917 | 0.648 | 0.998 | 0.929 | 0.000 | 0.000 | 0.0169 | 0.0147 | - | - |
| ivf_flat | {"nlist": 50} | nprobe=8 | 0.982 | 0.819 | 1.000 | 0.994 | 0.000 | 0.000 | 0.0302 | 0.0272 | - | - |
| ivf_flat | {"nlist": 50} | nprobe=16 | 0.998 | 0.941 | 1.000 | 1.000 | 0.000 | 0.000 | 0.0528 | 0.0484 | - | - |
| ivf_flat | {"nlist": 50} | nprobe=32 | 1.000 | 0.994 | 1.000 | 1.000 | 0.000 | 0.000 | 0.0997 | 0.0944 | - | - |
| ivf_pq | {"nlist": 50, "m": 16, "nbits": 8} | nprobe=1 | 0.406 | 0.231 | 0.596 | 0.366 | 0.072 | 0.226 | 0.0340 | 0.0218 | - | - |
| ivf_pq | {"nlist": 50, "m": 16, "nbits": 8} | nprobe=2 | 0.466 | 0.292 | 0.665 | 0.453 | 0.044 | 0.166 | 0.0214 | 0.0261 | - | - |
| ivf_pq | {"nlist": 50, "m": 16, "nbits": 8} | nprobe=4 | 0.488 | 0.332 | 0.690 | 0.503 | 0.034 | 0.129 | 0.0260 | 0.0312 | - | - |
| ivf_pq | {"nlist": 50, "m": 16, "nbits": 8} | nprobe=8 | 0.493 | 0.356 | 0.694 | 0.533 | 0.032 | 0.111 | 0.0258 | 0.0260 | - | - |
| ivf_pq | {"nlist": 50, "m": 16, "nbits": 8} | nprobe=16 | 0.493 | 0.366 | 0.694 | 0.545 | 0.032 | 0.104 | 0.0319 | 0.0314 | - | - |
| lsh | {"nbits": 128} | nbits=128 | 0.273 | 0.020 | 0.395 | 0.035 | 0.283 | 0.876 | 0.0091 | 0.0087 | - | - |
| lsh | {"nbits": 256} | nbits=256 | 0.425 | 0.032 | 0.589 | 0.055 | 0.109 | 0.826 | 0.0133 | 0.0195 | - | - |
| lsh | {"nbits": 512} | nbits=512 | 0.562 | 0.053 | 0.761 | 0.089 | 0.022 | 0.750 | 0.0348 | 0.0229 | - | - |

## Query distributions (exact search, top-10)

| statistic | image | text |
|---|---|---|
| queries | 1690 | 5162 |
| mean cosine to the mean train direction | 0.8837 | 0.2531 |
| mean top-1 cosine | 0.9444 | 0.2873 |
| mean top-10 cosine | 0.9134 | 0.2739 |
| median (top-1 minus top-10 cosine) | 0.0257 | 0.0124 |
| median (top-10 minus top-11 cosine) | 0.0008 | 0.0004 |
| distinct train images in any top-10 | 2419 | 2343 |
| share of top-10 slots held by the 1% most frequent train images | 0.0544 | 0.1080 |
| top-10 lists that the most frequent train image appears in | 61 | 515 |

Reference: the train vectors themselves have mean cosine 0.8834 to the mean train direction.
