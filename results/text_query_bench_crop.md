# Text vs image queries

Knowledge base: 2599 train images (PLIP, crop), d=512, cosine via inner product. Image queries: 1690 validation + test images. Text queries: 5162 unique validation + test questions (from 12978 QA rows), PLIP text embeddings. Each query set has its own ground truth: exact flat top-10.

recall@k = mean |approx top-k & flat top-k| / k. within top-N = share of the 10 returned slots holding an item whose exact rank is <= N (empty slots count as misses); beyond top-100 = share with exact rank > 100. Latency: one query at a time, k=10, 1 FAISS thread, 50 warm-up queries, mean over all queries. HNSW ndis = distance computations per query (faiss hnsw_stats).

faiss 1.16.0, Intel64 Family 6 Model 183 Stepping 1, GenuineIntel, Windows-10-10.0.26300-SP0

## Recall and search cost

| kind | build params | search | R@10 image | R@10 text | within top-20 image | within top-20 text | beyond top-100 image | beyond top-100 text | latency image (ms) | latency text (ms) | HNSW ndis image | HNSW ndis text |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flat | {} | exact | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.1171 | 0.1172 | - | - |
| hnsw | {"M": 32, "efConstruction": 200} | efSearch=8 | 0.940 | 0.587 | 0.999 | 0.871 | 0.000 | 0.001 | 0.0131 | 0.0130 | 189 | 176 |
| hnsw | {"M": 32, "efConstruction": 200} | efSearch=16 | 0.986 | 0.744 | 1.000 | 0.968 | 0.000 | 0.000 | 0.0165 | 0.0179 | 259 | 257 |
| hnsw | {"M": 32, "efConstruction": 200} | efSearch=32 | 0.999 | 0.875 | 1.000 | 0.997 | 0.000 | 0.000 | 0.0254 | 0.0275 | 376 | 395 |
| hnsw | {"M": 32, "efConstruction": 200} | efSearch=64 | 1.000 | 0.958 | 1.000 | 1.000 | 0.000 | 0.000 | 0.0493 | 0.0500 | 559 | 624 |
| hnsw | {"M": 32, "efConstruction": 200} | efSearch=128 | 1.000 | 0.990 | 1.000 | 1.000 | 0.000 | 0.000 | 0.0845 | 0.0930 | 824 | 978 |
| hnsw | {"M": 32, "efConstruction": 200} | efSearch=256 | 1.000 | 0.998 | 1.000 | 1.000 | 0.000 | 0.000 | 0.1652 | 0.1918 | 1184 | 1444 |
| ivf_flat | {"nlist": 50} | nprobe=1 | 0.588 | 0.350 | 0.819 | 0.569 | 0.008 | 0.056 | 0.0084 | 0.0077 | - | - |
| ivf_flat | {"nlist": 50} | nprobe=2 | 0.781 | 0.506 | 0.960 | 0.779 | 0.000 | 0.003 | 0.0112 | 0.0100 | - | - |
| ivf_flat | {"nlist": 50} | nprobe=4 | 0.922 | 0.671 | 0.998 | 0.937 | 0.000 | 0.000 | 0.0150 | 0.0145 | - | - |
| ivf_flat | {"nlist": 50} | nprobe=8 | 0.982 | 0.824 | 1.000 | 0.994 | 0.000 | 0.000 | 0.0255 | 0.0231 | - | - |
| ivf_flat | {"nlist": 50} | nprobe=16 | 0.998 | 0.939 | 1.000 | 1.000 | 0.000 | 0.000 | 0.0454 | 0.0426 | - | - |
| ivf_flat | {"nlist": 50} | nprobe=32 | 1.000 | 0.994 | 1.000 | 1.000 | 0.000 | 0.000 | 0.0874 | 0.0874 | - | - |
| ivf_pq | {"nlist": 50, "m": 16, "nbits": 8} | nprobe=1 | 0.412 | 0.252 | 0.607 | 0.396 | 0.066 | 0.227 | 0.0196 | 0.0189 | - | - |
| ivf_pq | {"nlist": 50, "m": 16, "nbits": 8} | nprobe=2 | 0.471 | 0.300 | 0.675 | 0.461 | 0.038 | 0.165 | 0.0199 | 0.0202 | - | - |
| ivf_pq | {"nlist": 50, "m": 16, "nbits": 8} | nprobe=4 | 0.497 | 0.334 | 0.702 | 0.504 | 0.029 | 0.135 | 0.0222 | 0.0215 | - | - |
| ivf_pq | {"nlist": 50, "m": 16, "nbits": 8} | nprobe=8 | 0.503 | 0.353 | 0.707 | 0.527 | 0.027 | 0.120 | 0.0244 | 0.0231 | - | - |
| ivf_pq | {"nlist": 50, "m": 16, "nbits": 8} | nprobe=16 | 0.503 | 0.362 | 0.708 | 0.537 | 0.027 | 0.113 | 0.0292 | 0.0284 | - | - |
| lsh | {"nbits": 128} | nbits=128 | 0.299 | 0.023 | 0.428 | 0.041 | 0.253 | 0.858 | 0.0076 | 0.0078 | - | - |
| lsh | {"nbits": 256} | nbits=256 | 0.455 | 0.037 | 0.632 | 0.061 | 0.086 | 0.819 | 0.0116 | 0.0111 | - | - |
| lsh | {"nbits": 512} | nbits=512 | 0.595 | 0.066 | 0.789 | 0.107 | 0.018 | 0.716 | 0.0185 | 0.0172 | - | - |

## Query distributions (exact search, top-10)

| statistic | image | text |
|---|---|---|
| queries | 1690 | 5162 |
| mean cosine to the mean train direction | 0.8472 | 0.2603 |
| mean top-1 cosine | 0.9293 | 0.2921 |
| mean top-10 cosine | 0.8885 | 0.2775 |
| median (top-1 minus top-10 cosine) | 0.0346 | 0.0134 |
| median (top-10 minus top-11 cosine) | 0.0011 | 0.0004 |
| distinct train images in any top-10 | 2437 | 2333 |
| share of top-10 slots held by the 1% most frequent train images | 0.0516 | 0.1339 |
| top-10 lists that the most frequent train image appears in | 59 | 519 |

Reference: the train vectors themselves have mean cosine 0.8467 to the mean train direction.
