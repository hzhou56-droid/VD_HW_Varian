# Index benchmark

Knowledge base: 2599 train images (PLIP, pad), d=512, cosine via inner product. Queries: 1690 validation + test images. Ground truth: exact flat top-10.

recall@k = mean |approx top-k & flat top-k| / k. Latency: one query at a time, k=10, 1 FAISS thread, 50 warm-up queries, mean and median over all queries. Build time includes training. Size = len(faiss.serialize_index(index)).

faiss 1.16.0, Intel64 Family 6 Model 183 Stepping 1, GenuineIntel, Windows-10-10.0.26300-SP0

| kind | build params | search | recall@1 | recall@5 | recall@10 | latency mean (ms) | latency p50 (ms) | build (s) | size (KB) |
|---|---|---|---|---|---|---|---|---|---|
| flat | {} | exact | 1.000 | 1.000 | 1.000 | 0.1288 | 0.1283 | 0.001 | 5198 |
| hnsw | {"M": 32, "efConstruction": 200} | efSearch=16 | 0.998 | 0.992 | 0.986 | 0.0192 | 0.0187 | 0.247 | 5887 |
| hnsw | {"M": 32, "efConstruction": 200} | efSearch=32 | 0.999 | 0.999 | 0.998 | 0.0273 | 0.0271 | 0.247 | 5887 |
| hnsw | {"M": 32, "efConstruction": 200} | efSearch=64 | 1.000 | 1.000 | 1.000 | 0.0486 | 0.0472 | 0.247 | 5887 |
| hnsw | {"M": 32, "efConstruction": 200} | efSearch=128 | 1.000 | 1.000 | 1.000 | 0.0924 | 0.0914 | 0.247 | 5887 |
| ivf_flat | {"nlist": 50} | nprobe=1 | 0.691 | 0.636 | 0.595 | 0.0085 | 0.0082 | 0.017 | 5319 |
| ivf_flat | {"nlist": 50} | nprobe=2 | 0.860 | 0.820 | 0.785 | 0.0121 | 0.0115 | 0.017 | 5319 |
| ivf_flat | {"nlist": 50} | nprobe=4 | 0.962 | 0.938 | 0.917 | 0.0167 | 0.0162 | 0.017 | 5319 |
| ivf_flat | {"nlist": 50} | nprobe=8 | 0.993 | 0.988 | 0.982 | 0.0279 | 0.0277 | 0.017 | 5319 |
| ivf_flat | {"nlist": 50} | nprobe=16 | 0.999 | 0.999 | 0.998 | 0.0490 | 0.0484 | 0.017 | 5319 |
| ivf_pq | {"nlist": 50, "m": 16, "nbits": 8} | nprobe=1 | 0.249 | 0.363 | 0.406 | 0.0209 | 0.0207 | 0.698 | 673 |
| ivf_pq | {"nlist": 50, "m": 16, "nbits": 8} | nprobe=2 | 0.278 | 0.405 | 0.466 | 0.0214 | 0.0213 | 0.698 | 673 |
| ivf_pq | {"nlist": 50, "m": 16, "nbits": 8} | nprobe=4 | 0.285 | 0.418 | 0.488 | 0.0215 | 0.0213 | 0.698 | 673 |
| ivf_pq | {"nlist": 50, "m": 16, "nbits": 8} | nprobe=8 | 0.285 | 0.422 | 0.493 | 0.0247 | 0.0243 | 0.698 | 673 |
| ivf_pq | {"nlist": 50, "m": 16, "nbits": 8} | nprobe=16 | 0.285 | 0.422 | 0.493 | 0.0301 | 0.0299 | 0.698 | 673 |
| lsh | {"nbits": 128} | nbits=128 | 0.194 | 0.244 | 0.273 | 0.0082 | 0.0082 | 0.021 | 297 |
| lsh | {"nbits": 256} | nbits=256 | 0.331 | 0.390 | 0.425 | 0.0118 | 0.0117 | 0.032 | 593 |
| lsh | {"nbits": 512} | nbits=512 | 0.477 | 0.531 | 0.562 | 0.0188 | 0.0187 | 0.048 | 1187 |
