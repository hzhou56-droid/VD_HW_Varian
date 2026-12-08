# Index benchmark

Knowledge base: 2599 train images (PLIP, crop), d=512, cosine via inner product. Queries: 1690 validation + test images. Ground truth: exact flat top-10.

recall@k = mean |approx top-k & flat top-k| / k. Latency: one query at a time, k=10, 1 FAISS thread, 50 warm-up queries, mean and median over all queries. Build time includes training. Size = len(faiss.serialize_index(index)).

faiss 1.16.0, Intel64 Family 6 Model 183 Stepping 1, GenuineIntel, Windows-10-10.0.26300-SP0

| kind | build params | search | recall@1 | recall@5 | recall@10 | latency mean (ms) | latency p50 (ms) | build (s) | size (KB) |
|---|---|---|---|---|---|---|---|---|---|
| flat | {} | exact | 1.000 | 1.000 | 1.000 | 0.1311 | 0.1328 | 0.001 | 5198 |
| hnsw | {"M": 32, "efConstruction": 200} | efSearch=16 | 0.992 | 0.991 | 0.986 | 0.0191 | 0.0179 | 0.223 | 5887 |
| hnsw | {"M": 32, "efConstruction": 200} | efSearch=32 | 0.999 | 0.999 | 0.999 | 0.0280 | 0.0274 | 0.223 | 5887 |
| hnsw | {"M": 32, "efConstruction": 200} | efSearch=64 | 1.000 | 1.000 | 1.000 | 0.0532 | 0.0505 | 0.223 | 5887 |
| hnsw | {"M": 32, "efConstruction": 200} | efSearch=128 | 1.000 | 1.000 | 1.000 | 0.0916 | 0.0880 | 0.223 | 5887 |
| ivf_flat | {"nlist": 50} | nprobe=1 | 0.680 | 0.619 | 0.588 | 0.0083 | 0.0081 | 0.017 | 5319 |
| ivf_flat | {"nlist": 50} | nprobe=2 | 0.857 | 0.806 | 0.781 | 0.0121 | 0.0114 | 0.017 | 5319 |
| ivf_flat | {"nlist": 50} | nprobe=4 | 0.955 | 0.935 | 0.922 | 0.0165 | 0.0159 | 0.017 | 5319 |
| ivf_flat | {"nlist": 50} | nprobe=8 | 0.993 | 0.987 | 0.982 | 0.0281 | 0.0270 | 0.017 | 5319 |
| ivf_flat | {"nlist": 50} | nprobe=16 | 1.000 | 0.999 | 0.998 | 0.0510 | 0.0498 | 0.017 | 5319 |
| ivf_pq | {"nlist": 50, "m": 16, "nbits": 8} | nprobe=1 | 0.243 | 0.354 | 0.412 | 0.0207 | 0.0200 | 0.766 | 673 |
| ivf_pq | {"nlist": 50, "m": 16, "nbits": 8} | nprobe=2 | 0.269 | 0.407 | 0.471 | 0.0217 | 0.0205 | 0.766 | 673 |
| ivf_pq | {"nlist": 50, "m": 16, "nbits": 8} | nprobe=4 | 0.280 | 0.426 | 0.497 | 0.0232 | 0.0229 | 0.766 | 673 |
| ivf_pq | {"nlist": 50, "m": 16, "nbits": 8} | nprobe=8 | 0.282 | 0.431 | 0.503 | 0.0260 | 0.0256 | 0.766 | 673 |
| ivf_pq | {"nlist": 50, "m": 16, "nbits": 8} | nprobe=16 | 0.282 | 0.431 | 0.503 | 0.0315 | 0.0310 | 0.766 | 673 |
| lsh | {"nbits": 128} | nbits=128 | 0.244 | 0.271 | 0.299 | 0.0089 | 0.0087 | 0.023 | 297 |
| lsh | {"nbits": 256} | nbits=256 | 0.363 | 0.426 | 0.455 | 0.0114 | 0.0113 | 0.034 | 593 |
| lsh | {"nbits": 512} | nbits=512 | 0.518 | 0.567 | 0.595 | 0.0196 | 0.0196 | 0.046 | 1187 |
