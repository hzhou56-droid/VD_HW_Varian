# VectorDB + RAG for Pathology

**CS 594: Vector Databases, Programming Project** · University of Illinois Chicago · Fall 2026 ·
Instructor: A. Asudeh · https://asudeh.github.io/teaching/archive/cs594fall26

**Demo video:** See [the Google Drive Link.](https://drive.google.com/file/d/12O8lJZ1yzO61wwg3e1MSTLJ08R6CFc24/view?usp=drive_link)

## 1. Team and contributions

| Member | Responsibilities |
|---|---|
| Hongliang Zhou (GitHub `hzhou56-droid`) | Only member: all parts of the project (data, retrieval, generation, evaluation, documentation, video). |

What this project delivers:

- **A working RAG system for pathology images.** A query image is matched against a library of PathVQA
  images in a FAISS vector store, and Qwen3-VL writes a description from the query image and the
  question-answer pairs of the retrieved images.
- **Experiment 1:** whether the retrieved text is true for the query image, compared with random images.
- **Experiment 2:** whether the generated descriptions are correct, in three modes that switch retrieval
  and the query image on and off.
- **Experiment 3:** a benchmark of five FAISS index types (recall vs. latency).

LLM use is documented in Section 8.

## 2. Problem, data and models

**Problem.** Pathology images often come with little descriptive text. The question is whether the
descriptions that *similar* images already have, found by vector search and passed to a generation model,
can provide useful descriptive information about a new image.

| Part | Choice | Why |
|---|---|---|
| Data | **PathVQA** (`flaviagiammarino/path-vqa`) | Course dataset: pathology images with question-answer (QA) pairs |
| Image encoder | **PLIP** (`vinid/plip`), CLIP ViT-B/32, 512-d | Trained on pathology image-text pairs, so similar pathology gives similar vectors |
| Vector database | **FAISS** 1.16 (`faiss-cpu`) | Local, no server; exact and approximate indexes in one library |
| Generation model | **Qwen3-VL-2B-Instruct** | Vision-language model that fits an 8 GB GPU; can be run with or without the query image |

**Data.** Every PathVQA row is one QA pair about one image. Images are de-duplicated by their decoded
pixels (SHA-256):

| split | unique images | QA pairs | role |
|---|---|---|---|
| train | 2,599 | 19,654 | reference library |
| validation | 832 | 6,259 | queries for Experiment 3 |
| test | 858 | 6,719 (3,357 open, 3,362 yes/no) | queries for Experiments 1 and 2 |

The QA pairs of an image serve as its description. An answer is always kept next to its question ("yes"
alone says nothing; "is there necrosis? yes" does).

## 3. System design

```
build_library.py   train images --PLIP--> 512-d unit vectors --> FAISS store (vector id i = image i -> its QA pairs)
query.py           query image --PLIP--> top-k cosine search --> QA pairs of the k images ("notes") --> Qwen3-VL --> description
evaluate.py        Experiments 1 and 2: tables, figures and results/evaluation.md
```

- **Encoding.** We encode every image with PLIP. We implemented two types of preprocessing: `crop` (the
  default) resizes the shorter side to 224 and cuts out the centre; `pad` first pads the image to a white
  square, so nothing is cut off. Either way PLIP gets a 224 × 224 image. Experiments 1 and 2 use `crop`;
  Experiment 3 was run on both. We normalize every vector to length 1, so inner product = cosine similarity.
- **Storage and search.** We implemented the class `VectorStore` (`src/pathrag/store.py`), which is
  essentially a FAISS index plus a metadata table: row *i* of the table belongs to vector id *i*. By default
  we use exact search (`IndexFlatIP`) with k = 5; `--index hnsw` switches to HNSW.
- **Notes.** For each retrieved image, we list its similarity score and all of its QA pairs, and pass this
  text to Qwen as the notes (`format_notes` in `src/pathrag/rag.py`).
- **Generation.** We run Qwen3-VL-2B-Instruct in bf16 with greedy decoding (the same input always gives the
  same text), repetition penalty 1.1 and at most 200 new tokens. We shrink the query image so its longer
  side is at most 448 px. The prompts are in `describe_prompt` (`src/pathrag/generate.py`).

To evaluate the RAG system and to measure how much retrieval and the query image each contribute, we
implemented ablation studies. The system can run in one of the following three modes (`--mode` in `query.py`):
| mode | sees query image | sees notes | role |
|---|---|---|---|
| `rag_image` (default) | yes | yes | full system |
| `rag_text` | no | yes | ablation: no image |
| `image_only` | yes | no | ablation: no retrieval (baseline) |


## 4. Experimental design

**Common setup (Experiments 1 and 2).** The library $\mathcal{L}$ consists of the 2,599 train images and the
query set $\mathcal{Q}$ of the 858 test images. Each image $x$ is embedded by the PLIP image encoder as a unit
vector $f(x)$, so similarity is the cosine $s(x, y) = f(x)^\top f(y)$. $R(x) \subset \mathcal{L}$ denotes the
$k = 5$ nearest library images under exact search (`crop` embeddings). Each image has a set $P(x)$ of
ground-truth QA pairs $(q, a)$, and the test QA set is

```math
\mathcal{T} = \{(x, q, a) : x \in \mathcal{Q},\ (q, a) \in P(x)\}, \qquad |\mathcal{T}| = 6{,}719 \ \ (3{,}357 \text{ open},\ 3{,}362 \text{ yes/no}).
```

The ground truth of a query is never shown to the generator. All questions and answers are normalised
(lower-cased, whitespace collapsed, leading and trailing punctuation stripped); two strings match only if
they are identical after normalisation.

Some test images are near-copies of train images, presumably the same figure placed in both splits. We
define the near-duplicate queries as

```math
\mathcal{D} = \{x \in \mathcal{Q} : \max_{y \in \mathcal{L}} s(x, y) \ge 0.95\}, \qquad |\mathcal{D}| = 209,
```

for which retrieval is trivially easy. All results are reported on $\mathcal{Q}$, on $\mathcal{D}$, and on the
remaining 649 queries ("other").

### Experiment 1: is the retrieved text true for the query image?

**Goal.** We test retrieval alone first, independent of the generator: do the QA pairs of the 5 retrieved images contain the correct answers for the query image?

**Definitions.** For $(x, q, a) \in \mathcal{T}$, the *evidence* $E(x, q)$ is the multiset of answers that the
retrieved images received for the same question; the *vote* $v(x, q)$ is its most frequent element (ties
broken by retrieval rank); $A(x)$ is the set of all answers in the retrieved context; $C$ is the set of
covered QA pairs:

```math
E(x, q) = \{a' : (q', a') \in P(r),\ r \in R(x),\ q' = q\},
\qquad v(x, q) = \mathrm{mode}(E(x, q)).
```

```math
A(x) = \{a' : (q', a') \in P(r),\ r \in R(x)\},
\qquad C = \{(x, q, a) \in \mathcal{T} : E(x, q) \neq \emptyset\}.
```
**Metrics.** With $\mathbf{1}[\cdot]$ the indicator function:

```math
\text{coverage} = \frac{|C|}{|\mathcal{T}|}, \qquad
\text{vote accuracy} = \frac{1}{|C|} \sum_{(x,q,a) \in C} \mathbf{1}[v(x,q) = a], \qquad
\text{vote correct} = \frac{1}{|\mathcal{T}|} \sum_{(x,q,a) \in C} \mathbf{1}[v(x,q) = a],
```

```math
\text{open hit} = \frac{1}{|\mathcal{T}^{\text{open}}|} \sum_{(x,q,a) \in \mathcal{T}^{\text{open}}} \mathbf{1}[a \in A(x)].
```

Coverage measures whether the retrieved images were asked the same question; vote accuracy (when covered),
whether their consensus answer is then correct; vote correct (overall) $=$ coverage $\times$ vote accuracy,
the share of questions answerable from the retrieved context alone; open hit, whether the ground-truth
answer appears anywhere in the context, an upper bound on what the context can supply. Every metric is
computed separately per question type and query group.

**Baseline.** The same metrics with $R(x)$ replaced by 5 library images drawn uniformly without replacement
(NumPy, seed 0).

### Experiment 2: are the generated descriptions correct?

**Goal.** We then test whether retrieval makes the generated descriptions more correct, and whether the model still needs the query image when it has the retrieved QA pairs. We therefore run an ablation stuides.

**Sample and generation.** We draw a sample $\mathcal{S}$ of 50 queries from $\mathcal{D}$ and 50 from
$\mathcal{Q} \setminus \mathcal{D}$, uniformly without replacement (NumPy, seed 0); its QA set $\mathcal{T}'$
has 822 pairs (432 open, 390 yes/no). For each query $x$ and mode $m$, Qwen produces one description
$d_m(x)$ by greedy decoding, 300 in total (`results/generation/descriptions.jsonl`).

**Judging.** PathVQA provides no reference descriptions, so each description is judged against every
ground-truth QA pair of its image: $822 \times 3 = 2{,}466$ judgments. A judge $J$ assigns each triple
(description $d$, question $q$, answer $a$) one verdict:

- *supported*: $d$ states or clearly entails $a$; synonyms and differences in granularity are accepted
  (e.g. $a$ = "oral", $d$ mentions "floor of the mouth");
- *contradicted*: $d$ states or clearly entails an answer incompatible with $a$ (e.g. $a$ = "liver",
  $d$ says "lung");
- *not stated*: $d$ does not address $q$; the absence of a finding is not read as a negative answer.

The judge is **Claude Opus 5.5** (Anthropic), run through Claude Code as 10 parallel instances that share a
written rubric ([`results/generation/judging_rubric.md`](results/generation/judging_rubric.md)) and cover 10
images each; every triple is judged once. Judging is blind: the judge sees only $(d, q, a)$, never the image,
the retrieved context or the mode; the three descriptions of an image are shuffled, relabelled D1–D3, and
mapped back to their modes only after judging. Each verdict is stored with a rationale of at most 10 words in
[`results/generation/judgments.csv`](results/generation/judgments.csv); `evaluate.py` only aggregates these
verdicts, so all results are reproducible without re-running the judge.

**Metrics.** For mode $m$ and verdict $c$, the verdict rate over $\mathcal{T}'$, computed per question type
and query group:

```math
\mathrm{rate}_m(c) = \frac{1}{|\mathcal{T}'|} \sum_{(x,q,a) \in \mathcal{T}'} \mathbf{1}\big[J(d_m(x), q, a) = c\big],
\qquad c \in \{\text{supported},\ \text{contradicted},\ \text{not stated}\}.
```

Two auxiliary measures. *True answer in notes* is open hit (Experiment 1) on $\mathcal{T}'$, an approximate
upper bound on what a context-grounded description can recover. *Carry-over* measures error propagation
from the retrieved context, on the QA pairs whose retrieved vote is wrong:

```math
W = \{(x, q, a) \in \mathcal{T}' : E(x, q) \neq \emptyset,\ v(x, q) \neq a\}, \qquad
\text{carry-over}_m = \frac{1}{|W|} \sum_{(x,q,a) \in W} \mathbf{1}\big[J(d_m(x), q, a) = \text{contradicted}\big].
```

`image_only` never sees the context, so its carry-over is the contradiction rate without retrieval and
serves as the reference.

### Experiment 3: which FAISS index?

**Goal.** We also compare approximate FAISS indexes with exact search: how much faster are they, and how many of the true nearest neighbours do they miss?

**Setup.** Library: the 2,599 train vectors ($d = 512$). Queries $\mathcal{Q}'$: all 1,690 validation and test
images. Ground truth $G_k(x)$: the exact top-$k$ of query $x$.

| index | principle | parameters |
|---|---|---|
| Flat (`IndexFlatIP`) | exhaustive inner product (reference) | – |
| HNSW | hierarchical proximity graph | M = 32, efConstruction = 200, efSearch ∈ {16, 32, 64, 128} |
| IVF-Flat | k-means partition; only the nprobe nearest cells are searched | nlist = 50, nprobe ∈ {1, 2, 4, 8, 16} |
| IVF-PQ | IVF with product-quantised vectors | nlist = 50, m = 16, nbits = 8, nprobe ∈ {1, 2, 4, 8, 16} |
| LSH | random-projection binary codes, Hamming distance | 128, 256, 512 bits |

**Metrics.** With $\hat{G}_k(x)$ the top-$k$ returned by the index:

```math
\text{recall@}k = \frac{1}{|\mathcal{Q}'|} \sum_{x \in \mathcal{Q}'} \frac{|\hat{G}_k(x) \cap G_k(x)|}{k}, \qquad k \in \{1, 5, 10\}.
```

**Latency** is the mean wall-clock time per query, issued one at a time on a single FAISS thread after 50
warm-up queries; we also report build time (including training) and serialised index size. A second run
uses 5,162 unique validation and test questions, embedded by the PLIP text encoder, as cross-modal queries
(with their own exact ground truth), to test whether approximate search degrades when the query
distribution differs from the indexed vectors.

## 5. Results

Full tables: [`results/evaluation.md`](results/evaluation.md), `results/eval_retrieval.csv`,
`results/eval_generation.csv`, [`results/index_bench_crop.md`](results/index_bench_crop.md),
[`results/text_query_bench_crop.md`](results/text_query_bench_crop.md).

### Experiment 1

![Experiment 1: retrieved vs random library images](results/eval_retrieval.png)

*Figure 1. Experiment 1 metrics on all test queries, retrieved vs random library images; open (left) and
yes/no (right) questions.*

| questions | queries | source | coverage | vote accuracy (when covered) | vote correct (overall) | open hit |
|---|---|---|---|---|---|---|
| open | all | retrieved | 0.744 | 0.431 | **0.321** | **0.485** |
| open | all | random | 0.666 | 0.055 | 0.036 | 0.095 |
| open | near-duplicate | retrieved | 0.841 | 0.519 | 0.437 | 0.639 |
| open | other | retrieved | 0.709 | 0.392 | 0.278 | 0.428 |
| open | other | random | 0.638 | 0.052 | 0.033 | 0.090 |
| yes/no | all | retrieved | 0.239 | 0.991 | **0.237** | – |
| yes/no | all | random | 0.040 | 0.933 | 0.037 | – |

1. **Retrieval recovers query-relevant information far above chance.** On open questions, vote correct
   rises from 0.036 (random) to 0.321 (8.9×) and open hit from 0.095 to 0.485 (5.1×). Coverage differs
   little (0.744 vs 0.666), since open questions recur across images; the gain comes from answer agreement,
   i.e. vote accuracy (0.431 vs 0.055).
2. **The effect is not driven by near-duplicates.** On the 649 other queries, open hit is 0.428 and vote
   correct 0.278 (random: 0.090 and 0.033). Near-duplicates score higher (0.639 and 0.437), as expected.
3. **On yes/no questions, retrieval helps through coverage, not accuracy.** Yes/no questions are mostly
   caption-specific, so coverage is low (0.239), though 6× random (0.040). Conditional vote accuracy is
   high for both sources (0.991 vs 0.933): recurring yes/no questions have a dominant answer, so this metric
   says little about retrieval quality.

### Experiment 2

![Experiment 2: verdicts per mode](results/eval_generation.png)

*Figure 2. Verdict rates per mode, by query group (rows) and question type (columns).*

| verdict rates, all queries | rag_image | rag_text | image_only |
|---|---|---|---|
| open (432): supported / contradicted / not stated | 0.475 / **0.234** / 0.292 | **0.519** / 0.273 / 0.208 | 0.282 / 0.451 / 0.266 |
| yes/no (390): supported / contradicted / not stated | 0.564 / **0.203** / 0.233 | **0.585** / 0.221 / 0.195 | 0.454 / 0.300 / 0.246 |

| open questions: supported / contradicted | rag_image | rag_text | image_only | true answer in notes |
|---|---|---|---|---|
| all (432) | 0.475 / 0.234 | 0.519 / 0.273 | 0.282 / 0.451 | 0.498 |
| near-duplicate (242) | 0.566 / 0.186 | 0.603 / 0.194 | 0.355 / 0.384 | 0.550 |
| other (190) | 0.358 / 0.295 | 0.411 / 0.374 | 0.190 / 0.537 | 0.432 |

| carry-over, open questions | pairs in W | rag_image | rag_text | image_only |
|---|---|---|---|---|
| all | 171 | **0.392** | 0.468 | 0.591 |
| near-duplicate | 91 | 0.319 | **0.297** | 0.462 |
| other | 80 | **0.475** | 0.663 | 0.738 |

1. **Retrieval improves factual correctness.** Relative to `image_only`, both RAG modes raise the supported
   rate on open questions from 0.282 to 0.475–0.519 and lower the contradicted rate from 0.451 to
   0.234–0.273; on yes/no questions, from 0.454 to 0.564–0.585 and from 0.300 to 0.203–0.221.
2. **The improvement holds without near-duplicates.** On other queries (open), supported rises from 0.190
   to 0.358–0.411 and contradicted falls from 0.537 to 0.295–0.374.
3. **The query image trades coverage for reliability.** `rag_text` attains the highest supported rate, but
   `rag_image` contradicts less (open, other: 0.295 vs 0.374) and abstains more often (not stated: 0.292 vs
   0.208): the image acts as a filter on the retrieved context.
4. **Retrieval errors propagate mainly without the image.** On W, both RAG modes contradict less often than
   `image_only` (0.392 and 0.468 vs 0.591), so a wrong vote does not, on average, make descriptions worse than
   no retrieval. On other queries, however, `rag_text` approaches the baseline (0.663 vs 0.738), while
   `rag_image` stays at 0.475. Carry-over is reported for open questions only, since W contains a single
   yes/no pair.
5. **Generation is not limited to copying.** Supported rates reach or exceed true answer in notes
   (`rag_text`: 0.519 vs 0.498), because the judge accepts paraphrases that exact matching misses and the
   generator contributes its own knowledge (`image_only` alone reaches 0.282). The ceiling is therefore
   approximate.

**Qualitative example** (test row 4066, other group; ground truth: liver, primary biliary cirrhosis).
`rag_text` states "a liver ... primary biliary cirrhosis" (correct); `image_only` states "Hodgkin lymphoma"
(incorrect); `rag_image` states "chronic lymphocytic leukemia", taken from a retrieved QA pair whose answer
was "no", i.e. a negated finding read as positive. Reproduce with
`python query.py --split test --row 4066 --mode rag_text`.

![Query test row 4066 and its five retrieved images](results/demo/test_row4066_rag_text_k5.png)

*Figure 3. Query (test row 4066) and its five retrieved library images.*

### Experiment 3

![Experiment 3: recall vs latency](results/index_bench_crop.png)

*Figure 4. Recall@10 vs mean query latency for each index and parameter setting (image queries).*

| index | setting | recall@10 (image) | recall@10 (text) | latency (ms) | size (KB) |
|---|---|---|---|---|---|
| Flat (exact) | – | 1.000 | 1.000 | 0.131 | 5,198 |
| HNSW | efSearch = 16 | 0.986 | 0.744 | 0.019 | 5,887 |
| HNSW | efSearch = 64 | 1.000 | 0.958 | 0.053 | 5,887 |
| IVF-Flat | nprobe = 8 | 0.982 | 0.824 | 0.028 | 5,319 |
| IVF-PQ | nprobe = 16 | 0.503 | 0.362 | 0.032 | 673 |
| LSH | 512 bits | 0.595 | 0.066 | 0.020 | 1,187 |

1. **HNSW gives the best recall–latency trade-off.** At efSearch = 16 it reaches recall@10 0.986 at
   0.019 ms per query, 6.9× faster than exact search (0.131 ms); at efSearch = 64 it matches exact search
   (1.000) at 0.053 ms (2.5×). IVF-Flat is close (0.982 at nprobe = 8, 0.028 ms) and builds faster
   (0.017 s vs 0.223 s).
2. **Compressed indexes lose too much recall.** IVF-PQ saturates at 0.503 regardless of nprobe, as
   quantisation error dominates, despite a 7.7× smaller index; LSH reaches only 0.595 at 512 bits.
3. **Cross-modal queries are harder.** Text queries lower recall@10 at every setting (HNSW, efSearch = 16:
   0.744 vs 0.986; IVF-Flat, nprobe = 8: 0.824 vs 0.982; LSH: 0.066 vs 0.595). This is consistent with the
   modality gap between CLIP text and image embeddings: graph navigation and cluster assignment built on
   image vectors are less reliable for text queries, which need a larger efSearch or nprobe (HNSW,
   efSearch = 128: 0.990).
4. **Choice.** At N = 2,599, exact search costs 0.131 ms per query, negligible next to generation, so the
   system uses exact search by default. HNSW (efSearch = 64, `--index hnsw`) is the recommended index for
   larger libraries.

## 6. Limitations

### System

- **The notes are short QA pairs, not real descriptions.** PathVQA generates its QA pairs from figure
  captions, so the notes are fragments, and negated pairs ("is X present? no") can be misread as positive
  findings (demo query 4, test row 4066).
- **No confidence or sources in the output.** The description does not show which statements come from the
  image and which from the notes, or how reliable they are.
- **Small, fixed library of single images.** 2,599 textbook figures cover a limited set of organs and
  diseases; adding images means rebuilding the library, and whole-slide images would need tiling, which the
  system does not do.

### Evaluation

- **LLM judge.** Verdicts come from one LLM in one pass, not from a pathologist, and the judge sees the true
  answer, which may make it lenient. All modes were judged the same way, so the comparison between modes is
  more reliable than the absolute rates.
- **Small sample and possible leakage.** Experiment 2 uses 100 images and one seed (95% interval about ±0.05
  per rate), and the 0.95 near-duplicate threshold may leave cropped or recoloured copies in the "other"
  group.
## 7. Installation and running

Tested on Windows 11, Python 3.11, NVIDIA RTX 4070 Laptop GPU (8 GB). Keep the repository in a folder whose
path has only ASCII characters (FAISS cannot open non-ASCII paths on Windows).

```
conda create -n cs594 python=3.11
conda activate cs594
pip install -r requirements.txt
pip install -e . --no-deps          # installs src/pathrag as the package pathrag
python tests/test_env.py            # checks environment, models and data
```

PathVQA (about 0.8 GB), PLIP (0.6 GB) and Qwen3-VL-2B-Instruct (4.3 GB) download to the Hugging Face cache
on first use.

```
python build_library.py                          # corpus, PLIP vectors, FAISS stores (about 4 minutes)
python query.py --split test --row 0             # one query, default mode rag_image
python query.py --split test --row 0 --mode rag_text
python query.py --image path/to/image.jpg        # any image file
python evaluate.py                               # Experiments 1 and 2: tables, figures, evaluation.md
python benchmark/bench_index.py                  # Experiment 3
```

`query.py` writes what the model saw and wrote to `results/demo/<name>.md` and a picture of the query and
its retrieved images to `results/demo/<name>.png`. `evaluate.py` reuses the cached descriptions and the
stored verdicts, so it runs in seconds; keep the defaults `--k 5 --n-images 100 --seed 0`, because other
values select images or descriptions that have no verdicts.

## 8. AI Usage
The author attests that they completed this coursework in accordance with the course’s AI policy. In particular, the AI was primarily used for the environmental setups, implementation of non-essential functions and scripts, consultations, writing, and plotting figures. Under Hongliang Zhou’s direction, Claude initialized the project, set up the development environment, and created the initial project template. Claude also prepared script templates, named functions, and managed all addresses and constants used throughout the project. It wrote all test scripts, including those in tests/, and all plotting scripts.

Claude also assisted with writing. When difficulties arose, Zhou consulted Claude for suggestions, explanations of the documentation, and guidance on specific tasks. GPT helped edit this documentation and README file.

In Experiment 2, the author also used Claude Opus 5.5 to evaluate the answers generated by the RAG pipeline. This evaluation was essential to completing the project.

Hongliang Zhou decided the core experimental design, wrote the entire core implementation, including but not restricted to the core functions in indexes.py, rag.py, retrieval.py, store.py, build_index.py, and embed_images.py, as well as the main function in buid_corpus.py.
