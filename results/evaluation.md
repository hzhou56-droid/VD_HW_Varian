# Evaluation

Library: 2599 train images. Queries: 858 test images (6719 QA pairs). k = 5. Near-duplicate queries (top-1 library cosine >= 0.95): 209 of 858.

## Part 1: retrieval

coverage = share of QA pairs whose question was also asked about at least one retrieved image; vote_accuracy_when_covered = the most common answer among those is correct; vote_correct_overall = the same over all QA pairs (uncovered counts as wrong); open_hit = the true open answer appears among all answers of the retrieved images. random = k random train images instead of the retrieved ones.

| subset | source | questions | n_qa | n_images | coverage | vote_accuracy_when_covered | vote_correct_overall | open_hit |
|---|---|---|---|---|---|---|---|---|
| all | random | open | 3357 | 849 | 0.666 | 0.055 | 0.036 | 0.095 |
| all | random | yes/no | 3362 | 839 | 0.040 | 0.933 | 0.037 | nan |
| all | retrieved | open | 3357 | 849 | 0.744 | 0.431 | 0.321 | 0.485 |
| all | retrieved | yes/no | 3362 | 839 | 0.239 | 0.991 | 0.237 | nan |
| near-duplicate | random | open | 907 | 209 | 0.742 | 0.061 | 0.045 | 0.109 |
| near-duplicate | random | yes/no | 886 | 206 | 0.047 | 0.952 | 0.045 | nan |
| near-duplicate | retrieved | open | 907 | 209 | 0.841 | 0.519 | 0.437 | 0.639 |
| near-duplicate | retrieved | yes/no | 886 | 206 | 0.339 | 0.987 | 0.334 | nan |
| other | random | open | 2450 | 640 | 0.638 | 0.052 | 0.033 | 0.090 |
| other | random | yes/no | 2476 | 633 | 0.038 | 0.925 | 0.035 | nan |
| other | retrieved | open | 2450 | 640 | 0.709 | 0.392 | 0.278 | 0.428 |
| other | retrieved | yes/no | 2476 | 633 | 0.204 | 0.994 | 0.203 | nan |

![Part 1: retrieved vs random](eval_retrieval.png)

## Part 2: generated descriptions

100 test images (sampled 100, half near-duplicates). Every (description, true QA pair) was judged once following results/generation/judging_rubric.md by Claude (an LLM) used as the judge, without knowing the mode; the verdicts are in results/generation/judgments.csv. supported = the description states or clearly implies the true answer; contradicted = it states or implies a different answer; not_stated = it does not address the question. answer_in_notes = the true open answer appears among the answers in the retrieved notes (the most a description built from the notes could contain). contradicted_when_retrieval_wrong = on questions where the retrieved images' majority answer is wrong, share of descriptions that contradict the true answer (image_only never sees the notes, so it is the no-retrieval baseline).

| subset | mode | questions | n_images | n_qa | supported | contradicted | not_stated | answer_in_notes | n_retrieval_wrong | contradicted_when_retrieval_wrong |
|---|---|---|---|---|---|---|---|---|---|---|
| all | rag_image | open | 100 | 432 | 0.475 | 0.234 | 0.292 | 0.498 | 171 | 0.392 |
| all | rag_text | open | 100 | 432 | 0.519 | 0.273 | 0.208 | 0.498 | 171 | 0.468 |
| all | image_only | open | 100 | 432 | 0.282 | 0.451 | 0.266 | 0.498 | 171 | 0.591 |
| all | rag_image | yes/no | 98 | 390 | 0.564 | 0.203 | 0.233 | nan | 1 | 0.000 |
| all | rag_text | yes/no | 98 | 390 | 0.585 | 0.221 | 0.195 | nan | 1 | 0.000 |
| all | image_only | yes/no | 98 | 390 | 0.454 | 0.300 | 0.246 | nan | 1 | 0.000 |
| near-duplicate | rag_image | open | 50 | 242 | 0.566 | 0.186 | 0.248 | 0.550 | 91 | 0.319 |
| near-duplicate | rag_text | open | 50 | 242 | 0.603 | 0.194 | 0.202 | 0.550 | 91 | 0.297 |
| near-duplicate | image_only | open | 50 | 242 | 0.355 | 0.384 | 0.260 | 0.550 | 91 | 0.462 |
| near-duplicate | rag_image | yes/no | 49 | 211 | 0.602 | 0.175 | 0.223 | nan | 0 | nan |
| near-duplicate | rag_text | yes/no | 49 | 211 | 0.626 | 0.175 | 0.199 | nan | 0 | nan |
| near-duplicate | image_only | yes/no | 49 | 211 | 0.483 | 0.284 | 0.232 | nan | 0 | nan |
| other | rag_image | open | 50 | 190 | 0.358 | 0.295 | 0.347 | 0.432 | 80 | 0.475 |
| other | rag_text | open | 50 | 190 | 0.411 | 0.374 | 0.216 | 0.432 | 80 | 0.662 |
| other | image_only | open | 50 | 190 | 0.189 | 0.537 | 0.274 | 0.432 | 80 | 0.738 |
| other | rag_image | yes/no | 49 | 179 | 0.520 | 0.235 | 0.246 | nan | 1 | 0.000 |
| other | rag_text | yes/no | 49 | 179 | 0.536 | 0.274 | 0.190 | nan | 1 | 0.000 |
| other | image_only | yes/no | 49 | 179 | 0.419 | 0.318 | 0.263 | nan | 1 | 0.000 |

![Part 2: judged descriptions](eval_generation.png)

