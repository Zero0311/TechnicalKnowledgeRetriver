5870 chunks | 55 answerable, 30 unanswerable queries

| Mode | Recall@1 | Recall@5 [95% CI] | Recall@10 | MRR@10 | nDCG@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| dense | 0.418 | 0.709 [0.582, 0.818] | 0.818 | 0.545 | 0.610 | 7.4 | 8.9 |
| bm25 | 0.455 | 0.782 [0.655, 0.891] | 0.836 | 0.597 | 0.656 | 16.9 | 24.6 |
| hybrid | 0.473 | 0.800 [0.691, 0.891] | 0.873 | 0.613 | 0.677 | 16.7 | 24.0 |
| rerank | 0.764 | 0.945 [0.873, 1.000] | 0.964 | 0.840 | 0.871 | 793.8 | 1069.7 |

Recall@5 bm25 minus dense: +0.073 (95% CI [-0.073, +0.218])

Recall@5 hybrid minus dense: +0.091 (95% CI [+0.000, +0.182])

Recall@5 rerank minus dense: +0.236 (95% CI [+0.127, +0.345])

Abstention sweep (dense cosine of top-1 chunk):

| min_score | abstains on unanswerable | wrongly abstains on answerable |
|---|---|---|
| 0.15 | 0.00 | 0.00 |
| 0.20 | 0.00 | 0.00 |
| 0.25 | 0.07 | 0.00 |
| 0.30 | 0.10 | 0.02 |
| 0.35 | 0.23 | 0.02 |
| 0.40 | 0.50 | 0.04 |
| 0.45 | 0.67 | 0.09 |
| 0.50 | 0.97 | 0.15 |