import math, random

def recall_at_k(ranked, gold, k):
    return float(any(c in gold for c in ranked[:k]))

def mrr_at_k(ranked, gold, k):
    for i, c in enumerate(ranked[:k], 1):
        if c in gold:
            return 1.0 / i
    return 0.0

def ndcg_at_k(ranked, gold, k):
    dcg = sum(1 / math.log2(i + 1) for i, c in enumerate(ranked[:k], 1) if c in gold)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return dcg / ideal if ideal else 0.0

def bootstrap_ci(values, n=2000, seed=0, alpha=0.05):
    rng = random.Random(seed)
    m = len(values)
    means = sorted(sum(values[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return means[int(n * alpha / 2)], means[int(n * (1 - alpha / 2)) - 1]

def paired_bootstrap(a, b, n=2000, seed=0, alpha=0.05):
    """Mean(b - a) with 95% CI, resampling queries jointly."""
    d = [y - x for x, y in zip(a, b)]
    lo, hi = bootstrap_ci(d, n, seed, alpha)
    return sum(d) / len(d), lo, hi
