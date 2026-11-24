from __future__ import annotations

import math
import statistics
from collections import Counter


def _validate_paired_nonempty(a: list, b: list, name: str) -> None:
    if len(a) != len(b):
        raise ValueError(f"{name}: input sequences must have equal length ({len(a)} != {len(b)})")
    if not a:
        raise ValueError(f"{name}: input sequences must be non-empty")


def cohen_kappa_quadratic(r1: list[int], r2: list[int]) -> float:
    _validate_paired_nonempty(r1, r2, "cohen_kappa_quadratic")
    a = [int(x) for x in r1]
    b = [int(x) for x in r2]
    n = len(a)

    lo = min(min(a), min(b))
    hi = max(max(a), max(b))
    if hi == lo:
        return 1.0

    c1 = Counter(a)
    c2 = Counter(b)
    observed = sum((x - y) ** 2 for x, y in zip(a, b)) / n
    expected = sum(
        (cnt1 / n) * (cnt2 / n) * ((v1 - v2) ** 2)
        for v1, cnt1 in c1.items()
        for v2, cnt2 in c2.items()
    )
    if math.isclose(expected, 0.0, abs_tol=1e-15):
        return 1.0 if math.isclose(observed, 0.0, abs_tol=1e-15) else 0.0
    return 1.0 - (observed / expected)


def cohen_kappa_unweighted(r1: list[str | int], r2: list[str | int]) -> float:
    _validate_paired_nonempty(r1, r2, "cohen_kappa_unweighted")
    n = len(r1)
    po = sum(1 for x, y in zip(r1, r2) if x == y) / n
    c1 = Counter(r1)
    c2 = Counter(r2)
    cats = set(c1) | set(c2)
    pe = sum((c1[cat] / n) * (c2[cat] / n) for cat in cats)
    denom = 1.0 - pe
    if math.isclose(denom, 0.0, abs_tol=1e-15):
        return 1.0 if math.isclose(po, 1.0, abs_tol=1e-15) else 0.0
    return (po - pe) / denom


def _average_ranks(values: list[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and values[order[j]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    return ranks


def _wilcoxon_exact_two_sided_p(two_ranks: list[int], stat_two: int) -> float:
    total = sum(two_ranks)
    dp = [0] * (total + 1)
    dp[0] = 1
    running_max = 0
    for r2 in two_ranks:
        for s in range(running_max, -1, -1):
            cnt = dp[s]
            if cnt:
                dp[s + r2] += cnt
        running_max += r2
    extreme = sum(cnt for s, cnt in enumerate(dp) if min(s, total - s) <= stat_two)
    return min(1.0, extreme / float(1 << len(two_ranks)))


def wilcoxon_signed_rank(a: list[float], b: list[float]) -> dict[str, float | int]:
    _validate_paired_nonempty(a, b, "wilcoxon_signed_rank")
    diffs = [float(x) - float(y) for x, y in zip(a, b)]
    median_diff = float(statistics.median(diffs))
    nonzero = [d for d in diffs if d != 0.0]
    n = len(nonzero)
    if n == 0:
        return {
            "statistic": 0.0,
            "n_nonzero": 0,
            "p_value": 1.0,
            "median_diff": median_diff,
        }

    abs_vals = [abs(d) for d in nonzero]
    ranks = _average_ranks(abs_vals)
    w_plus = sum(r for d, r in zip(nonzero, ranks) if d > 0.0)
    w_minus = sum(r for d, r in zip(nonzero, ranks) if d < 0.0)
    stat = min(w_plus, w_minus)

    if n <= 20:
        two_ranks = [int(round(2.0 * r)) for r in ranks]
        w_plus_2 = sum(r2 for d, r2 in zip(nonzero, two_ranks) if d > 0.0)
        total_2 = sum(two_ranks)
        stat_2 = min(w_plus_2, total_2 - w_plus_2)
        p_value = _wilcoxon_exact_two_sided_p(two_ranks, stat_2)
    else:
        mean_w = n * (n + 1) / 4.0
        var_w = 0.25 * sum(r * r for r in ranks)
        if var_w <= 0.0:
            p_value = 1.0
        else:
            delta = abs(w_plus - mean_w)
            z = max(0.0, delta - 0.5) / math.sqrt(var_w)
            p_value = math.erfc(z / math.sqrt(2.0))

    return {
        "statistic": float(stat),
        "n_nonzero": n,
        "p_value": float(min(1.0, max(0.0, p_value))),
        "median_diff": median_diff,
    }


def mcnemar_exact(a_pass: list[bool], b_pass: list[bool]) -> dict[str, float | int]:
    _validate_paired_nonempty(a_pass, b_pass, "mcnemar_exact")
    b = sum(1 for x, y in zip(a_pass, b_pass) if bool(x) and not bool(y))
    c = sum(1 for x, y in zip(a_pass, b_pass) if not bool(x) and bool(y))
    n = b + c
    if n == 0:
        p_value = 1.0
    else:
        k = min(b, c)
        tail = sum(math.comb(n, i) for i in range(0, k + 1)) / float(1 << n)
        p_value = min(1.0, 2.0 * tail)
    return {"b": b, "c": c, "p_value": float(p_value)}


def holm_bonferroni(p_values: list[float]) -> list[float]:
    if not p_values:
        return []
    cleaned: list[float] = []
    for p in p_values:
        val = float(p)
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            raise ValueError(f"p-value must be finite and within [0, 1], got {p!r}")
        cleaned.append(val)

    m = len(cleaned)
    order = sorted(range(m), key=lambda idx: cleaned[idx])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        cand = (m - rank) * cleaned[idx]
        if cand > running_max:
            running_max = cand
        adjusted[idx] = min(1.0, max(0.0, running_max))
    return adjusted
