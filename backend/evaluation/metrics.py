"""Plain-Python metric helpers so evaluation runs without extra dependencies.

If you prefer sklearn later (per the mentor's snippet), the signatures here
match accuracy_score / precision_recall_fscore_support(macro) outputs.
"""

from __future__ import annotations

from collections import defaultdict


def accuracy(actual: list[str], predicted: list[str]) -> float:
    assert len(actual) == len(predicted)
    if not actual:
        return 0.0
    return sum(1 for a, p in zip(actual, predicted) if a == p) / len(actual)


def macro_prf(actual: list[str], predicted: list[str]) -> tuple[float, float, float]:
    """Macro precision, recall and F1 over the labels seen in `actual`."""
    labels = sorted(set(actual))
    p_sum = r_sum = 0.0
    for label in labels:
        tp = sum(1 for a, p in zip(actual, predicted) if a == label and p == label)
        fp = sum(1 for a, p in zip(actual, predicted) if a != label and p == label)
        fn = sum(1 for a, p in zip(actual, predicted) if a == label and p != label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        p_sum += precision
        r_sum += recall
    if not labels:
        return 0.0, 0.0, 0.0
    macro_p, macro_r = p_sum / len(labels), r_sum / len(labels)
    f1 = 2 * macro_p * macro_r / (macro_p + macro_r) if (macro_p + macro_r) else 0.0
    return macro_p, macro_r, f1


def field_accuracy(expected: list, predicted: list) -> float:
    assert len(expected) == len(predicted)
    if not expected:
        return 0.0
    return sum(1 for e, p in zip(expected, predicted) if (e or None) == (p or None)) / len(expected)


def rate(correct: list[bool]) -> float:
    return sum(1 for c in correct if c) / len(correct) if correct else 0.0


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    idx = min(len(values) - 1, int(round(q * (len(values) - 1))))
    return values[idx]


def confusion(actual: list[str], predicted: list[str]) -> dict[str, dict[str, int]]:
    table: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for a, p in zip(actual, predicted):
        table[a][p] += 1
    return {label: dict(row) for label, row in table.items()}
