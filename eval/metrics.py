"""
metrics - 多标签任务的评测口径

数据集中约 41% 样本带多个标签，单标签口径会低估模型；主指标为 Top-N 命中与全部命中，两者须同时报告。
"""


def topn_hit(y_true: list[set], y_pred: list[list], n: int) -> float:
    """Top-N 命中率：前 N 个预测里至少有一个是真实标签

    y_true 为每样本真实标签集合，y_pred 为按概率降序的预测标签。
    """
    if not y_true:
        return 0.0
    hit = sum(1 for true, pred in zip(y_true, y_pred) if set(pred[:n]) & true)
    return hit / len(y_true)


def topn_all_hit(y_true: list[set], y_pred: list[list], n: int) -> float:
    """全部命中率：真实标签全部落在前 N 个预测里"""
    if not y_true:
        return 0.0
    hit = sum(1 for true, pred in zip(y_true, y_pred) if true and true <= set(pred[:n]))
    return hit / len(y_true)


def topn_curve(y_true: list[set], y_pred: list[list], ns=(1, 3, 5)) -> dict:
    """一次算出所有 Top-N 指标，报告里直接摊开"""
    result = {}
    for n in ns:
        result[f'top{n}'] = round(topn_hit(y_true, y_pred, n), 4)
        result[f'top{n}_all'] = round(topn_all_hit(y_true, y_pred, n), 4)
    return result


def label_stats(y_true: list[set]) -> dict:
    """真值侧分布统计

    「理论单标签上限」= 平均(1 / 标签数)：平均 1.546 个标签时约 0.65，
    即单标签口径下完美模型也仅约 65% 准确率，这是任务定义决定的基准。
    """
    if not y_true:
        return {}
    sizes = [len(t) for t in y_true]
    n_multi = sum(1 for s in sizes if s > 1)
    return {
        '样本数':         len(y_true),
        '平均标签数':     round(sum(sizes) / len(sizes), 3),
        '多标签占比':     round(n_multi / len(y_true), 4),
        '最大标签数':     max(sizes),
        '理论单标签上限': round(sum(1 / s for s in sizes) / len(sizes), 4),
    }


def per_class_f1(y_true: list[set], y_pred: list[list], labels: list[str]) -> list[dict]:
    """逐类的 precision / recall / F1（多标签口径按二分类计算）

    报告须带 support（该类真实样本数）：小样本类别的低 F1 与模型问题含义不同。
    """
    rows = []
    for name in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if name in t and name in p)
        fp = sum(1 for t, p in zip(y_true, y_pred) if name not in t and name in p)
        fn = sum(1 for t, p in zip(y_true, y_pred) if name in t and name not in p)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({
            'label': name,
            'support': tp + fn,
            'precision': round(prec, 4),
            'recall': round(rec, 4),
            'f1': round(f1, 4),
        })
    return rows


def error_overlap(y_true: list[set], pred_a: list[list], pred_b: list[list],
                  n: int = 1) -> dict:
    """两个模型的错误重叠程度 —— 分歧判据成立的前提

    agree 判据要求两模型错误不相关，须实测；expected 给出错误完全独立时的 Jaccard，
    单看 Jaccard 无法判断大小。Top-1 与 Top-3 都要报。
    union 为 0 时 jaccard 返回 None 而非 0.0，「没测出来」与「完全不重叠」不同。
    """
    if not y_true:
        return {'n': 0, 'top': n, 'err_a': 0, 'err_b': 0, 'both': 0,
                'union': 0, 'only_a': 0, 'only_b': 0,
                'jaccard': None, 'expected': None}

    total = len(y_true)
    # True = 这条答错了。判对错的式子必须与 topn_hit 一致，否则口径不同且不易察觉。
    err_a = [not (set(pa[:n]) & true) for true, pa in zip(y_true, pred_a)]
    err_b = [not (set(pb[:n]) & true) for true, pb in zip(y_true, pred_b)]

    a, b = sum(err_a), sum(err_b)
    both = sum(1 for x, y in zip(err_a, err_b) if x and y)
    union = sum(1 for x, y in zip(err_a, err_b) if x or y)

    jaccard = (both / union) if union else None

    # 错误完全独立时的期望 Jaccard = pA·pB / (pA + pB − pA·pB)，用于判断是否超出偶然。
    expected = None
    if a and b:
        p_a, p_b = a / total, b / total
        denom = p_a + p_b - p_a * p_b
        expected = (p_a * p_b / denom) if denom else None

    return {
        'n': total,
        'top': n,
        'err_a': a,
        'err_b': b,
        'both': both,
        'union': union,
        'only_a': a - both,       # 只有 a 错（b 这条答对了）
        'only_b': b - both,       # 只有 b 错（a 这条答对了）
        'jaccard': round(jaccard, 4) if jaccard is not None else None,
        'expected': round(expected, 4) if expected is not None else None,
    }
