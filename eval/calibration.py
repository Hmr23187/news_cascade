"""
calibration - 置信度校准

温度缩放是单调变换，只改变置信度数值、不改变排序，因此不改变级联的任何决策；
校准面向可解释性与对外接口，而非指标。
"""


def reliability_data(confs, correct, n_bins: int = 10) -> list[dict]:
    """按置信度分桶统计实际正确率（画校准曲线用）

    理想情况下 avg_conf 与 accuracy 相等；gap 为正表示过度自信，为负表示过度保守。
    share 列可看出样本是否集中在高置信度桶。
    """
    import numpy as np
    confs = np.asarray(confs, dtype=float)
    correct = np.asarray(correct, dtype=bool)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        # 最后一个桶取闭区间，否则置信度恰好为 1.0 的样本落不进任何桶
        if i < n_bins - 1:
            mask = (confs >= lo) & (confs < hi)
        else:
            mask = (confs >= lo) & (confs <= hi)
        if not mask.any():
            continue
        rows.append({
            'bin':      f'{lo:.1f}~{hi:.1f}',
            'n':        int(mask.sum()),
            'share':    round(float(mask.mean()), 4),
            'avg_conf': round(float(confs[mask].mean()), 4),
            'accuracy': round(float(correct[mask].mean()), 4),
            'gap':      round(float(confs[mask].mean() - correct[mask].mean()), 4),
        })
    return rows


def ece(confs, correct, n_bins: int = 10) -> float:
    """期望校准误差（ECE）

    按桶内样本数加权平均 |置信度 − 实际正确率|；不加权会被小样本桶主导。
    参考值：<0.02 校准良好，0.02~0.05 轻度偏差，>0.05 明显过度自信。
    """
    import numpy as np
    rows = reliability_data(confs, correct, n_bins)
    total = sum(r['n'] for r in rows)
    if not total:
        return 0.0
    return round(sum(r['n'] * abs(r['gap']) for r in rows) / total, 4)


def fit_temperature(logits, labels, max_iter: int = 200) -> float:
    """学一个温度系数 T，使 softmax(logits / T) 的置信度匹配实际正确率

    在验证集上最小化带温度的对数似然，无需重训模型；学出的 T 通常大于 1。
    温度在蒸馏中用于拉平分布传递暗知识，在校准中用于修正过度自信。
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    logits_t = torch.tensor(np.asarray(logits), dtype=torch.float32)
    labels_t = torch.tensor(np.asarray(labels), dtype=torch.long)

    # 用 log 空间参数化 T：T 必须为正，直接优化会在迭代中越过 0 导致崩溃。
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits_t / log_t.exp(), labels_t)
        loss.backward()
        return loss

    opt.step(closure)
    return round(float(log_t.exp().item()), 4)


def apply_temperature(probs_or_logits, T: float, is_logits: bool = True):
    """按温度 T 重算概率

    只改变数值、不改变排序，因此不影响级联决策，只改善置信度的含义。
    """
    import numpy as np
    x = np.asarray(probs_or_logits, dtype=float)
    if not is_logits:
        x = np.log(np.clip(x, 1e-12, None))     # 概率转 logits
    z = x / T
    z = z - z.max(axis=-1, keepdims=True)        # 减最大值，防 exp 溢出
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)
