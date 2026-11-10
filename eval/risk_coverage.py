"""
risk_coverage - 风险-覆盖率曲线与理论上限

阈值是曲线与业务约束的交点，不是经验值；理论上限用于判断级联是否有收益，
「吃到上限的比例」用于在同一尺度上比较不同升级判据。
"""


def risk_coverage_curve(confs, correct, thresholds=None) -> list[dict]:
    """扫阈值得到「覆盖率-风险」曲线上的点

    confs 为置信度，correct 为是否判对；accuracy 是被保留样本内的准确率，
    被升级/拒识的样本不参与计算。
    """
    import numpy as np
    confs = np.asarray(confs, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    if thresholds is None:
        thresholds = np.arange(0.05, 1.0, 0.025)

    curve = []
    for t in thresholds:
        keep = confs >= t
        if not keep.any():
            continue
        curve.append({
            'threshold': round(float(t), 4),
            'coverage':  round(float(keep.mean()), 4),
            'risk':      round(float(1 - correct[keep].mean()), 4),
            'accuracy':  round(float(correct[keep].mean()), 4),
        })
    return curve


def is_hit(pred, truth) -> bool:
    """一条预测是否命中真值（多标签口径）

    pred 可为 Top-1 标签名或 Top-N 列表，truth 为真实标签集合。
    必须用集合成员判断：字符串与集合直接比较会恒为不等且不报错，导致整条评测链静默失效。
    """
    if isinstance(pred, (list, tuple, set, frozenset)):
        return any(item in truth for item in pred)
    return pred in truth


def hit_mask(preds, y_true):
    """一批预测 → 布尔数组（True = 这一条答对了）"""
    import numpy as np
    return np.array([is_hit(p, y) for p, y in zip(preds, y_true)], dtype=bool)


def oracle_upper_bound(tier1_pred, tier2_pred, y_true) -> dict:
    """计算完美升级判据下级联的准确率上限

    headroom = oracle − base，即后续优化的天花板。
    口径为 Top-1 命中任一真实标签（多标签），与 is_hit 一致。
    """
    hits = hit_mask(tier1_pred, y_true)
    base = float(hits.mean())
    err1 = ~hits
    if err1.sum() == 0:
        return {'base': round(base, 4), 'oracle': round(base, 4),
                'headroom': 0.0, 'escalate_rate': 0.0, 'rescue_rate': 0.0}

    err_rows = [i for i in range(len(err1)) if err1[i]]
    escalate_rate = float(err1.mean())          # 完美判据的升级率 = 第一级错误率
    rescue_rate = float(hit_mask([tier2_pred[i] for i in err_rows],
                                 [y_true[i] for i in err_rows]).mean())
    oracle = base + escalate_rate * rescue_rate
    return {
        'base':          round(base, 4),
        'oracle':        round(oracle, 4),
        'headroom':      round(oracle - base, 4),
        'escalate_rate': round(escalate_rate, 4),
        'rescue_rate':   round(rescue_rate, 4),
    }


def capture_rate(actual_acc: float, bound: dict) -> float:
    """实际方案吃到理论上限的比例

    横向比较不同判据的统一标尺，不受数据集难度影响。
    """
    if bound['headroom'] <= 0:
        return 0.0
    return round((actual_acc - bound['base']) / bound['headroom'], 4)


def selector_report(esc_mask, tier1_pred, tier2_pred, y_true) -> dict:
    """评价一个升级判据

    precision 为被升级样本中第一级确实答错的比例，recall 为第一级错误被挑出的比例，
    两者此消彼长，工作点由第二级成本决定。
    """
    import numpy as np
    esc = np.asarray(esc_mask, dtype=bool)

    # 对错一律走 is_hit（集合成员判断），写成 `t1 != y_true` 会恒为不等且不报错。
    wrong = ~hit_mask(tier1_pred, y_true)

    hit = int((esc & wrong).sum())      # 升级了，且第一级确实答错 → 判据生效
    fa = int((esc & ~wrong).sum())      # 升级了，但第一级本来答对 → 白花算力
    final = [t2 if e else t1 for e, t1, t2
             in zip(esc, tier1_pred, tier2_pred)]
    return {
        'escalate_rate': round(float(esc.mean()), 4),
        'hit':           hit,
        'false_alarm':   fa,
        'precision':     round(hit / (hit + fa), 4) if hit + fa else 0.0,
        'recall':        round(hit / int(wrong.sum()), 4) if wrong.sum() else 0.0,
        'final_acc':     round(float(hit_mask(final, y_true).mean()), 4),
    }
