"""升级判据的离线批量外壳：把标量判据套到整批预测上，返回布尔数组（True=该升级）。

判据语义只在 common/selectors.py 实现一份；新增判据在 SELECTORS 注册即可。
"""
import numpy as np

from common import selectors as core


def _vectorize(predicate, *columns) -> np.ndarray:
    """把标量判据套到整批上，返回布尔数组（True=该升级）。

    逐元素循环即可：90k 条仅几十毫秒，远小于推理耗时，换来语义只维护一份。
    """
    return np.array([not predicate(*row) for row in zip(*columns)], dtype=bool)


def confidence_selector(tier1_conf, threshold: float = 0.95):
    """基线判据：第一级置信度低于阈值就升级。

    成本最低但分辨力差，主要作对照组（原因见 common/selectors.py::confident）。
    """
    return _vectorize(lambda c: core.confident(c, threshold), tier1_conf)


def disagreement_selector(pred_a, pred_b):
    """两个模型预测结果不一致就升级。

    需两个模型都在全量流量上推理，故应选便宜模型；有效性取决于错误相关性，须实测。
    """
    return _vectorize(core.agree, pred_a, pred_b)


def hierarchy_selector(l1_names, l2_names, taxonomy):
    """层级不一致就升级。

    二级类不属于一级类即为矛盾，无需额外计算；参数是类别名而非编号，None 折算为 False。
    """
    return _vectorize(lambda l1, l2: core.consistent(l1, l2, taxonomy) is True,
                      l1_names, l2_names)


def combine(*masks, mode: str = 'or'):
    """叠加多个判据。

    or：任一报警即升级（默认）；and：全部报警才升级。
    取舍取决于第二级成本，可用 eval/risk_coverage.py 扫曲线确定。
    """
    masks = [np.asarray(m, dtype=bool) for m in masks]
    if not masks:
        raise ValueError('至少要传入一个 mask')
    out = masks[0]
    for mask in masks[1:]:
        out = (out | mask) if mode == 'or' else (out & mask)
    return out


# 评测脚本遍历此表对比全部判据；key 为报告中的名字，value 接收各模型预测结果。

SELECTORS = {
    '置信度 < 0.90':  lambda c: confidence_selector(c['ft_conf'], 0.90),
    '置信度 < 0.95':  lambda c: confidence_selector(c['ft_conf'], 0.95),
    '分歧 ft≠cnn':    lambda c: disagreement_selector(c['ft_pred'], c['cnn_pred']),
    '分歧 ft≠stu':    lambda c: disagreement_selector(c['ft_pred'], c['stu_pred']),
    '分歧(任一)':      lambda c: combine(
        disagreement_selector(c['ft_pred'], c['cnn_pred']),
        disagreement_selector(c['ft_pred'], c['stu_pred']),
        mode='or',
    ),
}
