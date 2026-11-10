"""升级判据的标量实现：纯函数，离线评测与在线决策共用。

返回值均为「成立」（采信 / 一致 / 自洽），升级条件取其否定。
"""
from common.taxonomy import Taxonomy


def confident(confidence: float, threshold: float) -> bool:
    """置信度是否达标。

    fastText 实测 36% 样本概率恰为 1.0，该区间几乎没有分辨力；阈值须在本模型本数据上重扫。
    """
    return float(confidence) >= threshold


def agree(pred_a: str, pred_b: str) -> bool:
    """两个模型是否给出同一个答案（只比较 Top-1）。

    无超参数；有效性取决于两模型错误不相关，须实测验证。
    """
    return pred_a == pred_b


def consistent(l1_name: str, l2_name: str, taxonomy: Taxonomy) -> bool | None:
    """两个层级的预测是否自洽。

    参数为类别名字而非编号（L1/L2 编号各自独立）；None 表示查不到、判不了。
    """
    return taxonomy.is_consistent(l1_name, l2_name)


# 级联可叠加多个判据，取舍在 eval/risk_coverage.py 的曲线上决定。


def any_of(*flags: bool) -> bool:
    """任一成立即成立；None 按 False 处理（不知道就不升级）。"""
    return any(flags)


def all_of(*flags: bool) -> bool:
    """全部成立才成立；None 按 False 处理，与 any_of 一致。"""
    return all(flags)
