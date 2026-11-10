"""评测工具：风险-覆盖率、理论上限、判据报告与置信度校准。

这些函数是离线实验和线上阈值选择的共同口径；这里用可手算的小样本
把边界固定下来，避免换实现时数字悄悄漂移。
"""
import numpy as np
import pytest

from eval.calibration import apply_temperature, ece, reliability_data
from eval.risk_coverage import (capture_rate, hit_mask, is_hit,
                                oracle_upper_bound, risk_coverage_curve,
                                selector_report)

pytestmark = pytest.mark.skeleton


# ==================== 风险-覆盖率曲线 ====================


def test_风险覆盖率曲线的手算点():
    curve = risk_coverage_curve(
        [0.9, 0.8, 0.4], [True, False, True],
        thresholds=[0.3, 0.5, 0.9, 0.95])

    # 0.95 没有任何样本保留，不产生点；阈值是闭区间下界（0.9 仍保留）
    assert [point['threshold'] for point in curve] == [0.3, 0.5, 0.9]

    assert curve[0]['coverage'] == 1.0
    assert curve[0]['accuracy'] == pytest.approx(0.6667)
    assert curve[0]['risk'] == pytest.approx(0.3333)

    assert curve[1]['coverage'] == pytest.approx(0.6667)
    assert curve[1]['accuracy'] == 0.5
    assert curve[1]['risk'] == 0.5

    assert curve[2]['coverage'] == pytest.approx(0.3333)
    assert curve[2]['accuracy'] == 1.0
    assert curve[2]['risk'] == 0.0


def test_风险覆盖率曲线_没有样本保留时返回空():
    assert risk_coverage_curve([0.1], [True], thresholds=[0.9]) == []
    assert risk_coverage_curve([], [], thresholds=[0.5]) == []


def test_is_hit_支持单标签和多标签候选():
    assert is_hit('A', {'A', 'B'}) is True
    assert is_hit(['X', 'B'], {'A', 'B'}) is True
    assert is_hit([], {'A'}) is False
    assert is_hit('C', {'A'}) is False


def test_hit_mask_保持输入顺序():
    assert hit_mask(['A', 'X', 'B'], [{'A'}, {'A'}, {'B'}]).tolist() == [
        True, False, True]


# ==================== 理论上限与判据报告 ====================


def test_完美升级判据的理论上限():
    bound = oracle_upper_bound(
        ['A', 'X', 'Y'], ['A', 'B', 'Y'],
        [{'A'}, {'B'}, {'Y'}])

    assert bound['base'] == pytest.approx(0.6667)
    assert bound['oracle'] == 1.0
    assert bound['headroom'] == pytest.approx(0.3333)
    assert bound['escalate_rate'] == pytest.approx(0.3333)
    assert bound['rescue_rate'] == 1.0


def test_第一级全对时没有提升空间():
    bound = oracle_upper_bound(['A', 'B'], ['A', 'B'], [{'A'}, {'B'}])
    assert bound == {'base': 1.0, 'oracle': 1.0, 'headroom': 0.0,
                     'escalate_rate': 0.0, 'rescue_rate': 0.0}


def test_capture_rate_按上限归一化():
    assert capture_rate(0.8, {'base': 0.7, 'headroom': 0.2}) == 0.5
    assert capture_rate(0.8, {'base': 0.7, 'headroom': 0.0}) == 0.0
    assert capture_rate(0.8, {'base': 0.7, 'headroom': -0.1}) == 0.0


def test_判据报告分清白花算力和真升级():
    report = selector_report(
        [True, False, True, False],
        ['A', 'B', 'X', 'D'],
        ['A', 'B', 'C', 'D'],
        [{'A'}, {'B'}, {'C'}, {'D'}])

    assert report['escalate_rate'] == 0.5
    assert report['hit'] == 1
    assert report['false_alarm'] == 1
    assert report['precision'] == 0.5
    assert report['recall'] == 1.0
    assert report['final_acc'] == 1.0


def test_没有升级也没有错误时不出现除零():
    report = selector_report(
        [False, False], ['A', 'B'], ['A', 'B'], [{'A'}, {'B'}])

    assert report['escalate_rate'] == 0.0
    assert report['precision'] == 0.0
    assert report['recall'] == 0.0
    assert report['final_acc'] == 1.0


# ==================== 校准 ====================


def test_可靠性分桶_最后一个桶包含_1_0():
    rows = reliability_data(
        [0.05, 0.15, 0.95, 1.0], [False, True, True, True], n_bins=10)

    assert [row['bin'] for row in rows] == ['0.0~0.1', '0.1~0.2', '0.9~1.0']
    last = rows[-1]
    assert last['n'] == 2
    assert last['share'] == 0.5
    assert last['avg_conf'] == 0.975
    assert last['accuracy'] == 1.0
    assert last['gap'] == -0.025


def test_ECE_按桶内样本数加权():
    assert ece([0.05, 0.15, 0.95, 1.0],
               [False, True, True, True], n_bins=10) == pytest.approx(0.2375)


def test_空校准数据不炸():
    assert reliability_data([], []) == []
    assert ece([], []) == 0.0


def test_温度缩放保持排序但让分布更平():
    logits = [[1.0, 2.0, 3.0]]
    base = apply_temperature(logits, 1.0)
    flatter = apply_temperature(logits, 2.0)

    assert base.shape == (1, 3)
    assert base.sum(axis=1)[0] == pytest.approx(1.0)
    assert int(np.argmax(base)) == 2
    assert flatter.max() < base.max()


def test_温度缩放接受概率输入():
    probs = apply_temperature([[0.1, 0.9]], 1.0, is_logits=False)
    assert probs[0].tolist() == pytest.approx([0.1, 0.9], abs=1e-6)


def test_温度拟合需要_torch():
    pytest.importorskip('torch')
    from eval.calibration import fit_temperature

    temperature = fit_temperature([[2.0, 0.0], [0.0, 2.0]], [0, 1],
                                  max_iter=10)
    assert temperature > 0
