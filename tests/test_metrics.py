"""
test_metrics - 评测口径

测 eval/metrics.py，不需要服务或模型产物，输入是手写的假预测。

`error_overlap` 是 common/selectors.py::agree（两个模型答案一致就采信）的
前提：只有两个模型的错误不相关时该判据才成立。因此 `error_overlap` 的错误数
必须恒等于 `(1 - topn_hit) × 条数`，两个口径不能各写一套判法。
"""
import pytest

from eval.metrics import (error_overlap, label_stats, per_class_f1, topn_all_hit,
                          topn_curve, topn_hit)

pytestmark = pytest.mark.skeleton


# ==================== 一、口径必须和 topn_hit 一致 ====================

@pytest.mark.parametrize('n', [1, 3])
def test_错误数必须等于topn_hit漏掉的那些(n):
    """最要紧的一条：error_overlap 判错的样本必须恰好是 topn_hit 判漏的

    两边各写一套判法会导致口径分叉，并排放着看不出来。
    """
    y_true = [{'A', 'B'}, {'C'}, {'D', 'E'}, {'F'}, {'G', 'H'}]
    preds = [
        ['A', 'X', 'Y'],      # 命中（A 在真值里）
        ['Z', 'C', 'W'],      # Top-1 没中、Top-3 中
        ['D', 'E', 'F'],      # 命中
        ['Z', 'Y', 'X'],      # 全不中
        [],                   # 空预测 —— 算答错
    ]
    total = len(y_true)
    for name, other in (('a', preds), ('b', preds)):
        ov = error_overlap(y_true, preds, other, n=n)
        expected = round((1 - topn_hit(y_true, preds, n)) * total)
        got = ov['err_a'] if name == 'a' else ov['err_b']
        assert got == expected, (
            f'Top-{n}：error_overlap 说错了 {got} 条，'
            f'topn_hit 说漏了 {expected} 条 —— 两个口径分叉了')


def test_多标签样本不能被当成全部命中才算对():
    """多标签样本里命中一个真值标签就算对，不能要求全部命中

    `{'A','B'}` 预测 `['A']` 按 topn_hit 口径是命中；若用真值集合减去预测
    集合判错，剩余 `{'B'}` 非空，会被误判成答错。
    """
    y_true = [{'A', 'B'}]
    preds = [['A']]
    assert topn_hit(y_true, preds, 1) == 1.0, '按 topn_hit 口径这条是命中的'
    ov = error_overlap(y_true, preds, preds, n=1)
    assert ov['err_a'] == 0, (
        '多标签样本里只要有一个真值标签被命中就算对，'
        '不能要求「所有真值标签都命中」')
    assert ov['jaccard'] is None, '两边都零错误时 Jaccard 没有定义'


# ==================== 二、手工算得出的小例子 ====================

def test_四种重叠情形都对得上():
    """4 条样本，故意造出都错 / 只有 a 错 / 只有 b 错 / 都对"""
    y_true = [{'A'}, {'B'}, {'C'}, {'D'}]
    pred_a = [['X'], ['B'], ['Y'], ['D']]   # 0、2 错
    pred_b = [['X'], ['Q'], ['Y'], ['D']]   # 0、1、2 错
    ov = error_overlap(y_true, pred_a, pred_b, n=1)

    assert ov['n'] == 4
    assert ov['err_a'] == 2
    assert ov['err_b'] == 3
    assert ov['both'] == 2
    assert ov['union'] == 3
    # 都错 / 错其一 = 2 / 3
    assert ov['jaccard'] == pytest.approx(0.6667, abs=1e-4)
    # 只有 a 错（b 这条答对）
    assert ov['only_a'] == 0
    # 只有 b 错（a 这条答对）
    assert ov['only_b'] == 1
    # 错其一 = 都错 + 只有 a 错 + 只有 b 错，这三项必须自洽
    assert ov['union'] == ov['both'] + ov['only_a'] + ov['only_b']


def test_空预测算答错():
    """模型没给出任何候选 —— 按 topn_hit 的口径就是没命中，不是弃权"""
    y_true = [{'A'}, {'B'}]
    preds = [[], ['B']]
    ov = error_overlap(y_true, preds, preds, n=1)
    assert ov['err_a'] == 1
    assert topn_hit(y_true, preds, 1) == 0.5


def test_条数为零不炸():
    ov = error_overlap([], [], [], n=1)
    assert ov['n'] == 0
    assert ov['jaccard'] is None


# ==================== 三、两个参照量 ====================

def test_完全独立时的期望值():
    """`expected` = pA·pB / (pA + pB − pA·pB)

    Jaccard 单独看无法判断大小，它取决于两个模型各自的错误率；
    这个参照系用来判断错误重叠是否超出偶然。
    """
    # 10 条：a 错 5 条，b 错 5 条，且完全不重叠
    y_true = [{'T'}] * 10
    pred_a = [['X']] * 5 + [['T']] * 5
    pred_b = [['T']] * 5 + [['X']] * 5
    ov = error_overlap(y_true, pred_a, pred_b, n=1)

    assert ov['err_a'] == ov['err_b'] == 5
    assert ov['both'] == 0
    assert ov['jaccard'] == 0.0, '完全不重叠时 Jaccard 是 0.0（这是测量结果）'
    # pA = pB = 0.5 → 0.25 / (1.0 − 0.25) = 0.3333
    assert ov['expected'] == pytest.approx(0.3333, abs=1e-4)


def test_零错误和没测出来不是一回事():
    """union 为 0 时 Jaccard 无定义，返回 None

    返回 0.0 会被读成「完全不重叠」，与「测不出来」无法区分；
    同一条原则见 common/taxonomy.py::is_consistent。
    """
    y_true = [{'A'}, {'B'}]
    preds = [['A'], ['B']]
    ov = error_overlap(y_true, preds, preds, n=1)
    assert ov['err_a'] == 0 and ov['err_b'] == 0
    assert ov['jaccard'] is None
    assert ov['expected'] is None, '一边零错误时期望值也没有定义'


def test_一边有错另一边零错误时期望值无定义():
    """pA 为 0 时那个比例式没有意义 —— 返回 None，不返回 0.0 or 除零"""
    y_true = [{'A'}, {'B'}]
    err_all = [['X'], ['Y']]     # 全错
    ok_all = [['A'], ['B']]      # 全对
    ov = error_overlap(y_true, err_all, ok_all, n=1)
    assert ov['err_a'] == 2 and ov['err_b'] == 0
    assert ov['expected'] is None


# ==================== 四、多标签的其余统计口径 ====================

def test_全部命中率_n_不同结果不同():
    y_true = [{'A', 'B'}, {'C'}]
    preds = [['A', 'B', 'X'], ['C', 'X', 'Y']]

    assert topn_all_hit(y_true, preds, 1) == 0.5
    assert topn_all_hit(y_true, preds, 2) == 1.0
    assert topn_all_hit([], [], 2) == 0.0


def test_topn_curve_一次摊开所有_n():
    curve = topn_curve([{'A', 'B'}, {'C'}],
                       [['A', 'B', 'X'], ['C', 'X', 'Y']], ns=(1, 3))

    assert curve['top1'] == 1.0
    assert curve['top1_all'] == 0.5
    assert curve['top3'] == 1.0
    assert curve['top3_all'] == 1.0


def test_label_stats_给出长尾与单标签上限():
    stats = label_stats([{'A'}, {'A', 'B'}, {'C', 'D', 'E'}])

    assert stats['样本数'] == 3
    assert stats['平均标签数'] == 2.0
    assert stats['多标签占比'] == pytest.approx(0.6667)
    assert stats['最大标签数'] == 3
    assert stats['理论单标签上限'] == pytest.approx(0.6111)


def test_label_stats_空输入返回空字典():
    assert label_stats([]) == {}


def test_per_class_f1_带_support_且零样本不除零():
    rows = per_class_f1(
        [{'A', 'B'}, {'A'}, {'C'}],
        [['A'], ['B'], ['C']],
        ['A', 'B', 'C', 'D'])
    by_label = {row['label']: row for row in rows}

    assert by_label['A'] == {'label': 'A', 'support': 2,
                             'precision': 1.0, 'recall': 0.5, 'f1': 0.6667}
    assert by_label['B']['support'] == 1
    assert by_label['B']['precision'] == 0.0
    assert by_label['B']['recall'] == 0.0
    assert by_label['B']['f1'] == 0.0
    assert by_label['C']['support'] == 1
    assert by_label['D'] == {'label': 'D', 'support': 0,
                             'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
