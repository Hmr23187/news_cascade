"""离线批量判据：把 common.selectors 的标量语义套到整批预测上。"""
import numpy as np
import pytest

from training.selectors import (SELECTORS, combine, confidence_selector,
                                disagreement_selector, hierarchy_selector)

pytestmark = pytest.mark.skeleton


def test_置信度判据_低于阈值才升级():
    mask = confidence_selector(np.array([0.89, 0.90, 0.95]), threshold=0.90)
    assert mask.tolist() == [True, False, False]


def test_分歧判据_只比较_top1():
    mask = disagreement_selector(['A', 'B', 'C'], ['A', 'C', 'C'])
    assert mask.tolist() == [False, True, False]


class _Taxonomy:
    """层级判据只认 True；None / False 都按「需要升级」处理。"""

    def is_consistent(self, l1_name, l2_name):
        return {('A', 'B'): True, ('A', 'X'): None}.get(
            (l1_name, l2_name), False)


def test_层级判据_只有明确一致才不升级():
    mask = hierarchy_selector(['A', 'A', 'A'], ['B', 'X', 'C'], _Taxonomy())
    assert mask.tolist() == [False, True, True]


def test_combine_的_or_和_and():
    assert combine([True, False], [False, False], mode='or').tolist() == [
        True, False]
    assert combine([True, False], [True, False], mode='and').tolist() == [
        True, False]
    with pytest.raises(ValueError):
        combine()


def test_评测脚本的判据表能跑通():
    data = {
        'ft_conf': np.array([0.89, 0.95]),
        'ft_pred': ['A', 'B'],
        'cnn_pred': ['A', 'C'],
        'stu_pred': ['B', 'B'],
    }

    assert SELECTORS['置信度 < 0.90'](data).tolist() == [True, False]
    assert SELECTORS['分歧 ft≠cnn'](data).tolist() == [False, True]
    assert SELECTORS['分歧(任一)'](data).tolist() == [True, True]
