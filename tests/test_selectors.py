"""升级判据的标量实现：纯函数，覆盖边界、None 与类别树委托。"""
import pytest

from common.selectors import agree, all_of, any_of, confident, consistent

pytestmark = pytest.mark.skeleton


def test_confident_按阈值边界判定():
    assert confident(0.90, 0.90) is True
    assert confident(0.8999, 0.90) is False
    assert confident(1, 1.0) is True
    assert confident(0, 0.0) is True


def test_agree_只比较_top1():
    assert agree('A', 'A') is True
    assert agree('A', 'B') is False
    assert agree('A', None) is False


class _Taxonomy:
    """只记录调用参数的类别树替身；被测对象是 common.selectors.consistent。"""

    def __init__(self):
        self.calls = []

    def is_consistent(self, l1_name, l2_name):
        self.calls.append((l1_name, l2_name))
        return {('parent', 'child'): True,
                ('parent', 'other'): None}.get((l1_name, l2_name), False)


def test_consistent_把三个值原样带回来():
    tax = _Taxonomy()

    assert consistent('parent', 'child', tax) is True
    assert consistent('parent', 'other', tax) is None
    assert consistent('parent', 'unknown', tax) is False
    assert tax.calls == [('parent', 'child'), ('parent', 'other'),
                         ('parent', 'unknown')]


def test_any_of_和_all_of_把_none_当假():
    assert any_of(False, False) is False
    assert any_of(False, True) is True
    assert any_of(None, False) is False

    assert all_of(True, True) is True
    assert all_of(True, None) is False
    assert all_of() is True
