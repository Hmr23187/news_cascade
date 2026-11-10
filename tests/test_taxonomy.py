"""类别树与层级一致性。

is_consistent 有三档返回值：判不了必须与矛盾分开。下游是升级决策，
把「不知道」报成 False 会推高升级量且不报错。

测试基于固定小树，不依赖 data/hierarchy.txt；真实数据校验见文件末尾。
"""
import pytest

from common.taxonomy import Taxonomy

# 测试树含一条孤儿路径：父节点 news 不是合法一级类。
# 清洗后的真实数据同样会出现 news/temai 这类路径，仅凭树结构无法识别。
TREE = {
    'news_entertainment': ['film_tv', 'variety'],
    'news_finance': ['stock'],
    'news_sports': [],          # 没有下级，但仍是合法的一级类
    'news': ['temai'],          # ← 父节点不是合法一级类
}

# 合法一级类清单：不含兜底类 news
VALID_L1 = ['news_entertainment', 'news_finance', 'news_sports']


@pytest.fixture
def tax():
    return Taxonomy(TREE, valid_l1=VALID_L1)


@pytest.fixture
def tax_naive():
    """不传 valid_l1 的样子：只靠树自己判断"""
    return Taxonomy(TREE)


# ==================== 三档返回值 ====================

def test_true_when_child_of_predicted_parent(tax):
    assert tax.is_consistent('news_entertainment', 'film_tv') is True


def test_false_when_parent_is_a_different_known_channel(tax):
    """两个都是合法一级类，对不上 —— 这才是真矛盾"""
    assert tax.is_consistent('news_entertainment', 'stock') is False


def test_none_when_l2_unknown(tax):
    """二级类不在树中：判不了，不能记为矛盾"""
    assert tax.is_consistent('news_entertainment', '从来没见过的类') is None


def test_none_when_l2_hangs_off_an_illegal_parent(tax):
    """核心回归：temai 的父类 news 不是合法的一级类

    只按树的父子关系判断会返回 False，把这类样本整批报成「模型自相矛盾」
    并升级给最贵的模型。
    """
    assert tax.is_consistent('news_finance', 'temai') is None


def test_naive_construction_misses_the_orphan(tax_naive):
    """不传合法一级类清单时，孤儿父节点会被误判成矛盾

    这条记录 valid_l1 参数存在的原因：news 在树里是长得完全正常的父节点，
    没有第二份清单无法识别。
    """
    assert tax_naive.is_consistent('news_finance', 'temai') is False


def test_false_is_a_bool_not_just_falsy(tax):
    """False 和 None 必须能区分开

    写成 `assert not ...` 两者都通过，测试就白写了；必须用 `is False` / `is None`。
    """
    contradicted = tax.is_consistent('news_entertainment', 'stock')
    unknown = tax.is_consistent('news_entertainment', '从来没见过的类')
    assert contradicted is not unknown
    assert contradicted is False
    assert unknown is None


def test_childless_l1_still_gets_a_real_answer(tax):
    """没有下级的一级类，判断照样要有结论

    news_sports 没有孩子，但它是合法的一级类。预测 news_sports + stock
    是实打实的矛盾，必须报 False，不能因为「它没孩子」就说判不了。
    """
    assert tax.is_consistent('news_sports', 'stock') is False


def test_passing_a_file_path_is_rejected_loudly():
    """传文件路径要当场报错，不能静默当成一堆单字符类别名

    str 是可迭代的，`set('data/hierarchy.txt')` 会得到一个字符集合，
    然后所有判断都变成 None —— 静默失效。
    """
    with pytest.raises(TypeError, match='不是文件路径'):
        Taxonomy(TREE, valid_l1='data/L1_labels.txt')


# ==================== 一致率的口径 ====================

def test_consistency_rate_ignores_unjudgeable(tax):
    """判不了的样本不进分母

    3 条：1 条自洽、1 条矛盾、1 条判不了 → 只按判得出来的 2 条算 = 0.5。
    把判不了那条当成「不一致」算进去会得到 1/3 —— 系统性偏低。
    """
    rate = tax.consistency_rate(
        ['news_entertainment', 'news_entertainment', 'news_finance'],
        ['film_tv',            'stock',             '从来没见过的类'],
    )
    assert rate == pytest.approx(0.5)


def test_consistency_rate_counts_orphans_as_unjudgeable(tax):
    """挂在不合法父类下的样本同样不进分母"""
    rate = tax.consistency_rate(
        ['news_finance', 'news_finance'],
        ['stock',        'temai'],
    )
    assert rate == pytest.approx(1.0)


def test_consistency_rate_is_none_when_nothing_is_judgeable(tax):
    """一条都判不了时返回 None（未测出），不能记为 0.0。

    0.0 是具体测量结果，表示「全都矛盾」；用它表示没测出来会被误读成模型失效。
    """
    assert tax.consistency_rate(['a', 'b'], ['x', 'y']) is None


def test_consistency_rate_empty_input_is_none_too(tax):
    """空输入同样是「没有可判的」，不是「一致率 0」"""
    assert tax.consistency_rate([], []) is None


# ==================== 名字而不是编号 ====================

def test_lookup_is_by_name(tax):
    """一致性只按类别名判断。

    L1 和 L2 各自独立编号，'0' 在两边都可能是任意类；
    传编号进来应一律得到 None（树里查不到）。
    """
    assert tax.is_consistent('0', '0') is None
    assert tax.is_consistent('1', '2') is None


# ==================== 真实数据 ====================

def _real_data():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    l1_path = root / 'data' / 'L1_labels.txt'
    l2_path = root / 'data' / 'L2_labels.txt'
    tree_path = root / 'data' / 'hierarchy.txt'
    if not all(p.exists() for p in (l1_path, l2_path, tree_path)):
        pytest.skip('data/ 下的清单还没生成（先跑 python -m training.data_clean）')

    def read(path):
        return [ln.strip() for ln in path.read_text(encoding='utf-8').splitlines()
                if ln.strip() and not ln.startswith('#')]

    return read(l1_path), read(l2_path), tree_path


def test_real_tree_has_no_orphan_parents():
    """类别树里的每个父节点都必须是合法的一级类

    hierarchy.txt 里出现 L1_labels.txt 没有的父节点，说明清洗漏了一棵子树。
    """
    l1, _, tree_path = _real_data()
    tax = Taxonomy.load(tree_path, valid_l1=l1)
    orphans = [p for p in tax.parent_labels if p not in set(l1)]
    assert not orphans, (
        f'类别树里的这些父节点不是合法的一级类：{orphans}\n'
        f'把它们的一整棵子树从 L2 里清掉（见 training/data_clean.py 规则 3）'
    )


def test_real_tree_every_l2_is_judgeable():
    """真实数据里，二级类清单的每一个类都要判得出来

    L2_labels.txt 里的类如果判不了，线上预测出它时层级一致性判据就等于
    不存在，对那批流量静默失效；这类问题必须在离线阶段暴露。
    """
    l1, l2, tree_path = _real_data()
    tax = Taxonomy.load(tree_path, valid_l1=l1)
    valid = set(l1)
    unjudgeable = [name for name in l2 if tax.parent_of(name) not in valid]
    assert not unjudgeable, (
        f'这些二级类判不了（不在树里，或父类不是合法一级类）：{unjudgeable}'
    )
