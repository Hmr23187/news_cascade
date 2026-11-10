"""模型扩展的加载与并发可达性测试。

扩展内多个属性共用一把锁且互相调用，锁用错的表现是永远不返回而不是算错；
每条测试加硬超时，让死锁变成失败的断言而不是挂住的进程。
"""
import logging
import threading
from pathlib import Path

import pytest
from flask import Flask

from app.extensions import CascadeExtension

ROOT = Path(__file__).resolve().parent.parent
L1_LABELS = ROOT / 'data' / 'L1_labels.txt'
L2_LABELS = ROOT / 'data' / 'L2_labels.txt'
HIERARCHY = ROOT / 'data' / 'hierarchy.txt'

# 死锁测试上限；正常为毫秒级，10 秒是为慢机器留的余量
TIMEOUT = 10.0


def _fresh_extension(**extra) -> CascadeExtension:
    """构造全新的扩展实例，标签缓存为空。

    init_app 只记配置、不加载模型，构造很便宜。默认不配 FASTTEXT_L2，
    那正是该选配槽位缺席时的状态；要测配上的那一半通过 extra 传入。
    """
    if not all(p.exists() for p in (L1_LABELS, L2_LABELS, HIERARCHY)):
        pytest.skip('data/ 下的清单还没生成（先跑 python -m training.data_clean）')

    app = Flask(__name__)
    app.config.update(
        FASTTEXT_L1='unused', TEXTCNN_L1='unused',
        BERT_DISTILLED='unused', BERT_TEACHER='unused',
        L1_LABELS=str(L1_LABELS), L2_LABELS=str(L2_LABELS),
        HIERARCHY_FILE=str(HIERARCHY),
        ESCALATE_AT=0.70, REJECT_BELOW=0.60, USE_PLACEHOLDER=True,
    )
    app.config.update(extra)
    ext = CascadeExtension()
    ext.init_app(app)
    return ext


def run_with_timeout(func, seconds=TIMEOUT):
    """在子线程里跑 func，超时判定为卡死。

    死锁测试若直接调用，看到的是 pytest 不动而不是测试失败，
    容易被当成环境问题忽略，等于没测。
    """
    box = {}

    def target():
        try:
            box['value'] = func()
        except BaseException as exc:       # noqa: BLE001 - 原样带回主线程
            box['error'] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        pytest.fail(f'卡住了 {seconds}s —— 多半是持锁等锁（见 app/extensions.py 的 __init__）')
    if 'error' in box:
        raise box['error']
    return box.get('value')


# 锁

def test_lock_is_reentrant():
    """锁必须可重入。

    taxonomy 要读 l1_labels，两者各自拿同一把锁，普通 Lock 会让持锁方
    锁死自己。
    """
    ext = _fresh_extension()
    assert type(ext._lock).__name__ == 'RLock', (
        'app/extensions.py 的锁被换回非重入锁了：taxonomy / l1_labels 会互相调用，'
        '普通 Lock 会在第一次访问时死锁'
    )


def test_taxonomy_is_reachable_on_a_fresh_instance():
    """冷启动时第一个访问 taxonomy 的请求必须可达。

    曾出现 /api/v1/labels 先取 taxonomy 再读标签、同一把锁把 worker 锁死，
    请求永远不返回。标签缓存为空才能复现，命中缓存不会再去拿锁。
    """
    ext = _fresh_extension()
    assert ext._label_cache == {}, '新实例的标签缓存应该是空的，否则这条测试测不到东西'

    tax = run_with_timeout(lambda: ext.taxonomy)
    assert tax.parent_labels, '类别树读出来是空的'


def test_labels_reachable_on_a_fresh_instance():
    """与上一条对称：先读标签再读树，两条路都不能死锁。"""
    ext = _fresh_extension()
    l1 = run_with_timeout(lambda: ext.l1_labels)
    assert len(l1) > 0
    tax = run_with_timeout(lambda: ext.taxonomy)
    assert tax.parent_labels


def test_reading_labels_while_holding_the_lock_does_not_deadlock():
    """持锁时再取同一把锁的调用形态必须不死锁。

    前两条依赖「先读标签、再拿锁」的顺序，顺序改好后即使锁是错的也照样
    通过；这里直接摆出出事形态：属性调属性、两者共用一把锁。
    """
    ext = _fresh_extension()

    def critical():
        with ext._lock:                      # 已经持锁
            return ext._read_labels('l1_labels')   # 再去拿同一把锁

    labels = run_with_timeout(critical)
    assert labels, '标签读出来是空的'


def test_taxonomy_gets_the_valid_l1_list():
    """树必须与合法一级类清单一致。

    只喂树的话，is_consistent 认不出父节点不是一级类的孤儿类，
    会把它们一律当成矛盾。
    """
    ext = _fresh_extension()
    tax = run_with_timeout(lambda: ext.taxonomy)
    assert tax.valid_l1 == set(ext.l1_labels)


def test_二级类槽位缺席时_级联的四个槽位照旧():
    """未配置 FASTTEXT_L2 时，init_app 不能炸，四个级联槽位必须齐全。

    _fresh_extension() 的假配置故意没有 FASTTEXT_L2，正好是缺席状态。
    反过来配置 FASTTEXT_L2 需要真实模型路径，init_app 不加载权重，
    所以这里只断言结构，不断言模型能跑起来。
    """
    ext = _fresh_extension()
    slots = ext._config['slots']

    assert set(slots) == {'fasttext', 'textcnn', 'student', 'teacher'}, \
        '没有配 FASTTEXT_L2 时，槽位表应该正好是级联那四个'
    # 级联真正要用的四个名字，从 common/cascade.py 的角度看一个都不能缺
    assert {'fasttext', 'textcnn', 'student', 'teacher'} <= set(slots)


def test_配了二级类_才多出第五个槽位_且必须带着标签清单():
    """配置 FASTTEXT_L2 后必须多出第五个槽位，且带 labels_file。

    断言的是 labels_file 在不在，不是模型能不能跑。它是防静默错位的唯一
    参数：缺了它 fastText 会退回 L1 的类名，二级类编号全落在表内，
    名字全错却不报错。
    """
    ext = _fresh_extension(FASTTEXT_L2='unused')
    slots = ext._config['slots']

    assert set(slots) == {'fasttext', 'textcnn', 'student', 'teacher',
                          'fasttext_l2'}
    assert slots['fasttext_l2'] == ('unused', {'labels_file': str(L2_LABELS)}), \
        '二级类槽位漏了 labels_file —— 会静默返回一级类的名字'


# 二级输出头的降级

class _StubModel:
    """只返回固定 Top-1，用来驱动级联和输出头，不加载权重。"""

    def __init__(self, label: str, prob: float = 0.9):
        self.label = label
        self.prob = prob

    def __call__(self, texts, top_n=3):
        return [[{'label': self.label, 'prob': self.prob}] for _ in texts]


class _BrokenModel:
    """模拟选配产物缺失或加载失败。"""

    def __call__(self, texts, top_n=3):
        raise FileNotFoundError('二级输出头产物不存在')


def test_二级输出头成功时填_sub_labels():
    ext = _fresh_extension(FASTTEXT_L2='unused', USE_PLACEHOLDER=False)
    ext._models = {'fasttext_l2': _StubModel('子类')}
    results = [
        {'decision': 'accept', 'labels': [{'label': '一级', 'prob': 0.9}]},
        {'decision': 'rejected', 'labels': [{'label': '拒识', 'prob': 0.1}]},
    ]

    sub = ext._sub_labels(['a', 'b'], results, top_n=3)

    assert sub[0] == [{'label': '子类', 'prob': 0.9}]
    assert sub[1] is None, '拒识样本不该返回二级类'


def test_二级输出头失败时降级为_none_并告警(caplog):
    ext = _fresh_extension(FASTTEXT_L2='unused', USE_PLACEHOLDER=False)
    ext._models = {'fasttext_l2': _BrokenModel()}
    results = [{'decision': 'accept', 'labels': [{'label': '一级', 'prob': 0.9}]}]

    with caplog.at_level(logging.WARNING, logger='app.extensions'):
        sub = ext._sub_labels(['a'], results, top_n=3)

    assert sub == [None]
    assert '二级输出头不可用' in caplog.text
    assert 'sub_labels 降级为 None' in caplog.text


def test_二级输出头失败只告警一次(caplog):
    ext = _fresh_extension(FASTTEXT_L2='unused', USE_PLACEHOLDER=False)
    ext._models = {'fasttext_l2': _BrokenModel()}
    results = [{'decision': 'accept', 'labels': [{'label': '一级', 'prob': 0.9}]}]

    with caplog.at_level(logging.WARNING, logger='app.extensions'):
        ext._sub_labels(['a'], results, top_n=3)
        ext._sub_labels(['b'], results, top_n=3)

    warnings = [record for record in caplog.records
                if record.name == 'app.extensions'
                and record.levelno == logging.WARNING]
    assert len(warnings) == 1, '同一个不可用原因不该每个请求刷一遍'


def test_二级输出头失败不拖垮整条_predict(caplog):
    ext = _fresh_extension(FASTTEXT_L2='unused', USE_PLACEHOLDER=False)
    ext._models = {
        'fasttext': _StubModel('一级'),
        'textcnn': _StubModel('一级'),
        'fasttext_l2': _BrokenModel(),
    }

    with caplog.at_level(logging.WARNING, logger='app.extensions'):
        results = ext.predict(['央行降准'], top_n=3)

    assert len(results) == 1
    result = results[0]
    assert result['decision'] == 'accept'
    assert result['sub_labels'] is None
    assert result['consistent'] is None
    assert '二级输出头不可用' in caplog.text
