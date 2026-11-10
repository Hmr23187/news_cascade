"""级联决策结构测试：出口标签、trace 内容、结果顺序。

喂手写假预测，不依赖服务和模型产物。级联跑错不会报错，只会返回看似正常的
JSON，所以这里逐条钉死 app/extensions.py 里的 trace/rule 契约。
"""
import pytest

from common.cascade import (ACCEPT, ESCALATE, REJECT, Stage, agree_gate,
                            build_stages, confident_gate, run_cascade)

pytestmark = pytest.mark.skeleton


# 脚手架


class Canned:
    """把写死的预测包成模型对象。

    形状必须与真实模型一致：(texts, top_n) -> [[{'label','prob'}, ...], ...]。
    不简化成返回字符串，否则测不出调用方是否把 _rows 和 _topk 搞混。
    """

    def __init__(self, name, table):
        self.name = name
        self._table = table          # 文本 → [(label, prob), ...]

    def __call__(self, texts, top_n=3):
        return [[{'label': label, 'prob': prob}
                 for label, prob in self._table[text][:top_n]]
                for text in texts]


def one(label, prob=0.9):
    """单标签的预测表项"""
    return [(label, prob)]


# 一、出口标签
# 本节是出口标签 bug 的回归测试。accept 表示一级采信，escalated 表示升级后
# 才拍板，rejected 表示全程没把握转人工；accept 与 escalated 都算有答案，
# 区别只在走了几级。


def _run(ft_table, cnn_table, stu_table, tea_table, texts,
         escalate_at=0.85, reject_below=0.50):
    models = {
        'fasttext': Canned('fasttext', ft_table),
        'textcnn':  Canned('textcnn',  cnn_table),
        'student':  Canned('student',  stu_table),
        'teacher':  Canned('teacher',  tea_table),
    }
    return run_cascade(texts, models, build_stages(escalate_at, reject_below))


def test_一级采信是_accept():
    texts = ['a']
    results = _run({'a': one('sports')}, {'a': one('sports')},
                   {'a': one('sports')}, {'a': one('sports')}, texts)
    assert results[0]['decision'] == 'accept'
    assert results[0]['source'] == 'fasttext'
    assert len(results[0]['trace']) == 1


def test_二级采信是_escalated_不是_accept():
    """一级分歧后升级，二级置信度够即采信。

    回归：二级拍板被写成 accept 时，escalated 出口永远不会出现。
    """
    texts = ['a']
    results = _run({'a': one('sports')}, {'a': one('finance')},
                   {'a': one('finance', 0.95)}, {'a': one('finance')}, texts)
    assert results[0]['decision'] == 'escalated'
    assert results[0]['source'] == 'student'
    assert len(results[0]['trace']) == 2


def test_三级采信也是_escalated():
    """二级不够再升级，三级采信，出口仍是 escalated。

    升级后拍板不分升了几级，契约只有三种出口，前端只按三种出口处理。
    """
    texts = ['a']
    results = _run({'a': one('sports')}, {'a': one('finance')},
                   {'a': one('finance', 0.30)}, {'a': one('finance', 0.99)},
                   texts)
    assert results[0]['decision'] == 'escalated'
    assert results[0]['source'] == 'teacher'
    assert len(results[0]['trace']) == 3


def test_最后一级不达标是_rejected():
    """第三级的 gate 是 on_fail=REJECT，后面没有更强的模型。"""
    texts = ['a']
    results = _run({'a': one('sports')}, {'a': one('finance')},
                   {'a': one('finance', 0.30)}, {'a': one('finance', 0.10)},
                   texts)
    assert results[0]['decision'] == 'rejected'
    assert len(results[0]['trace']) == 3


def test_三种出口都能出现():
    """一批里三种出口各出现一条，证明它们不是互斥的全局状态。"""
    texts = ['agree', 'stu', 'rej']
    tables = (
        {'agree': one('sports'), 'stu': one('sports'), 'rej': one('sports')},
        {'agree': one('sports'), 'stu': one('finance'), 'rej': one('finance')},
        {'agree': one('sports'), 'stu': one('finance', 0.30),
         'rej': one('finance', 0.30)},
        {'agree': one('sports'), 'stu': one('finance'), 'rej': one('finance', 0.10)},
    )
    results = _run(*tables, texts)
    assert [r['decision'] for r in results] == ['accept', 'escalated', 'rejected']


# 二、trace


def test_trace_只记走过的级():
    """一级采信的样本 trace 只有一段。

    契约是只记实际走过的级；若为结构整齐改成预填三段，这条会红。
    """
    texts = ['a', 'b']
    results = _run({'a': one('sports'), 'b': one('sports')},
                   {'a': one('sports'), 'b': one('finance')},
                   {'a': one('x'), 'b': one('finance', 0.30)},
                   {'a': one('x'), 'b': one('finance', 0.10)},
                   texts)
    assert len(results[0]['trace']) == 1
    assert len(results[1]['trace']) == 3


def test_trace_每段的模型和级名对得上():
    texts = ['a']
    results = _run({'a': one('sports')}, {'a': one('finance')},
                   {'a': one('finance', 0.30)}, {'a': one('finance', 0.10)},
                   texts)
    trace = results[0]['trace']
    assert [seg['stage'] for seg in trace] == ['l1', 'l2', 'l3']
    assert [seg['models'] for seg in trace] == [
        ['fasttext', 'textcnn'], ['student'], ['teacher']]
    assert [seg['verdict'] for seg in trace] == [ESCALATE, ESCALATE, REJECT]
    # 每段的 outputs 条数 = 这一段模型个数
    for seg in trace:
        assert len(seg['outputs']) == len(seg['models'])
        assert [out['model'] for out in seg['outputs']] == seg['models']


# 三、顺序和条数


def test_结果顺序和输入一一对应():
    """批量结果必须与输入顺序一一对应。

    顺序错时每条标签会配到别的文本上，不报错、条数也对；这里让每条文本走
    不同出口，顺序一乱 decision 序列立刻对不上。
    """
    texts = ['c', 'a', 'b']          # 故意不是字典序，防实现按 sorted 处理
    results = _run(
        {'c': one('sports'), 'a': one('sports'), 'b': one('sports')},
        {'c': one('sports'), 'a': one('finance'), 'b': one('finance')},
        {'c': one('x'), 'a': one('finance', 0.95), 'b': one('finance', 0.20)},
        {'c': one('x'), 'a': one('x'), 'b': one('finance', 0.05)},
        texts)
    assert [r['decision'] for r in results] == ['accept', 'escalated', 'rejected']
    assert [r['labels'][0]['label'] for r in results] == ['sports', 'finance', 'finance']


def test_空批不炸():
    assert run_cascade([], {'fasttext': Canned('f', {}), 'textcnn': Canned('c', {}),
                            'student': Canned('s', {}), 'teacher': Canned('t', {})},
                       build_stages(0.85, 0.50)) == []


def test_重复文本各算各的():
    """同一条文本出现两次要产出两条结果，不能去重。

    离线评测的假模型按文本查表会把重复压成一条，这里钉住 run_cascade
    本身是按下标走的。
    """
    texts = ['a', 'a']
    results = _run({'a': one('sports')}, {'a': one('sports')},
                   {'a': one('x')}, {'a': one('x')}, texts)
    assert len(results) == 2
    assert all(r['decision'] == 'accept' for r in results)


# 四、gate 本身


def test_agree_gate_一致才采信():
    row = lambda label: [{'label': label, 'prob': 0.9}]
    assert agree_gate([row('sports'), row('sports')]) == ACCEPT
    assert agree_gate([row('sports'), row('finance')]) == ESCALATE


def test_agree_gate_空输出升级而不是采信():
    """拿不到答案时不能默认采信，必须升级或拒识。

    空列表经 run_cascade 的过滤后 len(tops) 为 0，既不等于 1 也不是一致。
    """
    row = lambda label: [{'label': label, 'prob': 0.9}]
    assert agree_gate([[], row('sports')]) == ESCALATE
    assert agree_gate([[], []]) == ESCALATE


def test_confident_gate_按阈值分流():
    gate = confident_gate(0.85, ESCALATE)
    assert gate([[{'label': 'a', 'prob': 0.90}]]) == ACCEPT
    assert gate([[{'label': 'a', 'prob': 0.85}]]) == ACCEPT    # 边界含等号
    assert gate([[{'label': 'a', 'prob': 0.84}]]) == ESCALATE


def test_confident_gate_概率缺失时绝不采信():
    """prob 为 None 时必须走 on_fail，不能当作可信。

    fastText 在 k>1 时除第一名外 prob 都是 None；若实现用
    .get('prob', 1.0) 之类的默认值，缺失就变成了「很可信」。
    断言必须等于 on_fail：只写 != ACCEPT 会漏掉实现把 on_fail 恒等于
    ESCALATE 的 bug，第三级就会把垃圾输入收成 escalated。
    """
    for on_fail in (ESCALATE, REJECT):
        for rows in ([], [[]], [[{'label': 'a', 'prob': None}]]):
            verdict = confident_gate(0.85, on_fail)(rows)
            assert verdict == on_fail, (
                f'{rows!r} 拿不到概率时应走 on_fail={on_fail}，实际 {verdict!r}')


def test_最后一级弃权必须拒识():
    """第三级拿不到概率必须拒识，不能将就收下。

    曾出现三级弃权却返回 ESCALATE，run_cascade 走兜底分支收成
    「升级后采信 · 置信度 0.000」，等于凭空多出一条答案。
    """
    from common.cascade import build_stages
    l3 = build_stages(0.70, 0.60)[-1]
    assert l3.name == 'l3'
    for empty in ([], [[]], [[{'label': 'news_society', 'prob': None}]]):
        assert l3.gate(empty) == REJECT, (
            f'第三级拿到 {empty!r} 时应当拒识，实际 {l3.gate(empty)!r}'
        )


def test_confident_gate_最后一级拒识():
    gate = confident_gate(0.50, REJECT)
    assert gate([[{'label': 'a', 'prob': 0.80}]]) == ACCEPT
    assert gate([[{'label': 'a', 'prob': 0.20}]]) == REJECT


# 五、结构


def test_build_stages_的形状():
    stages = build_stages(0.85, 0.50)
    assert [s.name for s in stages] == ['l1', 'l2', 'l3']
    assert stages[0].models == ('fasttext', 'textcnn')
    assert (stages[1].models, stages[2].models) == (('student',), ('teacher',))
    # 第一级用一致性判据（无超参数），后两级用置信度判据
    assert stages[0].gate is agree_gate


def test_阈值不同会改变出口分布():
    """两个阈值必须真正接到 gate 上，而不是构造完就忘了传。

    接线断了 gate 会一直用默认值，曲线与线上不一致且不报错。
    """
    texts = ['a']
    tables = ({'a': one('sports')}, {'a': one('finance')},
              {'a': one('finance', 0.60)}, {'a': one('finance', 0.99)})
    # 二级采信线 0.50 → 学生的 0.60 过线，二级就收工
    assert _run(*tables, texts, escalate_at=0.50)[0]['decision'] == 'escalated'
    assert len(_run(*tables, texts, escalate_at=0.50)[0]['trace']) == 2
    # 二级采信线 0.85 → 学生 0.60 不够，继续升到三级
    assert len(_run(*tables, texts, escalate_at=0.85)[0]['trace']) == 3
    # 三级拒识线 0.99 → 老师的 0.99 刚好过线（含等号）
    assert _run(*tables, texts, escalate_at=0.85,
                reject_below=0.99)[0]['decision'] == 'escalated'


def test_自定义级数_加一级不用改函数体():
    """级联结构是数据，加一级只需往元组里加一行。

    这是 common/cascade.py 存在的理由；硬编码三段 if-else 时写不出这条。
    """
    texts = ['a']
    models = {
        'fasttext': Canned('fasttext', {'a': one('sports')}),
        'textcnn':  Canned('textcnn',  {'a': one('finance')}),
        'student':  Canned('student',  {'a': one('finance', 0.30)}),
        'teacher':  Canned('teacher',  {'a': one('finance', 0.30)}),
    }
    stages = (Stage('l1', ('fasttext', 'textcnn'), agree_gate),
              Stage('l2', ('student',), confident_gate(0.85, ESCALATE)),
              Stage('l3', ('teacher',), confident_gate(0.85, REJECT)))
    results = run_cascade(texts, models, stages)
    assert results[0]['decision'] == 'rejected'
    assert [seg['stage'] for seg in results[0]['trace']] == ['l1', 'l2', 'l3']
