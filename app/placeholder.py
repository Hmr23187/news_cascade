"""占位结果，不是模型输出。

模型训练完成前用于跑通前后端接口，按比例模拟四种决策出口。
每条结果带 source='placeholder' 与 message 字段以便识别；
占位模式关闭后本模块可直接删除。
"""
# (bucket 上界, 第一级是否一致, 停在哪一级)，比例对照级联的预期效果。
_PLAN = (
    (55,  True,  'l1'),
    (80,  False, 'l2'),
    (94,  False, 'l3'),
    (100, False, 'reject'),
)


def plan(text: str, labels: list[str], top_n: int,
         escalate_at: float, reject_below: float) -> dict:
    """构造一条占位结果。

    labels 为类别清单，行号即类别编号。

    Args:
        text: 输入文本，决定占位场景；同一文本结果固定。
        labels: 类别清单。
        top_n: 返回的候选数。
        escalate_at: 第二级采信线，用于生成与阈值一致的 trace。
        reject_below: 第三级采信线。

    Returns:
        与真实级联同构的结果字典。
    """
    if not labels:
        labels = ['news_others']

    # 用文本内容定场景：同一输入永远得到同一结果，演示结论不会变化。
    seed = sum(ord(c) for c in str(text))
    bucket = seed % 100
    _, agree, stop = next(p for p in _PLAN if bucket < p[0])

    def pick(offset: int) -> str:
        return labels[(seed * 7 + offset * 13) % len(labels)]

    def conf(offset: int, sure: bool = False) -> float:
        """构造与该级结论一致的置信度。

        三档区间对应刻度轴：拒识路径 [0.12, 0.35]、采信 [0.86, 0.96]、
        升级区 [0.58, 0.84]。置信度与 verdict 不一致时，前端刻度轴会
        出现「判了采信却落在升级区」的矛盾展示。
        """
        if stop == 'reject':
            return round(0.12 + ((seed + offset * 29) % 24) / 100, 4)
        if sure:
            return round(0.86 + ((seed + offset * 29) % 11) / 100, 4)
        return round(0.58 + ((seed + offset * 29) % 27) / 100, 4)

    def top(label: str, confidence: float) -> list:
        """某个模型自己的 Top-N 输出，不做跨模型合并。"""
        out, seen = [{'label': label, 'prob': confidence}], {label}
        for i in range(1, top_n):
            nxt = labels[(seed + i * 17 + len(label)) % len(labels)]
            if nxt in seen:
                continue
            seen.add(nxt)
            out.append({'label': nxt, 'prob': round(confidence * (0.78 ** i), 4)})
        return out

    # 第一级采信要求答案一致且都够得着采信线，故两个模型都取 sure。
    # 分歧样本让其中一个仍有把握，以体现分歧判据的价值。
    ft_label, ft_conf = pick(0), conf(0, sure=agree or seed % 2 == 0)
    cnn_label, cnn_conf = pick(1), conf(1, sure=agree or seed % 3 == 0)
    # 一致/分歧必须在标签本身上成立：采信路径的前提是两个模型给出同一答案，
    # 否则界面会出现「结论一致但两个模型各报一类」的矛盾。
    if agree:
        cnn_label = ft_label
    elif cnn_label == ft_label:
        cnn_label = labels[(labels.index(ft_label) + 1) % len(labels)]

    trace = [{
        'stage': 'l1',
        'models': ['fasttext', 'textcnn'],
        'outputs': [
            {'model': 'fasttext', 'labels': top(ft_label, ft_conf)},
            {'model': 'textcnn', 'labels': top(cnn_label, cnn_conf)},
        ],
        'verdict': 'accept' if agree else 'escalate',
    }]

    # trace 只记实际走过的级。规则：拍板的级取 sure，路过的级留在升级区；
    # 第三级是最后一张牌，没到线也只能采信，置信度落在升级区内。
    l2_label, l2_conf = pick(2), conf(2, sure=(stop == 'l2'))
    l3_label, l3_conf = pick(3), conf(3)

    if stop != 'l1':
        trace.append({
            'stage': 'l2',
            'models': ['student'],
            'outputs': [{'model': 'student', 'labels': top(l2_label, l2_conf)}],
            'verdict': 'accept' if stop == 'l2' else 'escalate',
        })
    if stop in ('l3', 'reject'):
        trace.append({
            'stage': 'l3',
            'models': ['teacher'],
            'outputs': [{'model': 'teacher', 'labels': top(l3_label, l3_conf)}],
            'verdict': 'accept' if stop == 'l3' else 'escalate',
        })
    if stop == 'reject':
        trace.append({'stage': 'reject', 'models': [], 'outputs': [],
                      'verdict': 'reject'})

    # 最终候选 = 最后一段跑过模型的输出；拒识时退回上一级
    last = trace[-1] if trace[-1]['outputs'] else trace[-2]
    final_labels = last['outputs'][0]['labels']

    decision = {'l1': 'accept', 'l2': 'escalated',
                'l3': 'escalated', 'reject': 'rejected'}[stop]
    trigger = {
        'l1': 'l1.agree',
        'l2': 'l1.disagree',
        'l3': 'l2.uncertain',
        'reject': 'exhausted',
    }[stop]

    return {
        'text': text,
        'labels': final_labels,
        'confidence': final_labels[0]['prob'],
        'decision': decision,
        # source 固定为 'placeholder'：source 表示结论归属，占位数据不属于
        # 任何真实模型；填模型名会让假数据被计入该模型的统计。
        'source': 'placeholder',
        # 固定 None：占位模式只产出一级标签，没有二级类预测可比，
        # 编造 True/False 会把假判断渲染成结论。前端显示「无层级信息」。
        'consistent': None,
        # 占位模式不产二级类；字段保留以保证两种模式的响应形状一致。
        'sub_labels': None,
        'trace': trace,
        'rule': {
            'escalate_at': escalate_at,
            'reject_below': reject_below,
            'trigger': trigger,
        },
        'message': '占位结果，模型尚未接入。'
                   '把 app/config.py 的 USE_PLACEHOLDER 改为 False 即可切换。',
    }
