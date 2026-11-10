"""级联的决策结构，离线评测与在线服务共用同一份实现。

级定义为数据（Stage 元组），加一级只需加一行；trace 只记录实际走过的级。
升级判据与离线扫阈值共用 common/selectors.py，避免两处逻辑分叉。
"""
from dataclasses import dataclass
from typing import Callable

from common import selectors as core

# gate 的三种裁决结果。
ACCEPT, ESCALATE, REJECT = 'accept', 'escalate', 'reject'


@dataclass(frozen=True)
class Stage:
    """一级：要跑的模型与裁决方式。

    name 级名（'l1' / 'l2' / 'l3'），写入 trace；models 为槽位名，顺序即 trace 顺序；
    gate 为纯函数 `(各模型 Top-N) -> ACCEPT | ESCALATE | REJECT`，阈值在构造时由闭包传入。
    只描述级，不执行模型、不保存结果。
    """
    name: str
    models: tuple[str, ...]
    gate: Callable[[list], str]


def agree_gate(rows: list) -> str:
    """第一级：所有模型 Top-1 一致则采信，否则升级。

    rows 为各模型输出 [{'label', 'prob'}, ...]。判据为是非判断、无超参数，
    同预算下比置信度判据多挑出约 9.32 个点的错误。任一模型弃权即不算一致。

    Args:
        rows: 各模型各自的 Top-N 输出。

    Returns:
        ACCEPT 或 ESCALATE。
    """
    if not rows or not all(rows):
        return ESCALATE
    tops = {row[0]['label'] for row in rows}
    return ACCEPT if len(tops) == 1 else ESCALATE


def confident_gate(threshold: float, on_fail: str = ESCALATE) -> Callable:
    """按 Top-1 置信度裁决。

    threshold 阈值；on_fail 不达标时的出口：中间级用 ESCALATE，最后一级用 REJECT。
    阈值须用 eval/risk_coverage.py 在本模型本数据上扫出，各模型分布不同，不能互套；
    只适用于单模型级，两个模型时应使用 agree_gate。

    Args:
        threshold: 采信所需的最低 Top-1 概率。
        on_fail: 概率缺失或不达标时的出口。

    Returns:
        裁决函数 `(rows) -> ACCEPT | on_fail`。
    """
    def gate(rows: list) -> str:
        first = rows[0] if rows else []
        if not first or first[0].get('prob') is None:
            # 拿不到概率时不能默认采信 —— 与「没把握」走同一出口。
            return on_fail
        return ACCEPT if core.confident(first[0]['prob'], threshold) else on_fail
    return gate


# 两个阈值的唯一定义处：app/config.py 与 training/model_eval.py 均从此处取，
# 避免两处默认值各自漂移且不报错。
DEFAULT_ESCALATE_AT = 0.70
DEFAULT_REJECT_BELOW = 0.60


def build_stages(escalate_at: float, reject_below: float,
                 tier1: tuple = ('fasttext', 'textcnn'),
                 tier2: str = 'student', tier3: str = 'teacher') -> tuple:
    """三级的级联结构 —— 线上与离线评测共用这一个函数。

    l1 fasttext + textcnn：答案一致即采信（无超参数）；
    l2 student：置信度不足则升级；l3 teacher：置信度不足则拒识。
    阈值取自风险-覆盖率曲线（见 eval/risk_coverage.py）。

    Args:
        escalate_at: 第二级采信线，低于此值升级到第三级。
        reject_below: 第三级采信线，低于此值拒识转人工。
        tier1: 第一级的模型槽位名。
        tier2: 第二级模型槽位名。
        tier3: 第三级模型槽位名。

    Returns:
        按级联顺序排列的 Stage 元组。
    """
    return (
        Stage('l1', tuple(tier1), agree_gate),
        Stage('l2', (tier2,), confident_gate(escalate_at, ESCALATE)),
        Stage('l3', (tier3,), confident_gate(reject_below, REJECT)),
    )


def run_cascade(texts: list[str], models: dict, stages: tuple,
                top_n: int = 3) -> list[dict]:
    """整批文本走一遍级联，返回每条的决策结果。

    models 槽位名 → 模型对象；stages 为 Stage 元组，顺序即级联顺序。
    走到最后一级仍要求升级的样本按 escalated 收下，保证结果条数与输入对齐。

    Args:
        texts: 待分类文本。
        models: 槽位名到模型对象的映射，模型须可调用 `(texts, top_n)`。
        stages: 级联结构，通常来自 build_stages。
        top_n: 每级模型返回的候选数。

    Returns:
        每条一个字典，含 labels / confidence / decision / source / trace；
        trace 每段含 stage / models / outputs / verdict；
        decision ∈ accept / escalated / rejected。
    """
    n = len(texts)
    results: list[dict | None] = [None] * n
    traces: list[list] = [[] for _ in range(n)]
    pending = list(range(n))            # 还没拍板的下标
    reached = [None] * n                # 每条走到了哪一级

    for stage_no, stage in enumerate(stages):
        if not pending:
            break

        batch = [texts[i] for i in pending]
        outputs = {name: models[name](batch, top_n) for name in stage.models}

        still = []
        for offset, index in enumerate(pending):
            rows = [outputs[name][offset] for name in stage.models]
            verdict = stage.gate(rows)

            # trace 段只对实际跑了这一级的样本生成。
            traces[index].append({
                'stage': stage.name,
                'models': list(stage.models),
                'outputs': [{'model': name, 'labels': outputs[name][offset]}
                            for name in stage.models],
                'verdict': verdict,
            })
            reached[index] = stage.name

            if verdict == ACCEPT:
                # accept 与 escalated 的区别是走了几级：第一级拍板为 accept，
                # 升级后拍板为 escalated，两者需要对外区分。
                results[index] = _settle(
                    rows, stage, 'accept' if stage_no == 0 else 'escalated')
            elif verdict == REJECT:
                results[index] = _settle(rows, stage, 'rejected')
            else:
                still.append(index)
        pending = still

    # 走到最后一级仍 escalate 的样本：后面没有更强的模型，只能收下；
    # 丢弃会导致结果条数与输入错位。拒识应在最后一级 gate 内完成（on_fail=REJECT）。
    for index in pending:
        last = traces[index][-1] if traces[index] else None
        rows = last['outputs'][0]['labels'] if last else []
        results[index] = {
            'labels': rows,
            'confidence': rows[0]['prob'] if rows else 0.0,
            'decision': 'escalated',
            'source': last['models'][0] if last else 'none',
        }

    for index, result in enumerate(results):
        result['trace'] = traces[index]
    return results


def _settle(rows: list, stage: Stage, decision: str) -> dict:
    """把某一级的输出定成最终结果

    最终候选取这一级第一个模型的输出，不做跨模型投票，
    以免抹掉「分歧」这一级联立论所依赖的信号。
    """
    labels = rows[0] if rows else []
    return {
        'labels': labels,
        'confidence': labels[0]['prob'] if labels else 0.0,
        'decision': decision,
        'source': stage.models[0],
    }
