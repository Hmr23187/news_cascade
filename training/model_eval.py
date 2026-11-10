"""模型评测与升级判据对比：各模型 Top-N 指标、级联上限、判据对比。

训练集用于训练，验证集调参、选阈值、选判据，测试集只报告一次。

运行：python -m training.model_eval
"""
import hashlib
import pickle
import sys
from pathlib import Path

import numpy as np

from common.console import use_utf8_output
from common.cascade import (DEFAULT_ESCALATE_AT, DEFAULT_REJECT_BELOW,
                            build_stages, run_cascade)
from eval.metrics import error_overlap, label_stats, per_class_f1, topn_curve
from eval.risk_coverage import (capture_rate, hit_mask, oracle_upper_bound,
                                selector_report)
from infer import build
from training import selectors as sel
from training.config import Config
from training.dataset import load_corpus

# ==================== 模型接入 ====================

# 级联槽位 → (ctx 键前缀, Config 中的路径)
# 键前缀必须与 training/selectors.py 的 SELECTORS 一致，否则判据取不到数据。
# 所有槽位指向量化后的 ONNX 产物：线上不装 torch、跑 int8，评测必须测 int8，
# 否则用 torch 版分数定的阈值会静默偏掉。
MODEL_SLOTS = {
    'fasttext': ('ft',  lambda: Config.fasttext_l1),
    # textcnn 同为 ONNX 版：线上不装 torch，三级产物形态一致。
    'textcnn':  ('cnn', lambda: Config.textcnn_onnx),
    'student':  ('stu', lambda: Config.bert_distilled_onnx),
    'teacher':  ('tea', lambda: Config.bert_teacher_onnx),
}

# 级联分级：第一级是 ft + cnn 的分歧（需两个模型的预测），
# 第二级是蒸馏量化后的 RBT3。report_* 以此为默认参数。
TIER1, TIER2 = 'ft_pred', 'stu_pred'

# 预测结果的落盘缓存：指纹不变则复用，任一指纹变化就重算并打印原因。
# 缓存绝不能静默返回旧结果。
_CACHE_DIR = Config.model_dir / 'cache'


def _mtime_of(path: Path):
    """文件/目录的内容修改时间。

    目录取内部最新文件的 mtime：原地覆盖文件不会改变目录自身的 mtime。
    """
    path = Path(path)
    if path.is_file():
        return path.stat().st_mtime
    if path.is_dir():
        stamps = [f.stat().st_mtime for f in path.rglob('*') if f.is_file()]
        return max(stamps) if stamps else None
    return None


def _sha256_of(path: Path) -> str | None:
    """文件内容的 sha256（读不到返回 None）"""
    digest = hashlib.sha256()
    try:
        with open(path, 'rb') as file_obj:
            for chunk in iter(lambda: file_obj.read(1 << 20), b''):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _fingerprint(split_file) -> dict:
    """缓存新鲜度指纹：切分文件内容哈希 + 各模型产物 mtime。

    切分文件每次清洗都会重写，用哈希只认内容；模型产物体量大、
    变更粒度为整文件覆盖，用 mtime 即可。
    """
    split_path = Path(split_file)
    stamp = {f'split:{split_path.name}': _sha256_of(split_path)}
    for slot, (_, path_of) in MODEL_SLOTS.items():
        path = Path(path_of())
        stamp[f'{slot}:{path.name}'] = _mtime_of(path)
    return stamp


def collect_predictions(split_file, use_cache: bool = True) -> dict:
    """在指定数据集上运行所有可用模型，收集预测结果。

    每个模型贡献五个键（前缀取自 MODEL_SLOTS）：
        {prefix}_rows / _pred / _conf / _topk / _labels
    三种格式并存是因为下游消费方式不同。缺失的模型跳过并打印原因，不抛异常。
    """
    cache_file = _CACHE_DIR / f'preds_{Path(split_file).stem}.pkl'
    stamp = _fingerprint(split_file)
    if use_cache and cache_file.exists():
        cached = None
        try:
            with open(cache_file, 'rb') as file_obj:
                cached = pickle.load(file_obj)
        except Exception as exc:
            # 缓存读坏时重算，不中断评测
            print(f'  [缓存] {cache_file.name} 读不出来（{exc}），重算')
        if cached and cached.get('stamp') == stamp:
            print(f'  [缓存] 命中 {cache_file.name}（切分文件和模型产物都没变）')
            return cached['ctx']
        if cached:
            print('  [缓存] 过期，重新推理。变了的：')
            for key, value in stamp.items():
                if cached.get('stamp', {}).get(key) != value:
                    print(f'      {key}')

    corpus = load_corpus(split_file)
    ctx = {
        'y_true': [labels for labels, _ in corpus],
        'corpus': corpus,
    }

    texts = [text for _, text in corpus]
    for slot, (prefix, path_of) in MODEL_SLOTS.items():
        path = Path(path_of())
        if not path.exists():
            print(f'  [跳过] {slot:<8} 产物不存在：{path}')
            continue
        try:
            model = build(slot, path)
            rows = model(texts, top_n=5)          # 原始形式，其余三个从它派生
        except Exception as exc:
            # 环境缺包（无 torch / onnxruntime）时打印原因并跳过该模型。
            print(f'  [跳过] {slot:<8} {type(exc).__name__}：{exc}')
            continue

        preds = [row[0]['label'] if row else '' for row in rows]
        ctx[f'{prefix}_rows'] = rows
        ctx[f'{prefix}_pred'] = preds
        # fastText 仅第 1 名概率有效，其余为 None；空预测（空文本）时取 0.0。
        ctx[f'{prefix}_conf'] = [row[0]['prob'] if row else 0.0 for row in rows]
        ctx[f'{prefix}_topk'] = [[item['label'] for item in row] for row in rows]
        ctx[f'{prefix}_labels'] = model.labels
        ctx[f'{prefix}_path'] = str(path)
        print(f'  [就绪] {slot:<8} {len(preds):,} 条预测')

    if use_cache:
        try:
            _CACHE_DIR.mkdir(parents=True, exist_ok=True)
            with open(cache_file, 'wb') as file_obj:
                pickle.dump({'stamp': stamp, 'ctx': ctx}, file_obj)
            size_mb = cache_file.stat().st_size / 1024 / 1024
            print(f'  [缓存] 已存 {cache_file.name}（{size_mb:.0f} MB）'
                  f'—— 下次改报告格式不用重跑模型')
        except OSError as exc:
            # 缓存写入失败不影响评测
            print(f'  [缓存] 写不进去（{exc}），忽略')
    return ctx


def report_single_models(ctx: dict, split: str = 'test') -> None:
    """各模型的 Top-N 指标"""
    print('\n' + '=' * 74)
    print(f'一、单模型表现（{split} 集）')
    print('=' * 74)

    stats = label_stats(ctx['y_true'])
    print(f'\n  真值分布：{stats["样本数"]:,} 条，'
          f'平均 {stats["平均标签数"]} 个标签/条，'
          f'多标签占 {stats["多标签占比"]:.1%}')
    print(f'  ★ 单标签口径的理论上限：{stats["理论单标签上限"]:.4f}'
          f'（任务定义决定，不是模型问题）')

    # 单标签口径上限 = 平均(1/标签数)，完美模型也只能达到这个值。
    reported = 0
    for slot, (prefix, _) in MODEL_SLOTS.items():
        if f'{prefix}_topk' not in ctx:
            continue
        reported += 1
        metrics = topn_curve(ctx['y_true'], ctx[f'{prefix}_topk'], ns=(1, 3, 5))
        print(f'\n  {slot}   ({Path(ctx[f"{prefix}_path"]).name})')
        print(f'    Top-N 命中      1: {metrics["top1"]:.4f}   '
              f'3: {metrics["top3"]:.4f}   '
              f'5: {metrics["top5"]:.4f}')
        print(f'    全部命中        1: {metrics["top1_all"]:.4f}   '
              f'3: {metrics["top3_all"]:.4f}   '
              f'5: {metrics["top5_all"]:.4f}')

        # 多标签数据集里部分标签近乎强制共存：Top-1 口径下其中一个 F1 必然为 0。
        # 并排报 Top-5 口径才能区分「排第二」和「没学会」。
        labels = ctx[f'{prefix}_labels']
        rows1 = {r['label']: r for r in per_class_f1(
            ctx['y_true'], [[p] for p in ctx[f'{prefix}_pred']], labels)}
        rows5 = {r['label']: r for r in per_class_f1(
            ctx['y_true'], ctx[f'{prefix}_topk'], labels)}

        order = sorted(labels, key=lambda n: (rows1[n]['f1'], -rows1[n]['support']))
        print(f'\n    逐类 F1 —— 最差的 8 个（两种口径并排）：')
        print(f'      {"类别":<26}{"support":>8}{"F1@Top1":>10}{"F1@Top5":>10}')
        for name_ in order[:8]:
            print(f'      {name_:<26}{rows1[name_]["support"]:>8,}'
                  f'{rows1[name_]["f1"]:>10.3f}{rows5[name_]["f1"]:>10.3f}')

        macro1 = sum(r['f1'] for r in rows1.values()) / len(labels)
        macro5 = sum(r['f1'] for r in rows5.values()) / len(labels)
        dead1 = sum(1 for n in labels if rows1[n]['f1'] == 0)
        dead5 = sum(1 for n in labels if rows5[n]['f1'] == 0)
        print(f'      ... 共 {len(labels)} 类')
        print(f'      Macro-F1    Top-1 口径 {macro1:.4f}（{dead1} 个类为 0）'
              f'    Top-5 口径 {macro5:.4f}（{dead5} 个类为 0）')
        print(f'\n      ★ support = 该类在真值里出现的次数。')
        print(f'      ★ 一个类「F1@Top1 = 0 但 F1@Top5 不为 0」，说明模型认得它，')
        print(f'        只是排在某个共现标签后面 —— 这是**标签体系重叠**，不是没学会。')
        print(f'        但要看清楚：这类标签的 F1@Top5 通常也只有 0.2~0.4，')
        print(f'        因为模型会给所有「沾边」的样本都挂上它（召回高、精确低）。')
        print(f'        要按 F1 做决策之前，两列都要看。')

    if not reported:
        print('\n  模型预测还没接入，跳过。')
        print('  接入位置：training/model_eval.py 顶部的 MODEL_SLOTS')


def report_oracle(ctx: dict, tier1: str = TIER1, tier2: str = TIER2) -> dict:
    """级联的理论上限 —— 决定这件事值不值得做"""
    print('\n' + '=' * 74)
    print('二、级联的理论上限')
    print('=' * 74)

    if tier1 not in ctx or tier2 not in ctx:
        print('\n  模型预测还没接入，跳过。（接入位置见 collect_predictions）')
        return {}

    bound = oracle_upper_bound(ctx[tier1], ctx[tier2], ctx['y_true'])
    print(f'\n  第一级准确率        {bound["base"]:.4f}')
    print(f'  完美判据的升级率    {bound["escalate_rate"]:.2%}'
          f'（= 第一级的错误率）')
    print(f'  第二级救回率        {bound["rescue_rate"]:.2%}'
          f'（第一级答错的样本里，第二级能答对多少）')
    print(f'  ──────────────────────────────────')
    print(f'  ★ 理论上限          {bound["oracle"]:.4f}'
          f'（比第一级高 {bound["headroom"]:+.4f}）')

    if bound['headroom'] < 0.005:
        print('\n  → 上限几乎等于第一级本身，说明第二级救不回什么，级联没有价值。')
    else:
        print(f'\n  → 有 {bound["headroom"]:.4f} 的空间。接下来看实际判据能吃到多少。')
    return bound


def report_error_overlap(ctx: dict, pair: tuple = ('ft', 'cnn')) -> None:
    """第一级两个模型的错误重叠 —— 「分歧」判据的前提。

    放在判据对比之前：判据是否成立取决于两个模型的错误是否相关。
    Top-1 与 Top-3 两种口径都报，因为错误集大小与重叠程度不同。
    """
    prefix_a, prefix_b = pair
    key_a, key_b = f'{prefix_a}_topk', f'{prefix_b}_topk'
    if key_a not in ctx or key_b not in ctx:
        print(f'\n  （缺 {prefix_a} 或 {prefix_b} 的预测，跳过错误重叠）')
        return

    print(f'\n  ★ 先看判据的前提：{prefix_a} 与 {prefix_b} 的错误重叠')
    print('  ' + '-' * 88)
    print(f'  {"口径":<8}{"错误数":>10}{"错误数":>10}{"都错":>10}'
          f'{"错其一":>10}{"Jaccard":>10}{"独立时":>10}{"倍数":>8}')
    print(f'  {"":<8}{prefix_a:>10}{prefix_b:>10}')
    print('  ' + '-' * 88)

    for n in (1, 3):
        ov = error_overlap(ctx['y_true'], ctx[key_a], ctx[key_b], n=n)
        jaccard, expected = ov['jaccard'], ov['expected']
        ratio = f'{jaccard / expected:.2f}x' if jaccard and expected else '—'
        print(f'  Top-{n:<5}{ov["err_a"]:>10,}{ov["err_b"]:>10,}'
              f'{ov["both"]:>10,}{ov["union"]:>10,}'
              f'{(f"{jaccard:.4f}" if jaccard is not None else "—"):>10}'
              f'{(f"{expected:.4f}" if expected is not None else "—"):>10}'
              f'{ratio:>8}')

    print('  ' + '-' * 88)
    print('  Jaccard = 都错 / 错其一。判据成立的前提是它**明显小于 1** —— 两个模型')
    print('  错在同一批样本上的话，「答案一致」就退化成「要么都会、要么都不会」。')
    print('  ★ 但**别读成「接近独立」**：最后一列是实测相对「完全独立时会是多少」')
    print('    的倍数，大于 1 就说明错误有共同来源（同一份分词、同一份标签噪声）。')


def report_selectors(ctx: dict, bound: dict, tier2: str = TIER2) -> None:
    """所有升级判据的横向对比 —— 本文件的核心产出"""
    print('\n' + '=' * 74)
    print('三、升级判据对比')
    print('=' * 74)

    if not bound:
        print('\n  需要先算出理论上限，跳过。')
        return

    report_error_overlap(ctx)

    print('\n  ' + '-' * 96)
    print(f'  {"判据":<20}{"升级比例":>10}{"升级准确率":>12}{"错误覆盖率":>12}'
          f'{"最终准确率":>12}{"吃到上限":>10}')
    print('  ' + '-' * 96)

    results = []
    for name, fn in sel.SELECTORS.items():
        try:
            mask = fn(ctx)
        except KeyError as e:
            print(f'  {name:<20}  跳过（缺少 {e}）')
            continue
        r = selector_report(mask, ctx['ft_pred'], ctx[tier2], ctx['y_true'])
        r['name'] = name
        r['capture'] = capture_rate(r['final_acc'], bound)
        results.append(r)
        print(f'  {name:<20}{r["escalate_rate"]:>10.2%}{r["precision"]:>12.2%}'
              f'{r["recall"]:>12.2%}{r["final_acc"]:>12.4f}{r["capture"]:>10.1%}')

    # oracle 那一行作为参照系放在最后
    print(f'  {"oracle（拿不到）":<20}{bound["escalate_rate"]:>10.2%}'
          f'{1.0:>12.2%}{1.0:>12.2%}{bound["oracle"]:>12.4f}{1.0:>10.1%}')
    print('  ' + '-' * 96)
    print('  升级准确率 = 被升级的样本里第一级确实答错的比例（判据挑得准不准）')
    print('  错误覆盖率 = 第一级全部错误里被挑出来的比例（漏没漏）')
    print('  吃到上限   = 该判据吃到了理论上限空间的百分之几 ← 换判据时用这个比较')

    if results:
        best = max(results, key=lambda r: r['capture'])
        print(f'\n  → 当前最好：{best["name"]}，吃到上限 {best["capture"]:.1%}')


# ==================== 四、阈值 ====================

# 判据（用不用分歧）是结构问题，阈值（置信度切在哪）是数值问题，分开调。


class _CannedModel:
    """把已算好的预测包装成模型对象，供 run_cascade 使用。

    复用线上同一个 run_cascade，保证离线评测的升级率、拒识率与线上一致；
    按文本查表，重复文本返回相同预测（模型本身是确定性的）。
    """

    def __init__(self, name: str, texts, rows):
        self.name = name
        self._map = dict(zip(texts, rows))

    def __call__(self, texts, top_n=3):
        return [self._map[text][:top_n] for text in texts]


def _run_and_score(texts: list, models: dict, stages: tuple,
                   y_true: list) -> dict:
    """跑一遍级联，统计出口计数与两个口径的准确率；阈值扫描时反复调用。

    全量口径 = 答对条数 / 全部条数，拒识记为答错；
    若让拒识样本也按预测计分，拒识率越高数字越乐观。
    """
    results = run_cascade(texts, models, stages)
    decisions = [r['decision'] for r in results]
    counts = {name: decisions.count(name) for name in
              ('accept', 'escalated', 'rejected')}

    answered = [r for r, y in zip(results, y_true) if r['decision'] != 'rejected']
    hit = hit_mask([r['labels'][0]['label'] if r['labels'] else '' for r in answered],
                   [y for r, y in zip(results, y_true)
                    if r['decision'] != 'rejected'])

    # 最后一级实际执行的比例是级联的核心成本指标；
    # 以 trace 中出现最后一级为准（被拒识的样本同样消耗了算力）。
    last = stages[-1].name
    ran_last = sum(1 for r in results
                   if any(seg['stage'] == last for seg in r['trace']))

    return {
        'results': results,
        'counts': counts,
        'answered_acc': float(hit.mean()) if len(hit) else 0.0,
        'overall_acc': float(hit.sum() / len(results)) if results else 0.0,
        'last_stage_traffic': ran_last / len(results) if results else 0.0,
    }


def report_thresholds(ctx: dict, escalate_at: float = None,
                      reject_below: float = None) -> dict:
    """扫描每级置信度阈值，并跑一遍完整的三级级联。

    阈值在被升级的样本上扫：全量由易判样本主导，分布不同，读数无意义。
    这里看的是升级率与挽回错误的权衡，不是风险-覆盖率的取舍。

    Args:
        ctx: collect_predictions 返回的预测上下文。
        escalate_at: 第二级采信线；缺省取线上默认值。
        reject_below: 第三级采信线；缺省取线上默认值。

    Returns:
        含 counts / answered_acc / overall_acc / 两个阈值 / teacher_alone /
        reject_sweep / escalate_sweep 的字典。
    """
    import numpy as np

    # 默认值取 common/cascade.py 的唯一定义，保证评测复现线上行为。
    escalate_at = (DEFAULT_ESCALATE_AT if escalate_at is None else escalate_at)
    reject_below = (DEFAULT_REJECT_BELOW if reject_below is None else reject_below)

    print('\n' + '=' * 74)
    print('四、阈值（级联每级的采信线 / 拒识线）')
    print('=' * 74)

    # 第一级升级判据固定为 ft≠cnn，复用 SELECTORS 中的同一函数，避免两处判据分叉。
    esc1 = sel.disagreement_selector(ctx['ft_pred'], ctx['cnn_pred'])
    tier1_hit = hit_mask(ctx['ft_pred'], ctx['y_true'])

    print(f'\n  第一级（fasttext + textcnn）')
    print(f'    采信 {1 - esc1.mean():.2%}（两个模型答案一致）'
          f'   升级 {esc1.mean():.2%}')
    agree_acc = float(tier1_hit[~esc1].mean())
    print(f'    一致子集上第一级的准确率 {agree_acc:.4f}'
          f'（全量只有 {tier1_hit.mean():.4f}）')
    print(f'    ★ 这个差就是分歧判据的全部价值来源：一致的样本确实更可信。')

    # ---------- l2：在被升级的样本上扫 student 的采信线 ----------
    texts = [text for _, text in ctx['corpus']]
    idx2 = np.flatnonzero(esc1)
    hit2 = hit_mask(ctx['stu_pred'], ctx['y_true'])

    print(f'\n  第二级（student / RBT3 蒸馏 + int8 量化）'
          f'—— 在 {len(idx2):,} 条被升级的样本上扫')
    print(f'    {"采信线":>8}{"本级采信":>10}{"采信子集准确率":>16}'
          f'{"放行到三级":>12}')
    print('    ' + '-' * 48)
    for t in np.arange(0.50, 1.00, 0.05):
        keep = np.array([c >= t for c in ctx['stu_conf']])[idx2]
        if not keep.any():
            continue
        print(f'    {t:>8.2f}{keep.mean():>10.2%}'
              f'{hit2[idx2][keep].mean():>16.4f}{1 - keep.mean():>12.2%}')

    # ---------- 端到端：跑线上那条级联 ----------
    print(f'\n  端到端（跑的是 common/cascade.py 里那个 run_cascade，'
          f'和服务同一个函数）')
    print(f'    参数：escalate_at={escalate_at}  reject_below={reject_below}')

    # 必须喂 _rows（[{'label','prob'}]）：run_cascade 的 agree_gate 要读 row[0]['label']。
    models = {
        'fasttext': _CannedModel('fasttext', texts, ctx['ft_rows']),
        'textcnn':  _CannedModel('textcnn',  texts, ctx['cnn_rows']),
        'student':  _CannedModel('student',  texts, ctx['stu_rows']),
        'teacher':  _CannedModel('teacher',  texts, ctx['tea_rows']),
    }
    score = _run_and_score(texts, models,
                           build_stages(escalate_at, reject_below), ctx['y_true'])
    counts, total = score['counts'], len(score['results'])
    print(f'\n    {"出口":<12}{"条数":>10}{"占比":>10}')
    for name, label in (('accept', '第一级采信'), ('escalated', '升级后采信'),
                        ('rejected', '拒识转人工')):
        print(f'    {label:<12}{counts[name]:>10,}{counts[name] / total:>10.2%}')

    print(f'\n    系统准确率（**答出来的那些**里判对的比例）'
          f'{score["answered_acc"]:.4f}')
    print(f'    全量口径（拒识算答错）              {score["overall_acc"]:.4f}')
    print(f'    ──────────────────────────────────')
    print(f'    对比：第一级全量 {tier1_hit.mean():.4f}   '
          f'老师单模型 {hit_mask(ctx["tea_pred"], ctx["y_true"]).mean():.4f}   '
          f'理论上限 {oracle_upper_bound(ctx[TIER1], ctx[TIER2], ctx["y_true"])["oracle"]:.4f}')
    print('''
    ★ 「系统准确率」分母是答出来的那些，拒识的不算 —— 拒识的代价体现在
      「拒识转人工」那一行的占比上。两个数要一起看：
      拒识线定得越高，系统准确率越好看，但转人工的流量也越大。
    ★ 全量口径（拒识算答错）是**保守**的口径，对外汇报建议用它，
      因为它不靠「拒识的都不算」来美化。''')

    # ---------- 拒识线：l3 拿不准时硬答还是转人工 ----------
    # 固定 escalate_at 只动 reject_below：l3 是最后一级，不影响 l2 裁决，
    # 因此是单变量扫描。「三级拍板那批」的准确率反映拒识线买到的质量。
    print(f'\n  拒识线扫描（l2 采信线固定 {escalate_at:.2f}，只动 l3 的拒识线）')
    print(f'    {"拒识线":>8}{"拒识率":>10}{"系统准确率":>12}{"全量口径":>12}'
          f'{"三级拍板那批":>16}{"那批的准确率":>14}')
    print('    ' + '-' * 72)

    reject_rows = []
    for t3 in np.arange(0.20, 0.85, 0.05):
        stages = build_stages(escalate_at, t3)
        sweep = _run_and_score(texts, models, stages, ctx['y_true'])
        l3_name = stages[-1].models[0]
        decided = [(r, y) for r, y in zip(sweep['results'], ctx['y_true'])
                   if r['source'] == l3_name and r['decision'] != 'rejected']
        l3_hit = hit_mask([r['labels'][0]['label'] if r['labels'] else ''
                           for r, _ in decided], [y for _, y in decided])
        reject_rows.append({
            'threshold': float(t3),
            'reject_rate': sweep['counts']['rejected'] / total,
            'answered_acc': sweep['answered_acc'],
            'overall_acc': sweep['overall_acc'],
            'l3_acc': float(l3_hit.mean()) if len(l3_hit) else 0.0,
        })
        mark = '  ← 当前' if abs(t3 - reject_below) < 0.001 else ''
        print(f'    {t3:>8.2f}{sweep["counts"]["rejected"] / total:>10.2%}'
              f'{sweep["answered_acc"]:>12.4f}{sweep["overall_acc"]:>12.4f}'
              f'{len(decided):>16,}'
              f'{l3_hit.mean() if len(l3_hit) else 0.0:>14.4f}{mark}')

    print('''
    ★ 拒识率是**全量口径**的分母上的比例，不是「走到三级那批」里的比例。
    ★ 「三级拍板那批」= 走到第三级并且被它收下的样本（拒识的不算）。
      这批的准确率就是拒识线买到的那个东西：线往上抬，这批越干净，
      代价是抬出去的那些全部转人工。
    ★ ★ 注意两个口径的方向是**反的**：拒识线往上抬，系统准确率涨，
      全量口径**跌**。这不是矛盾，是因为全量口径把拒识当成答错 ——
      而拒识的样本本来还能蒙对三成多（看「那批的准确率」那一列）。
      所以「对外汇报用保守口径」和「拒识线抬高一点更好看」不能同时成立：
      抬线是在**用人工换自动准确率**，不是白赚。
      到底切哪，取决于「一个错误自动答案」比「一次人工复核」贵多少倍 ——
      见 docs/阈值依据.md 里那张代价表。''')

    # ---------- l2 采信线：第二级自己拍板还是交给第三级 ----------
    # 「教师流量」是级联的核心成本指标：线越高，第二级越少拍板，第三级跑得越多。
    # 读表看「用多少教师流量换多少准确率」；低于老师全量的点没有意义。
    print(f'\n  采信线扫描（l3 拒识线固定 {reject_below:.2f}）')
    print(f'    {"escalate_at":>12}{"系统准确率":>12}{"全量口径":>11}'
          f'{"拒识率":>9}{"教师流量":>10}')
    print('    ' + '-' * 56)

    tea_alone = hit_mask(ctx['tea_pred'], ctx['y_true']).mean()
    escalate_rows = []
    for ea in np.arange(0.50, 1.00, 0.05):
        sweep = _run_and_score(texts, models,
                               build_stages(ea, reject_below), ctx['y_true'])
        escalate_rows.append({
            'threshold': float(ea),
            'answered_acc': sweep['answered_acc'],
            'overall_acc': sweep['overall_acc'],
            'reject_rate': sweep['counts']['rejected'] / total,
            'last_stage_traffic': sweep['last_stage_traffic'],
        })
        mark = '  ← 当前' if abs(ea - escalate_at) < 0.001 else ''
        if sweep['answered_acc'] < tea_alone:
            mark = mark or '  ← 不如老师全量'
        print(f'    {ea:>12.2f}{sweep["answered_acc"]:>12.4f}'
              f'{sweep["overall_acc"]:>11.4f}'
              f'{sweep["counts"]["rejected"] / total:>9.2%}'
              f'{sweep["last_stage_traffic"]:>10.2%}{mark}')

    print(f'''
    ★ 参照：老师单模型（全量跑第三级、不打级联）{tea_alone:.4f}，
      教师流量 100%。级联的意义就是在**不低于这条线**的前提下把流量压下来。
    ★ 教师流量 = trace 里真的出现了第三级的比例。走到第三级又被拒识的
      也算 —— 模型跑了，算力就花了，不能只数它采纳的那些。''')

    return {'counts': counts, 'answered_acc': score['answered_acc'],
            'overall_acc': score['overall_acc'],
            'escalate_at': escalate_at, 'reject_below': reject_below,
            'teacher_alone': float(tea_alone),
            'reject_sweep': reject_rows, 'escalate_sweep': escalate_rows}


def report_curves(thresholds: dict) -> None:
    """把两个阈值的扫描画成图（docs/figures/）。

    曲线上标出选中的阈值点，让「阈值为什么落在这里」可追溯。
    左右两幅口径不同：左为拒识线的覆盖率-风险，右为采信线的教师流量-准确率。
    """
    from matplotlib.ticker import FuncFormatter
    # 色值统一从 plot_style 取，避免同文档内配色不一致。
    from training.plot_style import (ACCENT, BLUE_MAIN, INK, MUTED, SURFACE,
                                     save, setup, style_axis)

    # pyplot 须在 plot_style 之后导入：绘图后端在后者中设置。
    import matplotlib.pyplot as plt

    setup()
    reject = thresholds['reject_sweep']
    escalate = thresholds['escalate_sweep']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # ---------- 左：拒识线（风险-覆盖率） ----------
    cov = [1 - r['reject_rate'] for r in reject]
    risk = [1 - r['answered_acc'] for r in reject]
    ax1.plot(cov, risk, color=BLUE_MAIN, linewidth=2, zorder=3)
    ax1.scatter(cov, risk, s=18, color=BLUE_MAIN, zorder=4,
                edgecolor=SURFACE, linewidth=0.8)

    now = thresholds['reject_below']
    pick = min(reject, key=lambda r: abs(r['threshold'] - now))
    ax1.scatter([1 - pick['reject_rate']], [1 - pick['answered_acc']],
                s=110, facecolor=ACCENT, edgecolor=SURFACE, linewidth=1.6,
                zorder=6)
    ax1.annotate(f'拒识线 {now:.2f}\n覆盖 {1 - pick["reject_rate"]:.1%}'
                 f' · 风险 {1 - pick["answered_acc"]:.1%}',
                 xy=(1 - pick['reject_rate'], 1 - pick['answered_acc']),
                 xytext=(-14, 22), textcoords='offset points',
                 fontsize=9, color=ACCENT, ha='right',
                 arrowprops=dict(arrowstyle='-', color=ACCENT, linewidth=1))

    # 老师全量参照线：低于它级联没有意义
    ax1.axhline(1 - thresholds['teacher_alone'], color=MUTED, linestyle='--',
                linewidth=1.2, zorder=1)
    ax1.annotate(f'老师单模型全量 {1 - thresholds["teacher_alone"]:.3f}',
                 xy=(0.02, 1 - thresholds['teacher_alone']),
                 xycoords=('axes fraction', 'data'),
                 xytext=(0, 5), textcoords='offset points',
                 fontsize=8.5, color=MUTED)

    ax1.set_xlabel('覆盖率（自动答出来的比例）')
    ax1.set_ylabel('风险（答出来的里面判错的）')
    ax1.set_title('拒识线：拿覆盖率换风险', fontsize=11, color=INK,
                  pad=10, loc='left')
    # 横轴保持自然方向；纵轴用一位小数，否则相邻刻度会被舍入成同一百分比。
    ax1.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.0%}'))
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.1%}'))
    style_axis(ax1)

    # ---------- 右：采信线（成本-准确率） ----------
    traffic = [r['last_stage_traffic'] for r in escalate]
    acc = [r['answered_acc'] for r in escalate]
    ax2.plot(traffic, acc, color=BLUE_MAIN, linewidth=2, zorder=3)
    ax2.scatter(traffic, acc, s=18, color=BLUE_MAIN, zorder=4,
                edgecolor=SURFACE, linewidth=0.8)

    now = thresholds['escalate_at']
    pick = min(escalate, key=lambda r: abs(r['threshold'] - now))
    ax2.scatter([pick['last_stage_traffic']], [pick['answered_acc']],
                s=110, facecolor=ACCENT, edgecolor=SURFACE, linewidth=1.6,
                zorder=6)
    # 标注放右下方，避开近乎竖直的曲线和左侧纵轴标题。
    ax2.annotate(f'采信线 {now:.2f}\n教师流量 {pick["last_stage_traffic"]:.1%}'
                 f' · 准确率 {pick["answered_acc"]:.4f}',
                 xy=(pick['last_stage_traffic'], pick['answered_acc']),
                 xytext=(18, -30), textcoords='offset points',
                 fontsize=9, color=ACCENT, ha='left',
                 arrowprops=dict(arrowstyle='-', color=ACCENT, linewidth=1))

    # 老师全量：横轴 100% 处的点，级联要超过它。
    ax2.axhline(thresholds['teacher_alone'], color=MUTED, linestyle='--',
                linewidth=1.2, zorder=1)
    ax2.scatter([1.0], [thresholds['teacher_alone']], s=60,
                marker='D', color=MUTED, zorder=5)
    ax2.annotate(f'老师全量 {thresholds["teacher_alone"]:.4f}（流量 100%）',
                 xy=(1.0, thresholds['teacher_alone']),
                 xytext=(-6, 8), textcoords='offset points',
                 fontsize=8.5, color=MUTED, ha='right')

    ax2.set_xlabel('教师流量（第三级真的跑了的比例）')
    ax2.set_ylabel('系统准确率（答出来的那些）')
    ax2.set_title('采信线：拿教师算力换准确率', fontsize=11, color=INK,
                  pad=10, loc='left')
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.0%}'))
    # 下界留到老师全量以下一点，否则「不如老师全量」那半截看不见
    ax2.set_ylim(min(min(acc), thresholds['teacher_alone']) - 0.002, None)
    style_axis(ax2)

    save(fig, '06_级联阈值曲线.png')


def main():
    use_utf8_output()

    split = 'test'
    for item in sys.argv[1:]:
        key, sep, value = item.partition('=')
        if key == 'split' and sep:
            split = value
        else:
            raise SystemExit('用法：python -m training.model_eval [split=test|valid]')

    split_file = {'test': Config.l1_test_file,
                  'valid': Config.l1_valid_file}.get(split)
    if split_file is None:
        raise SystemExit(f'split 只能是 test 或 valid，收到 {split!r}')

    print('=' * 74)
    print(f'模型评测与升级判据对比（{split} 集）')
    print('=' * 74)

    if not split_file.exists():
        raise SystemExit(
            f'{split} 集不存在：{split_file}\n'
            f'先跑 python -m training.data_clean 生成切分文件。'
        )

    if split == 'valid':
        print('\n  ★ 这是**诊断**，不是最终结论。')
        print('    训练中途看模型状态用验证集；测试集只在最后用一次 ——')
        print('    在测试集上反复试不同方案，它就不再是测试集了。')

    ctx = collect_predictions(split_file)
    report_single_models(ctx, split)
    bound = report_oracle(ctx)
    report_selectors(ctx, bound)
    thresholds = report_thresholds(ctx)
    report_curves(thresholds)


if __name__ == '__main__':
    main()
