"""导出二级类输出头的统计 JSON，供前端画图。

只统计「在 L1_valid 且不在 L2_train」的行：两级数据独立切分，L2 见过的样本
会背答案、推高一致率。meta.clean_n 即统计适用范围。

用法：
    python scripts/export_l2_consistency.py [--check]
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from app.config import BaseConfig
from common.console import use_utf8_output
from common.preprocess import clean_text_for_bert
from common.taxonomy import Taxonomy
from eval.risk_coverage import hit_mask
from infer.base import build, read_label_list
from training.config import Config
from training.model_eval import collect_predictions

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'front' / 'src' / 'data' / 'l2.json'

# 三个分组与 is_consistent 的三档返回值一一对应；unknown 需单独一档，
# 混入 conflict 会把「判不了」当成「矛盾」，令矛盾率虚高。
GROUPS = [
    ('agree',    '一致',   True),
    ('conflict', '矛盾',   False),
    ('unknown',  '判不了', None),
]


def read_texts(path: Path) -> set:
    """把 `标签\\t文本` 数据集里的文本读成集合（用于排重）

    必须过 clean_text_for_bert：缓存 corpus 做过 NFKC 归一化，用原文
    比较会落在不同键空间，大量脏样本漏检。
    """
    out = set()
    with open(path, encoding='utf-8') as file_obj:
        for line in file_obj:
            if '\t' not in line:
                continue
            text = clean_text_for_bert(line.split('\t', 1)[1].strip())
            if text:
                out.add(text)
    return out


def main() -> int:
    use_utf8_output()
    check_only = '--check' in sys.argv[1:]

    print('读一级类的预测缓存…')
    ctx = collect_predictions(Config.l1_valid_file)
    all_texts = [t for _, t in ctx['corpus']]
    all_y = ctx['y_true']
    all_l1 = ctx['ft_pred']          # fastText 在一级类上的 Top-1
    print(f'  L1 验证集 {len(all_texts):,} 条')

    print('排除 L2 训练时见过的行（见文件头『为什么必须过滤』）…')
    seen = read_texts(Config.l2_train_file)
    keep = np.array([t not in seen for t in all_texts])
    n, dropped = int(keep.sum()), int((~keep).sum())
    print(f'  排除 {dropped:,} 条（{dropped / len(all_texts):.1%}），'
          f'留下 {n:,} 条')
    if n < 1000:
        print('\n  ⚠️ 剩下的样本太少，统计没有意义。'
              '先确认 data/raw/L2_train.txt 在不在。')
        return 1

    texts = [t for t, k in zip(all_texts, keep) if k]
    y_true = [t for t, k in zip(all_y, keep) if k]
    ft_l1 = [t for t, k in zip(all_l1, keep) if k]

    print('跑二级类 fastText（和线上同一个外壳、同一份标签清单）…')
    # 走 infer.build 而不是直接调 fasttext：不给 labels_file 会静默退回
    # L1 的 73 个类名。路径取 BaseConfig.FASTTEXT_L2，与线上加载的文件一致。
    l2 = build('fasttext_l2', BaseConfig.FASTTEXT_L2,
               labels_file=BaseConfig.L2_LABELS)
    l2_top1, _, _ = l2.top1(texts, top_n=1)

    print('算层级一致性…')
    # 传 valid_l1：否则「二级类挂在不属于一级类的父节点下」会被判成矛盾
    # 而非判不了，令矛盾率虚高。
    tax = Taxonomy.load(Config.hierarchy_file,
                        valid_l1=read_label_list(Config.l1_class_file))

    verdicts = np.array([
        {True: 'agree', False: 'conflict', None: 'unknown'}[tax.is_consistent(a, b)]
        for a, b in zip(ft_l1, l2_top1)
    ], dtype=object)

    # L1 的 Top-1 命中，逐条算一次，后面按组切片
    l1_hit = np.array(hit_mask(list(ft_l1), y_true))

    # 把二级类的父类当成 73 类分类器打分，是拿 L1 真值衡量 L2 的唯一口径，
    # 用于回答「这个并行头是否值得」。
    l2_parent = np.array([tax.parent_of(x) or '' for x in l2_top1])
    l2_as_l1_hit = np.array(hit_mask(list(l2_parent), y_true))

    groups = []
    for key, zh, _ in GROUPS:
        mask = verdicts == key
        cnt = int(mask.sum())
        groups.append({
            'key': key, 'zh': zh, 'n': cnt,
            'share': round(cnt / n, 4) if n else 0.0,
            # 判不了 / 无样本 → None 而非 0.0：0.0 是测量结果，None 是未测出。
            'l1_acc': round(float(l1_hit[mask].mean()), 4) if cnt else None,
            # 与 l1_acc 并排看，判断矛盾来自 L1 还是 L2
            'l2_parent_acc': round(float(l2_as_l1_hit[mask].mean()), 4) if cnt else None,
        })

    judged = int((verdicts != 'unknown').sum())
    payload = {
        'meta': {
            'split': 'valid',
            # 两个 n 都带出：clean_n 用于画图，source_n 说明筛选规模。
            'source_n': len(all_texts),
            'clean_n': n,
            'excluded_n': dropped,
            'excluded_reason': '这些行在 L2 的训练集里（两级各自独立切分所致）',
            'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'generator': 'scripts/export_l2_consistency.py',
            'l1_model': 'fastText（一级类，73 类）',
            'l2_model': 'fastText（二级类 ova，313 类）',
            'note': ('本文件由脚本生成，不要手改。重跑：'
                     'python scripts/export_l2_consistency.py'),
        },
        'groups': groups,
        'summary': {
            # 一致率只在判得出来的样本里计算
            'consistency_rate': (
                round(sum(1 for v in verdicts if v == 'agree') / judged, 4)
                if judged else None),
            'judged': judged,
            'l1_acc_overall': round(float(l1_hit.mean()), 4),
            'l2_parent_acc_overall': round(float(l2_as_l1_hit.mean()), 4),
        },
    }

    # ---------- 自检 ----------
    problems = []
    if sum(g['n'] for g in groups) != n:
        problems.append(f'三组加起来 {sum(g["n"] for g in groups):,} 条，总数 {n:,} 条')
    if groups[0]['n'] + groups[1]['n'] != judged:
        problems.append(f'一致 {groups[0]["n"]:,} + 矛盾 {groups[1]["n"]:,} '
                        f'≠ 判得出来 {judged:,}')
    # 矛盾组 L1 准确率须明显低于一致组（差距 ≥ 10 个点），
    # 否则该标志没有信息量，图上的主张需重写。
    if groups[1]['n'] and groups[0]['n']:
        gap = groups[0]['l1_acc'] - groups[1]['l1_acc']
        if gap < 0.10:
            problems.append(
                f'一致组 L1 准确率 {groups[0]["l1_acc"]:.4f} 与矛盾组 '
                f'{groups[1]["l1_acc"]:.4f} 只差 {gap:.4f} —— '
                f'这个标志不足以当风险信号，图上的主张要重写')

    print()
    for g in groups:
        acc = f'{g["l1_acc"]:.4f}' if g['l1_acc'] is not None else '—'
        pacc = (f'{g["l2_parent_acc"]:.4f}' if g['l2_parent_acc'] is not None else '—')
        print(f'  {g["zh"]:<4} {g["n"]:>7,} 条 ({g["share"]:>6.1%})   '
              f'L1 准确率 {acc}   L2 父类准确率 {pacc}')
    s = payload['summary']
    print(f'\n  一致率（只算判得出来的 {s["judged"]:,} 条）：{s["consistency_rate"]:.4f}')
    print(f'  L1 整体准确率 {s["l1_acc_overall"]:.4f}'
          f'   L2 父类整体准确率 {s["l2_parent_acc_overall"]:.4f}')
    print(f'  （以上全部只在 L2 没见过的 {n:,} 条上算）')

    if problems:
        print('\n  ⚠️ 自检没过：')
        for line in problems:
            print(f'      {line}')
        return 1
    print('\n  ✅ 自检通过')

    if check_only:
        print('  --check：没有写文件。')
        return 0

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                   encoding='utf-8')
    print(f'\n  写出 {OUT.relative_to(ROOT)}  ({OUT.stat().st_size / 1024:.1f} KB)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
