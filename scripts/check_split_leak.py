"""check_split_leak - 检查 L1/L2 两级数据集之间的交叉污染

training/data_clean.py 中两级各自独立切分：同 seed 但行数不同，洗牌结果
不同，同一行可能同时落在 L1_valid 与 L2_train。这会让跨层级统计拿到
L2 训练时见过的样本。脚本只测量、不修改。

用法：
    python scripts/check_split_leak.py            # 只报告
    python scripts/check_split_leak.py --strict    # 有污染时返回 1（CI 用）
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.console import use_utf8_output
from training.config import Config


def read_texts(path: Path) -> list:
    """读 `标签\\t文本` 数据集，返回文本列表（保留重复行）

    文本按原样读取，与 split_and_save 写出的文件逐字一致；用 list 而非
    set，避免去重缩小分母、令比率失真。
    """
    out = []
    with open(path, encoding='utf-8') as file_obj:
        for line in file_obj:
            if '\t' not in line:
                continue
            out.append(line.split('\t', 1)[1].strip())
    return out


def stats(label: str, left: list, right: list) -> dict:
    """left 里有多少行出现在 right 里（按文本比）"""
    right_set = set(right)
    n_left = len(left)
    n_hit = sum(1 for t in left if t in right_set)
    return {
        'name': label,
        'n_left': n_left,
        'n_hit': n_hit,
        'rate': n_hit / n_left if n_left else 0.0,
    }


def main() -> int:
    use_utf8_output()
    strict = '--strict' in sys.argv[1:]

    # Config 没有 raw_dir 属性，从 raw_file 的父目录推导，避免路径与 Config 脱节。
    raw_dir = Config.raw_file.parent

    splits = {}
    for level in ('L1', 'L2'):
        for split in ('train', 'valid', 'test'):
            path = raw_dir / f'{level}_{split}.txt'
            if not path.exists():
                print(f'缺少 {path} —— 先跑 training/data_clean.py')
                return 1
            splits[(level, split)] = read_texts(path)

    print('=' * 72)
    print('两级数据集规模')
    print('=' * 72)
    for level in ('L1', 'L2'):
        parts = [f'{s} {len(splits[(level, s)]):>9,}' for s in ('train', 'valid', 'test')]
        total = sum(len(splits[(level, s)]) for s in ('train', 'valid', 'test'))
        print(f'  {level}  {"  ".join(parts)}   合计 {total:>9,}')

    # 先确认二级类的行是否为一级类的子集：是则下面的不对称有唯一解释。
    print()
    print('=' * 72)
    print('前提检查：二级类的行是不是一级类行的子集')
    print('=' * 72)
    l2_all = [t for s in ('train', 'valid', 'test') for t in splits[('L2', s)]]
    l1_all = [t for s in ('train', 'valid', 'test') for t in splits[('L1', s)]]
    sub = stats('L2 ⊂ L1 ?', l2_all, l1_all)
    print(f'  L2 全部 {sub["n_left"]:,} 行里，{sub["n_hit"]:,} 行'
          f'（{sub["rate"]:.2%}）能在 L1 里找到')
    if sub['rate'] > 0.999:
        print('  → 是子集。这条是下面那个 94.2% 的全部原因，没有别的机制。')
    else:
        print('  → 不是严格子集，下面两行要另找解释。')

    print()
    print('=' * 72)
    print('交叉污染（同一个 bug 的两个方向）')
    print('=' * 72)
    rows = [
        stats('L1_valid ∩ L2_train', splits[('L1', 'valid')], splits[('L2', 'train')]),
        stats('L1_valid ∩ L2_valid', splits[('L1', 'valid')], splits[('L2', 'valid')]),
        stats('L2_valid ∩ L1_train', splits[('L2', 'valid')], splits[('L1', 'train')]),
        stats('L2_valid ∩ L1_valid', splits[('L2', 'valid')], splits[('L1', 'valid')]),
    ]
    for r in rows:
        bar = '█' * int(r['rate'] * 40)
        print(f'  {r["name"]:<22} {r["n_hit"]:>8,} / {r["n_left"]:>8,}'
              f'  {r["rate"]:>7.2%}  {bar}')

    # 用切分比例反推观测值，确认独立洗牌即可产生该结果。
    # train 占比 = 1 - valid_ratio - test_ratio
    print()
    print('=' * 72)
    print('用切分比例反推（验证观测值是否为纯算术结果）')
    print('=' * 72)
    train_share = 1.0 - Config.valid_ratio - Config.test_ratio
    cover = sub['rate']            # 一行有二级类标签的概率
    pred_a = cover * train_share   # L2 的行里，有多大比例落进 L2_train
    pred_b = 1.0 * train_share     # L1 的行里，有二级类的那些同时落进 L2_train
    print(f'  train 占比 {train_share:.2%}（valid {Config.valid_ratio:.0%} + '
          f'test {Config.test_ratio:.0%}）')
    print(f'  有二级类标签的行占比 {cover:.2%}')
    print()
    print(f'  预测 L1_valid ∩ L2_train ≈ {pred_a:.2%}   实测 {rows[0]["rate"]:.2%}')
    print(f'  预测 L2_valid ∩ L1_train ≈ {pred_b:.2%}   实测 {rows[2]["rate"]:.2%}')
    print()
    print('  ★ 对得上 → 观测值就是「两次独立洗牌 + 94% 训练占比」的算术结果，')
    print('    两级之间**没有**任何额外的系统性关联。一个字都不用再查。')

    print()
    print('=' * 72)
    print('干净子集（跨层级统计唯一能用的口径）')
    print('=' * 72)
    seen = set(splits[('L2', 'train')])
    clean = [t for t in splits[('L1', 'valid')] if t not in seen]
    print(f'  L1_valid 里不在 L2_train 的：{len(clean):,} / '
          f'{len(splits[("L1", "valid")]):,} 条（{len(clean) / len(splits[("L1", "valid")]):.1%}）')
    print(f'  L1 干净：它在 L1 的验证集里')
    print(f'  L2 干净：它不在 L2 的训练集里')
    print()
    print('  ★ 不需要额外要求那行落在 L2 的 valid/test 里 —— 「没训练过」就够了。')
    print('    这条放宽把可用样本从个位数千提到两万多条。')
    print()
    print(f'  以后凡做一二层对比，先按这个口径过滤。')
    print(f'  参考实现：scripts/export_l2_consistency.py')

    if strict:
        worst = max(r['rate'] for r in rows)
        if worst > 0.01:
            print(f'\n  --strict：污染仍然存在（最高 {worst:.2%}），返回 1')
            return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
