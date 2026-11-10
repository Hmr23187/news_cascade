"""data_report - 生成数据分布图和数据节选，输出到 docs/figures/ 与 docs/数据节选.md。

图可随数据/切分重新生成：python -m training.data_report
配色与字体样式统一取自 training/plot_style.py，不在本文件另写色值。
"""
import sys
from collections import Counter
from pathlib import Path

from common.console import use_utf8_output
from training.config import BASE_DIR, Config
from training.plot_style import (ACCENT, AXIS, BLUE, BLUE_MAIN, GRID, INK,  # noqa: F401
                                 INK_2, MUTED, SURFACE, save as _save,
                                 setup as _setup, style_axis as _style)

# pyplot 必须在 plot_style 之后导入：绘图后端（Agg）由 plot_style 设置，
# 先导入会在无显示器的服务器上崩溃。
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# ==================== 读数据 ====================

def _load_l1():
    """读 L1 训练集 → (每条的标签数列表, 类别计数, 文本长度列表)

    只读切分文件、不跑分词：画分布图用不着，几百万条分词要好几分钟。
    """
    labels_per_row, counter, lengths = [], Counter(), []
    with open(Config.l1_train_file, encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            if not line:
                continue
            parts = line.split('\t', 1)
            if len(parts) != 2:
                continue
            labels = [x for x in parts[0].split(',') if x]
            labels_per_row.append(len(labels))
            counter.update(labels)
            lengths.append(len(parts[1]))
    return labels_per_row, counter, lengths


def _load_level_coverage(sample: int = 0):
    """从原始文件统计各层覆盖率

    sample=0 表示全量，正数表示只统计前 N 行（调试用）。
    """
    counts = Counter()
    total = 0
    with open(Config.raw_file, encoding='utf-8', errors='replace') as f:
        for line in f:
            parts = line.split('|,|')
            if len(parts) < 3:
                continue
            paths = [p for p in parts[1].split(',') if p.strip()]
            if not paths:
                continue
            total += 1
            for depth in range(1, 5):
                if any(len(p.split('/')) >= depth for p in paths):
                    counts[depth] += 1
            if sample and total >= sample:
                break
    return {d: counts[d] / total for d in range(1, 5) if total}, total


# ==================== 出图（5 张：长尾分清洗前后两张）====================

def fig_class_distribution(counter: Counter, tag: str = ''):
    """图 1：类别长尾 —— 左边看头部，右边看尾部

    清洗前后各出一张：data/raw/ 下的切分文件会被 data_clean 覆盖，
    只出一张时图与文档引用的数字对不上；两张一起出也能展示清洗效果。
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.6))

    # ---- 左：前 20 类 ----
    top = counter.most_common(20)
    names = [n for n, _ in top][::-1]
    values = [v for _, v in top][::-1]
    y = range(len(names))
    ax1.barh(list(y), values, height=0.68, color=BLUE_MAIN, zorder=3)
    for i, v in enumerate(values):
        ax1.text(v + max(values) * 0.015, i, f'{v / 1000:.0f}k',
                 va='center', fontsize=8.5, color=INK_2)
    ax1.set_yticks(list(y))
    ax1.set_yticklabels(names, fontsize=8.5)
    ax1.set_xlim(0, max(values) * 1.16)
    ax1.set_xlabel('训练集样本数')
    ax1.set_title('前 20 个一级类', fontsize=11, color=INK, pad=10, loc='left')
    ax1.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v / 1000:.0f}k'))
    _style(ax1, xgrid=True)

    # ---- 右：累积覆盖曲线（尾部就藏在这条曲线里）----
    counts = sorted(counter.values(), reverse=True)
    total = sum(counts)
    ranks = list(range(1, len(counts) + 1))
    cum = []
    acc = 0
    for c in counts:
        acc += c
        cum.append(acc / total)

    ax2.plot(ranks, cum, color=BLUE_MAIN, linewidth=2, zorder=3)
    ax2.fill_between(ranks, cum, color=BLUE[0], alpha=0.28, zorder=2)
    for r, txt in ((10, '前 10 类'), (20, '前 20 类'), (50, '前 50 类')):
        if r <= len(cum):
            ax2.plot([r], [cum[r - 1]], 'o', ms=7, color=BLUE_MAIN,
                     markeredgecolor=SURFACE, markeredgewidth=2, zorder=4)
            ax2.annotate(f'{txt}　{cum[r - 1]:.1%}',
                         (r, cum[r - 1]), textcoords='offset points',
                         xytext=(9, -4), fontsize=8.5, color=INK_2)
    ax2.set_xlabel('类别排名')
    ax2.set_ylabel('累计覆盖的标签占比')
    ax2.set_ylim(0, 1.03)
    ax2.set_xlim(0, len(cum) + 1)
    ax2.set_title(f'累计覆盖率（共 {len(cum)} 个类）',
                  fontsize=11, color=INK, pad=10, loc='left')
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.0%}'))
    _style(ax2)

    fig.suptitle(f'一级类样本分布{"（" + tag + "）" if tag else ""}：头部很集中，尾部很长',
                 fontsize=13, color=INK, x=0.055, ha='left', y=1.03)
    _save(fig, f'{"02" if tag == "清洗后" else "01"}_类别长尾'
               f'{"_清洗后" if tag == "清洗后" else "_清洗前"}.png')


def fig_multi_label(labels_per_row: list[int]):
    """图 2：多标签分布 —— 一条堆叠条 + 图例

    窄段直接标数值会挤在一起，改用图例由 matplotlib 排布，各段数值都能带上。
    """
    counter = Counter(labels_per_row)
    n = len(labels_per_row)
    buckets = [(1, '1 个标签'), (2, '2 个标签'), (3, '3 个标签'), (4, '4 个及以上')]

    fig, ax = plt.subplots(figsize=(11, 3.0))
    left = 0.0
    handles = []
    for i, (k, name) in enumerate(buckets):
        share = counter.get(k, 0) / n
        ax.barh([0], [share], left=left, height=0.5,
                color=BLUE[i], zorder=3,
                edgecolor=SURFACE, linewidth=2)     # 2px 背景色描边 = 段间留白
        # 只有够宽的段才在段内标数值，避免文字压到相邻段上
        if share >= 0.12:
            ax.text(left + share / 2, 0, f'{share:.1%}', ha='center',
                    va='center', fontsize=10.5,
                    color='#ffffff' if i >= 2 else INK)
        handles.append(
            plt.Rectangle((0, 0), 1, 1, color=BLUE[i],
                          label=f'{name}　{share:.1%}'))
        left += share

    multi = sum(v for k, v in counter.items() if k > 1) / n
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.46, 0.42)
    ax.axis('off')
    ax.set_title(f'每条样本带几个标签：{multi:.1%} 是多标签',
                 fontsize=13, color=INK, loc='left', pad=8)
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.02),
              ncol=4, frameon=False, fontsize=9.5, handlelength=1.1,
              handleheight=0.9, columnspacing=2.2)
    _save(fig, '03_多标签分布.png')


def fig_level_coverage(cov: dict):
    """图 3：层级覆盖率 —— 越往下越少，第 3 层开始不能用了

    说明文字里的数字从 cov 读取，不写死，避免数据更新后图文不一致。
    """
    depths = sorted(cov)
    values = [cov[d] for d in depths]
    names = [f'第 {d} 层' for d in depths]

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    # 覆盖率越高颜色越深 —— 量级用单色阶，不用彩虹
    colors = [BLUE[3] if v >= 0.85 else BLUE[2] if v >= 0.7 else
              BLUE[1] if v >= 0.4 else BLUE[0] for v in values]
    bars = ax.bar(names, values, width=0.52, color=colors, zorder=3)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.022, f'{v:.1%}',
                ha='center', fontsize=10, color=INK_2)

    ax.axhline(0.7, color=MUTED, linewidth=1, linestyle=(0, (4, 4)), zorder=2)
    ax.text(len(depths) - 0.42, 0.715, '70% 可用线', fontsize=8.5,
            color=MUTED, ha='right', va='bottom')

    ax.set_ylim(0, 1.12)
    ax.set_ylabel('有标签的样本占比')
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.0%}'))
    ax.set_title('标签的层级覆盖率：只有前两层能用',
                 fontsize=13, color=INK, loc='left', pad=12)
    ax.text(0, -0.22,
            f'第 3 层只有 {cov[3]:.0%} 的样本有标签 —— '
            f'再往下切不是「更细粒度」，是「样本被大量丢弃」。',
            transform=ax.transAxes, fontsize=8.5, color=MUTED)
    _style(ax)
    _save(fig, '04_层级覆盖率.png')


def fig_text_length(lengths: list[int], max_len: int = 32):
    """图 4：文本长度分布 —— 顺便确认 max_len 设对了没有"""
    import numpy as np
    a = np.asarray(lengths)
    p95 = int(np.percentile(a, 95))

    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.hist(a, bins=range(0, min(int(a.max()), 120) + 2), color=BLUE_MAIN, zorder=3)
    ax.axvline(max_len, color='#e34948', linewidth=1.8, zorder=4)
    ax.annotate(f'max_len = {max_len}\n覆盖 {(a <= max_len).mean():.1%} 的样本',
                (max_len, ax.get_ylim()[1] * 0.78),
                textcoords='offset points', xytext=(10, 0),
                fontsize=9, color=INK_2, va='top')

    ax.set_xlabel('标题字符数')
    ax.set_ylabel('样本数')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}'))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v / 1000:.0f}k'))
    ax.set_title(f'标题长度分布：中位数 {int(np.median(a))} 字，p95 {p95} 字',
                 fontsize=13, color=INK, loc='left', pad=12)
    _style(ax)
    _save(fig, '05_文本长度.png')


def _print_numbers(counter: Counter, n_rows: int, labels_per_row=None):
    counts = sorted(counter.values(), reverse=True)
    total = sum(counts)
    print(f'  样本数 {n_rows:,}，类别数 {len(counter)} 个')
    print(f'  不平衡比 {counts[0]:,} : {counts[-1]:,} = {counts[0] / max(counts[-1], 1):,.0f} : 1')
    for k in (10, 20, 50):
        if len(counts) >= k:
            print(f'  前 {k:>2} 类覆盖 {sum(counts[:k]) / total:.2%}')
    for th in (10, 100, 1000):
        c = sum(1 for x in counts if x < th)
        print(f'  样本数 < {th:>5} 的类：{c:>3} 个（{c / len(counts):.1%}）')
    if labels_per_row:
        n = len(labels_per_row)
        print(f'  多标签占比 {sum(1 for k in labels_per_row if k > 1) / n:.2%}')


def write_excerpt(rows, seed: int = 42, per_group: int = 6):
    """生成 docs/数据节选.md —— 真实的样本长什么样

    样本按规则抽取并固定随机种子，保证可复现、不夹带人工挑选。
    抽五组，对应 docs/数据体检.md 里记录的四类标注问题：
        普通样本 / news 兜底桶 / society-politics 歧义 / car 类目漂移 / 多标签乱贴
    """
    import random
    rng = random.Random(seed)

    def match(pred):
        """从满足条件的样本里均匀抽 per_group 条（蓄水池抽样）

        不能用「取前 N 条再随机」：原始文件按批次拼接，同频道样本常连在一起，
        取前 N 条会全落到同一类上。
        """
        out, seen = [], 0
        for labels, text in rows:
            if not pred(labels, text):
                continue
            seen += 1
            if len(out) < per_group:
                out.append((labels, text))
            else:
                j = rng.randint(0, seen - 1)
                if j < per_group:
                    out[j] = (labels, text)
        return out

    groups = [
        ('普通样本', '随机抽的几条，看看这个数据集的「正常样子」',
         match(lambda L, t: len(L) == 1)),

        ('★ `news` 兜底桶 —— 桶内零共同主题',
         '这些样本的标签都只有 `news`。它们之间没有任何共同点 —— '
         '模型学这个类就是在学噪声，这也是为什么要把它剔掉。',
         match(lambda L, t: L == ["news"])),

        ('★ `news_society` 与 `news_politics` 的边界',
         '同一条新闻，标社会还是时政，取决于标注员当时怎么想。'
         '**这部分误差是数据本身的熵，不是优化空间** —— 清洗时要能认出来并放过。',
         match(lambda L, t: 'news_society' in L and 'news_politics' in L)),

        ('★ 类目漂移：`news_car` 里的交警新闻',
         '这些不是汽车资讯，只因为涉及「车」被归到 car。'
         '**这是明确的标注错误，可修** —— 和上一组性质完全不同。',
         match(lambda L, t: 'news_car' in L and any(k in t for k in ('交警', '路况')))),

        ('★ 多标签乱贴：沾边就贴',
         '一条样本挂 4 个标签，其中好几个是机械的关键词匹配，不是语义判断。'
         '数据集里 39% 的样本是多标签，但并非每个标签都真的成立。',
         match(lambda L, t: len(L) >= 4)),
    ]

    lines = [
        '# 数据节选',
        '',
        '> 由 `python -m training.data_report` 自动生成，**不要手工编辑**。',
        '> 样本是从原始数据里**按规则抽的**（固定随机种子），不是挑出来的 —— '
        '任何人都能跑出同一份。',
        '',
        '这一页的目的：让新人一眼看到「原来我做的是这样一个东西」。',
        '数据的问题在 `数据体检.md` 里有完整的量化分析，这里只看例子。',
        '',
    ]
    for title, desc, samples in groups:
        lines += [f'## {title}', '', desc, '']
        if not samples:
            lines += ['_（没有抽到符合条件的样本）_', '']
            continue
        for labels, text in samples:
            # 表格里的竖线会破坏排版，换成全角
            lines.append(f'- `{" + ".join(labels)}`')
            lines.append(f'  {text.replace("|", "｜")}')
        lines.append('')

    path = BASE_DIR / 'docs' / '数据节选.md'
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'  {path.relative_to(BASE_DIR)}  ({len("\n".join(lines)) / 1024:.0f} KB)')


def main():
    use_utf8_output()          # 见 common/console.py
    _setup()
    print('生成数据分布图与数据节选\n')

    missing = [p for p in (Config.l1_train_file, Config.raw_file) if not p.exists()]
    if missing:
        raise SystemExit(
            '缺少数据文件：\n  ' + '\n  '.join(str(p) for p in missing) +
            '\n\n先跑：python scripts/download_data.py'
            '\n      python -m training.data_clean'
        )

    print('[1/5] 读训练集 ...')
    labels_per_row, counter, lengths = _load_l1()
    print(f'      {len(labels_per_row):,} 条，{len(counter)} 个一级类')

    print('[2/5] 统计层级覆盖率（要扫原始文件，慢一点）...')
    cov, total = _load_level_coverage()
    print(f'      {total:,} 条样本')

    print('[3/5] 出图 ...')
    # 清洗会覆写切分文件，清洗前分布直接从原始文件统计。
    from training.data_clean import extract_level, parse_raw
    raw_rows = parse_raw(Config.raw_file)
    raw_l1 = extract_level(raw_rows, 1)
    raw_counter = Counter()
    for labels, _ in raw_l1:
        raw_counter.update(labels)
    fig_class_distribution(raw_counter, '清洗前')
    fig_class_distribution(counter, '清洗后')
    fig_multi_label(labels_per_row)
    fig_level_coverage(cov)
    fig_text_length(lengths)

    print('[4/5] 抽数据节选 ...')
    write_excerpt(raw_rows)

    print('\n[5/5] 关键数字（可以直接抄进文档）：')
    # 清洗前后都打印：文档引用「清洗前」的数字时才有出处，那也是清洗策略的依据。
    print('\n  ── 清洗前（原始标签，未做任何处理）──')
    _print_numbers(raw_counter, len(raw_l1), labels_per_row=None)
    print('\n  ── 清洗后（当前 data/raw/ 里的切分文件）──')
    _print_numbers(counter, len(labels_per_row), labels_per_row=labels_per_row)
    for d in sorted(cov):
        print(f'  第 {d} 层覆盖率 {cov[d]:.2%}')


if __name__ == '__main__':
    sys.exit(main())
