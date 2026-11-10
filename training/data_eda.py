"""探索性数据分析：训练前先看清数据集长什么样、有哪些坑，先看数据再谈模型。

输出的类别分布、多标签比例、层级覆盖率与兜底类占比直接影响清洗、评测口径与层级选择决策。
运行：python -m training.data_eda
"""
from collections import Counter, defaultdict

from common.console import use_utf8_output
from training.config import Config
from training.dataset import load_corpus, load_label_list


def _hist(values) -> dict:
    """分位数 + 极值，用来看长尾"""
    import numpy as np
    a = np.asarray(list(values), dtype=float)
    if not a.size:
        return {}
    return {
        'min':    float(a.min()),
        'p25':    float(np.percentile(a, 25)),
        '中位数':  float(np.percentile(a, 50)),
        'p75':    float(np.percentile(a, 75)),
        'p95':    float(np.percentile(a, 95)),
        'max':    float(a.max()),
    }


def report_labels(corpus, name: str, top_n: int = 20) -> None:
    """类别分布：长尾有多长、前 N 类占多少"""
    counter = Counter()
    for labels, _ in corpus:
        counter.update(labels)

    total = sum(counter.values())
    print(f'\n【{name} 类别分布】')
    print(f'  类别数     : {len(counter)}')
    print(f'  标签总数   : {total:,}（平均每样本 {total / len(corpus):.3f} 个）')

    counts = sorted(counter.values(), reverse=True)
    print(f'  最大 : 最小 = {counts[0]:,} : {counts[-1]:,}'
          f'   不平衡比 {counts[0] / max(counts[-1], 1):,.0f} : 1')

    for k in (10, 20, 50):
        if len(counts) >= k:
            print(f'  前 {k:>3} 类覆盖了 {sum(counts[:k]) / total:.2%} 的标签')

    # 样本极少的类别基本学不出来，Macro-F1 每类等权，会明显拖分。
    for th in (10, 100, 1000):
        n_small = sum(1 for c in counts if c < th)
        print(f'  样本数 < {th:>5} 的类别: {n_small:>4} 个'
              f'（占类别数 {n_small / len(counts):.1%}）')

    print(f'\n  出现最多的 {top_n} 个类别：')
    for label, cnt in counter.most_common(top_n):
        print(f'    {label:<32} {cnt:>9,}  {cnt / total:>7.3%}')


def report_text_length(corpus) -> None:
    """文本长度分布，用于确定 max_len。

    max_len 过小会截断长文本丢信息，过大浪费显存与算力；一般取 p95 或 p99，
    使 95%~99% 的样本完整保留。
    """
    print('\n【文本长度】')
    for name, lengths in (('字符数', [len(t) for _, t in corpus]),):
        stats = _hist(lengths)
        print(f'  {name}: 中位数 {stats["中位数"]:.0f}，'
              f'p95 {stats["p95"]:.0f}，最大 {stats["max"]:.0f}')

    over_32 = sum(1 for _, t in corpus if len(t) > 32)
    over_64 = sum(1 for _, t in corpus if len(t) > 64)
    print(f'  超过 32 字的: {over_32:,}（{over_32 / len(corpus):.2%}）')
    print(f'  超过 64 字的: {over_64:,}（{over_64 / len(corpus):.2%}）')


def report_multi_label(corpus) -> None:
    """多标签比例，用于确定评测口径。

    多标签占比不可忽略时（如超过 10%）必须用 Top-N 命中率评估，
    单标签 accuracy 会系统性低估模型（见 eval/metrics.py）。
    """
    sizes = Counter(len(labels) for labels, _ in corpus)
    n = len(corpus)
    print('\n【多标签分布】')
    for size in sorted(sizes):
        print(f'  {size} 个标签: {sizes[size]:>9,}  {sizes[size] / n:>7.2%}')
    multi = sum(c for s, c in sizes.items() if s > 1)
    print(f'  多标签样本占比: {multi / n:.2%}')

    # 单标签口径的理论准确率上限。
    upper = sum(1 / len(labels) for labels, _ in corpus) / n
    print(f'  ★ 单标签口径的理论上限: {upper:.4f}')
    print(f'     （即使模型每次都能猜中一个真实标签，单标签准确率也只有这么多。'
          f'这是任务定义决定的，不是模型问题。）')


def report_hierarchy(raw_file) -> None:
    """层级覆盖率，用于确定可用几层类别。

    逐层统计有标签的样本比例；第 3、4 层覆盖率低说明大量路径只有一两段，
    继续往下切只会大量丢弃样本，不能当作更细粒度分类。
    """
    print('\n【层级覆盖率】（原始文件的路径标签）')
    depth_counts = defaultdict(int)
    total = 0
    try:
        with open(raw_file, encoding='utf-8') as file_obj:
            for line in file_obj:
                parts = line.split('|,|')
                if len(parts) < 3:
                    continue
                paths = [p for p in parts[1].split(',') if p.strip()]
                if not paths:
                    continue
                total += 1
                for depth in range(1, 6):
                    if any(len(p.split('/')) >= depth for p in paths):
                        depth_counts[depth] += 1
    except FileNotFoundError:
        print(f'  原始文件不存在，跳过：{raw_file}')
        return

    if not total:
        print('  没解析出任何路径')
        return
    for depth in sorted(depth_counts):
        cov = depth_counts[depth] / total
        flag = '  ← 覆盖率过低，不建议使用' if cov < 0.7 else ''
        print(f'  第 {depth} 层: {depth_counts[depth]:>9,} 条  覆盖 {cov:>7.2%}{flag}')


def main():
    use_utf8_output()
    print('=' * 70)
    print('探索性数据分析')
    print('=' * 70)

    for path, name in ((Config.l1_train_file, 'L1'), (Config.l2_train_file, 'L2')):
        if not path.exists():
            print(f'\n{name} 数据不存在，跳过：{path}')
            print('  先跑 python -m training.data_clean 生成切分文件')
            continue
        corpus = load_corpus(path)
        print(f'\n{"=" * 70}\n{name}  共 {len(corpus):,} 条\n{"=" * 70}')
        report_labels(corpus, name)
        report_text_length(corpus)
        report_multi_label(corpus)

    report_hierarchy(Config.raw_file)

    print('\n' + '=' * 70)
    print('看完了吗？下一步应该做的决策：')
    print('  1. 长尾类别怎么处理 —— 样本 < 100 的类别，学不出来，考虑合并或剔除')
    print('  2. 是否有语义空洞的兜底类别 —— 如果某个类别什么内容都有，它的标签是噪声')
    print('  3. max_len 设多少 —— 看长度分布，取 p95 附近')
    print('=' * 70)


if __name__ == '__main__':
    main()
