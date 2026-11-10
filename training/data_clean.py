"""原始数据解析、清洗与切分：把原始数据集解析成训练格式，并切分训练/验证/测试集。

原始格式为 ID|,|路径1,路径2,...|,|标题|,|关键词|,|，路径形如 news_entertainment/film_tv/movie；
切分必须固定随机种子，否则实验之间无法比较。产出切分文件、类别清单、类别树与 MANIFEST。
"""
import random
import re
from collections import Counter
from pathlib import Path

from common.console import use_utf8_output
from training.config import BASE_DIR, CleanPolicy, Config
from training.data_manifest import write as write_manifest

# 每行标签数上限；挂 5 个以上标签的多为标注时沾边就贴，保留反而引入噪声。
MAX_LABELS = 4

# 纯数字行号用于识别记录起点。
RECORD_ID_PATTERN = re.compile(r'^\d{6,}$')
# 合法路径字段仅含字母、数字、下划线、横线、斜杠和逗号。
PATH_FIELD_PATTERN = re.compile(r'^[A-Za-z0-9_\-/,\s]*$')


def parse_raw(raw_file: Path) -> list[tuple[list[str], str]]:
    """解析原始文件，返回 [(路径列表, 标题), ...]。

    原始记录会跨行：部分标题内部带换行，按行解析会把续行当新记录、把关键词当类别
    （实测 291 万行中约 1.1 万行为续行，不处理会使一级类从 158 虚增到 646）。
    处理方式：以纯数字 ID 开头的行为记录起点，其余行用空格拼回上一条，同时拼回被截断的标题。
    """
    rows = []
    bad = 0
    buffer = ''

    def flush(buf: str):
        """解析一条记录；格式不合法则计入 bad。"""
        nonlocal bad
        if not buf:
            return
        parts = buf.split('|,|')
        if len(parts) < 3:
            bad += 1
            return
        path_field = parts[1].strip()
        # 不像路径的字段视为续行或杂数据。
        if not PATH_FIELD_PATTERN.match(path_field):
            bad += 1
            return
        paths = [p.strip() for p in path_field.split(',') if p.strip()]
        title = ' '.join(parts[2].split())
        if not paths or not title:
            bad += 1
            return
        rows.append((paths, title))

    with open(raw_file, encoding='utf-8', errors='replace') as file_obj:
        for line in file_obj:
            line = line.rstrip('\r\n')
            if not line:
                continue
            first_field = line.split('|,|', 1)[0].strip()
            if RECORD_ID_PATTERN.match(first_field):
                flush(buffer)
                buffer = line
            else:
                # 续行拼回上一条；用空格拼接，避免截断的两半粘成原文不存在的词。
                buffer = f'{buffer} {line}' if buffer else line
    flush(buffer)

    print(f'  解析出 {len(rows):,} 条有效样本，'
          f'丢弃 {bad:,} 条（字段缺失 / 空标题 / 格式异常）')
    return rows


def extract_level(rows, depth: int) -> list[tuple[list[str], str]]:
    """从路径列表里取出第 depth 层作为标签；多路径标签去重后可能为多标签。"""
    out = []
    for paths, title in rows:
        labels = {
            p.split('/')[depth - 1]
            for p in paths
            if len(p.split('/')) >= depth and p.split('/')[depth - 1].strip()
        }
        if not labels:
            continue
        out.append((sorted(labels)[:MAX_LABELS], title))
    return out


def apply_policy(rows, policy: CleanPolicy, level: str,
                 parent_of: dict | None = None):
    """按清洗策略处理样本，返回 (清洗后的样本, 分阶段报告)。

    parent_of 为二级类到父类的映射，仅 level='L2' 使用。
    删标签优先于删样本：仅当所有标签被删光才丢弃样本，使涨分归因于去噪而非筛掉难样本。
    每条规则执行后记录影响，分阶段报告可直接写入文档。

    Args:
        rows: [(标签列表, 标题), ...] 形式的样本。
        policy: 清洗策略。
        level: 'L1' 或 'L2'。
        parent_of: 二级类到父类的映射，仅 L2 使用。

    Returns:
        (清洗后的样本, 分阶段报告)；报告每项含规则名、依据与前后行数/标签数。
    """
    stages = []

    def _record(rule: str, before_rows: int, before_labels: int,
                cur_rows: int, cur_labels: int, basis: str):
        stages.append({
            'rule': rule, 'basis': basis,
            'rows': (before_rows, cur_rows),
            'labels': (before_labels, cur_labels),
        })

    def _counts(data):
        return len(data), sum(len(L) for L, _ in data)

    n_rows, n_labels = _counts(rows)
    cur = list(rows)

    # 规则 1：每条最多保留 N 个标签。
    before = _counts(cur)
    cur = [(labels[:policy.max_labels], title) for labels, title in cur]
    _record(f'每条最多 {policy.max_labels} 个标签', *before, *_counts(cur),
            '数据集里存在一条挂 5 个以上标签的，多半是标注时「沾边就贴」')

    # 规则 2：去掉兜底类别标签。
    before = _counts(cur)
    drop = set(policy.drop_labels)
    cur = [(kept, title) for labels, title in cur
           if (kept := [x for x in labels if x not in drop])]
    _record(f'去掉兜底类标签 {" / ".join(policy.drop_labels)}',
            *before, *_counts(cur),
            '兜底类语义空洞，桶内零共同主题，学它就是在学噪声')

    # 规则 3：删除兜底类的下级，仅对二级类生效。规则 2 删的是标签，
    # 够不着 news/temai 这类路径：二级层标签是 temai，父类指向已删兜底桶，
    # 会让层级一致性判据全盘误报并把样本全部升级给最贵模型；故按父类判断，整棵子树一并删除。
    if level == 'L2' and parent_of:
        before = _counts(cur)
        drop = set(policy.drop_labels)
        orphan = {l2 for l2, p in parent_of.items() if p in drop}
        cur = [(kept, title) for labels, title in cur
               if (kept := [x for x in labels if x not in orphan])]
        _record(f'去掉兜底类的下级（{len(orphan)} 个）', *before, *_counts(cur),
                f'{"、".join(sorted(orphan))} 的父类是已删除的兜底桶 '
                f'{" / ".join(policy.drop_labels)}，它们没有合法的一级类可挂')

    # 规则 4：去掉子桶标签，仅对二级类生效（一级类标签为频道名，不会出现 other）。
    if level == 'L2' and policy.drop_sub_buckets:
        before = _counts(cur)
        sub = set(policy.drop_sub_buckets)
        cur = [(kept, title) for labels, title in cur
               if (kept := [x for x in labels if x not in sub])]
        _record(f'去掉子桶 {" / ".join(policy.drop_sub_buckets)}',
                *before, *_counts(cur),
                '「频道下的其他内容」不是频道，是「没细分」，作为类别学不到东西')

    # 规则 5：剔除长尾类别。
    if policy.min_class_count > 0:
        before = _counts(cur)
        counter = Counter()
        for labels, _ in cur:
            counter.update(labels)
        keep = {c for c, n in counter.items() if n >= policy.min_class_count}
        cur = [(kept, title) for labels, title in cur
               if (kept := [x for x in labels if x in keep])]
        _record(f'剔除样本数 < {policy.min_class_count} 的类',
                *before, *_counts(cur),
                f'{len(counter) - len(keep)} 个类样本太少学不出来，'
                f'而 Macro-F1 每类等权，F1=0 的类会拖垮总分')

    return cur, stages


def print_clean_report(stages, before_rows: int, final_rows: int, level: str):
    """打印清洗报告，逐条规则列出样本与标签的删减量。"""
    print(f'\n  【{level} 清洗报告】')
    print('  ' + '-' * 84)
    print(f'  {"规则":<26}{"样本":>18}{"标签":>18}')
    print('  ' + '-' * 84)
    for s in stages:
        r0, r1 = s['rows']
        l0, l1 = s['labels']
        print(f'  {s["rule"]:<26}{r0:>9,} → {r1:>6,}{l0:>9,} → {l1:>6,}'
              f'   (−{r0 - r1:,} / −{l0 - l1:,})')
    print('  ' + '-' * 84)
    print(f'  合计：样本 {before_rows:,} → {final_rows:,}'
          f'（保留 {final_rows / before_rows:.1%}）')
    print('\n  依据：')
    for s in stages:
        print(f'    · {s["rule"]}：{s["basis"]}')


def split_and_save(rows, name: str, seed: int, valid_ratio: float, test_ratio: float):
    """切分并落盘；先按固定种子打乱，保证任何人跑出来完全一致。"""
    rng = random.Random(seed)
    rows = list(rows)
    rng.shuffle(rows)

    n = len(rows)
    n_test = int(n * test_ratio)
    n_valid = int(n * valid_ratio)
    parts = {
        'test':  rows[:n_test],
        'valid': rows[n_test:n_test + n_valid],
        'train': rows[n_test + n_valid:],
    }

    for split, data in parts.items():
        path = BASE_DIR / 'data' / 'raw' / f'{name}_{split}.txt'
        with open(path, 'w', encoding='utf-8', newline='\n') as file_obj:
            for labels, title in data:
                # 制表符和换行会破坏行格式，需清除。
                title = title.replace('\t', ' ').replace('\n', ' ')
                file_obj.write(f'{",".join(sorted(labels))}\t{title}\n')
        print(f'  {path.name:<16} {len(data):>9,} 条')


def save_label_files(rows_l1, rows_l2, parent_of: dict):
    """写类别清单和类别树。

    行号即类别编号，顺序一旦确定不可再改：改动会让已训练模型输出的编号整体错位，
    线上预测张冠李戴且不会报错。
    """
    l1_counter, l2_counter = Counter(), Counter()
    for labels, _ in rows_l1:
        l1_counter.update(labels)
    for labels, _ in rows_l2:
        l2_counter.update(labels)

    with open(Config.l1_class_file, 'w', encoding='utf-8', newline='\n') as f:
        for label, _ in l1_counter.most_common():
            f.write(f'{label}\n')
    with open(Config.l2_class_file, 'w', encoding='utf-8', newline='\n') as f:
        for label, _ in l2_counter.most_common():
            f.write(f'{label}\n')

    # 父子关系直接从路径读取，如 news_entertainment/film_tv 中 film_tv 的父类为 news_entertainment。
    parents = {parent_of[l2] for l2 in l2_counter if l2 in parent_of}
    with open(Config.hierarchy_file, 'w', encoding='utf-8', newline='\n') as f:
        f.write('# 类别树，格式：一级类 <TAB> 二级类，一行一条\n')
        f.write('# 由 python -m training.data_clean 从原始路径自动生成。\n')
        f.write('# 用途见 common/taxonomy.py。\n\n')
        for l1 in sorted(parents):
            for l2, _ in l2_counter.most_common():
                if parent_of.get(l2) == l1:
                    f.write(f'{l1}\t{l2}\n')

    print(f'  一级类 {len(l1_counter):>4} 个 → {Config.l1_class_file.name}')
    print(f'  二级类 {len(l2_counter):>4} 个 → {Config.l2_class_file.name}')
    print(f'  类别树 {len(parents):>4} 个父节点 → {Config.hierarchy_file.name}')


def main():
    # 报告含 GBK 无法编码的字符，启用 UTF-8 输出，保证重定向到日志文件时正常运行。
    use_utf8_output()

    print('=' * 70)
    print('数据解析与切分')
    print('=' * 70)

    if not Config.raw_file.exists():
        raise SystemExit(
            f'\n原始数据不存在：{Config.raw_file}\n'
            f'先下载：python scripts/download_data.py\n'
            f'（或者找组员拷一份解压好的文件）'
        )

    print('\n[1/6] 解析原始文件')
    rows = parse_raw(Config.raw_file)

    print('\n[2/6] 抽取两级标签')
    rows_l1 = extract_level(rows, 1)
    rows_l2 = extract_level(rows, 2)

    # 二级类父类按多数投票统计，不取第一条遇到的：极少数路径前缀不规整
    # （如 6 条 agriculture/farmer），setdefault 会被带偏，导致层级一致性判据大面积误报。
    # 实测 392 个二级类中 16 个有多个父类，多为此类噪声，除 military_history 外无真正语义歧义。
    parent_counter: dict[str, Counter] = {}
    for paths, _ in rows:
        for p in paths:
            seg = p.split('/')
            if len(seg) >= 2:
                parent_counter.setdefault(seg[1], Counter())[seg[0]] += 1
    parent_of = {l2: c.most_common(1)[0][0] for l2, c in parent_counter.items()}

    ambiguous = [l2 for l2, c in parent_counter.items() if len(c) > 1]
    if ambiguous:
        print(f'  ★ {len(ambiguous)} 个二级类有多个父类，已按多数取值：')
        for l2 in ambiguous[:5]:
            top = parent_counter[l2].most_common(3)
            detail = ', '.join(f'{a}({b:,})' for a, b in top)
            print(f'      {l2:<22} → {detail}')

    print(f'  一级类样本 {len(rows_l1):,} 条')
    print(f'  二级类样本 {len(rows_l2):,} 条'
          f'（部分样本路径只有一段，二级类覆盖不全）')

    print('\n[3/6] 应用清洗策略')
    policy = CleanPolicy()
    print(f'  策略：兜底类={list(policy.drop_labels)}  '
          f'子桶={list(policy.drop_sub_buckets)}  '
          f'长尾阈值={policy.min_class_count}  最多标签数={policy.max_labels}')
    n_l1_raw, n_l2_raw = len(rows_l1), len(rows_l2)
    rows_l1, stages_l1 = apply_policy(rows_l1, policy, 'L1')
    # 二级类传入 parent_of，供规则 3 识别兜底桶子树，与上面的父类统计共用同一张表。
    rows_l2, stages_l2 = apply_policy(rows_l2, policy, 'L2', parent_of)
    print_clean_report(stages_l1, n_l1_raw, len(rows_l1), 'L1')
    print_clean_report(stages_l2, n_l2_raw, len(rows_l2), 'L2')

    print('\n[4/6] 切分并落盘')
    split_and_save(rows_l1, 'L1', Config.seed, Config.valid_ratio, Config.test_ratio)
    split_and_save(rows_l2, 'L2', Config.seed, Config.valid_ratio, Config.test_ratio)
    save_label_files(rows_l1, rows_l2, parent_of)

    # 数据不进版本库，MANIFEST 进版本库，是数据与代码之间的锚点。
    # 在此处自动生成可保证清单不过期：数据一变清单即随之更新。
    print('\n[5/6] 写数据版本清单')
    write_manifest()

    print('\n[6/6] 完成')
    print('  ★ data/MANIFEST.txt 要**提交进版本库** —— 数据不进，它进。')
    print('  下一步：python -m training.data_report   （出图 + 数据节选）')
    print('          python -m training.data_eda      （看清洗后的分布）')


if __name__ == '__main__':
    main()
