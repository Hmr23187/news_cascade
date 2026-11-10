"""各级模型的训练入口。

第一级 fastText / TextCNN，第二级蒸馏 BERT，第三级 BERT。
tier（第几级）与 level（判哪层类别，L1/L2）是两个独立维度；
L2 用 `--level l2` 训练，两层编号各自独立，混用不会报错但会整体错位。

数据约 39% 样本带多个标签：fastText 分 softmax / ova 两种模式，
TextCNN/BERT 用 sigmoid + BCE。

用法：
    python -m training.model_train fasttext|textcnn|bert [--level l2] [key=value ...]
BERT 每轮写 train_state.pt，中断后重跑即可续训；resume=0 强制从头训练。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from common.console import use_utf8_output
from common.provenance import write_provenance
from eval.metrics import label_stats, topn_curve
from training.config import BASE_DIR, LEVELS, Config, get_level
from training.dataset import load_label_list, tokenize_corpus_multilabel


def _prep_fasttext(split_file: Path, out_file: Path, label2id: dict,
                   preprocessor, label_file: Path,
                   multi_label: bool = False) -> int:
    """把切分文件转成 fastText 格式 `__label__<id> <空格分隔的词>`。

    分词在这里做且只做一次，结果缓存到 data/pre/。
    label_file 必填：它参与缓存新鲜度判断，防止「类别编号换了、缓存没换」的静默错位。
    多标签模式下写全部标签，单标签模式只写第一个。
    """
    # 同时比较类别清单的 mtime：只比切分文件会漏掉 data_clean 重排类别编号的情况。
    fresh = max(split_file.stat().st_mtime, Path(label_file).stat().st_mtime)
    if out_file.exists() and out_file.stat().st_mtime >= fresh:
        n = sum(1 for _ in open(out_file, encoding='utf-8'))
        print(f'      {out_file.name} 已是最新（{n:,} 行），跳过')
        return n

    out_file.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    t0 = time.time()
    with open(split_file, encoding='utf-8') as fin, \
            open(out_file, 'w', encoding='utf-8', newline='\n') as fout:
        for i, line in enumerate(fin):
            parts = line.rstrip('\n').split('\t', 1)
            if len(parts) != 2:
                continue
            labels = [x for x in parts[0].split(',') if x in label2id]
            if not labels:
                continue
            text = preprocessor(parts[1])
            if not text:
                continue
            # 单标签只写第一个（配 softmax）；多标签写全部（配 ova）。
            use = sorted(labels) if multi_label else sorted(labels)[:1]
            tags = ' '.join(f'__label__{label2id[x]}' for x in use)
            fout.write(f'{tags} {text}\n')
            n += 1
            if (i + 1) % 500_000 == 0:
                print(f'        {i + 1:,} 行 ... {time.time() - t0:.0f}s')
    print(f'      {out_file.name}  {n:,} 行  ({time.time() - t0:.0f}s)')
    return n


def _eval_fasttext(model, split_file: Path, label_list: list[str],
                   preprocessor) -> tuple[dict, list[set], list[list]]:
    """在测试集上按多标签口径算 Top-N：前 N 个预测是否命中任一真实标签。

    用单标签 accuracy 会系统性低估（实测差约 9 个点）。
    """
    texts, y_true = [], []
    with open(split_file, encoding='utf-8') as f:
        for line in f:
            parts = line.rstrip('\n').split('\t', 1)
            if len(parts) != 2:
                continue
            labels = {x for x in parts[0].split(',') if x}
            if not labels:
                continue
            texts.append(preprocessor(parts[1]))
            y_true.append(labels)

    # predict 返回二维列表：labels[i][j] 是完整字符串，含 __label__ 前缀。
    labels, _ = model.predict(texts, k=5)
    y_pred = [[label_list[int(lab[len('__label__'):])] for lab in row]
              for row in labels]
    return topn_curve(y_true, y_pred, ns=(1, 3, 5)), y_true, y_pred


def train_fasttext(mode: str = 'single', level: str = 'l1'):
    """训练并评估 fastText 基线。

    已知的坑：
    1. 推理输入必须是 list，fastText 内部做 `type(text) == list` 的严格判断。
    2. k > 1 时返回的概率不可用（top-1 概率被复制 k 份），标签本身正确。
       因此级联不能用 fastText 的概率做置信度，改用「与 TextCNN 是否分歧」。
    3. 模型体积由 bucket 决定而不是词表：wordNgrams=2 时为词对建 200 万桶哈希表，
       约 800 MB；调 minCount 对体积几乎无影响。

    Args:
        mode: 'single' 用 softmax，'multi' 用 ova 多标签。
        level: 'l1' 或 'l2'，决定数据与产物路径。

    Returns:
        测试集指标字典，含 Top-1/3/5 命中率与全部命中率。
    """
    import fasttext

    from common.preprocess import TextPreprocessor

    lv = get_level(level)
    multi = (mode == 'multi')
    print('=' * 70)
    print(f'fastText 基线 · {lv.name.upper()} '
          f'（{"多标签 loss=ova" if multi else "单标签 loss=softmax"}）')
    print('=' * 70)

    label_list = load_label_list(lv.label_file)
    label2id = {name: i for i, name in enumerate(label_list)}
    print(f'\n  类别数 {len(label_list)}（{lv.label_file.name}）')

    pre = TextPreprocessor(str(Config.stopwords_file), str(Config.user_dict_file))

    print('\n[1/3] 生成 fastText 训练数据（要跑 jieba，慢）')
    train_txt = lv.corpus('train', multi)
    valid_txt = lv.corpus('valid', multi)
    test_txt = lv.corpus('test', multi)
    _prep_fasttext(lv.train_file, train_txt, label2id, pre, lv.label_file, multi)
    _prep_fasttext(lv.valid_file, valid_txt, label2id, pre, lv.label_file, multi)
    _prep_fasttext(lv.test_file, test_txt, label2id, pre, lv.label_file, multi)

    # 单标签和多标签各存各的模型，互不覆盖 —— 要对比两种模式的效果
    model_path = lv.fasttext_variant(multi)
    print('\n[2/3] 训练')
    # 模型比训练数据新时直接加载，避免调评估参数时重复训练；删除 .bin 可强制重训。
    if (model_path.exists()
            and model_path.stat().st_mtime >= train_txt.stat().st_mtime):
        print(f'      已有模型比训练数据新，直接加载：{model_path.name}')
        model = fasttext.load_model(str(model_path))
        trained_now = False         # 加载已有模型，溯源记录需区分来源
    else:
        t0 = time.time()
        model = fasttext.train_supervised(
            input=str(train_txt),
            lr=0.2, dim=100, epoch=25, minCount=20,
            minn=0, maxn=0, wordNgrams=2,
            # bucket 决定模型体积（200 万桶 × 100 维 × 4 字节 ≈ 800 MB）。
            # 实测桶降到 20 万后 Top-3 从 0.9015 掉到 0.8244，因此保持默认值，压缩交给量化。
            bucket=2_000_000,
            # 多标签用 one-vs-all（各类独立判断），单标签用 softmax。
            loss='ova' if multi else 'softmax', thread=8,
        )
        print(f'      训练耗时 {time.time() - t0:.0f}s')
        # int8 量化 + 裁词表，体积降一个数量级，精度损失很小。
        # qout 必须为 False：输出矩阵行数 = 类别数，L1 只有 73 行，fastText 要求至少 256 行。
        # L2 虽然超过 256 类，也保持一致关闭，便于两级对比。
        model.quantize(input=str(train_txt), qout=False, cutoff=200_000,
                       retrain=False, epoch=4, lr=0.05, thread=8)
        model.save_model(str(model_path))
        trained_now = True

    # 在产物旁记录训练所用清单：条数相同但顺序被换过时，条数检查无法发现，
    # 而顺序就是类别映射本身（见 common/provenance.py）。
    # source 区分两种断言：train=训练当时即用此清单，backfill=事后补写核对。
    write_provenance(
        model_path, lv.label_file, label_list, lv.name,
        source='train' if trained_now else 'backfill',
        note=None if trained_now else
        '加载已有产物时补写 —— 记录的是补写那天核对通过的映射，'
        '不是训练当时写的')

    size_mb = model_path.stat().st_size / 1024 ** 2
    print(f'      模型 {size_mb:.1f} MB')

    # fastText 自带的评估 —— 单标签口径，仅供参考，不作为主指标
    n, prec, rec = model.test(str(test_txt))
    print(f'      fastText 自带 test()：单标签 P={prec:.4f} R={rec:.4f}')

    print('\n[3/3] 评估（多标签 Top-N 口径）')
    metrics, y_true, y_pred = _eval_fasttext(model, lv.test_file,
                                             label_list, pre)
    stats = label_stats(y_true)
    print(f'      测试集 {stats["样本数"]:,} 条，'
          f'平均 {stats["平均标签数"]} 个标签/条，'
          f'多标签占 {stats["多标签占比"]:.1%}')
    print()
    print(f'      {"指标":<16}{"命中率":>10}')
    print('      ' + '-' * 26)
    for k in (1, 3, 5):
        print(f'      Top-{k} 命中任一{"":<5}{metrics[f"top{k}"]:>10.4f}')
    for k in (3, 5):
        print(f'      全部命中 Top-{k}{"":<6}{metrics[f"top{k}_all"]:>10.4f}')
    print()
    print(f'      ★ 主指标是 Top-3 命中率：{metrics["top3"]:.4f}')
    print(f'        （单标签 accuracy 在这份数据上不成立 —— '
          f'理论天花板只有 {stats["理论单标签上限"]:.4f}）')

    # 报告里要给每个类都有个数，不然长尾的问题看不见
    print(f'\n  产物：{model_path}')
    return metrics


def predict_fasttext(texts: list[str], top_n: int = 3, model_path=None) -> list[dict]:
    """原始标题 → 预测结果（兼容旧格式的薄封装，实现在 infer/fasttext_model.py）。

    返回旧格式 {'labels', 'confidence', 'ids'}；新代码直接用 infer.build。
    保留 fastText 的三个实测行为：k>1 时第 2 名起 prob 为 None（fastText 复制
    top-1 概率）、Top-1 概率截到 1.0、空文本给出 0.999 假高分。None 不可补值。
    """
    from infer import build

    model = build('fasttext', model_path or Config.fasttext_l1)
    rows = model(texts, top_n)
    order = {name: i for i, name in enumerate(model.labels)}
    return [{
        'labels': row,
        'confidence': row[0]['prob'] if row else 0.0,
        'ids': [order[item['label']] for item in row],
    } for row in rows]


# ==================== TextCNN ====================
# 第一级的第二个模型。与 fastText 原理不同（词袋 vs 局部卷积），错误才不相关，
# 「分歧」判据才有信息量。
# 网络定义在 infer/textcnn_net.py，训练与推理共用同一份，避免两份定义不一致。
import numpy as np
import torch

from infer.textcnn_model import CNN_PAD, CNN_UNK            # noqa: F401
from infer.textcnn_net import TextCNN                       # noqa: F401

CNN_MAX_LEN = 32          # 实测 250 万条平均 8.7 词，32 不会截断，留有余量。
_LABEL_PREFIX = '__label__'   # 与 fastText 共用分词缓存


def _build_vocab(corpus_file: Path, min_freq: int, max_vocab: int) -> dict:
    """建词表：0 = PAD，1 = UNK，真实词从 2 开始。

    输入是共用的 fastText 分词缓存；标签数字不进词表。
    排序固定为「词频降序 + 同频字典序」，否则同频词顺序随环境变化，权重与词表编号会对不上。
    """
    counter: dict = {}
    with open(corpus_file, encoding='utf-8') as fin:
        for line in fin:
            for word in line.split():
                if not word.startswith(_LABEL_PREFIX):
                    counter[word] = counter.get(word, 0) + 1

    kept = sorted((w for w, c in counter.items() if c >= min_freq),
                  key=lambda w: (-counter[w], w))[:max_vocab - 2]
    vocab = {'<pad>': CNN_PAD, '<unk>': CNN_UNK}
    for word in kept:
        vocab[word] = len(vocab)

    total = sum(counter.values())
    covered = sum(counter[w] for w in kept)
    print(f'      词 {len(counter):,} → 保留 {len(kept):,}，'
          f'词表覆盖率 {covered / max(1, total):.2%}')
    return vocab


def _encode(corpus_file: Path, vocab: dict, num_classes: int,
            max_len: int = CNN_MAX_LEN) -> tuple:
    """编码成定长矩阵：(ids (N,L) int32, targets (N,C) bool, true_ids)。

    一次性编码，训练时只做切片；流式填入预分配矩阵，避免中间 list 占用 GB 级内存。
    超长标题取前 max_len 个词，标题核心通常在前半段。
    """
    n_lines = sum(1 for _ in open(corpus_file, encoding='utf-8'))
    ids = np.zeros((n_lines, max_len), dtype=np.int32)        # 0 = PAD
    targets = np.zeros((n_lines, num_classes), dtype=np.bool_)
    true_ids, kept, truncated, n_tokens, n_oov = [], 0, 0, 0, 0

    with open(corpus_file, encoding='utf-8') as fin:
        for line in fin:
            label_ids, words = [], []
            for token in line.split():
                if token.startswith(_LABEL_PREFIX):
                    label_ids.append(int(token[len(_LABEL_PREFIX):]))
                else:
                    words.append(token)
            if not words or not label_ids:
                continue            # 空样本留着的话整行 PAD，池化出 -inf → NaN
            n_tokens += len(words)
            truncated += len(words) > max_len
            row = [vocab.get(w, CNN_UNK) for w in words[:max_len]]
            n_oov += row.count(CNN_UNK)
            ids[kept, :len(row)] = row
            targets[kept, label_ids] = True
            true_ids.append(label_ids)
            kept += 1

    print(f'      样本 {kept:,}  平均 {n_tokens / max(1, kept):.1f} 词  '
          f'截断 {truncated / max(1, kept):.2%}  OOV {n_oov / max(1, n_tokens):.2%}')
    return ids[:kept], targets[:kept], true_ids


def _predict(model, ids, top_n: int = 5, batch_size: int = 1024) -> np.ndarray:
    """→ (N, top_n) 类别编号，按概率从高到低

    直接对 logits 取 topk：sigmoid 单调递增，先排序再 sigmoid 和反过来结果一样。
    """
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(ids), batch_size):
            logits = model(torch.from_numpy(ids[start:start + batch_size]).long())
            out.append(logits.topk(min(top_n, logits.size(1)), dim=1).indices.numpy())
    model.train()
    return np.concatenate(out) if out else np.zeros((0, top_n), dtype=np.int64)


def _topn(model, ids, true_ids, label_list, top_n: int = 5) -> dict:
    """Top-N 指标，统一走 eval.metrics。

    topn_curve 只认类别名字，编号到名字的换算在这里完成。
    """
    pred = _predict(model, ids, top_n)
    y_true = [{label_list[i] for i in row} for row in true_ids]
    y_pred = [[label_list[i] for i in row] for row in pred]
    return topn_curve(y_true, y_pred)


def train_textcnn(max_train: int = 0, epochs: int = 8, batch_size: int = 256,
                  lr: float = 1e-3, embed_dim: int = 100, num_filters: int = 128,
                  kernel_sizes: tuple = (2, 3, 4), dropout: float = 0.5,
                  min_freq: int = 2, max_vocab: int = 50_000,
                  patience: int = 2, seed: int | None = None,
                  level: str = 'l1') -> dict:
    """训练 TextCNN（第一级，多标签 sigmoid + BCEWithLogitsLoss）。

    训练只用训练集，早停看验证集 Top-3，测试集最后跑一次。
    超参依据：max_len 来自长度实测；核宽 [2,3,4] 覆盖中文标题常见词组长度；
    batch 256 在 CPU 上够用；epochs 8 配早停，通常 4~6 轮最优。
    L2 使用同一套超参，产物落在 model/textcnn_L2.pt，保证两级可对比。

    Args:
        max_train: 最多使用的训练样本数，0 表示全量。
        epochs: 最大训练轮数。
        batch_size: 批大小。
        lr: 学习率。
        embed_dim: 词向量维度。
        num_filters: 每种卷积核的通道数。
        kernel_sizes: 卷积核宽度。
        dropout: Dropout 比例。
        min_freq: 进词表的最低词频。
        max_vocab: 词表上限。
        patience: 验证集连续多少轮无提升则早停。
        seed: 随机种子；None 时取 Config.seed。
        level: 'l1' 或 'l2'。

    Returns:
        含 metrics / history / best_epoch / best_valid_top3 / vocab_size 的字典。
    """
    from common.preprocess import TextPreprocessor

    lv = get_level(level)
    seed = Config.seed if seed is None else seed
    torch.manual_seed(seed)
    np.random.seed(seed)

    print('=' * 70)
    print(f'TextCNN · {lv.name.upper()}'
          f'（第一级 · 多标签 sigmoid + BCEWithLogitsLoss）')
    print('=' * 70)

    label_list = load_label_list(lv.label_file)
    label2id = {name: i for i, name in enumerate(label_list)}
    num_classes = len(label_list)
    pre = TextPreprocessor(str(Config.stopwords_file), str(Config.user_dict_file))
    print(f'  类别 {num_classes}（{lv.label_file.name}）  '
          f'词数上限 {CNN_MAX_LEN}  线程 {torch.get_num_threads()}')

    print('\n[1/5] 分词缓存（和 fastText 共用，jieba 只跑这一次）')
    # 复用 fastText 的多标签分词产物，避免重复跑 jieba；文件名统一由 Level.corpus() 拼接。
    cnn_train = lv.corpus('train')
    cnn_valid = lv.corpus('valid')
    cnn_test = lv.corpus('test')
    for split_file, corpus in ((lv.train_file, cnn_train),
                               (lv.valid_file, cnn_valid),
                               (lv.test_file, cnn_test)):
        _prep_fasttext(split_file, corpus, label2id, pre, lv.label_file,
                       multi_label=True)

    print('\n[2/5] 建词表')
    vocab = _build_vocab(cnn_train, min_freq, max_vocab)

    print('\n[3/5] 编码成定长矩阵')
    ids, targets, true_ids = _encode(cnn_train, vocab, num_classes)
    if max_train and max_train < len(ids):
        # 切分文件按类别排序，直接取前 N 条会漏类；用固定种子随机抽样保证全类覆盖。
        pick = np.sort(np.random.RandomState(seed).permutation(len(ids))[:max_train])
        ids, targets = ids[pick], targets[pick]
        true_ids = [true_ids[i] for i in pick]
        print(f'      ★ 限流：只取 {max_train:,} 条（随机抽样）')
    valid_ids, _, valid_true = _encode(cnn_valid, vocab, num_classes)
    test_ids, _, test_true = _encode(cnn_test, vocab, num_classes)

    print('\n[4/5] 训练')
    model = TextCNN(len(vocab), num_classes, embed_dim, num_filters,
                    tuple(kernel_sizes), dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    # BCEWithLogitsLoss 把 sigmoid 与损失合在数值稳定的实现里，避免 log(0) 产生 nan。
    criterion = torch.nn.BCEWithLogitsLoss()

    n, n_steps = len(ids), (len(ids) + batch_size - 1) // batch_size
    best_top3, best_epoch, best_state, history = -1.0, 0, None, []
    generator = torch.Generator().manual_seed(seed)
    report_every = max(1, n_steps // 8)
    print(f'      样本 {n:,}  batch {batch_size}  →  {n_steps:,} 步/epoch')

    for epoch in range(1, epochs + 1):
        t0, running = time.time(), 0.0
        perm = torch.randperm(n, generator=generator)

        for step, start in enumerate(range(0, n, batch_size), start=1):
            index = perm[start:start + batch_size].numpy()
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(torch.from_numpy(ids[index]).long()),
                             torch.from_numpy(targets[index]).float())
            loss.backward()
            # 个别 batch 梯度会突然变大（长标题 + 稀有标签凑一起），裁一下更稳
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running += loss.item()

            if step % report_every == 0 or step == n_steps:
                used = time.time() - t0
                print(f'      epoch {epoch}  {step:,}/{n_steps:,} 步  '
                      f'loss {running / step:.4f}  {used:.0f}s  '
                      f'({used / step * 1000:.0f} ms/步，单 epoch 约 '
                      f'{used / step * n_steps / 60:.1f} min)')

        valid = _topn(model, valid_ids, valid_true, label_list)
        history.append({'epoch': epoch, 'sec': round(time.time() - t0, 1),
                        'valid': valid})
        print(f'      ── epoch {epoch}  验证 Top-1 {valid["top1"]:.4f}  '
              f'★Top-3 {valid["top3"]:.4f}  Top-5 {valid["top5"]:.4f}')

        if valid['top3'] > best_top3:
            best_top3, best_epoch = valid['top3'], epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            Config.model_dir.mkdir(parents=True, exist_ok=True)
            # 存 state_dict + 词表 + 类别清单，不存模型对象：torch 2.6 起
            # weights_only=True 会拒绝加载 pickle 对象；类别清单随权重一起存，
            # 避免编号错位这种静默失效。
            torch.save({
                'state_dict': model.state_dict(),
                'vocab': vocab,
                'labels': label_list,
                'hparams': {'embed_dim': embed_dim, 'num_filters': num_filters,
                            'kernel_sizes': list(kernel_sizes),
                            'dropout': dropout, 'max_len': CNN_MAX_LEN},
            }, str(lv.textcnn))
            print(f'         ↑ 验证集最好，已存 {lv.textcnn.name}')
        elif epoch - best_epoch >= patience:
            print(f'      验证集连续 {patience} 轮无提升，提前停止'
                  f'（最好是第 {best_epoch} 轮）')
            break

    print('\n[5/5] 测试集评估（只跑这一次）')
    model.load_state_dict(best_state)
    metrics = _topn(model, test_ids, test_true, label_list)
    for k in (1, 3, 5):
        print(f'      Top-{k} 命中任一{"":<5}{metrics[f"top{k}"]:>8.4f}')
    for k in (3, 5):
        print(f'      全部命中 Top-{k}{"":<6}{metrics[f"top{k}_all"]:>8.4f}')
    print(f'\n  产物：{lv.textcnn}')
    return {'metrics': metrics, 'history': history, 'best_epoch': best_epoch,
            'best_valid_top3': best_top3, 'vocab_size': len(vocab)}


def load_textcnn(model_path=None) -> tuple:
    """加载模型，返回 (model, vocab, label_list, hparams)。

    词表与类别清单从 checkpoint 读取，不回读 data/，保证与训练时一致。
    返回前切到 eval：否则 Dropout 会让同一文本两次推理结果不同。
    """
    checkpoint = torch.load(str(model_path or Config.textcnn_l1),
                            map_location='cpu', weights_only=True)
    hparams = checkpoint['hparams']
    model = TextCNN(len(checkpoint['vocab']), len(checkpoint['labels']),
                    hparams['embed_dim'], hparams['num_filters'],
                    tuple(hparams['kernel_sizes']), hparams['dropout'])
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model, checkpoint['vocab'], checkpoint['labels'], hparams


def predict_textcnn(texts: list[str], top_n: int = 3, model_path=None) -> list[dict]:
    """原始标题 → 预测结果（兼容旧接口，实现在 infer/textcnn_model.py）。

    返回 `{'labels', 'confidence', 'ids'}`；新代码直接用 infer.build。
    输入必须是原始标题，不要预先分词，口径与训练保持一致。
    confidence 是 sigmoid 概率（每类独立、总和不为 1），阈值不能与 fastText 互套。
    """
    from infer import build

    model = build('textcnn', model_path or Config.textcnn_l1)
    rows = model(texts, top_n)
    order = {name: i for i, name in enumerate(model.labels)}
    return [{
        'labels': row,
        'confidence': row[0]['prob'] if row else 0.0,
        'ids': [order[item['label']] for item in row],
    } for row in rows]




def _eval_bert(model, ids: np.ndarray, mask: np.ndarray, y_true: list[set],
               label_list: list[str], batch_size: int = 256,
               k: int = 5) -> tuple[dict, list[list]]:
    """在验证/测试集上算多标签 Top-N。

    输出是各类独立的 sigmoid 概率，预测要靠排序取前 k 个，argmax 无意义。
    argsort 用 stable，保证打平时排序稳定、指标可复现。
    """
    import torch

    model.eval()
    device = next(model.parameters()).device
    chunks = []
    with torch.no_grad():
        for start in range(0, len(ids), batch_size):
            batch_ids = torch.from_numpy(ids[start:start + batch_size]).long().to(device)
            batch_mask = torch.from_numpy(mask[start:start + batch_size]).long().to(device)
            logits = model(input_ids=batch_ids, attention_mask=batch_mask).logits
            chunks.append(torch.sigmoid(logits).float().cpu().numpy())

    prob = np.concatenate(chunks, axis=0)
    top = np.argsort(-prob, axis=1, kind='stable')[:, :k]
    y_pred = [[label_list[j] for j in row] for row in top]
    return topn_curve(y_true, y_pred, ns=(1, 3, 5)), y_pred


def train_bert(model_dir, train_file, label_file, valid_file=None, epochs: int = 3,
               batch_size: int = 64, lr: float = 2e-5, max_len: int = 32,
               base_model=None, max_train: int = 0, max_valid: int = 0,
               seed: int = 42, resume: bool = True):
    """微调 BERT（第三级），也可用于训练第二级的 RBT3。

    label_file 必填：它决定模型使用哪套类别清单，缺省会用 L1 清单训练 L2，
    编号错位且不报错。num_labels 必须显式传；输入走字级，max_len 取 32（p95）。
    保存时连同 tokenizer 与 label_list.txt 一起存。
    多标签用 multi-hot + BCE：约 39% 样本带多个标签，softmax 会强迫互斥。

    Args:
        model_dir: 产物目录。
        train_file: 训练集。
        label_file: 类别清单，决定编号映射。
        valid_file: 验证集；缺省按文件名把 _train 换成 _valid。
        epochs: 训练轮数。
        batch_size: 批大小。
        lr: 学习率。
        max_len: 截断与补齐长度。
        base_model: 预训练权重目录；缺省用 model/bert-base-chinese。
        max_train: 最多使用的训练样本数，0 表示全量。
        max_valid: 最多使用的验证样本数，0 表示全量。
        seed: 随机种子。
        resume: 是否从断点续训。

    Returns:
        含 best_epoch / valid_top3 的字典。
    """
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    torch.manual_seed(seed)
    np.random.seed(seed)

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    train_file = Path(train_file)
    if valid_file is None:
        # L1_train.txt → L1_valid.txt。这样 main() 只传一个文件也能跑。
        valid_file = Path(str(train_file).replace('_train', '_valid'))
    valid_file = Path(valid_file)
    if base_model is None:
        base_model = BASE_DIR / 'model' / 'bert-base-chinese'

    label_list = load_label_list(label_file)
    label2id = {name: i for i, name in enumerate(label_list)}

    print('=' * 70)
    print('BERT 微调（第三级，多标签 BCE）')
    print('=' * 70)
    print(f'  预训练权重  {base_model}')
    print(f'  类别数      {len(label_list)}（{Path(label_file).name}）')
    print(f'  训练集      {train_file.name}')
    print(f'  验证集      {valid_file.name}')
    print(f'  超参        epochs={epochs} batch={batch_size} lr={lr} '
          f'max_len={max_len} seed={seed}')
    if max_train:
        print(f'  ★ 只用前 {max_train:,} 条训练（调试用，不是完整训练）')

    tokenizer = AutoTokenizer.from_pretrained(str(base_model))

    print('\n[1/4] 切训练集')
    t0 = time.time()
    train_ids, train_mask, train_labels, train_true = tokenize_corpus_multilabel(
        train_file, tokenizer, label2id, max_len=max_len, max_samples=max_train)
    print(f'      {len(train_true):,} 条，{time.time() - t0:.0f}s')

    print('\n[2/4] 切验证集')
    t0 = time.time()
    valid_ids, valid_mask, _, valid_true = tokenize_corpus_multilabel(
        valid_file, tokenizer, label2id, max_len=max_len, max_samples=max_valid)
    print(f'      {len(valid_true):,} 条，{time.time() - t0:.0f}s')

    print('\n[3/4] 载入预训练模型')
    model = AutoModelForSequenceClassification.from_pretrained(
        str(base_model), num_labels=len(label_list),
        # 声明多标签任务，否则默认单标签 CrossEntropyLoss，喂 multi-hot 会报形状错。
        problem_type='multi_label_classification').to('cuda')

    train_ds = TensorDataset(torch.from_numpy(train_ids),
                             torch.from_numpy(train_mask),
                             torch.from_numpy(train_labels))
    # 数据已预先切成张量，取 batch 只是切片；Windows 上多 worker 会重复 pickle 整个数据集。
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                        num_workers=0, pin_memory=True, drop_last=True,
                        generator=torch.Generator().manual_seed(seed))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * 0.1), total_steps)
    scaler = torch.amp.GradScaler('cuda')
    criterion = torch.nn.BCEWithLogitsLoss()

    # ---------- 断点续训 ----------
    # train_state.pt 保存上一轮完整状态（权重 + 优化器动量 + 调度器 + 轮次）。
    # 只恢复权重会让前几百步明显回退；保存的是训练轨迹，最好模型另存。
    # 按轮写入（单次约 1.2 GB），逐步保存会拖慢训练。
    state_file = model_dir / 'train_state.pt'
    start_epoch, best_top3, best_epoch, done_epochs = 1, -1.0, 0, 0
    if state_file.exists():
        if not resume:
            print(f'      resume=0 —— 忽略 {state_file.name}，从头训')
        else:
            state = torch.load(state_file, map_location='cuda',
                               weights_only=False)
            model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler'])
            scaler.load_state_dict(state['scaler'])
            done_epochs = state['epoch']
            start_epoch = done_epochs + 1
            best_top3 = state['best_top3']
            best_epoch = state['best_epoch']
            print(f'      ★ 接着上次继续：已完成 {done_epochs} 轮，'
                  f'从第 {start_epoch} 轮开始'
                  f'（目前最好的是第 {best_epoch} 轮，Top-3 {best_top3:.4f}）')

    print(f'      参数量 {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M'
          f'，{total_steps:,} 步')

    if start_epoch > epochs:
        print(f'\n  已经训满 {done_epochs} 轮，而这次要求 {epochs} 轮 —— 没有要做的。')
        print(f'  要接着往下训：加大 epochs（例：epochs={done_epochs + 2}）')
        print(f'  要重新训：  删除 {state_file}，或用 resume=0')
        return {'best_epoch': best_epoch, 'valid_top3': best_top3}

    print('\n[4/4] 训练')
    log_every = max(1, len(loader) // 10)

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        for step, (batch_ids, batch_mask, batch_labels) in enumerate(loader, start=1):
            batch_ids = batch_ids.to('cuda', non_blocking=True)
            batch_mask = batch_mask.to('cuda', non_blocking=True).long()
            batch_labels = batch_labels.to('cuda', non_blocking=True).float()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.float16):
                logits = model(input_ids=batch_ids,
                               attention_mask=batch_mask).logits
            # loss 在 autocast 外、logits 转回 fp32 再算：BCE 内部有 log/exp，fp16 易溢出成 nan。
            loss = criterion(logits.float(), batch_labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)          # 先还原梯度，再裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running += loss.item()
            if step % log_every == 0 or step == len(loader):
                elapsed = time.time() - t0
                eta = elapsed / step * (len(loader) - step)
                print(f'      epoch {epoch}  {step:,}/{len(loader):,}  '
                      f'loss {running / step:.4f}  '
                      f'{elapsed:.0f}s  剩 {eta / 60:.0f} 分钟')

        print(f'    → epoch {epoch} 训练完，均 loss {running / len(loader):.4f}，'
              f'用时 {(time.time() - t0) / 60:.1f} 分钟')

        metrics, _ = _eval_bert(model, valid_ids, valid_mask, valid_true, label_list)
        print(f'      [验证集] Top-1 {metrics["top1"]:.4f}  '
              f'Top-3 {metrics["top3"]:.4f}  Top-5 {metrics["top5"]:.4f}  '
              f'全部命中 Top-3 {metrics["top3_all"]:.4f}')

        # 按验证集 Top-3 保存最优轮；最后一轮常已过拟合，测试集不能用于选模型。
        if metrics['top3'] > best_top3:
            best_top3, best_epoch = metrics['top3'], epoch
            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)
            (model_dir / 'label_list.txt').write_text(
                '\n'.join(label_list), encoding='utf-8')
            (model_dir / 'train_config.json').write_text(json.dumps({
                'base_model': str(base_model), 'train_file': train_file.name,
                'samples': len(train_true), 'labels': len(label_list),
                'epochs': epochs, 'batch_size': batch_size, 'lr': lr,
                'max_len': max_len, 'seed': seed, 'best_epoch': epoch,
                'valid_top3': metrics['top3'],
            }, ensure_ascii=False, indent=2), encoding='utf-8')
            print(f'      ★ 验证集最好，已存到 {model_dir}')

        # 断点续训状态，每轮结束时覆写
        torch.save({
            'epoch': epoch,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'scaler': scaler.state_dict(),
            'best_top3': best_top3,
            'best_epoch': best_epoch,
        }, state_file)
        size_mb = state_file.stat().st_size / 1024 ** 2
        print(f'      断点已存（{size_mb:.0f} MB），下次重跑会从第 {epoch + 1} 轮继续')

    print(f'\n  最好的一轮：epoch {best_epoch}，验证集 Top-3 = {best_top3:.4f}')
    print(f'  产物：{model_dir}')
    return {'best_epoch': best_epoch, 'valid_top3': best_top3}


def _take_option(argv: list[str], name: str) -> tuple[str | None, list[str]]:
    """从参数列表摘出 `--name value`，返回 (值, 剩余参数)。

    不做模糊匹配：拼错的选项必须报错，不能静默丢弃后按默认层级训练。
    """
    if name not in argv:
        return None, argv
    index = argv.index(name)
    if index + 1 >= len(argv):
        raise SystemExit(f'{name} 后面要跟一个值')
    return argv[index + 1], argv[:index] + argv[index + 2:]


def main():
    use_utf8_output()          # 见 common/console.py

    # 层级开关由三个分支共用，缺省为 L1。
    level_name, argv = _take_option(sys.argv[1:], '--level')
    level_name = level_name or 'l1'
    if level_name not in LEVELS:
        raise SystemExit(f'不认识这个层级：{level_name}'
                         f'（可选：{" / ".join(LEVELS)}）')

    target = argv[0] if argv else ''
    if target == 'fasttext':
        train_fasttext(level=level_name)
    elif target == 'fasttext-ova':
        train_fasttext('multi', level=level_name)
    elif target == 'textcnn':
        # 可选第二个位置参数：只取前 N 条训练，用于快速跑通。
        train_textcnn(max_train=int(argv[1]) if len(argv) > 1 else 0,
                      level=level_name)
    elif target == 'bert':
        # 超参用 key=value 覆盖，例：bert epochs=2 max_train=500000
        int_keys = ('epochs', 'batch_size', 'max_len', 'max_train', 'max_valid', 'seed')
        kwargs = {}
        for item in argv[1:]:
            key, sep, value = item.partition('=')
            if not sep:
                raise SystemExit(f'参数要写成 key=value 的形式：{item}')
            if key in int_keys:
                kwargs[key] = int(value)
            elif key == 'lr':
                kwargs[key] = float(value)
            elif key == 'resume':
                kwargs[key] = value not in ('0', 'false', 'False', 'no')
            elif key in ('valid_file', 'base_model'):
                kwargs[key] = value
            else:
                raise SystemExit(f'不认识这个参数：{key}')
        # 三个路径一起从层级推出，避免类别清单与模型层级错配。
        lv = LEVELS[level_name]
        train_bert(lv.bert_dir, lv.train_file, lv.label_file, **kwargs)
    else:
        print(__doc__)
        raise SystemExit('用法：python -m training.model_train '
                         '[fasttext|fasttext-ova|textcnn|bert] [--level l1|l2]')


if __name__ == '__main__':
    main()
