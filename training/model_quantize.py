"""模型量化：ONNX 导出 + INT8 动态量化。

选 ONNX 而非 torch.quantization：后者对 Transformer 支持差且不量化 Gather（词嵌入表），
RBT3 词表占一半以上体积，不量化达不到 4x 压缩。动态量化只量化权重，无需校准数据。

评测口径与 eval/metrics.py 一致，用 Top-N 命中率。

用法：
    python -m training.model_quantize teacher|distilled
"""
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common.console import use_utf8_output
from eval.metrics import topn_all_hit, topn_hit
from infer.base import EXPORT_STAMP, write_export_stamp
from training.config import Config
from training.dataset import tokenize_corpus_multilabel

MAX_LEN = 32         # 必须与训练时一致
EVAL_BATCH = 128     # 评测批次（纯推理，显存占用小）
BENCH_RUNS = 30      # 单条延迟测量次数
BENCH_WARMUP = 5     # 预热次数，避免首次建内存池/加载算子的开销计入耗时
TOPN = 5             # 多标签评测取 Top-5

# 要量化哪个模型
SRC_DIRS = {
    'teacher':   Config.bert_teacher,       # BERT 老师   12 层 / 102.3M 参数
    'distilled': Config.bert_distilled,     # 蒸馏学生     3 层 /  38.5M 参数
}


# ==================== 评估用的小工具 ====================

def _load_eval_data(tokenizer, label2id):
    """验证集 → (真实标签索引集合, DataLoader)。

    用 valid 而非 test，避免调参阶段污染测试集。
    """
    ids, mask, labels, _ = tokenize_corpus_multilabel(
        Config.l1_valid_file, tokenizer, label2id, max_len=MAX_LEN)
    # multi-hot 矩阵转每条样本的标签索引集合，避免标签名往返查表。
    y_true = [set(np.flatnonzero(row).tolist()) for row in labels]
    ds = TensorDataset(torch.from_numpy(ids), torch.from_numpy(mask))
    loader = DataLoader(ds, batch_size=EVAL_BATCH, shuffle=False,
                        drop_last=False, num_workers=0)
    return y_true, loader


def _topn(logits: np.ndarray, n: int = TOPN) -> list[list[int]]:
    """(N, C) logits → 每条样本的 Top-n 类别索引（按分数降序）。

    kind='stable' 保证同分时按类别号排序，评测结果可复现。
    """
    return np.argsort(-logits, axis=-1, kind='stable')[:, :n].tolist()


def _eval_torch(model, loader, device='cpu'):
    """PyTorch 跑一遍验证集 → (每条 Top-5 索引, 总耗时)。

    指标与设备无关；延迟必须在同一设备上比较，另行测量。
    """
    model.to(device)
    model.eval()
    preds = []
    start = time.perf_counter()
    with torch.inference_mode():
        for ids, mask in loader:
            logits = model(input_ids=ids.to(device),
                           attention_mask=mask.to(device)).logits
            preds.extend(torch.topk(logits.float(), TOPN, dim=-1)
                         .indices.cpu().tolist())
    return preds, time.perf_counter() - start


def _eval_onnx(session, loader):
    """ONNX Runtime 跑一遍验证集 → (每条 Top-5 索引, 总耗时)。

    与 _eval_torch 使用同一数据集、同一批次顺序，可逐条对比预测。
    """
    preds = []
    start = time.perf_counter()
    for ids, mask in loader:
        feed = {
            # ONNX Runtime 要求 int64
            'input_ids': ids.numpy().astype(np.int64),
            'attention_mask': mask.numpy().astype(np.int64),
        }
        logits = session.run(['logits'], feed)[0]
        preds.extend(_topn(logits))
    return preds, time.perf_counter() - start


def _bench_onnx(session, input_ids, attention_mask, runs=BENCH_RUNS):
    """单条推理延迟（秒）—— 模拟线上「用户来一条判一条」的场景"""
    feed = {
        'input_ids': input_ids.numpy().astype(np.int64),
        'attention_mask': attention_mask.numpy().astype(np.int64),
    }
    for _ in range(BENCH_WARMUP):
        session.run(['logits'], feed)
    start = time.perf_counter()
    for _ in range(runs):
        session.run(['logits'], feed)
    return (time.perf_counter() - start) / runs


def _bench_torch(model, input_ids, attention_mask, device='cpu', runs=BENCH_RUNS):
    """单条推理延迟（秒），PyTorch 版，预热与次数同 _bench_onnx。

    设备与 ONNX 不同，延迟不可直接比较。
    """
    model.to(device)
    model.eval()
    input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
    with torch.inference_mode():
        for _ in range(BENCH_WARMUP):
            model(input_ids=input_ids, attention_mask=attention_mask)
        if device.type == 'cuda':
            torch.cuda.synchronize()  # GPU 是异步的，不 sync 会把计时算成"派发任务的时间"
        start = time.perf_counter()
        for _ in range(runs):
            model(input_ids=input_ids, attention_mask=attention_mask)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        return (time.perf_counter() - start) / runs


def _mb(path) -> float:
    """文件/目录大小（MB）"""
    path = Path(path)
    if path.is_dir():
        return sum(f.stat().st_size for f in path.rglob('*') if f.is_file()) / 1024 ** 2
    return path.stat().st_size / 1024 ** 2


def _weights_mb(src_dir: Path) -> float:
    """只算权重文件体积，与单个 .onnx 文件可比（不含分词器等杂项）。"""
    for name in ('model.safetensors', 'pytorch_model.bin'):
        f = src_dir / name
        if f.exists():
            return _mb(f)
    return _mb(src_dir)


# ONNX 里的数据类型编号 → 名字。看 initializer 的 data_type 用
_ONNX_DTYPE = {1: 'FP32', 2: 'UINT8', 3: 'INT8', 7: 'INT64', 9: 'BOOL', 10: 'FP16'}


def _tensor_bytes(init) -> int:
    """一个 initializer 实际占多少字节（onnx 存的是序列化后的 raw bytes）"""
    return len(init.raw_data) if init.raw_data else 0


def _report_quantization(fp32_path, int8_path):
    """加载两个 ONNX 图，统计实际发生的量化（以图内容为准，不靠文档推断）。"""
    import onnx
    from collections import Counter

    g32, g8 = onnx.load(str(fp32_path)).graph, onnx.load(str(int8_path)).graph
    ops32 = Counter(n.op_type for n in g32.node)
    ops8 = Counter(n.op_type for n in g8.node)

    n_mm = ops32.get('MatMul', 0)
    n_mm_q = ops8.get('MatMulInteger', 0)
    print(f'\n★ 图上实际发生了什么（把 onnx 图 load 出来数的）')
    print(f'  矩阵乘 MatMul → MatMulInteger：{n_mm} → {n_mm_q}')

    # 剩余 MatMul 按有无权重输入分类：有权重的是投影层，无权重的是激活×激活。
    inits8 = {i.name for i in g8.initializer}
    rest = [n for n in g8.node if n.op_type == 'MatMul']
    with_w = [n for n in rest if any(i in inits8 for i in n.input)]
    no_w = [n for n in rest if not any(i in inits8 for i in n.input)]
    if rest:
        print(f'  剩下 {len(rest)} 个 MatMul 没量化，按「有没有权重」拆开：')
        print(f'    {len(no_w):>3} 个是「激活 × 激活」——两个操作数都是算出来的，'
              f'动态量化没东西可量化')
        print(f'         （BERT 里就是每层的 Q@Kᵀ 和 attn@V）')
        print(f'    {len(with_w):>3} 个仍带权重 —— 这些才是量化器主动跳过的')
        for n in no_w[:2]:
            print(f'         例：{n.name}')

    # 词嵌入表决定压缩比能否达到 4x；RBT3 仅 3 层、词表占比过半，尤其关键。
    for tag, g in (('FP32', g32), ('INT8', g8)):
        for init in g.initializer:
            if 'word_embeddings' in init.name and len(init.dims) == 2:
                print(f'  词嵌入表 [{tag}]：{init.name}')
                print(f'      {_ONNX_DTYPE.get(init.data_type, "?"):>5}  '
                      f'dims={list(init.dims)}  {_tensor_bytes(init) / 1024 ** 2:.1f} MB')


# ==================== 主流程 ====================

def quantize(source: str = 'distilled'):
    """把 source 指定的模型导成 ONNX 并做 INT8 动态量化。

    Args:
        source: 'teacher' 或 'distilled'（见 SRC_DIRS）。

    Returns:
        None；产物写入 model/quantized/<source>/。

    Raises:
        ValueError: source 不在 SRC_DIRS 中。
        FileNotFoundError: 源模型或 label_list.txt 不存在。
    """
    if source not in SRC_DIRS:
        raise ValueError(f'source 只能是 {list(SRC_DIRS)}，收到 {source!r}')

    src_dir = Path(SRC_DIRS[source])
    if not src_dir.exists():
        raise FileNotFoundError(
            f'源模型不存在：{src_dir}\n'
            f'（{"蒸馏学生还没训练出来，先跑 training.model_compress distill" if source == "distilled" else "检查 Config.bert_teacher"}）'
        )

    # 老师和学生各存各的，互不覆盖
    out_dir = Path(Config.model_dir) / 'quantized' / source
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f'源模型 : {src_dir}  ({_mb(src_dir):.1f} MB)')
    print(f'输出到 : {out_dir}\n')

    # ---------- 1. 加载 ----------
    tokenizer = AutoTokenizer.from_pretrained(str(src_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(src_dir))
    model.eval()
    # 导出必须在 CPU 上做（torch.onnx.export 对 GPU 张量支持不稳），之后可移到 GPU 评测。
    model.to('cpu')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    label_list = (src_dir / 'label_list.txt')
    if not label_list.exists():
        raise FileNotFoundError(
            f'{src_dir} 里没有 label_list.txt，没法把预测索引还原成标签。\n'
            f'（train_bert / distill 存模型时都会一起写这个文件）')
    label2id = {n: i for i, n in enumerate(
        label_list.read_text(encoding='utf-8').splitlines())}

    n_params = sum(p.numel() for p in model.parameters())
    n_layers = model.config.num_hidden_layers
    print(f'参数量 : {n_params:,}（{n_layers} 层）   权重本身（FP32）：'
          f'{n_params * 4 / 1024 ** 2:.1f} MB')

    # ---------- 2. 导出 ONNX（FP32）----------
    # 先导 FP32 再量化：FP32 产物用于区分导出误差与量化误差，
    # 且 onnxruntime 的量化工具只接受 FP32 ONNX。
    onnx_fp32 = out_dir / 'model_fp32.onnx'
    dummy = tokenizer(['测试'], return_tensors='pt', max_length=MAX_LEN,
                      padding='max_length', truncation=True)

    print('\n[1/3] 导出 ONNX (FP32) ...')
    t0 = time.perf_counter()
    torch.onnx.export(
        model,
        (dummy['input_ids'], dummy['attention_mask']),
        str(onnx_fp32),
        input_names=['input_ids', 'attention_mask'],
        output_names=['logits'],
        # dynamic_axes：批次与序列长度不写死，避免按 dummy 输入固定为 [1, 32]。
        dynamic_axes={
            'input_ids':      {0: 'batch', 1: 'sequence'},
            'attention_mask': {0: 'batch', 1: 'sequence'},
            'logits':         {0: 'batch'},
        },
        opset_version=14,          # 14 是 BERT 系导出的稳定档位
        do_constant_folding=True,  # 把能提前算的常量折叠掉，图更小
        dynamo=False,              # 用经典导出器；dynamo 那条路对 BERT 还不够稳
    )
    print(f'      完成，{_mb(onnx_fp32):.1f} MB，耗时 {time.perf_counter() - t0:.1f}s')

    # ---------- 3. INT8 动态量化 ----------
    onnx_int8 = out_dir / 'model_int8.onnx'
    print('\n[2/3] INT8 动态量化 ...')
    t0 = time.perf_counter()
    quantize_dynamic(
        model_input=str(onnx_fp32),
        model_output=str(onnx_int8),
        # QUInt8：ONNX Runtime 对 Transformer 的推荐档位（QInt8 精度可能略好但更慢）。
        weight_type=QuantType.QUInt8,
    )
    print(f'      完成，{_mb(onnx_int8):.1f} MB，耗时 {time.perf_counter() - t0:.1f}s')

    # 分词器与配置随产物一起拷贝，目录可独立加载。
    # train_config.json 必须带上：max_len 不一致会静默截断/补齐，导致掉分。
    for name in ['vocab.txt', 'tokenizer.json', 'tokenizer_config.json',
                 'special_tokens_map.json', 'config.json', 'label_list.txt',
                 'train_config.json']:
        src_file = src_dir / name
        if src_file.exists():
            shutil.copy2(src_file, out_dir / name)

    # 记录导出源目录，加载时可由 infer/base.py 检查产物是否过期。
    write_export_stamp(out_dir, src_dir, 'training/model_quantize.py')
    print(f'\n  导出溯源：{EXPORT_STAMP}（源模型指纹，供加载时校验）')

    # ---------- 4. 三方对比 ----------
    print(f'\n[3/3] 评测（同一个验证集、同一个批次顺序），PyTorch 跑在 {device} ...')
    y_true, loader = _load_eval_data(tokenizer, label2id)

    sess_fp32 = ort.InferenceSession(str(onnx_fp32), providers=['CPUExecutionProvider'])
    sess_int8 = ort.InferenceSession(str(onnx_int8), providers=['CPUExecutionProvider'])

    def hit(preds, n):
        return topn_hit(y_true, preds, n)

    results = []

    p_torch, sec = _eval_torch(model, loader, device)
    results.append((f'PyTorch FP32 ({device.type})', _weights_mb(src_dir), p_torch, sec))

    p_fp32, sec = _eval_onnx(sess_fp32, loader)
    results.append(('ONNX    FP32 (cpu)', _mb(onnx_fp32), p_fp32, sec))

    p_int8, sec = _eval_onnx(sess_int8, loader)
    results.append(('ONNX    INT8 (cpu)', _mb(onnx_int8), p_int8, sec))

    # 逐条比对预测：总命中率相同不代表错的是同一批样本。
    n_export_diff = sum(1 for a, b in zip(p_torch, p_fp32) if a != b)
    n_quant_diff = sum(1 for a, b in zip(p_torch, p_int8) if a != b)

    # 单条延迟：仅 ONNX 两行可直接比较（同为 CPU）；PyTorch 行仅作参考。
    one = tokenizer(['这是一条用于测延迟的新闻标题'], return_tensors='pt',
                    max_length=MAX_LEN, padding='max_length', truncation=True)
    lat_torch = _bench_torch(model, one['input_ids'], one['attention_mask'], device)
    lat_fp32 = _bench_onnx(sess_fp32, one['input_ids'], one['attention_mask'])
    lat_int8 = _bench_onnx(sess_int8, one['input_ids'], one['attention_mask'])
    lats = [lat_torch, lat_fp32, lat_int8]

    # ---------- 5. 报告 ----------
    print()
    print('=' * 92)
    print(f'{"模型":<24}{"体积(MB)":>10}{"相对原始":>10}'
          f'{"Top-1命中":>12}{"Top-3命中":>12}{"Top-5命中":>12}{"延迟(ms)":>12}')
    print('-' * 92)
    base_mb = results[0][1]
    for (name, mb, preds, _), lat in zip(results, lats):
        print(f'{name:<24}{mb:>10.1f}{base_mb / mb:>9.2f}x'
              f'{hit(preds, 1):>12.4f}{hit(preds, 3):>12.4f}{hit(preds, 5):>12.4f}'
              f'{lat * 1000:>12.2f}')
    print('=' * 92)
    print('注：延迟只有 ONNX 那两行之间可比（同在 CPU）。PyTorch 行跑在 '
          f'{device.type.upper()} 上，仅作参考。')
    print('    指标用 Top-N 命中率（前 N 个预测里有没有真实标签），'
          '不是单标签的 accuracy —— 本数据集 39% 的样本有多个标签。')

    _report_quantization(onnx_fp32, onnx_int8)

    mb_fp32, mb_int8 = _mb(onnx_fp32), _mb(onnx_int8)
    print(f'\n只看量化这一步（ONNX FP32 → INT8）：{mb_fp32:.1f} → {mb_int8:.1f} MB，'
          f'压缩 {mb_fp32 / mb_int8:.2f}x')
    print(f'  理论极限 4x（每参数 4 字节 → 1 字节），差的那点来自没被量化的算子。')
    print(f'从原始权重算起（{base_mb:.1f} → {mb_int8:.1f} MB）：{base_mb / mb_int8:.2f}x')

    print(f'\n导出损失（PyTorch → ONNX FP32）：Top-5 预测不一致 {n_export_diff} / {len(y_true)} 条')
    if n_export_diff:
        print('  → 不为 0 说明导出过程本身改变了数值（多半是浮点累加顺序变了）。')
        print('    只要 Top-N 命中率不掉就不用管；掉得多的话，问题在导出，不在量化')
    else:
        print('  → 0 条不一致，导出完全无损，后面掉分就全是量化的锅')

    # 差值 = 量化后 - 量化前，正数表示变好。
    acc_base = hit(p_torch, 3)
    acc_int8 = hit(p_int8, 3)
    delta = acc_int8 - acc_base
    print(f'\n量化带来的 Top-3 命中率变化：{delta:+.4f}'
          f'（{acc_base:.4f} → {acc_int8:.4f}），{n_quant_diff} 条预测改变')
    if abs(delta) < 0.002:
        print('  → 基本没动，这次量化是赚的')
    elif delta > 0:
        print('  → 居然还涨了。动态量化里不罕见：INT8 的舍入偶尔起到正则化作用')
    else:
        print(f'  → 掉了 {abs(delta):.4f}。能不能接受，看这个数字和体积/延迟收益的比值')

    print(f'\n产物目录：{out_dir}')
    print('  model_fp32.onnx  未压缩，用来验证导出无损')
    print('  model_int8.onnx  ★ 量化后的模型，部署用这个')
    print(f'\n（全部命中 Top-5 参考：PyTorch {topn_all_hit(y_true, p_torch, 5):.4f} '
          f'/ INT8 {topn_all_hit(y_true, p_int8, 5):.4f}）')


if __name__ == '__main__':
    use_utf8_output()
    # 默认量化蒸馏学生；传 teacher 可量化 BERT 老师，用于对比不同层数的量化收益。
    quantize(sys.argv[1] if len(sys.argv) > 1 else 'distilled')
