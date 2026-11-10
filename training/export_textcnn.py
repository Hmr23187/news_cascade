"""export_textcnn - 把 TextCNN 导出成 ONNX

生产镜像不装 torch，只带 onnxruntime；导出后用整个验证集逐条比对
torch 版与 ONNX 版的 Top-5，作为「导出没有改变模型行为」的证据
（掩码 max pooling 与空文本兜底两处最易出现数值差异）。

运行：python -m training.export_textcnn
"""
import json
import shutil
import sys
import time

import numpy as np
import torch

from common.console import use_utf8_output
from eval.metrics import topn_hit
from infer.base import EXPORT_STAMP, build, write_export_stamp
from infer.textcnn_model import META_FILE, VOCAB_FILE
from training.config import Config

MAX_LEN_FALLBACK = 32   # 产物里没记 max_len 时才用它（不该发生）


def _load_checkpoint(path):
    checkpoint = torch.load(str(path), map_location='cpu', weights_only=True)
    hparams = checkpoint['hparams']
    print(f'  checkpoint : {path.name}（{path.stat().st_size / 1024 / 1024:.1f} MB）')
    print(f'  词表 {len(checkpoint["vocab"]):,} 词 · 类别 {len(checkpoint["labels"])} 个'
          f' · max_len {hparams.get("max_len")}')
    return checkpoint, hparams


def export(src: 'Config.textcnn_l1', out_dir) -> int:
    """把 TextCNN checkpoint 导出为 ONNX，并写侧车文件。

    网络定义统一从 infer/textcnn_net.py 取：训练、导出、离线推理必须是同一个类。
    只导权重不够：输出编号只对应训练时那份词表和类别清单，
    拿错版本会整体错位且不报错。

    Args:
        src: TextCNN checkpoint 路径。
        out_dir: ONNX 产物目录。

    Returns:
        训练时使用的 max_len；调用方随后可用 verify() 比对数值。

    Raises:
        SystemExit: checkpoint 不存在。
    """
    from infer.textcnn_net import TextCNN

    print('=' * 74)
    print('TextCNN → ONNX')
    print('=' * 74)

    if not src.exists():
        raise SystemExit(f'找不到 checkpoint：{src}\n'
                         f'先训练：python -m training.model_train textcnn')

    checkpoint, hparams = _load_checkpoint(src)
    vocab, labels = checkpoint['vocab'], checkpoint['labels']
    max_len = int(hparams.get('max_len', MAX_LEN_FALLBACK))

    model = TextCNN(len(vocab), len(labels), hparams['embed_dim'],
                    hparams['num_filters'], tuple(hparams['kernel_sizes']),
                    hparams['dropout'])
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()            # 必须 eval：否则 Dropout 仍开启，导出的是带随机性的图

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_file = out_dir / 'model.onnx'

    # dummy input 用训练时的定长：TextCNN 掩码依赖固定 L，
    # 动态长度会在卷积输出长度处对不上。
    dummy = torch.zeros(1, max_len, dtype=torch.long)
    print(f'\n[1/3] 导出 ONNX ...')
    start = time.perf_counter()
    torch.onnx.export(
        model, dummy, str(onnx_file),
        input_names=['input_ids'], output_names=['logits'],
        # 只把批次维声明为动态；序列长度必须写死，掩码按卷积输出长度
        # 与固定 L 的关系切分，动态 L 会切不准。
        dynamic_axes={'input_ids': {0: 'batch'}, 'logits': {0: 'batch'}},
        opset_version=14,          # 和 model_quantize 那边一致
        do_constant_folding=True,
        # dynamo=False：新导出器依赖 onnxscript，环境未安装；
        # 经典导出器对这几个模型已够用。
        dynamo=False,
    )
    print(f'      完成，{onnx_file.stat().st_size / 1024 / 1024:.1f} MB，'
          f'耗时 {time.perf_counter() - start:.1f}s')

    # ---------- 侧车文件 ----------
    # 只导权重不够：输出编号只对应训练时那份词表和类别清单，
    # 拿错版本会整体错位且不报错。
    print(f'\n[2/3] 写侧车文件 ...')
    (out_dir / META_FILE).write_text(json.dumps({
        'max_len': max_len,
        'embed_dim': hparams['embed_dim'],
        'num_filters': hparams['num_filters'],
        'kernel_sizes': list(hparams['kernel_sizes']),
        'dropout': hparams['dropout'],
        'labels': labels,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    # 行号即编号 —— 和 fastText 的类别清单同一套约定
    (out_dir / VOCAB_FILE).write_text('\n'.join(vocab), encoding='utf-8')
    # 记录源 checkpoint 指纹；重训后未重导时，infer/base.py::warn_if_export_stale 会告警。
    write_export_stamp(out_dir, src, 'training/export_textcnn.py')
    print(f'      {META_FILE}（超参 + {len(labels)} 个类别）')
    print(f'      {VOCAB_FILE}（{len(vocab):,} 行，行号即编号）')
    print(f'      {EXPORT_STAMP}（源模型指纹，供加载时校验）')

    return max_len


def verify(out_dir) -> None:
    """在验证集上逐条比对 torch 版和 ONNX 版：「导出成功」不等于数值一致。"""
    from training.dataset import load_corpus

    print(f'\n[3/3] 比对（整个验证集）...')
    corpus = load_corpus(Config.l1_valid_file)
    texts = [text for _, text in corpus]
    y_true = [set(labels) for labels, _ in corpus]

    torch_model = build('textcnn', Config.textcnn_l1)
    onnx_model = build('textcnn', out_dir)

    print(f'  torch 版（{Config.textcnn_l1.name}）推理中 ...')
    start = time.perf_counter()
    p_torch, _, top_torch = torch_model.top1(texts, top_n=5)
    sec_torch = time.perf_counter() - start
    print(f'  ONNX 版（{out_dir.name}/）推理中 ...')
    start = time.perf_counter()
    p_onnx, _, top_onnx = onnx_model.top1(texts, top_n=5)
    sec_onnx = time.perf_counter() - start

    n_top1_diff = sum(1 for a, b in zip(p_torch, p_onnx) if a != b)
    n_top5_diff = sum(1 for a, b in zip(top_torch, top_onnx) if a != b)

    print(f'\n{"":<14}{"Top-1":>10}{"Top-3":>10}{"Top-5":>10}{"耗时(s)":>12}')
    print('  ' + '-' * 56)
    print(f'{"torch":<14}{topn_hit(y_true, top_torch, 1):>10.4f}'
          f'{topn_hit(y_true, top_torch, 3):>10.4f}'
          f'{topn_hit(y_true, top_torch, 5):>10.4f}{sec_torch:>12.1f}')
    print(f'{"ONNX":<14}{topn_hit(y_true, top_onnx, 1):>10.4f}'
          f'{topn_hit(y_true, top_onnx, 3):>10.4f}'
          f'{topn_hit(y_true, top_onnx, 5):>10.4f}{sec_onnx:>12.1f}')

    print(f'\n逐条比对：Top-1 不一致 {n_top1_diff} / {len(texts)} 条，'
          f'Top-5 不一致 {n_top5_diff} 条')
    if n_top1_diff == 0:
        print('  → Top-1 完全一致，导出没有改变模型行为')
    else:
        print(f'  → ⚠ 有 {n_top1_diff} 条 Top-1 变了。'
              f' 先看指标掉了多少：')
        print('     只掉千分之几 → 多半是浮点累加顺序，可以接受；')
        print('     掉得多     → 问题在导出（掩码池化那一段最可疑），不要部署')
    if sec_onnx > 0:
        ratio = sec_torch / sec_onnx
        # 用「倍速」而不说「快 N 倍」：比值可能小于 1（ONNX 更慢），避免读反。
        print(f'\n速度：ONNX 是 torch 的 {ratio:.2f} 倍速'
              f'（同一台机器、CPU、同一批数据）')
        if ratio < 1:
            print('  → ONNX 这里**更慢**，这是预期的，不是导出没导好：')
            print('      TextCNN 是 32 个 token 上的 4 个小卷积，张量小到')
            print('      onnxruntime 的逐算子调度开销盖过了算术本身；而 torch 的')
            print('      conv 直接进 MKL-DNN，少一层间接。ONNX 的优势在')
            print('      **大矩阵乘**上 —— BERT 那两级才是它的主场（那里 3.6 倍）。')
            print('      这一级导 ONNX 的目的是**去掉 torch 依赖**，不是提速。')


def main():
    use_utf8_output()
    out_dir = Config.textcnn_onnx
    for item in sys.argv[1:]:
        if item == '--verify-only':
            verify(out_dir)
            return
        raise SystemExit('用法：python -m training.export_textcnn [--verify-only]')

    export(Config.textcnn_l1, out_dir)
    verify(out_dir)

    print(f'''
{'=' * 74}
产物：{out_dir}
    model.onnx          部署用（onnxruntime，不需要 torch）
    {META_FILE}
    {VOCAB_FILE}

下一步：
    1. 把 Config.textcnn_l1 / TEXTCNN_L1 指向这个目录
       （评测和线上都指过来，否则又是「测的和跑的不是一个东西」）
    2. pytest tests/test_infer.py -v   ← 确认四个模型都不依赖 torch''')


if __name__ == '__main__':
    main()
