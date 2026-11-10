"""测量各级模型的真实单条耗时 —— 级联省算力的立论依据，不能靠估算

用法：python -m tools.time_tiers [n=256]

在跑评测的同一台机器上测量，只测 Top-1（级联第二三级均为单模型 gate，不看 Top-N）。
"""
import os
import sys
import time

# 必须在 import torch 之前清空，强制 CPU 推理：
# 部署镜像只有 ONNX、全链路 CPU，只有在 CPU 上量出的耗时比才有意义。
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import infer  # noqa: E402  （须在设置环境变量之后导入）
from common.console import use_utf8_output  # noqa: E402
from training.config import Config  # noqa: E402


def _bench(model, texts, rounds=3):
    """跑 rounds 轮取最快值，排除偶发抢占"""
    best = float('inf')
    for _ in range(rounds):
        start = time.perf_counter()
        model(texts, top_n=1)
        best = min(best, time.perf_counter() - start)
    return best


def main():
    use_utf8_output()
    n = 256
    for item in sys.argv[1:]:
        key, sep, value = item.partition('=')
        if key == 'n' and sep:
            n = int(value)

    # 用真实语料，长度分布才真实（BERT 耗时随 token 数增长）
    from training.dataset import load_corpus
    corpus = load_corpus(Config.l1_valid_file)
    texts = [text for _, text in corpus[:n]]

    slots = [
        ('fasttext', '第一级', Config.model_dir / 'ft_L1.bin'),
        # 指 ONNX 版而非 textcnn_L1.pt：量的是线上实际运行的进程；两者输出一致，但速度不同。
        ('textcnn',  '第一级', Config.textcnn_onnx),
        ('student',  '第二级', Config.model_dir / 'quantized' / 'distilled'),
        ('teacher',  '第三级', Config.bert_teacher_onnx),
    ]

    # 全部量完再统一打印：「相对老师」需要老师耗时作分母
    timings = []
    for name, tier, path in slots:
        if not path.exists():
            print(f'  ⚠ {name} 产物不存在，跳过：{path}')
            continue
        model = infer.build(name, path)
        model([texts[0]], top_n=1)          # 预热：触发惰性加载与图优化
        timings.append((name, tier, _bench(model, texts)))

    teacher = next((s for name, _, s in timings if name == 'teacher'), None)
    print(f'\n  {n} 条真实语料，各跑 3 轮取最快一轮'
          f'（CPU-only，见文件开头的说明）\n')
    print(f'  {"模型":<10}{"级":<8}{"总耗时(s)":>12}{"单条(ms)":>12}{"相对老师":>12}')
    print('  ' + '-' * 52)
    for name, tier, seconds in timings:
        ratio = f'{seconds / teacher:.3f}×' if teacher else '—'
        print(f'  {name:<10}{tier:<8}{seconds:>12.3f}'
              f'{seconds / n * 1000:>12.2f}{ratio:>12}')

    print('''
  ★ 这个比值是「同级联为什么能省算力」的依据，写进文档时要连**机器**一起写 ——
    换成 GPU 或者换台 CPU，比值会变（int8 在 CPU 上的加速比在 GPU 上不成立）。''')


if __name__ == '__main__':
    main()
