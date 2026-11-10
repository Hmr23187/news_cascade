"""model_compress - 模型压缩（知识蒸馏 + 量化）

蒸馏：BERT 当老师教 RBT3，参数量真实减少（102.3M → 38.5M，层数 12 → 3）。
量化：参数精度从 32 位降到 8 位，参数量不变、单参数占用变小。两者可叠加。

多标签蒸馏用逐类独立的二元蒸馏（sigmoid + BCEWithLogits），
软损失乘 T 而非 T²：sigmoid 没有归一化项，链式法则只带一个 1/T。

运行：
    python -m training.model_compress distill [key=value ...]
量化（ONNX + INT8）在 training/model_quantize.py，与本文件代码零重叠。
"""
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from common.console import use_utf8_output
from training.config import Config
from training.dataset import load_label_list, tokenize_corpus_multilabel
from training.model_train import _eval_bert


def distill(student_dir=None, teacher_dir=None, out_dir=None,
            epochs: int = 4, temperature: float = 4.0, alpha: float = 0.7,
            batch_size: int = 256, lr: float = 5e-4, max_len: int = 32,
            max_train: int = 0, max_valid: int = 0, seed: int = 42,
            resume: bool = True) -> dict:
    """把 BERT（老师）蒸馏到 RBT3（学生），多标签版。

    student_dir 学生起点（model/rbt3_student）；teacher_dir 老师权重；
    out_dir 产物目录（model/rbt3_distilled），与起点分开以免覆盖。
    学生必须显式传 num_labels；与老师共用分词器；按验证集指标存最好轮。

    Args:
        student_dir: 学生起点目录；缺省 Config.bert_student。
        teacher_dir: 老师权重目录；缺省 Config.bert_teacher。
        out_dir: 产物目录；缺省 Config.bert_distilled。
        epochs: 训练轮数。
        temperature: 蒸馏温度。
        alpha: 软标签损失权重，硬标签为 1 - alpha。
        batch_size: 批大小。
        lr: 学习率。
        max_len: 截断与补齐长度。
        max_train: 最多使用的训练样本数，0 表示全量。
        max_valid: 最多使用的验证样本数，0 表示全量。
        seed: 随机种子。
        resume: 是否从断点续训。

    Returns:
        含 best_epoch / valid_top3 的字典，与 train_bert 同形。
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        raise SystemExit('蒸馏要跑几十万步，CPU 上跑不动。先把 CUDA 环境配好。')

    student_dir = Path(student_dir or Config.bert_student)
    teacher_dir = Path(teacher_dir or Config.bert_teacher)
    out_dir = Path(out_dir or Config.bert_distilled)
    for tag, d in (('学生起点', student_dir), ('老师权重', teacher_dir)):
        if not d.exists():
            raise FileNotFoundError(f'{tag}不存在：{d}')
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)

    label_list = load_label_list(Config.l1_class_file)
    label2id = {name: i for i, name in enumerate(label_list)}
    n_labels = len(label_list)

    print('=' * 70)
    print('知识蒸馏（BERT-base → RBT3，多标签 BCE）')
    print('=' * 70)
    print(f'  老师        {teacher_dir.name}')
    print(f'  学生起点    {student_dir.name}')
    print(f'  产物        {out_dir}')
    print(f'  类别数      {n_labels}')
    print(f'  超参        epochs={epochs} batch={batch_size} lr={lr} '
          f'T={temperature} alpha={alpha} max_len={max_len} seed={seed}')
    if max_train:
        print(f'  ★ 只用前 {max_train:,} 条训练（调试用，不是完整训练）')

    # ---------- 分词器 ----------
    # 两个模型词表相同（21128 词），共用老师的 tokenizer。
    tokenizer = AutoTokenizer.from_pretrained(str(teacher_dir))

    # ---------- 老师 ----------
    print('\n[1/4] 载入老师')
    teacher = AutoModelForSequenceClassification.from_pretrained(
        str(teacher_dir), num_labels=n_labels,
        problem_type='multi_label_classification').to(device)
    # eval 模式关闭 dropout：老师每次必须给出相同答案，否则学生在学噪声。
    teacher.eval()
    # 老师只提供目标分布，不参与梯度更新；显式冻结参数，防止误改。
    for param in teacher.parameters():
        param.requires_grad = False

    # ---------- 学生 ----------
    print('[2/4] 载入学生')
    student = AutoModelForSequenceClassification.from_pretrained(
        str(student_dir), num_labels=n_labels,
        problem_type='multi_label_classification').to(device)
    student.train()

    n_tea = sum(p.numel() for p in teacher.parameters())
    n_stu = sum(p.numel() for p in student.parameters())
    print(f'      老师 {n_tea / 1e6:.1f}M 参数 → 学生 {n_stu / 1e6:.1f}M 参数'
          f'（压到 {n_stu / n_tea:.1%}，层数 {teacher.config.num_hidden_layers}'
          f' → {student.config.num_hidden_layers}）')

    # ---------- 数据 ----------
    print('\n[3/4] 切数据')
    t0 = time.time()
    train_ids, train_mask, train_labels, train_true = tokenize_corpus_multilabel(
        Config.l1_train_file, tokenizer, label2id,
        max_len=max_len, max_samples=max_train)
    print(f'      训练集 {len(train_true):,} 条，{time.time() - t0:.0f}s')

    t0 = time.time()
    valid_ids, valid_mask, _, valid_true = tokenize_corpus_multilabel(
        Config.l1_valid_file, tokenizer, label2id,
        max_len=max_len, max_samples=max_valid)
    print(f'      验证集 {len(valid_true):,} 条，{time.time() - t0:.0f}s')

    train_ds = TensorDataset(torch.from_numpy(train_ids),
                             torch.from_numpy(train_mask),
                             torch.from_numpy(train_labels))
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                        num_workers=0, pin_memory=True, drop_last=True,
                        generator=torch.Generator().manual_seed(seed))

    optimizer = AdamW(student.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * 0.1), total_steps)
    scaler = torch.amp.GradScaler('cuda')

    # ---------- 断点续训 ----------
    # 存每轮结束的完整状态（权重 + 优化器动量 + 调度器与 scaler 进度）。
    # 动量必须一起存：从零开始会让前几百步明显回退。
    state_file = out_dir / 'train_state.pt'
    start_epoch, best_top3, best_epoch, done_epochs = 1, -1.0, 0, 0
    if state_file.exists():
        if not resume:
            print(f'      resume=0 —— 忽略 {state_file.name}，从头训')
        else:
            state = torch.load(state_file, map_location=device,
                               weights_only=False)
            student.load_state_dict(state['model'])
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

    print(f'      学生 {total_steps:,} 步（{len(loader):,} 步/轮 × {epochs} 轮）')

    if start_epoch > epochs:
        print(f'\n  已经训满 {done_epochs} 轮，而这次要求 {epochs} 轮 —— 没有要做的。')
        print(f'  要接着往下训：加大 epochs（例：epochs={done_epochs + 2}）')
        return {'best_epoch': best_epoch, 'valid_top3': best_top3}

    # ---------- 蒸馏 ----------
    print('\n[4/4] 蒸馏')
    log_every = max(1, len(loader) // 10)

    for epoch in range(start_epoch, epochs + 1):
        student.train()
        t0 = time.time()
        run_loss = run_hard = run_soft = 0.0

        for step, (batch_ids, batch_mask, batch_y) in enumerate(loader, start=1):
            batch_ids = batch_ids.to(device, non_blocking=True)
            batch_mask = batch_mask.to(device, non_blocking=True).long()
            batch_y = batch_y.to(device, non_blocking=True).float()

            optimizer.zero_grad(set_to_none=True)

            # ========== 第一步：两边各跑一次前向 ==========
            with torch.amp.autocast('cuda', dtype=torch.float16):
                stu_logits = student(input_ids=batch_ids,
                                     attention_mask=batch_mask).logits
                # 老师只出答案、不记计算图；inference_mode 比 no_grad 更彻底，
                # 连 autograd 版本计数都关掉，更快也更省显存。
                with torch.inference_mode():
                    tea_logits = teacher(input_ids=batch_ids,
                                         attention_mask=batch_mask).logits

            # 转回 fp32 再算损失：BCE 含 log/exp，fp16 下容易溢出成 nan。
            stu_logits = stu_logits.float()
            tea_logits = tea_logits.float()

            # ========== 第二步：hard loss（跟真实标签比）==========
            # 真实标签是多标签 → multi-hot + BCE，不能换成交叉熵
            loss_hard = F.binary_cross_entropy_with_logits(stu_logits, batch_y)

            # ========== 第三步：soft loss（跟老师的分布比）==========
            # 老师给的是每类一个概率（软标签），含硬标签没有的类间关系
            # （暗知识），多标签任务里这种共现信息尤其有价值。
            # 温度 T 把分布拉平、浮出小概率类；末尾乘 T 还原梯度量级
            # （sigmoid 只带一个 1/T）。
            p_tea = torch.sigmoid(tea_logits / temperature)
            loss_soft = F.binary_cross_entropy_with_logits(
                stu_logits / temperature, p_tea) * temperature

            # ========== 第四步：加权求和 ==========
            # alpha=0.7 时七成跟老师学、三成跟真实标签学。保留 hard loss
            # 是因为老师也会错；真实标签是锚，防止把老师的错误一起学过来。
            loss = (1.0 - alpha) * loss_hard + alpha * loss_soft

            # ========== 第五步：回传 ==========
            # 梯度只沿学生计算图回传；老师被 inference_mode 和
            # requires_grad=False 挡住。
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            run_loss += loss.item()
            run_hard += loss_hard.item()
            run_soft += loss_soft.item()

            if step % log_every == 0 or step == len(loader):
                elapsed = time.time() - t0
                eta = elapsed / step * (len(loader) - step)
                print(f'      epoch {epoch}  {step:,}/{len(loader):,}  '
                      f'loss {run_loss / step:.4f} '
                      f'(hard {run_hard / step:.4f} + soft {run_soft / step:.4f})  '
                      f'{elapsed:.0f}s  剩 {eta / 60:.0f} 分钟')

        print(f'    → epoch {epoch} 蒸馏完，均 loss {run_loss / len(loader):.4f}，'
              f'用时 {(time.time() - t0) / 60:.1f} 分钟')

        # 每轮验证：loss 降不等于指标升，模型可能只是在背训练集。
        metrics, _ = _eval_bert(student, valid_ids, valid_mask, valid_true,
                                label_list)
        print(f'      [验证集] Top-1 {metrics["top1"]:.4f}  '
              f'Top-3 {metrics["top3"]:.4f}  Top-5 {metrics["top5"]:.4f}  '
              f'全部命中 Top-3 {metrics["top3_all"]:.4f}')

        if metrics['top3'] > best_top3:
            best_top3 = metrics['top3']
            best_epoch = epoch
            student.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
            (out_dir / 'label_list.txt').write_text(
                '\n'.join(label_list), encoding='utf-8')
            (out_dir / 'train_config.json').write_text(json.dumps({
                'best_epoch': epoch, 'valid_top3': round(metrics['top3'], 4),
                'valid_top1': round(metrics['top1'], 4),
                'samples': len(train_true), 'labels': n_labels,
                'epochs': epochs, 'batch_size': batch_size, 'lr': lr,
                'temperature': temperature, 'alpha': alpha,
                'max_len': max_len, 'seed': seed,
                'teacher': teacher_dir.name,
            }, ensure_ascii=False, indent=2), encoding='utf-8')
            print(f'      ★ 验证集最好，已存到 {out_dir}')

        torch.save({'epoch': epoch, 'model': student.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'scaler': scaler.state_dict(),
                    'best_top3': best_top3, 'best_epoch': best_epoch},
                   state_file)
        print(f'      断点已存（下一轮从这里接着跑）')

    print(f'\n蒸馏结束。学生最好一轮（第 {best_epoch} 轮）验证集 Top-3 {best_top3:.4f}')
    print(f'  老师在同一验证集上的成绩见 docs/实验记录.md，可以对比掉了多少')
    return {'best_epoch': best_epoch, 'valid_top3': best_top3}


def main():
    use_utf8_output()          # 见 common/console.py
    target = sys.argv[1] if len(sys.argv) > 1 else ''
    if target == 'distill':
        # 超参用 key=value 覆盖，和 model_train.py 一个风格
        int_keys = ('epochs', 'batch_size', 'max_len', 'max_train',
                    'max_valid', 'seed')
        float_keys = ('lr', 'temperature', 'alpha')
        kwargs = {}
        for item in sys.argv[2:]:
            key, sep, value = item.partition('=')
            if not sep:
                raise SystemExit(f'参数要写成 key=value 的形式：{item}')
            if key in int_keys:
                kwargs[key] = int(value)
            elif key in float_keys:
                kwargs[key] = float(value)
            elif key == 'resume':
                kwargs[key] = value not in ('0', 'false', 'False', 'no')
            else:
                raise SystemExit(f'不认识这个参数：{key}')
        distill(**kwargs)
    else:
        print(__doc__)
        raise SystemExit('用法：python -m training.model_compress distill [key=value ...]\n'
                         '量化请用：python -m training.model_quantize [teacher|distilled]')


if __name__ == '__main__':
    main()
