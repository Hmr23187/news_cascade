"""导出「级联值不值」的统计 JSON，供前端画图。

三张图的数据为只读静态网格，随前端打包，滑块查表即可，无后端依赖；
meta.artifacts 记录产物来源以便识别过期数据。图上与线上共用 run_cascade，
每个网格点都带完整四段流量，保证各图口径一致。

用法：
    python scripts/export_analytics.py [--check]

前置：model/cache/preds_L1_valid.pkl 已生成（python -m training.model_eval split=valid）。
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from common.cascade import DEFAULT_ESCALATE_AT, DEFAULT_REJECT_BELOW, build_stages
from common.console import use_utf8_output
from eval.risk_coverage import hit_mask, oracle_upper_bound
from training.config import Config
from training.model_eval import (
    MODEL_SLOTS, TIER1, TIER2, _CannedModel, _run_and_score,
    collect_predictions,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'front' / 'src' / 'data' / 'analytics.json'

# 校准图使用 student：ESCALATE_AT = 0.70 取自它的置信度，
# 在该模型上评估校准最有直接意义。
CALIBRATION_SLOT = 'student'
N_BINS = 10

# 槽位 → 展示名；中文名属于界面展示，不放进评测模块。
SLOT_ZH = {
    'fasttext': 'fastText',
    'textcnn': 'TextCNN',
    'student': 'RBT3（蒸馏 + int8）',
    'teacher': 'BERT int8',
}

# 滑块扫 ESCALATE_AT；REJECT_BELOW 固定，两个都动会变成二维曲面。
GRID_START, GRID_STOP, GRID_STEP = 0.30, 0.99, 0.03


def _corners(rows: list) -> tuple:
    """把每条结果的 Top-N 折成 Top-1 标签与 Top-1 置信度

    空行折成 '' / 0.0 而不是跳过，保证各模型分母一致。
    """
    top1 = [row[0]['label'] if row else '' for row in rows]
    conf = [float(row[0]['prob']) if row else 0.0 for row in rows]
    return np.array(top1), np.array(conf, dtype=float)


def calibration(rows: list, y_true: list) -> dict:
    """置信度分桶 → 每桶的实际正确率

    横轴按置信度等分 10 桶，纵轴为桶内 Top-1 命中率；按命中率分桶会
    得到人为单调的曲线，无法说明校准问题。
    """
    top1, conf = _corners(rows)
    hit = hit_mask(top1.tolist(), y_true)

    edges = np.linspace(0.0, 1.0, N_BINS + 1)
    bins = []
    for i in range(N_BINS):
        lo, hi = float(edges[i]), float(edges[i + 1])
        # 最后一桶要闭区间，否则 conf == 1.0 的样本哪儿都不落
        if i == N_BINS - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        n = int(mask.sum())
        bins.append({
            'lo': round(lo, 2), 'hi': round(hi, 2), 'n': n,
            'share': round(n / len(conf), 4) if len(conf) else 0.0,
            # 桶内无样本时给 None 而非 0：0 会被读成「一条都没判对」。
            'acc': round(float(hit[mask].mean()), 4) if n else None,
            'mean_conf': round(float(conf[mask].mean()), 4) if n else None,
        })
    return {'bins': bins, 'n': int(len(conf))}


def _segments(results: list, y_true: list) -> list:
    """按「谁拍板」把结果分成 l1 / l2 / l3 / rejected 四段

    「谁拍板」与「谁跑了」口径不同：走到第三级又被拒识的样本同样消耗
    教师算力，故教师流量 = l3 + 拒识，成本账按后者计算。
    """
    def decider(result):
        if result['decision'] == 'rejected':
            return 'rejected'
        return result['trace'][-1]['stage']

    seg_defs = [
        ('l1', '第一级采信', 'fastText + TextCNN'),
        ('l2', '第二级采信', 'RBT3（蒸馏 + int8）'),
        ('l3', '第三级采信', 'BERT int8'),
        ('rejected', '拒识 · 转人工', '转人工复核'),
    ]

    total = len(results)
    out = []
    for key, zh, cost in seg_defs:
        picked = [(r, y) for r, y in zip(results, y_true) if decider(r) == key]
        n = len(picked)
        if key == 'rejected':
            acc = None          # 拒识没有「答对」这回事，别编一个
        else:
            hit = hit_mask([r['labels'][0]['label'] if r['labels'] else ''
                            for r, _ in picked], [y for _, y in picked])
            acc = round(float(hit.mean()), 4) if n else None
        out.append({
            'key': key, 'zh': zh, 'cost': cost,
            'n': n, 'share': round(n / total, 4) if total else 0.0, 'acc': acc,
        })
    return out


def risk_coverage(ctx: dict, y_true: list) -> dict:
    """扫 ESCALATE_AT → 每个点的准确率 / 教师流量 / 拒识率 / 四段流量

    横轴为教师流量，纵轴为系统准确率 answered_acc（拒识不进分母），
    与文档口径一致；overall_acc（拒识算错）仅作对账用。
    """
    texts = [text for _, text in ctx['corpus']]
    models = {
        'fasttext': _CannedModel('fasttext', texts, ctx['ft_rows']),
        'textcnn':  _CannedModel('textcnn',  texts, ctx['cnn_rows']),
        'student':  _CannedModel('student',  texts, ctx['stu_rows']),
        'teacher':  _CannedModel('teacher',  texts, ctx['tea_rows']),
    }

    points = []
    grid = np.arange(GRID_START, GRID_STOP + 1e-9, GRID_STEP)
    # 默认点必须精确落在网格上，避免滑块显示值与线上生效值不一致。
    grid = sorted({round(float(g), 3) for g in grid} | {DEFAULT_ESCALATE_AT})

    for ea in grid:
        stages = build_stages(ea, DEFAULT_REJECT_BELOW)
        score = _run_and_score(texts, models, stages, y_true)
        points.append({
            'escalate_at': round(float(ea), 3),
            'answered_acc': round(score['answered_acc'], 4),
            'overall_acc': round(score['overall_acc'], 4),
            'teacher_traffic': round(score['last_stage_traffic'], 4),
            'segments': _segments(score['results'], y_true),
        })

    return {
        'points': points,
        'fixed': {'reject_below': DEFAULT_REJECT_BELOW},
        'reference': {
            # 三个参照系均从同一份缓存现算，避免硬编码数值过期。
            # 老师单模型不带拒识出口，即 BERT 全量 Top-1 命中率。
            'teacher_alone': round(float(hit_mask(
                ctx['tea_pred'], y_true).mean()), 4),
            'first_tier': round(float(hit_mask(
                ctx['ft_pred'], y_true).mean()), 4),
            'oracle': round(float(oracle_upper_bound(
                ctx[TIER1], ctx[TIER2], y_true)['oracle']), 4),
        },
    }


def _stamp(ctx: dict) -> dict:
    """记录本 JSON 对应的产物版本 → 写入 meta.artifacts

    缓存不进版本库而 JSON 进，需记录产物路径与 mtime 以说明数据来源；
    不记 sha256：产物共一百多 MB，逐次读取不划算，精确对账以缓存 pkl
    内的 stamp 为准。
    """
    out = {}
    for slot, (prefix, _) in MODEL_SLOTS.items():
        path = Path(ctx.get(f'{prefix}_path', ''))
        if not path.exists():
            continue
        stat = path.stat()
        # 目录型产物的 mtime 会随原地覆盖变化，仅供人查看，不参与判断。
        out[slot] = {
            'path': str(path.relative_to(ROOT)).replace('\\', '/'),
            'mtime': int(stat.st_mtime),
        }
    return out


def main() -> int:
    use_utf8_output()
    check_only = '--check' in sys.argv[1:]

    print('读预测缓存（`collect_predictions` 会自己判断新不新鲜）…')
    ctx = collect_predictions(Config.l1_valid_file)
    y_true = ctx['y_true']
    print(f'  验证集 {len(y_true):,} 条')

    prefix = MODEL_SLOTS[CALIBRATION_SLOT][0]

    print('算三张图…')
    cal = calibration(ctx[f'{prefix}_rows'], y_true)
    rc = risk_coverage(ctx, y_true)

    # 默认点：滑块初始停的地方，也是线上此刻生效的那个点
    here = [p for p in rc['points']
            if abs(p['escalate_at'] - DEFAULT_ESCALATE_AT) < 1e-9]
    here = here[0] if here else rc['points'][-1]

    payload = {
        'meta': {
            'split': 'valid',
            'n': len(y_true),
            'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'generator': 'scripts/export_analytics.py',
            'thresholds': {'escalate_at': DEFAULT_ESCALATE_AT,
                           'reject_below': DEFAULT_REJECT_BELOW},
            # 溯源：记录本 JSON 由哪些产物计算得出。
            'artifacts': _stamp(ctx),
            'calibration_model': {
                'slot': CALIBRATION_SLOT,
                'zh': SLOT_ZH[CALIBRATION_SLOT],
            },
            'note': ('本文件由脚本生成，不要手改。重跑：'
                     'python scripts/export_analytics.py'),
        },
        'calibration': cal,
        'risk_coverage': rc,
    }

    # ---------- 自检：三张图的数需能互相印证 ----------
    # 数值对不上时界面不会报错，只能在导出阶段校验。
    problems = []
    n_bins = sum(b['n'] for b in cal['bins'])
    if n_bins != cal['n']:
        problems.append(f'分桶加起来 {n_bins:,} 条，总数是 {cal["n"]:,} 条')

    for point in rc['points']:
        ea = point['escalate_at']
        segs = point['segments']
        total = sum(s['share'] for s in segs)
        if abs(total - 1.0) > 1e-3:
            problems.append(f'升级线 {ea}：四段流量加起来是 {total:.4f}，不是 1')
        # 教师流量 = l3 + 拒识（拒识只可能发生在最后一级，见 _segments）。
        # 用整数条数现算，避免取整后的 share 相加产生假报；容差 1e-4。
        want = (segs[2]['n'] + segs[3]['n']) / len(y_true)
        if abs(point['teacher_traffic'] - want) > 1e-4:
            problems.append(
                f'升级线 {ea}：教师流量 {point["teacher_traffic"]:.4f} ≠ '
                f'(l3 {segs[2]["n"]:,} + 拒识 {segs[3]["n"]:,}) / '
                f'{len(y_true):,} = {want:.4f}')

    if not any(abs(p['escalate_at'] - DEFAULT_ESCALATE_AT) < 1e-9
               for p in rc['points']):
        problems.append(f'网格里没有 {DEFAULT_ESCALATE_AT} 这个点')

    print()
    print(f'  校准（{SLOT_ZH[CALIBRATION_SLOT]}）：'
          f'{sum(1 for b in cal["bins"] if b["n"])} 个非空桶，'
          f'满分桶占 {cal["bins"][-1]["share"]:.1%}')
    print(f'  风险-覆盖率：{len(rc["points"])} 个点，'
          f'扫描 {rc["points"][0]["escalate_at"]} → {rc["points"][-1]["escalate_at"]}')
    print(f'  默认点（升级线 {here["escalate_at"]}）：'
          + '  '.join(f'{s["zh"]} {s["share"]:.2%}' for s in here['segments']))
    print(f'    系统准确率 {here["answered_acc"]:.4f}'
          f'   教师流量 {here["teacher_traffic"]:.2%}'
          f'   拒识率 {here["segments"][3]["share"]:.2%}')
    print(f'    参照：老师单模型 {rc["reference"]["teacher_alone"]:.4f}'
          f'（教师流量 100%）  理论上限 {rc["reference"]["oracle"]:.4f}')

    if problems:
        print('\n  ⚠️ 自检没过：')
        for line in problems:
            print(f'      {line}')
        return 1
    print('\n  ✅ 自检通过（分桶不漏样本、每点四段流量加起来是 1、'
          '教师流量 = l3 + 拒识）')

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
