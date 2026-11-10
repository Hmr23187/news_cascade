"""给已有 fastText 产物补写类别溯源 sidecar。

sidecar 由 common/provenance.py 在训练时写入；旧产物缺失时加载只能报 unproven。
本脚本只读产物、只写 sidecar，不重训、不改模型。

补写记录 source='backfill'；此后类别清单若被重排，对账仍会报错。

用法：
    python scripts/write_provenance.py [--check]
"""
import sys
from pathlib import Path

# 直接以脚本方式运行时项目根不在 sys.path 上，需在导入项目模块前插入。
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.console import use_utf8_output
from common.provenance import (
    check_provenance, labels_digest, read_provenance, write_provenance,
)
from infer.base import read_label_list
from training.config import LEVELS


def _targets() -> list[tuple]:
    """返回所有已在盘上的 fastText 产物 → [(Level, 路径, 是否多标签)]

    路径从 LEVELS 取，不解析文件名：命名变化时不会静默漏扫产物。
    """
    found = []
    for level in LEVELS.values():
        for multi, path in ((False, level.fasttext),
                            (True, level.fasttext_variant(True))):
            if path.exists():
                found.append((level, path, multi))
    return found


def main() -> int:
    use_utf8_output()

    check_only = '--check' in sys.argv[1:]
    targets = _targets()
    if not targets:
        print('  model/ 下没找到任何 fastText 产物 —— 先训一个再来。')
        print('      python -m training.model_train fasttext')
        return 1

    import fasttext

    print(f'fastText 产物的类别溯源（{len(targets)} 个）'
          f'{"，只对账不写" if check_only else ""}\n')

    bad = 0
    for level, path, multi in targets:
        labels = read_label_list(level.label_file)
        # 产物自身声明的类别数也参与比对，防止它与清单一致、与 sidecar 不一致。
        n_model = len(fasttext.load_model(str(path)).labels)

        tag = '多标签' if multi else '单标签'
        before = read_provenance(path)

        if not check_only:
            write_provenance(path, level.label_file, labels, level.name,
                             source='backfill')

        status, message = check_provenance(path, level.label_file, labels,
                                           n_model=n_model)
        mark = '✅' if status == 'ok' else '⚠️'
        if status != 'ok':
            bad += 1

        # 「写没写」和「写的对不对」是两件事，分开说
        if check_only or status != 'ok':
            note = ''
        elif before and before.get('source') == 'train':
            note = '原有一份训练时写的记录，没动它'
        elif before:
            note = '已有记录，已刷新'
        else:
            note = '已补写'

        print(f'  {mark} {str(path.relative_to(path.parent.parent)):<22} '
              f'{n_model:>4} 类  {tag}  {note}')

        if status == 'ok':
            print(f'       清单指纹 {labels_digest(labels)[:8]}'
                  f'（{level.label_file.name}）')
        else:
            for line in message.splitlines():
                print(f'       {line}')

    print()
    if check_only:
        print('  这批产物对账全都通过。' if not bad
              else f'  ⚠️ 有 {bad} 个对不上，看上面。')
    else:
        print("  补写的是 source='backfill' —— 记的是「今天核对出来是这样」，")
        print("  不是「训练当时就是这样」。下次真训一个模型会写成 'train'。")
        print('  再验一遍：python scripts/write_provenance.py --check')
    return 1 if bad else 0


if __name__ == '__main__':
    raise SystemExit(main())
