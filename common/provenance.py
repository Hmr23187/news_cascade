"""
provenance - 记录并校验「产物照哪份类别清单训练」

fastText 的 .bin 只存类别编号，编号到名字的映射依赖外部清单；清单重排而模型未重训时指标会静默失效。
本模块在产物旁写 sidecar，加载时逐条比对。
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SIDE_CAR_SUFFIX = '.meta.json'

# sidecar 格式版本；结构变更时 +1，读取时按版本分支。
SCHEMA = 1


def sidecar_path(artifact: str | Path) -> Path:
    """产物 → sidecar 路径

    文件 → 同目录 `<原名>.meta.json`（后缀追加，不替换原扩展名，避免不同产物算出同一路径）；
    目录 → 目录内 `provenance.json`（容器按目录挂载，放旁边进不了容器）。
    """
    artifact = Path(artifact)
    if artifact.is_dir():
        return artifact / 'provenance.json'
    return artifact.with_name(artifact.name + SIDE_CAR_SUFFIX)


def labels_digest(labels: list[str]) -> str:
    """清单顺序的 sha256

    下标即类别编号，顺序就是映射本身；只对逐行内容哈希，换行符与空行不参与。
    """
    import hashlib
    return hashlib.sha256('\n'.join(labels).encode('utf-8')).hexdigest()


def _rel(path: str | Path) -> str:
    """尽量存相对项目根的路径

    绝对路径在产物拷贝或进入容器后会对不上，导致每次启动都误报。
    """
    path = Path(path)
    try:
        return path.resolve().relative_to(BASE_DIR).as_posix()
    except ValueError:
        return str(path)          # 不在项目里（比如别人给的绝对路径），照实存


def read_provenance(artifact: str | Path) -> dict | None:
    """读 sidecar；不存在、读不动或格式不对时返回 None，不抛异常

    容器中 sidecar 未挂载时，Docker 会在该路径建目录，读文件会抛 IsADirectoryError；
    可选的溯源文件不应有让服务起不来的权力。
    """
    import json
    try:
        raw = sidecar_path(artifact).read_text(encoding='utf-8')
    except OSError:
        return None                     # 不存在 / 是目录 / 没权限，一律当没有
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def write_provenance(artifact: str | Path, label_file: str | Path,
                     labels: list[str], level: str,
                     source: str = 'train',
                     note: str | None = None) -> Path | None:
    """在产物旁记录「照哪份清单训练」。

    labels 由调用方读好传入，避免出现第二套「什么算一行」的读法。
    source='train' 为训练时的硬断言，'backfill' 为补写；已有 train 记录时补写不覆盖，
    防止硬证据被降级。写入失败只告警，不打断训练。

    Args:
        artifact: 产物路径（.bin 文件或模型目录）。
        label_file: 训练所用的类别清单。
        labels: 清单内容，按行读好的列表。
        level: 类别层级，'l1' 或 'l2'。
        source: 'train' 或 'backfill'。
        note: 可选备注，写入 sidecar。

    Returns:
        sidecar 路径；补写被跳过或写入失败时返回 None。
    """
    import json
    import time

    artifact = Path(artifact)
    path = sidecar_path(artifact)

    if source == 'backfill':
        existing = read_provenance(artifact)
        if existing and existing.get('source') == 'train':
            return None                 # 别降级，见 docstring

    payload = {
        'schema': SCHEMA,
        'artifact': artifact.name,
        'level': level,
        'labels_file': _rel(label_file),
        'labels_sha256': labels_digest(list(labels)),
        'n_labels': len(labels),
        'labels': list(labels),         # 下标即 __label__N 的 N
        'source': source,
        'written_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'writer': 'common/provenance.py',
    }
    if note:
        payload['note'] = note

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding='utf-8')
    except OSError as err:
        print(f'  ⚠ 溯源文件写不出去：{path}（{err}）')
        print(f'    后果：以后**证明不了**这个产物的类别映射对不对 ——'
              f' 清单重排过也看不出来。')
        return None
    return path


def check_provenance(artifact: str | Path, label_file: str | Path,
                     labels: list[str],
                     n_model: int | None = None) -> tuple[str, str]:
    """核对产物与类别清单，返回 `(status, message)`。

    n_model 为模型自己声明的类别数；它是独立一方，不能由 sidecar 顶替，
    否则会漏掉「sidecar 与清单一致、但都与模型对不上」的情况。

    Args:
        artifact: 产物路径。
        label_file: 当前类别清单。
        labels: 清单内容，按行读好的列表。
        n_model: 模型声明的类别数；None 表示该产物不声明。

    Returns:
        status ∈ 'ok' / 'unproven' / 'mismatch'，message 为可直接展示的说明。
    """
    labels = list(labels)
    n_file = len(labels)
    name = Path(artifact).name

    # 重训耗时且会改动文档中的数字，补写只读产物，提示时须区分。
    retrain = 'python -m training.model_train fasttext'
    backfill = 'python scripts/write_provenance.py'

    # 条数对不上时索引无意义，无需逐条比对。
    if n_model is not None and n_model != n_file:
        return 'mismatch', (
            f'{name} 里有 {n_model} 个类，{Path(label_file).name} 有 {n_file} 行 —— '
            f'条数就对不上，__label__N 一定指向了别的类。\n'
            f'    按当前清单重训：{retrain}')

    side = read_provenance(artifact)
    recorded = side.get('labels') if side else None
    if not isinstance(recorded, list):
        # 没有 sidecar 或读不出清单 —— 都只能判为「证明不了」
        hint = ('旁边没有 ' + sidecar_path(artifact).name
                if side is None else '的 sidecar 里读不出清单')
        return 'unproven', (
            f'{name} {hint} —— 它对的是哪份清单**证明不了**。\n'
            f'    条数是对得上的（{n_file}），但**条数一样、顺序被换过，'
            f'这个检查看不出来**，而顺序就是映射本身。\n'
            f'    补写（只读产物、不重训）：{backfill}')

    if n_model is not None and len(recorded) != n_model:
        return 'mismatch', (
            f'{name} 的 sidecar 记着 {len(recorded)} 个类，产物自己说它有 '
            f'{n_model} 个 —— sidecar 不是这份产物的。\n'
            f'    多半是拷贝 / 改名时跟着带过来的，内容不能信。\n'
            f'    修法：把那份 sidecar 删掉，再跑一次 {backfill}\n'
            f'    （补写**故意不会**覆盖已有的 train 记录 —— 见 write_provenance，'
            f'所以要先删。）')

    if len(recorded) != n_file:
        return 'mismatch', (
            f'{name} 是照 {len(recorded)} 个类训的，'
            f'{Path(label_file).name} 现在有 {n_file} 行 —— 条数变了。\n'
            f'    {retrain}')

    diff = [i for i, (was, now) in enumerate(zip(recorded, labels)) if was != now]
    if diff:
        head = diff[:5]
        detail = '\n'.join(
            f'    第 {i:>3} 号：训练时是 {recorded[i]}，现在是 {labels[i]}'
            for i in head)
        more = (f'\n    …… 还有 {len(diff) - len(head)} 个，'
                f'共 {len(diff)} 个对不上' if len(diff) > len(head) else '')
        return 'mismatch', (
            f'{name} 的类别映射**对不上**训练时的记录 —— '
            f'这个模型的输出全部失去意义。\n'
            f'{detail}{more}\n'
            f'    清单重排过而模型没重训就会这样。重训：{retrain}')

    return 'ok', (f'{name} 与记录一致（{n_file} 类，'
                  f'清单指纹 {labels_digest(labels)[:8]}）')
