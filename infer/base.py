"""推理层抽象与注册表：四个模型统一加载、预处理、推理与产物类型检测。

离线侧与在线侧共用这份实现，保证评测口径与线上一致；实现模块按需 import。
"""
import importlib.util
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent

# 默认值与 app/config.py、training/config.py 一致，均相对项目根。
# 环境变量可覆盖，但离线与线上必须指向同一份文件。
L1_LABELS = Path(os.getenv('L1_LABELS', BASE_DIR / 'data' / 'L1_labels.txt'))
STOPWORDS = Path(os.getenv('STOPWORDS_FILE', BASE_DIR / 'common' / 'stopwords.txt'))
USER_DICT = Path(os.getenv('USER_DICT_FILE', BASE_DIR / 'common' / 'user_dict.txt'))


def read_label_list(label_file: str | Path) -> list[str]:
    """读类别清单，行号即类别编号，顺序不可变。"""
    with open(label_file, encoding='utf-8') as file_obj:
        return [line.strip() for line in file_obj if line.strip()]


def require(*modules: str) -> None:
    """检查依赖是否存在，缺失时给出可执行的安装提示。

    服务侧与离线侧依赖不同，默认 ImportError 无法指明该装哪份 requirements。
    """
    missing = [name for name in modules
               if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(
            f'缺少依赖：{"、".join(missing)}\n'
            f'  离线环境：pip install -r requirements-train.txt\n'
            f'  在线环境：pip install -r requirements.txt'
        )


# 词级预处理器进程内单例：jieba 加载词典开销大，四个模型共用一份。
# 惰性构造，避免 import 本模块时加载 jieba。
_word_preprocessor = None


def word_preprocessor():
    """返回词级预处理器单例（jieba + 停用词），首次调用时构造。"""
    global _word_preprocessor
    if _word_preprocessor is None:
        from common.preprocess import TextPreprocessor
        _word_preprocessor = TextPreprocessor(str(STOPWORDS), str(USER_DICT))
    return _word_preprocessor


class TierModel(ABC):
    """模型统一外壳。

    子类实现 load() 与 _infer()；预处理由 text_mode 决定，基类统一完成。
    """

    kind: ClassVar[str] = ''            # 实现类型，KINDS 注册表键
    text_mode: ClassVar[str] = ''       # 'word' | 'char'
    requires: ClassVar[tuple] = ()      # 依赖的第三方包，load() 时检查
    uses_labels_file: ClassVar[bool] = False   # 类名是否由外部传入

    def __init__(self, name: str, path, labels_file=None):
        self.name = name                # 级联槽位名，trace 中显示
        self.path = Path(path)
        self._loaded = False

        # 「编号 → 类名」来源分两类：自带标签文件的模型（BERT、TextCNN）
        # 从产物目录读取；fastText 的 .bin 只有编号，需调用方传入。
        # 自带标签的模型收到 labels_file 时直接报错，避免静默忽略导致层级错位。
        if labels_file is not None and not self.uses_labels_file:
            raise TypeError(
                f'{type(self).__name__} 的类名是从产物目录里读的，不接受 labels_file '
                f'—— 传进来会被静默忽略，所以在这里拦掉')
        self._labels_file = labels_file

    # 子类实现

    @abstractmethod
    def load(self) -> None:
        """加载权重；重型依赖（torch / transformers / onnxruntime）只在这里 import。

        Web 服务启动时会导入本模块，顶部 import 会连带加载 torch 与 transformers。
        """

    @abstractmethod
    def _infer(self, texts: list[str], top_n: int) -> list[list[dict]]:
        """接收已预处理文本，返回每条一个 Top-N 列表 [{'label','prob'}, ...]。

        输入是 prepare() 的输出，不要重复预处理。
        """

    # 基类提供

    def prepare(self, texts: list[str]) -> list[str]:
        """按 text_mode 选择预处理口径：word 走 jieba，char 只做清洗归一化。"""
        if self.text_mode == 'char':
            from common.preprocess import clean_text_for_bert
            return [clean_text_for_bert(text) for text in texts]

        if self.text_mode == 'word':
            pre = word_preprocessor()
            return [pre(text) for text in texts]
        raise ValueError(f'{type(self).__name__} 没有声明 text_mode')

    def __call__(self, texts: list[str], top_n: int = 3) -> list[list[dict]]:
        """文本列表 → 每条一个 Top-N 标签列表（含概率）。

        无内容样本弃权并返回空行，避免纯标点被两个模型猜成相同默认标签，
        反而在一致性判据下获得高置信度。
        有内容的样本保留下标后一次批量推理，避免 BERT 退化为 batch=1。
        """
        # 函数内 import，避免顶部引入 common/preprocess.py 时连带加载 jieba。
        from common.preprocess import has_content

        if not texts:
            return []
        if not self._loaded:
            self.load()

        prepared = self.prepare(texts)
        rows: list[list[dict]] = [[] for _ in texts]
        keep = [i for i, item in enumerate(prepared) if has_content(item)]
        if keep:
            inferred = self._infer([prepared[i] for i in keep], top_n)
            for slot, index in enumerate(keep):
                rows[index] = inferred[slot]
        return rows

    @property
    def labels(self) -> list[str]:
        """模型的类别清单，顺序即类别编号。

        必须使用训练该模型时的标签表，版本错位不会报错，只会整体映射错误。
        """
        if not self._loaded:
            self.load()
        return self._labels

    def top1(self, texts: list[str], top_n: int = 3) -> tuple[list[str], list[float], list[list[str]]]:
        """扁平输出：(Top-1 标签名, Top-1 置信度, 完整 Top-N 标签名)。

        供 training/selectors.py 的判据和 eval/ 的指标使用。
        fastText 在 k>1 时部分概率为 None，这里统一为 0.0；需要真实置信度时只看 Top-1。
        """
        rows = self(texts, top_n)
        preds, confs, topk = [], [], []
        for row in rows:
            preds.append(row[0]['label'] if row else '')
            first = row[0]['prob'] if row else None
            confs.append(0.0 if first is None else float(first))
            topk.append([item['label'] for item in row])
        return preds, confs, topk

    def __repr__(self) -> str:
        return f'<{type(self).__name__} {self.name} {self.kind} {self.path.name}>'


# 注册表

KINDS: dict[str, type[TierModel]] = {}


def sigmoid(logits: np.ndarray) -> np.ndarray:
    """数值稳定的 sigmoid。

    按符号分两半计算，指数均不大于 0，避免大负数触发 exp 溢出警告。
    三个多标签模型共用，保证置信度口径一致。
    """
    # 显式 float64：整型 logits 会把概率全部截断为 0 且不报错。
    out = np.empty(logits.shape, dtype=np.float64)
    positive = logits >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    exp_neg = np.exp(logits[~positive])
    out[~positive] = exp_neg / (1.0 + exp_neg)
    return out


def top_rows(probs: np.ndarray, labels: list[str], top_n: int) -> list[list[dict]]:
    """概率矩阵 (B, C) → 每条一个 Top-N 标签列表。

    多标签模型使用 argsort 取排序后的标签，argmax 会丢失同时命中的类别。
    kind='stable' 保证并列时按类别编号排序，使多次评测结果一致。
    """
    k = min(top_n, len(labels))
    order = np.argsort(-probs, axis=1, kind='stable')[:, :k]
    rows = []
    for row in range(order.shape[0]):
        idx = order[row]
        rows.append([{'label': labels[j], 'prob': round(float(probs[row, j]), 4)}
                     for j in idx])
    return rows

# 导出产物溯源：detect_kind 优先用 .onnx，源模型重训后若忘记重新导出，
# 线上与评测会静默继续运行旧模型。export_source.json 记录源权重的
# size/mtime/sha256；mtime 触发、sha256 判定，避免对大文件反复哈希。

EXPORT_STAMP = 'export_source.json'

# 源模型中决定输出的权重文件名；config 与 tokenizer 不影响导出，不纳入校验。
_WEIGHT_NAMES = ('model.safetensors', 'pytorch_model.bin', 'model.pt', 'model.pth')


def _sha256_file(path: Path) -> str:
    """分块计算 sha256，避免一次性读入大文件。"""
    import hashlib
    digest = hashlib.sha256()
    with open(path, 'rb') as file_obj:
        while chunk := file_obj.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _weight_files(source: Path) -> list[Path]:
    """返回源模型（文件或目录）中的权重文件。"""
    if source.is_file():
        return [source]
    found = [source / name for name in _WEIGHT_NAMES if (source / name).exists()]
    if not found:
        raise SystemExit(
            f'{source} 里找不到权重文件（找的是 {_WEIGHT_NAMES}）——\n'
            f'  导出产物要靠它来溯源，认不出来的话守卫就形同虚设。')
    return found


def write_export_stamp(out_dir, source, exporter: str) -> None:
    """在导出目录写入源模型溯源信息。

    out_dir   导出产物目录
    source    源模型（目录或单文件）
    exporter  写入溯源的脚本名

    路径存相对项目根，产物迁移到其他机器或容器后仍可校验。
    """
    import json
    import time

    source = Path(source).resolve()
    base = Path(BASE_DIR).resolve()

    def rel(path: Path) -> str:
        return path.relative_to(base).as_posix()

    files = {}
    for path in _weight_files(source):
        stat = path.stat()
        files[rel(path)] = {
            'size': stat.st_size,
            'mtime': int(stat.st_mtime),
            'sha256': _sha256_file(path),
        }

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / EXPORT_STAMP).write_text(json.dumps({
        'source': rel(source),
        'files': files,
        'exported_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'exporter': exporter,
    }, ensure_ascii=False, indent=2), encoding='utf-8')


def warn_if_export_stale(model_dir) -> None:
    """检查 ONNX 是否由当前源模型导出，不一致时提示重新导出。

    以下情况直接返回：没有 export_source.json、源文件不在本机（部署常态）、
    mtime 变化但哈希一致。
    """
    import json

    model_dir = Path(model_dir)
    stamp_file = model_dir / EXPORT_STAMP
    if not stamp_file.exists():
        return
    try:
        stamp = json.loads(stamp_file.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return

    for rel, recorded in stamp.get('files', {}).items():
        path = Path(BASE_DIR) / rel
        if not path.exists():
            return                              # 源不在本机，部署常态
        stat = path.stat()
        if stat.st_size != recorded['size']:
            break
        if int(stat.st_mtime) == recorded['mtime']:
            continue                            # mtime 未变，跳过哈希
        if _sha256_file(path) != recorded['sha256']:
            break
    else:
        return                                  # 全部一致

    print(f'  ⚠ {model_dir.name}/ 里的 ONNX **不是**当前 {stamp["source"]} 导出来的')
    print(f'    源模型在导出之后改过，但没人重新导出 —— 现在跑的其实是旧模型。')
    print(f'    重新导出：{_REEXPORT_HINT.get(model_dir.name, "见 docs/部署说明.md")}')
    print(f'    （刚重训完就会这样，是必然的，不是误报。）')


# 各产物的重新导出命令。
_REEXPORT_HINT = {
    'textcnn':   'python -m training.export_textcnn',
    'distilled': 'python -m training.model_quantize distilled',
    'teacher':   'python -m training.model_quantize teacher',
}

# kind → 实现模块，按需 import。
# textcnn / torch-bert 在模块顶部依赖 torch，在线服务不装 torch，
# 因此不在 __init__.py 全量导入。实现模块用 @register 自行注册。
_IMPLEMENTATIONS = {
    'fasttext':     'infer.fasttext_model',
    'textcnn':      'infer.textcnn_model',
    'onnx-textcnn': 'infer.textcnn_model',
    'onnx-bert':    'infer.bert_model',
    'torch-bert':   'infer.bert_model',
}


def register(cls: type[TierModel]) -> type[TierModel]:
    """把 TierModel 子类注册到 KINDS 表。"""
    KINDS[cls.kind] = cls
    return cls


def _ensure_loaded(kind: str) -> None:
    """按需 import 实现模块，模块内的 @register 会填充注册表。"""
    if kind in KINDS:
        return
    module_path = _IMPLEMENTATIONS.get(kind)
    if module_path is None:
        raise KeyError(f'没有注册名为 {kind!r} 的实现，已注册：{sorted(KINDS)}')
    import importlib
    importlib.import_module(module_path)


def detect_kind(path) -> str:
    """按产物形态判断实现类型。

    目录含 .onnx 时优先 ONNX，确保评测使用线上真正部署的产物，
    而不是依据本地安装了什么。
    """
    path = Path(path)
    if path.is_file():
        if path.suffix == '.bin':
            return 'fasttext'
        if path.suffix in ('.pt', '.pth'):
            return 'textcnn'
    elif path.is_dir():
        if any(path.glob('*.onnx')):
            # TextCNN 与 BERT 均可导出 ONNX，靠侧车文件区分：
            # TextCNN 带 textcnn_config.json，BERT 带 label_list.txt。
            if (path / 'textcnn_config.json').exists():
                return 'onnx-textcnn'
            return 'onnx-bert'
        if (path / 'config.json').exists():
            return 'torch-bert'
    raise ValueError(f'认不出这是什么模型产物：{path}\n'
                     f'  文件：.bin = fastText，.pt = TextCNN\n'
                     f'  目录：含 *.onnx = 导出/量化版（靠 textcnn_config.json\n'
                     f'        区分 TextCNN 和 BERT），含 config.json = torch 原版')


def build(name: str, path, kind: str | None = None, verbose: bool = True,
          labels_file=None) -> TierModel:
    """按名字与路径构造模型外壳，不加载权重，首次调用时才加载。

    Args:
        name: 槽位名，用于日志与报错。
        path: 模型产物文件或目录。
        kind: 产物类型；缺省由 detect_kind 推断。
        verbose: 是否打印实际加载的产物。
        labels_file: fastText 的类别清单；缺省回退 L1_LABELS。

    Returns:
        对应的 TierModel 实例，权重在首次推理时加载。

    Raises:
        FileNotFoundError: 产物路径不存在。
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f'{name} 的模型产物不存在：{path}\n'
            f'  模型不进版本库（见 README 的模型一节），需要单独下载或自己训。'
        )
    kind = kind or detect_kind(path)
    # 仅导出产物需要溯源；fastText 的 .bin 即源文件，无需对账。
    if kind.startswith('onnx-'):
        warn_if_export_stale(path)
    _ensure_loaded(kind)
    model = KINDS[kind](name, path, labels_file=labels_file)
    if verbose:
        print(f'  [infer] {name:<9} ← {path.name}/（{kind}）')
    return model
