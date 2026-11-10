"""级联决策服务扩展层。

对外只暴露 predict()：模型选择、阈值判定与结果组装全部封装在此，
HTTP 层不接触模型。决策逻辑在 common/cascade.py，与离线评测共用。
"""
import logging
from threading import RLock

from flask import Flask

from common.cascade import build_stages, run_cascade
from common.taxonomy import Taxonomy
from infer import build

logger = logging.getLogger(__name__)

# trigger 枚举：哪一级把样本升级的。机器可读，展示文案由前端组织。
_TRIGGER_BY_STAGE = {'l1': 'l1.disagree', 'l2': 'l2.uncertain'}


class _ModelRegistry(dict):
    """按需构造模型外壳的字典。

    run_cascade 只访问当前要跑的级的模型；提前构造会让尚未训练的产物
    拖垮所有请求。build() 只创建对象，权重在首次调用时加载。
    """

    def __init__(self, loader):
        super().__init__()
        self._loader = loader

    def __getitem__(self, slot):
        if slot not in self:
            super().__setitem__(slot, self._loader(slot))
        return super().__getitem__(slot)


class CascadeExtension:
    """级联决策服务。

    启动阶段不加载模型：三级模型合计 500MB 以上，预热会让容器健康检查
    超时。首次调用时加载，之后常驻内存。
    """

    def __init__(self, app: Flask = None, placeholder=None):
        # 必须用可重入锁：taxonomy 会读取 l1_labels，两者使用同一把锁，
        # 普通 Lock 会在首次访问时自锁，请求挂起且没有访问日志可查。
        self._lock = RLock()
        self._taxonomy = None
        self._label_cache: dict[str, list[str]] = {}
        self._config: dict = {}
        self._models = _ModelRegistry(self._build_model)
        # 占位结果是演示依赖，由应用工厂注入，避免 extensions 反向 import app。
        self._placeholder = placeholder
        self._l2_failure_logged = False
        if app is not None:
            self.init_app(app, placeholder=placeholder)

    def init_app(self, app: Flask, placeholder=None):
        """挂载到 Flask 实例。只记录配置，不加载任何模型。"""
        if placeholder is not None:
            self._placeholder = placeholder
        # 槽位 → (产物路径, 额外参数)。键名须与 common/cascade.py::build_stages
        # 一致，否则 run_cascade 会 KeyError；统一为二元组，避免按槽位名分支。
        slots = {
            'fasttext': (app.config['FASTTEXT_L1'], {}),
            'textcnn':  (app.config['TEXTCNN_L1'], {}),
            # 量化后的 ONNX 目录：线上不装 torch，实际运行 int8 模型。
            'student':  (app.config['BERT_DISTILLED'], {}),
            'teacher':  (app.config['BERT_TEACHER'], {}),
        }
        # L2 是选配输出头，缺失不影响启动，空串可显式关闭；
        # 槽位名不与级重名，且必须提供 L2_LABELS，否则会静默回退到 L1 类名。
        if app.config.get('FASTTEXT_L2'):
            slots['fasttext_l2'] = (app.config['FASTTEXT_L2'],
                                    {'labels_file': app.config['L2_LABELS']})

        self._config = {
            'slots': slots,
            'l1_labels':    app.config['L1_LABELS'],
            'l2_labels':    app.config['L2_LABELS'],
            'hierarchy':    app.config['HIERARCHY_FILE'],
            # 用中括号取、不给默认值：配置项改名时应暴露为 KeyError，避免静默传入错误阈值。
            'escalate_at':  app.config['ESCALATE_AT'],
            'reject_below': app.config['REJECT_BELOW'],
            'placeholder':  app.config.get('USE_PLACEHOLDER', True),
        }
        app.extensions = getattr(app, 'extensions', {})
        app.extensions['cascade'] = self

    # 模型

    def _build_model(self, slot: str):
        """造一个模型外壳，不加载权重。

        infer.build 按产物形态选择实现：目录含 .onnx 走 onnxruntime，
        否则回落 torch；更换部署形态无需修改这里。
        """
        path, options = self._config['slots'][slot]
        return build(slot, path, **options)

    # 类别清单

    # 类别清单（L1_labels.txt）的行号即类别编号，模型输出的是编号；
    # 类别树（hierarchy.txt）只包含路径至少两段的类，不能当类别清单使用，
    # 否则会缺失大部分类，且顺序与模型输出的编号不符。

    @property
    def l1_labels(self) -> list[str]:
        """一级类清单，顺序即类别编号。"""
        return self._read_labels('l1_labels')

    @property
    def l2_labels(self) -> list[str]:
        """二级类清单，顺序即类别编号。"""
        return self._read_labels('l2_labels')

    def _read_labels(self, key: str) -> list[str]:
        if key not in self._label_cache:
            with self._lock:
                if key not in self._label_cache:
                    with open(self._config[key], encoding='utf-8') as file_obj:
                        self._label_cache[key] = [
                            line.strip() for line in file_obj
                            if line.strip() and not line.startswith('#')]
        return self._label_cache[key]

    @property
    def taxonomy(self) -> Taxonomy:
        """类别树，用于判定层级一致性。

        需传入合法一级类清单，否则无法区分「判不了」与「矛盾」；
        标签在锁外先读取，避免持锁等锁。
        """
        if self._taxonomy is None:
            valid_l1 = self.l1_labels
            with self._lock:
                if self._taxonomy is None:
                    self._taxonomy = Taxonomy.load(self._config['hierarchy'],
                                                   valid_l1=valid_l1)
        return self._taxonomy

    def predict(self, texts: list[str], top_n: int = 3) -> list[dict]:
        """文本列表 → 决策结果列表，服务的唯一对外接口。"""
        texts = [str(text) for text in texts]
        if not texts:
            return []
        if self._config['placeholder']:
            if self._placeholder is None:
                raise RuntimeError(
                    '占位模式需要注入 placeholder.plan；'
                    '请通过 create_app() 构造应用，或显式传给 init_app。')
            return [self._placeholder(text, self.l1_labels, top_n,
                                      self._config['escalate_at'],
                                      self._config['reject_below'])
                    for text in texts]
        return self._decide(texts, top_n)

    def _decide(self, texts: list[str], top_n: int) -> list[dict]:
        """跑一遍级联。

        决策在 common/cascade.py::run_cascade；本方法只递入模型与阈值，
        并把结果补成契约要求的形状，离线评测复用同一函数。
        """
        stages = build_stages(self._config['escalate_at'],
                              self._config['reject_below'])
        results = run_cascade(texts, self._models, stages, top_n)
        sub = self._sub_labels(texts, results, top_n)

        for text, result, sub_labels in zip(texts, results, sub):
            result['text'] = text
            result['rule'] = {
                'escalate_at':  self._config['escalate_at'],
                'reject_below': self._config['reject_below'],
                'trigger':      _trigger_of(result),
            }
            result['sub_labels'] = sub_labels
            result['consistent'] = self._consistency_of(result, sub_labels)
        return results

    # 二级类（层，不是级）

    def _sub_labels(self, texts: list[str], results: list[dict],
                    top_n: int) -> list[list[dict] | None]:
        """二级类预测：并行的第二个输出头，不在级联内。

        级联各级判断「是否升级」，二级类判断「采信后的细分」，
        两者互不影响。拒识样本不返回二级类，避免结果自相矛盾。
        """
        sub: list[list[dict] | None] = [None] * len(texts)
        # 没有该槽位时整层不出声，不是错误：它是选配的，
        # 「没配」与「配了但跑挂」对前端都表现为 None（没判）。
        if 'fasttext_l2' not in self._config['slots']:
            return sub
        wanted = [i for i, r in enumerate(results)
                  if r['decision'] != 'rejected' and r.get('labels')]
        if not wanted:
            return sub
        try:
            rows = self._models['fasttext_l2']([texts[i] for i in wanted],
                                               top_n=top_n)
        except Exception as exc:
            # 选配输出头不能反过来把主分类拖成 500；失败只降级 sub_labels。
            # 日志只记第一次，避免每个请求都刷同一条不可用原因。
            if not self._l2_failure_logged:
                logger.warning('二级输出头不可用，sub_labels 降级为 None：%s',
                               exc, exc_info=True)
                self._l2_failure_logged = True
            return sub
        self._l2_failure_logged = False
        for index, row in zip(wanted, rows):
            sub[index] = row
        return sub

    def _consistency_of(self, result: dict, sub_labels) -> bool | None:
        """层级一致性：拍板的一级类是否为二级类的父类。

        比较 result['labels'][0] 而非第一级输出，升级样本的答案由更强的模型给出。
        返回三档：None 表示判不了，False 表示确实矛盾，两者不可合并。
        """
        if not sub_labels or not result.get('labels'):
            return None
        return self.taxonomy.is_consistent(result['labels'][0]['label'],
                                           sub_labels[0]['label'])

    def stats(self) -> dict:
        """服务状态，供 /api/v1/ 与健康检查使用，不触发模型加载。"""
        return {
            'placeholder':   self._config['placeholder'],
            'loaded_models': [slot for slot, model in self._models.items()
                              if model._loaded],
            'escalate_at':   self._config['escalate_at'],
            'reject_below':  self._config['reject_below'],
        }


def _trigger_of(result: dict) -> str:
    """返回触发升级的条件。

    从 trace 读取而非重新计算，避免判据改动后原因说明与实际不符。
    """
    if result['decision'] == 'rejected':
        return 'exhausted'
    for segment in result['trace']:
        if segment['verdict'] == 'escalate':
            return _TRIGGER_BY_STAGE.get(segment['stage'], 'unknown')
    return 'l1.agree'          # 没有升级段即第一级采信


# 模块级单例，与 Flask 的 app.extensions 配合使用
cascade_extension = CascadeExtension()
