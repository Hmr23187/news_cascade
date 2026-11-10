"""fastText 第一级：词袋模型，只看词是否出现。

与 TextCNN（局部卷积）原理不同、错误不相关，这是分歧判据成立的前提（见 common/selectors.py）。
"""
from common.provenance import check_provenance
from infer.base import L1_LABELS, TierModel, read_label_list, register, require

_LABEL_PREFIX = '__label__'     # fastText 的输出长这样：__label__42


@register
class FastTextModel(TierModel):
    """fastText 推理。

    predict() 只接受 list；k>1 时概率不可信（top-1 概率被复制给其余名次），
    因此分两次调用：k=top_n 取名次，k=1 取真实置信度。Top-1 概率截断到 1.0。
    """

    kind = 'fasttext'
    text_mode = 'word'          # 词袋模型：必须分词（见 common/preprocess.py）
    requires = ('fasttext',)
    uses_labels_file = True     # .bin 里只有编号，类名要外部给（见下）

    def load(self) -> None:
        """加载 .bin 模型与类别清单，并校验两者配套。"""
        require(*self.requires)
        import fasttext

        # .bin 只存编号（__label__N），类名由外部清单按行号映射；
        # 清单与模型不配套不会报错，只会整体错位。
        self._model = fasttext.load_model(str(self.path))
        self._labels = read_label_list(self._labels_file or L1_LABELS)
        self._check_labels()
        self._loaded = True

    def _check_labels(self) -> None:
        """核对 __label__N 与类别清单，不一致时告警；只报不抛。"""
        status, message = check_provenance(
            self.path, self._labels_file or L1_LABELS, self._labels,
            n_model=len(self._model.labels))
        if status != 'ok':
            print(f'  ⚠ {message}')

    def _infer(self, texts: list[str], top_n: int) -> list[list[dict]]:
        # predict() 只接受 list，显式转换。
        texts = list(texts)

        k = min(top_n, len(self._labels))
        ranked = self._model.predict(texts, k=k)[0]
        confs = self._model.predict(texts, k=1)[1]      # 只有 k=1 的置信度可用

        rows = []
        for labels, conf in zip(ranked, confs):
            ids = [int(label[len(_LABEL_PREFIX):]) for label in labels]
            confidence = round(min(1.0, float(conf[0])), 4)
            rows.append([
                {'label': self._labels[i], 'prob': confidence if rank == 0 else None}
                for rank, i in enumerate(ids)
            ])
        return rows
