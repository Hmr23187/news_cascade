"""RBT3 / BERT 推理：ONNX（线上）与 torch（离线）两种后端封装为 TierModel。

后端由 detect_kind 按产物形态选择，含 .onnx 时优先 ONNX。
text_mode 固定为 char，该族模型不先分词。
"""
import numpy as np

from infer.base import (TierModel, read_label_list, register, require,
                        sigmoid, top_rows)

DEFAULT_MAX_LEN = 32
"""字级输入 token 上限，由训练数据的长度分布确定。

产物中的 train_config.json 优先于此常量，避免训练改动 max_len 后推理静默截断。
"""


def _read_max_len(model_dir) -> int:
    """从 train_config.json 读取训练时的 max_len，缺失时回退默认值。

    不报错是刻意设计：部分产物没有该文件，可用性优先；同时打印提示避免误以为改动生效。
    """
    import json
    config_file = model_dir / 'train_config.json'
    if config_file.exists():
        try:
            return int(json.loads(config_file.read_text(encoding='utf-8'))['max_len'])
        except (KeyError, ValueError, TypeError):
            pass
    print(f'  [infer] {model_dir.name}/ 里没有 max_len，用默认 {DEFAULT_MAX_LEN}')
    return DEFAULT_MAX_LEN


class _BertBase(TierModel):
    """两个后端共用部分：读类别清单、加载 tokenizer、编码。"""

    text_mode = 'char'

    def load(self) -> None:
        """加载类别清单、分词器与后端运行时。"""
        require(*self.requires)

        from transformers import AutoTokenizer

        # 类别清单从模型目录读取：行号即编号，必须与该模型配套，错版本会整体错位。
        self._labels = read_label_list(self.path / 'label_list.txt')
        # ONNX 版也使用 transformers 的 tokenizer，保证与训练时 token 化一致。
        self._tokenizer = AutoTokenizer.from_pretrained(str(self.path))
        self._max_len = _read_max_len(self.path)
        self._load_backend()
        self._loaded = True

    def _load_backend(self) -> None:
        """加载各后端的运行时（onnxruntime session / torch 模型）。"""

    def _encode(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """清洗过的文本 → (input_ids, attention_mask)，定长 padding。

        定长与训练时保持一致，避免动态长度下单条与批量推理的 padding 不同。
        """
        batch = self._tokenizer(texts, padding='max_length',
                                max_length=self._max_len, truncation=True,
                                return_tensors='np')
        return (batch['input_ids'].astype(np.int64),
                batch['attention_mask'].astype(np.int64))

    def _batch_sizes(self, total: int, batch_size: int):
        for start in range(0, total, batch_size):
            yield start, min(start + batch_size, total)

    def _top(self, probs: np.ndarray, top_n: int) -> list[list[dict]]:
        """概率矩阵 → 每条一个 Top-N 列表。

        统一用 infer/base.py::top_rows（TextCNN 也用同一份），避免各写一份
        导致名次错位且不报错。
        """
        return top_rows(probs, self._labels, top_n)


@register
class OnnxBertModel(_BertBase):
    """量化后的 ONNX 模型 —— 线上跑的就是这个

    不依赖 torch，装 onnxruntime + transformers 即可。
    优先 model_int8.onnx，没有才退回 model_fp32.onnx：int8 是部署形态，
    fp32 是量化前的对照；默认取 int8 是为了让评测默认测的就是线上运行的形态。
    要看 fp32 的分数，显式指定路径即可。
    """

    kind = 'onnx-bert'
    requires = ('onnxruntime', 'transformers')

    def _load_backend(self) -> None:
        import onnxruntime as ort

        candidates = [self.path / 'model_int8.onnx', self.path / 'model_fp32.onnx']
        onnx_file = next((p for p in candidates if p.exists()),
                         next(iter(self.path.glob('*.onnx')), None))
        if onnx_file is None:
            raise FileNotFoundError(f'{self.path} 里没有 .onnx 文件')

        # intra_op_num_threads 保持默认：多线程比单线程快约 3.6 倍
        # （512 条 / batch 64 / max_len 32 实测）。高并发下默认值会与
        # 多 worker 争核，生产需按 worker 数调整，属部署期参数。
        self._session = ort.InferenceSession(
            str(onnx_file), providers=['CPUExecutionProvider'])
        self._onnx_file = onnx_file.name

    def _infer(self, texts: list[str], top_n: int) -> list[list[dict]]:
        rows = []
        for start, end in self._batch_sizes(len(texts), 64):
            ids, mask = self._encode(texts[start:end])
            logits = self._session.run(
                ['logits'], {'input_ids': ids, 'attention_mask': mask})[0]
            rows.extend(self._top(sigmoid(logits), top_n))
        return rows


@register
class TorchBertModel(_BertBase):
    """原版 transformers 模型 —— 离线用，线上不装 torch。目录无 .onnx 时走这里。"""

    kind = 'torch-bert'
    requires = ('torch', 'transformers')

    def _load_backend(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification

        self._torch = torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self._device = device
        model = AutoModelForSequenceClassification.from_pretrained(str(self.path))
        self._model = model.to(device).eval()

    def _infer(self, texts: list[str], top_n: int) -> list[list[dict]]:
        torch = self._torch
        rows = []
        with torch.no_grad():
            for start, end in self._batch_sizes(len(texts), 128):
                ids, mask = self._encode(texts[start:end])
                batch = {'input_ids': torch.from_numpy(ids).to(self._device),
                         'attention_mask': torch.from_numpy(mask).to(self._device)}
                logits = self._model(**batch).logits
                prob = torch.sigmoid(logits).float().cpu().numpy()
                rows.extend(self._top(prob, top_n))
        return rows
