"""TextCNN 第一级：一维卷积看局部词组，与 fastText（词袋）原理不同、错误不相关。

两个后端：OnnxTextCnnModel（线上，onnxruntime）与 TorchTextCnnModel（离线对照）。
模块顶层不 import torch；网络定义在 infer/textcnn_net.py，由 Torch 后端在 load() 中惰性导入。

置信度每类独立 sigmoid，阈值不能沿用 fastText 的 softmax 分布，需用 risk_coverage 重扫。
"""
import json

import numpy as np

from infer.base import TierModel, top_rows, sigmoid, register, require
from infer.textcnn_spec import CNN_PAD, CNN_UNK

META_FILE = 'textcnn_config.json'
"""ONNX 目录里的超参和类别清单；词表另放 vocab.txt（一行一个，行号即编号）。

导出时必须连同权重一起带上：输出的编号只对得上训练时那份清单，
拿错版本会整体错位且不报错。
"""

VOCAB_FILE = 'vocab.txt'


class _TextCnnBase(TierModel):
    """两个后端共用的部分：词表 / 类别清单 / 编码 / 取 Top-N"""

    text_mode = 'word'          # 词级：走 jieba + 停用词，和训练时完全一样

    def load(self) -> None:
        require(*self.requires)
        self._read_meta()
        self._load_backend()
        self._loaded = True

    def _read_meta(self) -> None:
        """子类各自去拿 max_len / vocab / labels"""

    def _load_backend(self) -> None:
        """子类各自装运行时（onnxruntime session / torch 模型）"""

    def _logits(self, encoded: np.ndarray) -> np.ndarray:
        """(B, L) 的 id 矩阵 → (B, C) 的 logits。子类实现"""
        raise NotImplementedError

    def _encode(self, texts: list[str]) -> np.ndarray:
        """已预处理的词序列 → 定长 id 矩阵。

        输入是 prepare() 的输出（空格分隔的词），这里 split 回来。
        """
        encoded = np.zeros((len(texts), self._max_len), dtype=np.int32)
        for i, text in enumerate(texts):
            words = text.split()[:self._max_len]
            # `or [CNN_UNK]`：词序列为空时不能留全 PAD —— 掩码会置成 -inf，
            # 进线性层得到 NaN。训练语料已过滤空行，只有推理接口会碰到。
            ids = [self._vocab.get(word, CNN_UNK) for word in words] or [CNN_UNK]
            encoded[i, :len(ids)] = ids
        return encoded

    def _infer(self, texts: list[str], top_n: int) -> list[list[dict]]:
        encoded = self._encode(texts)
        rows = []
        for start in range(0, len(encoded), 512):
            logits = self._logits(encoded[start:start + 512])
            # sigmoid 复用 infer/base.py 的实现（含溢出处理），保证两条路径数值一致
            rows.extend(top_rows(sigmoid(logits), self._labels, top_n))
        return rows


@register
class OnnxTextCnnModel(_TextCnnBase):
    """导出成 ONNX 的 TextCNN —— 线上跑的就是这个

    不依赖 torch：生产镜像不装 torch，而第一级 100% 的流量都要过它。
    代价是速度下降（约为 torch 的 0.65~0.84 倍），数值上与 torch 等价，
    属于用速度换部署形态。

    这里不做 int8 量化：模型体积不大，且 quantize_dynamic 主要针对
    MatMul/Gemm，对卷积收益有限；本级的目的是去掉 torch 依赖而非压缩体积。
    """

    kind = 'onnx-textcnn'
    requires = ('onnxruntime',)

    def _read_meta(self) -> None:
        meta_file = self.path / META_FILE
        if not meta_file.exists():
            raise FileNotFoundError(
                f'{self.path} 里没有 {META_FILE} —— 这个目录不是导出产物。\n'
                f'  导出：python -m training.export_textcnn')
        meta = json.loads(meta_file.read_text(encoding='utf-8'))
        self._labels = list(meta['labels'])
        self._max_len = int(meta['max_len'])
        vocab_file = self.path / VOCAB_FILE
        # 行号即编号 —— 和 fastText 的类别清单是同一套约定
        self._vocab = {word: i for i, word in
                       enumerate(vocab_file.read_text(encoding='utf-8').splitlines())}

    def _load_backend(self) -> None:
        import onnxruntime as ort
        onnx_file = self.path / 'model.onnx'
        if not onnx_file.exists():
            onnx_file = next(iter(self.path.glob('*.onnx')), None)
        if onnx_file is None:
            raise FileNotFoundError(f'{self.path} 里没有 .onnx 文件')
        # 不设 intra_op_num_threads：默认多线程更快（依据见 bert_model.py）
        self._session = ort.InferenceSession(
            str(onnx_file), providers=['CPUExecutionProvider'])
        self._onnx_file = onnx_file.name

    def _logits(self, encoded: np.ndarray) -> np.ndarray:
        return self._session.run(
            ['logits'], {'input_ids': encoded.astype(np.int64)})[0]


@register
class TorchTextCnnModel(_TextCnnBase):
    """torch 版 —— 离线对照用，线上不装 torch。产物是 .pt checkpoint 时走这里。"""

    kind = 'textcnn'
    requires = ('torch',)

    def _read_meta(self) -> None:
        # 方法内 import：模块顶层 import torch 会导致线上第一级无法启动。
        # 网络定义在 infer/textcnn_net.py。
        from infer.textcnn_net import TextCNN

        torch = self._import_torch()
        # weights_only=True：checkpoint 只含张量和标量，避免 pickle 反序列化任意对象
        checkpoint = torch.load(str(self.path), map_location='cpu',
                               weights_only=True)

        hparams = checkpoint['hparams']
        self._vocab = checkpoint['vocab']
        self._labels = checkpoint['labels']
        # max_len 用产物里记录的值，不用模块常量，否则输入长度会静默漂移、指标变差
        self._max_len = hparams['max_len']

        self._torch = torch
        self._model = TextCNN(len(self._vocab), len(self._labels),
                              hparams['embed_dim'], hparams['num_filters'],
                              tuple(hparams['kernel_sizes']), hparams['dropout'])
        self._model.load_state_dict(checkpoint['state_dict'])
        self._model.eval()      # 必须 eval()：否则 Dropout 仍生效，同一文本两次调用
                                # 结果不同且置信度偏低

    @staticmethod
    def _import_torch():
        import torch
        return torch

    def _logits(self, encoded: np.ndarray) -> np.ndarray:
        torch = self._torch
        with torch.no_grad():
            return self._model(
                torch.from_numpy(encoded).long()).numpy()
