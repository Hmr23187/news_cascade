"""TextCNN 网络定义，需要 torch。

仅训练、ONNX 导出和离线对照路径使用；在线服务跑 ONNX，不会 import 本模块。
"""
import torch

from infer.textcnn_spec import CNN_PAD, CNN_UNK  # noqa: F401

__all__ = ['TextCNN', 'CNN_PAD', 'CNN_UNK']


class TextCNN(torch.nn.Module):
    """卷积 + 掩码 max pooling → 类别数维 logits。

    输出 logits 而非概率，配 BCEWithLogitsLoss，不要再叠加 sigmoid。
    多标签样本约占 39%，用 sigmoid/BCE 而非 softmax/交叉熵，避免类别互相竞争。
    池化必须掩掉 padding：PAD 卷积仍会加 bias，不掩会产生与输入无关的常数项。
    """

    def __init__(self, vocab_size: int, num_classes: int, embed_dim: int = 100,
                 num_filters: int = 128, kernel_sizes: tuple = (2, 3, 4),
                 dropout: float = 0.5):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, embed_dim,
                                            padding_idx=CNN_PAD)
        self.convs = torch.nn.ModuleList(
            torch.nn.Conv1d(embed_dim, num_filters, k) for k in kernel_sizes)
        self.dropout = torch.nn.Dropout(dropout)
        self.fc = torch.nn.Linear(num_filters * len(kernel_sizes), num_classes)

        # Embedding 默认 N(0, 1) 对卷积输入过大，改用 0.1；PAD 行必须为零向量。
        torch.nn.init.normal_(self.embedding.weight, std=0.1)
        with torch.no_grad():
            self.embedding.weight[CNN_PAD].fill_(0)

    def forward(self, input_ids):
        mask = (input_ids != CNN_PAD).unsqueeze(1)               # (B, 1, L)
        emb = self.embedding(input_ids).transpose(1, 2)          # (B, E, L)
        pooled = []
        for conv in self.convs:
            h = torch.relu(conv(emb))
            # 卷积后长度变短，掩码取前 L-k+1 位；窗口全为 padding 当且仅当首元素是 padding。
            h = h.masked_fill(~mask[:, :, :h.size(2)], float('-inf'))
            pooled.append(h.max(dim=2).values)
        return self.fc(self.dropout(torch.cat(pooled, dim=1)))
