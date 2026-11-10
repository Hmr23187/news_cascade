"""TextCNN 的词表保留位。

单独放在这个不依赖 torch 的模块里，供在线 ONNX 路径与离线 torch 路径共用。
这样 infer/textcnn_net.py 不需要反向 import infer/textcnn_model.py。
"""

CNN_PAD, CNN_UNK = 0, 1
"""PAD 必须为 0：TextCNN 的掩码是 input_ids != CNN_PAD。"""
