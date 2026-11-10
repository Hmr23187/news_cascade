"""推理层：四个模型的加载、预处理与推理，离线评测与在线服务共用同一份实现。

顶层不 import 实现模块，由 build 按需加载，保证无 torch 环境下 `import infer` 可用。
"""

from infer.base import (L1_LABELS, STOPWORDS, USER_DICT, TierModel,
                        detect_kind, build, read_label_list, register,
                        require, word_preprocessor)

__all__ = [
    'TierModel', 'build', 'detect_kind', 'register', 'require',
    'read_label_list', 'word_preprocessor',
    'L1_LABELS', 'STOPWORDS', 'USER_DICT',
]
