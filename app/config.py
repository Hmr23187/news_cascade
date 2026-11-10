"""Web 服务配置。

级联阈值的唯一来源是 common/cascade.py，此处不写字面量；
离线评测与线上服务必须读取同一份默认值。
"""
import os
from pathlib import Path

# 阈值只在 common/cascade.py 定义一份；两边各写一份会让报告与线上不一致。
# 该 import 链只到 pathlib，不把 numpy / torch 拖入服务启动路径。
from common.cascade import DEFAULT_ESCALATE_AT, DEFAULT_REJECT_BELOW

BASE_DIR = Path(__file__).resolve().parent.parent


class BaseConfig:
    """所有环境共享的基础配置。"""

    # 生成方式：openssl rand -hex 32
    SECRET_KEY = os.getenv('SECRET_KEY', 'fallback-secret-key-for-dev')

    # 类别体系
    L1_LABELS = os.getenv('L1_LABELS', str(BASE_DIR / 'data' / 'L1_labels.txt'))
    L2_LABELS = os.getenv('L2_LABELS', str(BASE_DIR / 'data' / 'L2_labels.txt'))
    HIERARCHY_FILE = os.getenv('HIERARCHY_FILE', str(BASE_DIR / 'data' / 'hierarchy.txt'))

    # 文本预处理资源
    STOPWORDS_FILE = os.getenv('STOPWORDS_FILE', str(BASE_DIR / 'common' / 'stopwords.txt'))
    USER_DICT_FILE = os.getenv('USER_DICT_FILE', str(BASE_DIR / 'common' / 'user_dict.txt'))

    # 模型产物
    FASTTEXT_L1 = os.getenv('FASTTEXT_L1', str(BASE_DIR / 'model' / 'ft_L1.bin'))
    # 指向导出的 ONNX 目录，不是 textcnn_L1.pt：镜像不含 torch，.pt 只作导出源。
    TEXTCNN_L1 = os.getenv(
        'TEXTCNN_L1', str(BASE_DIR / 'model' / 'quantized' / 'textcnn'))
    # 指向量化后的 ONNX 目录；线上推理走 onnxruntime（154MB → 37MB，Top-3 降 0.0035）。
    BERT_DISTILLED = os.getenv(
        'BERT_DISTILLED', str(BASE_DIR / 'model' / 'quantized' / 'distilled'))
    # 同样指向量化后的 ONNX 目录：无 torch 镜像只能用 ONNX，评测与线上须同一产物。
    BERT_TEACHER = os.getenv(
        'BERT_TEACHER', str(BASE_DIR / 'model' / 'quantized' / 'teacher'))

    # L2 是层级而非级联级，只作可选并行输出头（sub_labels），不参与阈值判断。
    # 加载/推理失败时由 extensions 降级为 None，不影响主分类。
    # ova 训练的 Top-3/Top-5 候选更完整，故保留 ova；与一级 softmax 口径不同。
    FASTTEXT_L2 = os.getenv(
        'FASTTEXT_L2', str(BASE_DIR / 'model' / 'ft_L2_ova.bin'))

    # 实测阈值，依据见 docs/阈值依据.md；默认值取自 common/cascade.py。
    ESCALATE_AT = float(os.getenv('ESCALATE_AT', str(DEFAULT_ESCALATE_AT)))  # 低于此值升级
    REJECT_BELOW = float(os.getenv('REJECT_BELOW', str(DEFAULT_REJECT_BELOW)))  # 低于此值拒识

    # True 时 /classify 返回占位结果，供前端联调；接入真实模型后必须置 False。
    USE_PLACEHOLDER = os.getenv('USE_PLACEHOLDER', 'true').lower() == 'true'


class DevelopmentConfig(BaseConfig):
    """开发环境：开启调试。"""
    DEBUG = True


class ProductionConfig(BaseConfig):
    """生产环境：关闭调试。"""
    DEBUG = False


class TestingConfig(BaseConfig):
    """测试环境：强制占位模式，不加载模型。"""
    USE_PLACEHOLDER = True


config_map = {
    'development': DevelopmentConfig,
    'production':  ProductionConfig,
    'testing':     TestingConfig,
}
