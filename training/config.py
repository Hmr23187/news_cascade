"""离线训练侧配置：路径与超参集中于此，训练脚本统一通过 Config 读取，换机器只改本文件。

类别信息分 L1_labels.txt / L2_labels.txt / hierarchy.txt 三个文件，一二级类别各自独立编号，
跨层级比较须先查表转成类别名（见 common/taxonomy.py）。
"""
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Config:
    """配置类；frozen=True 使实例化后不可改，避免训练中途被篡改。"""

    # 放在 common/ 与在线服务侧共用，避免两处各存一份、改漏其一。
    stopwords_file:    Path = BASE_DIR / 'common' / 'stopwords.txt'
    user_dict_file:    Path = BASE_DIR / 'common' / 'user_dict.txt'

    l1_class_file:     Path = BASE_DIR / 'data' / 'L1_labels.txt'
    l2_class_file:     Path = BASE_DIR / 'data' / 'L2_labels.txt'
    hierarchy_file:    Path = BASE_DIR / 'data' / 'hierarchy.txt'

    # 原始文件格式：ID|,|路径1,路径2,...|,|标题|,|关键词|,|
    raw_file:          Path = BASE_DIR / 'data' / 'raw' / 'mlc_dataset.txt'

    # 切分产物格式：标签<TAB>文本；多标签用逗号分隔，如 news_entertainment,news_fashion<TAB>标题
    l1_train_file:     Path = BASE_DIR / 'data' / 'raw' / 'L1_train.txt'
    l1_valid_file:     Path = BASE_DIR / 'data' / 'raw' / 'L1_valid.txt'
    l1_test_file:      Path = BASE_DIR / 'data' / 'raw' / 'L1_test.txt'
    l2_train_file:     Path = BASE_DIR / 'data' / 'raw' / 'L2_train.txt'
    l2_valid_file:     Path = BASE_DIR / 'data' / 'raw' / 'L2_valid.txt'
    l2_test_file:      Path = BASE_DIR / 'data' / 'raw' / 'L2_test.txt'

    # 预处理产物目录（fastText 要求的格式）。
    pre_dir:           Path = BASE_DIR / 'data' / 'pre'

    model_dir:         Path = BASE_DIR / 'model'
    fasttext_l1:       Path = BASE_DIR / 'model' / 'ft_L1.bin'
    textcnn_l1:        Path = BASE_DIR / 'model' / 'textcnn_L1.pt'

    # L2 产物与 L1 并列放在 model/ 下，靠文件名里的 _L2 区分，互不覆盖。
    # 线上 L2 只用多标签 fastText（app/config.py 的 FASTTEXT_L2 指向 ft_L2_ova.bin），
    # 作为并行输出头给出 sub_labels，不参与级联阈值。
    fasttext_l2:       Path = BASE_DIR / 'model' / 'ft_L2.bin'
    textcnn_l2:        Path = BASE_DIR / 'model' / 'textcnn_L2.pt'
    bert_l2:           Path = BASE_DIR / 'model' / 'bert_L2'
    # rbt3_student 是原始 RBT3 预训练权重，仅为蒸馏起点而非产物，故产物另存 rbt3_distilled。
    bert_student:      Path = BASE_DIR / 'model' / 'rbt3_student'
    bert_distilled:    Path = BASE_DIR / 'model' / 'rbt3_distilled'
    bert_teacher:      Path = BASE_DIR / 'model' / 'bert_teacher'
    # 量化产物单独放一个目录，评测与线上均指向它而非 bert_distilled：
    # torch 版与 int8 ONNX 逐条预测约 0.4% 不一致，偏差会静默混入阈值（见 infer/base.py）。
    bert_distilled_onnx: Path = BASE_DIR / 'model' / 'quantized' / 'distilled'
    # TextCNN 为第一级，全部流量都经过，同样导出 ONNX 以适配不装 torch 的镜像。
    textcnn_onnx:      Path = BASE_DIR / 'model' / 'quantized' / 'textcnn'
    # bert_teacher 是量化输入源（torch 版，仅离线用），bert_teacher_onnx 才是评测与线上的产物。
    # 分两个键是因为 model_quantize.py 要从 bert_teacher 读源模型，改指过去会把它当输入。
    bert_teacher_onnx: Path = BASE_DIR / 'model' / 'quantized' / 'teacher'

    # 固定随机种子，保证切分可复现。
    seed:              int = 42
    valid_ratio:       float = 0.03
    test_ratio:        float = 0.03


# 「级」(tier) 指判定顺序与成本，「层」(level) 指 L1/L2 类别体系：
# 现有四个模型均为 L1 层、分属三个 tier；L2 层是另一套独立编号、从零训练的模型，编号混用不会报错只会整体错位。
# 层级收敛到 Level 对象：入口处定死本趟层级，函数体只认 lv.xxx，避免硬编码 Config.l1_* 漏改而静默错位。


@dataclass(frozen=True)
class Level:
    """一个类别层级的完整训练配置，实例见 LEVELS。"""

    name: str            # 'l1' / 'l2'，命令行 `--level` 认的就是它
    label_file: Path     # 类别清单，行号即类别编号
    train_file: Path
    valid_file: Path
    test_file: Path
    fasttext: Path       # fastText 产物
    textcnn: Path        # TextCNN 产物
    bert_dir: Path       # BERT 产物目录（save_pretrained 的目标）
    pre_suffix: str      # 分词缓存的文件名后缀，见 corpus()

    def corpus(self, split: str, multi_label: bool = True) -> Path:
        """返回分词缓存路径（fastText 与 TextCNN 共用）

        命名约定只在一处实现，两处各写一遍时不一致会重跑 jieba 或静默读错层级；
        L1 文件名不带后缀以免作废已生成的分词缓存，L2 才加后缀。
        """
        suffix = '_ova' if multi_label else ''
        return Config.pre_dir / f'ft_{split}{suffix}{self.pre_suffix}.txt'

    def fasttext_variant(self, multi_label: bool) -> Path:
        """返回多标签 fastText 产物路径（单标签即 self.fasttext）

        单标签与多标签各存一个模型以便对比（数据约 39% 为多标签），多标签文件名插 _ova；
        路径由 self.fasttext 推出，避免两级各写常量时拼错而静默串层或覆盖。
        """
        if not multi_label:
            return self.fasttext
        return self.fasttext.with_name(
            f'{self.fasttext.stem}_ova{self.fasttext.suffix}')


LEVELS: dict[str, Level] = {
    # L1 路径必须指向 Config 现有键：改动会作废已训练的四个模型与 model/cache/ 预测缓存
    # （缓存按产物 mtime 判新鲜度，路径一变即全部失效）。
    'l1': Level(
        name='l1',
        label_file=Config.l1_class_file,
        train_file=Config.l1_train_file,
        valid_file=Config.l1_valid_file,
        test_file=Config.l1_test_file,
        fasttext=Config.fasttext_l1,
        textcnn=Config.textcnn_l1,
        bert_dir=Config.bert_teacher,
        pre_suffix='',
    ),
    'l2': Level(
        name='l2',
        label_file=Config.l2_class_file,
        train_file=Config.l2_train_file,
        valid_file=Config.l2_valid_file,
        test_file=Config.l2_test_file,
        fasttext=Config.fasttext_l2,
        textcnn=Config.textcnn_l2,
        bert_dir=Config.bert_l2,
        pre_suffix='_l2',
    ),
}


def get_level(name: str) -> Level:
    """按名字取层级配置，取不到直接报错，不做猜测。

    猜错会拿一个层级的类别清单去训另一个层级的模型，训练与指标均正常但结果无意义。
    """
    try:
        return LEVELS[name]
    except KeyError:
        raise ValueError(
            f'不认识这个层级：{name!r}（可选：{" / ".join(LEVELS)}）') from None


@dataclass(frozen=True)
class CleanPolicy:
    """数据清洗策略

    规则需有依据且可修改：写死在代码或直接用他人洗好的数据，无法追溯数据被改了什么，也无法对比不同洗法。
    默认值只是起点，跑 `python -m training.data_clean` 会打印每条规则的影响，按数字调整。
    """

    # 1) 兜底类别语义空洞、内容混杂，模型学到的只是噪声；
    #    news 实测占全部标签的 11%，article / tip / cc 为同类小桶。
    drop_labels: tuple[str, ...] = ('news', 'article', 'tip', 'cc')

    # 2) xxx/other 表示频道下未细分的内容，作为二级类学不到东西；
    #    仅影响二级类，一级类标签（news_society）仍然有效。
    drop_sub_buckets: tuple[str, ...] = ('other',)

    # 3) 样本数少于此值的类别剔除：实测 50.3% 的一级类样本数 < 100，
    #    样本过少学不出来，而 Macro-F1 每类等权，F1=0 的类会明显拖分。
    #    设 0 表示不剔除，可对比 N=0 与 N=100 衡量长尾影响。
    min_class_count: int = 100

    # 4) 单条样本最多保留的标签数：标注时常沾边就贴，标签过多反而引入噪声。
    max_labels: int = 4
