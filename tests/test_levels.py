"""类别层级（L1 / L2）训练路由的契约测试。

层级接错不会报错：清单错位会让训练集被过滤到个位数，或让 __label__N
指向另一套类名。这里钉住路径不重合、层级名报错、切分标签属于本层。
"""
from pathlib import Path

import pytest

pytestmark = pytest.mark.skeleton

ROOT = Path(__file__).resolve().parent.parent

# L1 路径的冻结值：model/cache/ 按产物路径 + mtime 判新鲜度，
# 路径一改缓存全废，评测需重推。改动需同步评估代价。
_L1_FROZEN = {
    'label_file': 'data/L1_labels.txt',
    'train_file': 'data/raw/L1_train.txt',
    'valid_file': 'data/raw/L1_valid.txt',
    'test_file': 'data/raw/L1_test.txt',
    'fasttext': 'model/ft_L1.bin',
    'textcnn': 'model/textcnn_L1.pt',
    'bert_dir': 'model/bert_teacher',
}

_LEVEL_FIELDS = tuple(_L1_FROZEN)
_SPLITS = ('train', 'valid', 'test')


def _levels():
    from training.config import LEVELS
    return LEVELS


# 一、两层不许撞


def test_l1的路径一个都没动():
    """L1 产物路径必须与加 L2 之前逐字一致。

    失败不代表坏了，代表要算账：已训好的四个 L1 模型和预测缓存都会作废。
    """
    from training.config import BASE_DIR
    l1 = _levels()['l1']
    moved = {field: str(getattr(l1, field))
             for field, rel in _L1_FROZEN.items()
             if getattr(l1, field) != BASE_DIR / rel}
    assert not moved, f'L1 的路径被改动了：{moved}'


def test_两层的产物路径无一重合():
    l1, l2 = _levels()['l1'], _levels()['l2']
    same = [f for f in _LEVEL_FIELDS if getattr(l1, f) == getattr(l2, f)]
    assert not same, f'两层指向了同一个产物：{same}'


@pytest.mark.parametrize('split', _SPLITS)
@pytest.mark.parametrize('multi_label', [True, False])
def test_两层的分词缓存无一重合(split, multi_label):
    """分词缓存撞了，就是拿一个层级的类别编号去喂另一个层级的模型。"""
    l1, l2 = _levels()['l1'], _levels()['l2']
    assert l1.corpus(split, multi_label) != l2.corpus(split, multi_label)


def test_分词缓存的命名约定():
    """文件名由 Level.corpus() 一处拼出。

    该约定原先在训练函数里写了两遍，一旦不一致，TextCNN 要么重跑 jieba，
    要么读到另一个层级的文件（静默错位）。
    """
    from training.config import Config
    l1, l2 = _levels()['l1'], _levels()['l2']
    assert l1.corpus('train') == Config.pre_dir / 'ft_train_ova.txt'
    assert l1.corpus('train', multi_label=False) == Config.pre_dir / 'ft_train.txt'
    assert l2.corpus('train') == Config.pre_dir / 'ft_train_ova_l2.txt'
    assert l2.corpus('valid', multi_label=False) == Config.pre_dir / 'ft_valid_l2.txt'


def test_fasttext的ova产物是从单标签路径推出来的():
    """多标签产物在文件名里插一个 _ova，两级都不能推歪。

    推歪不会报错：某一层会静默训到另一层的产物上，或覆盖对方的 .bin，
    下一次评测才会发现数字不对。
    """
    l1, l2 = _levels()['l1'], _levels()['l2']
    assert l1.fasttext_variant(True).name == 'ft_L1_ova.bin'
    assert l2.fasttext_variant(True).name == 'ft_L2_ova.bin'
    for lv in (l1, l2):
        assert lv.fasttext_variant(False) == lv.fasttext


# 二、认不出来就报错，不许猜


@pytest.mark.parametrize('bad', ['l3', 'L1', 'L2', '', '1', 'l1 ', 'l1\t', ' l1'])
def test_层级名写错要报错(bad):
    """大小写、空格、层级不存在一律报错。

    不能宽容地把 L2 认成 l2：那等于替用户决定去训另一个模型。
    """
    from training.config import get_level
    with pytest.raises(ValueError):
        get_level(bad)


def test_层级名报错时要说清可选值():
    from training.config import LEVELS, get_level
    with pytest.raises(ValueError) as excinfo:
        get_level('l9')
    for name in LEVELS:
        assert name in str(excinfo.value)


@pytest.mark.parametrize('argv,expected', [
    (['textcnn'], (None, ['textcnn'])),
    (['textcnn', '--level', 'l2'], ('l2', ['textcnn'])),
    (['--level', 'l2', 'textcnn'], ('l2', ['textcnn'])),
    (['textcnn', '500000', '--level', 'l2'], ('l2', ['textcnn', '500000'])),
    (['bert', '--level', 'l2', 'epochs=3'], ('l2', ['bert', 'epochs=3'])),
    (['bert', 'epochs=3', 'max_train=100', '--level', 'l2'],
     ('l2', ['bert', 'epochs=3', 'max_train=100'])),
])
def test_level开关位置随意且不吞别的参数(argv, expected):
    model_train = pytest.importorskip('training.model_train')
    assert model_train._take_option(list(argv), '--level') == expected


def test_level后面没跟值要报错():
    model_train = pytest.importorskip('training.model_train')
    with pytest.raises(SystemExit):
        # 悬空的话必须报错 —— 悄悄当成「没传」就会按 L1 训一整晚
        model_train._take_option(['textcnn', '--level'], '--level')


def test_train_bert的label_file不许有默认值():
    """三个路径必须一起给，不能有默认值。

    默认值意味着忘了传也不报错，会拿默认清单给另一层级的模型编号。
    """
    import inspect
    model_train = pytest.importorskip('training.model_train')
    empty = inspect.Parameter.empty
    assert inspect.signature(model_train.train_bert).parameters['label_file'].default is empty
    assert inspect.signature(model_train._prep_fasttext).parameters['label_file'].default is empty


def test_两个训练入口都收level参数():
    import inspect
    model_train = pytest.importorskip('training.model_train')
    for func in (model_train.train_fasttext, model_train.train_textcnn):
        assert 'level' in inspect.signature(func).parameters, func.__name__
        # 默认仍是 L1，既有的命令无需改动
        assert inspect.signature(func).parameters['level'].default == 'l1'


# 三、真实数据：标签必须属于本层级


def _labels_used(split_file: Path) -> set:
    """切分文件里出现过的所有标签名（只读第一列，不碰正文）"""
    used = set()
    with open(split_file, encoding='utf-8') as file_obj:
        for line in file_obj:
            head = line.split('\t', 1)[0]
            used.update(x for x in head.split(',') if x)
    return used


@pytest.mark.parametrize('level', ['l1', 'l2'])
@pytest.mark.parametrize('split', _SPLITS)
def test_切分文件的标签全部属于本层级(level, split):
    """类别清单与切分文件必须属于同一层级。

    层级接错（如 L2 训练读到 L1 的切分文件）会在这里暴露成一片越界标签，
    而不是训练后拿一份看似正常的低分去猜原因。
    """
    lv = _levels()[level]
    if not lv.train_file.exists():
        pytest.skip(f'切分文件还没生成：{lv.train_file}')
    declared = {x.strip() for x in
                lv.label_file.read_text(encoding='utf-8').splitlines() if x.strip()}
    outside = _labels_used(getattr(lv, f'{split}_file')) - declared
    assert not outside, (
        f'{level} 的 {split} 里有 {len(outside)} 个标签不在 '
        f'{lv.label_file.name} 里：{sorted(outside)[:10]}\n'
        f'  多半是层级接错了（这份切分其实是另一层的），或者清单该重跑 data_clean 了。')


def test_两层的清单行数就是那两个数():
    """73 / 313 用数字钉住，改了要知道。"""
    l1, l2 = _levels()['l1'], _levels()['l2']
    if not l2.label_file.exists():
        pytest.skip('类别清单还没生成')
    n_l1 = len(l1.label_file.read_text(encoding='utf-8').splitlines())
    n_l2 = len(l2.label_file.read_text(encoding='utf-8').splitlines())
    assert (n_l1, n_l2) == (73, 313), (
        f'类别数变成了 {n_l1} / {n_l2}。\n'
        f'  改了 data_clean 的话这是**预期内**的，改这里的数字即可；\n'
        f'  没改的话说明清单被别的什么东西动过，先查清楚再继续。')


def test_两层有3个同名类这是数据的固有性质():
    """L1 与 L2 各有 business / marvel / photography 同名。

    这是路径式类别体系的必然：business 是单段路径，news_finance/business
    的第二段也叫 business，同名不同义、编号各排各的。
    接层级一致性判据前必须知道：判据按类名查树，两个模型都答对同一概念
    也会被判成矛盾。
    """
    l1, l2 = _levels()['l1'], _levels()['l2']
    if not l2.label_file.exists():
        pytest.skip('类别清单还没生成')
    names_l1 = {x.strip() for x in l1.label_file.read_text(encoding='utf-8').splitlines()}
    names_l2 = {x.strip() for x in l2.label_file.read_text(encoding='utf-8').splitlines()}
    assert names_l1 & names_l2 == {'business', 'marvel', 'photography'}
