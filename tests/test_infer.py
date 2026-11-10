"""推理层测试：产物识别、导出溯源、无 torch 可运行、空内容弃权。

这四组防的都是静默失效：认错产物、线上依赖不存在的包、无内容输入被瞎猜，
出错时不报错，只会让离线数字和线上表现对不上。
"""
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from infer import detect_kind
from infer.base import (EXPORT_STAMP, _IMPLEMENTATIONS, KINDS, TierModel,
                        warn_if_export_stale)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skeleton


# 一、产物形态 → 实现


def test_量化目录认成_onnx():
    """量化目录里有 .onnx 时走 onnxruntime，线上跑的就是这份。"""
    from training.config import Config
    for path in (Config.bert_distilled_onnx, Config.bert_teacher_onnx):
        if not path.exists():
            pytest.skip(f'产物不存在（还没量化）：{path}')
        assert detect_kind(path) == 'onnx-bert', (
            f'{path} 应该认成 onnx-bert，实际认成 {detect_kind(path)}'
        )


def test_未量化的目录认成_torch():
    """只有 config.json 的目录走 torch，离线使用。"""
    from training.config import Config
    if not Config.bert_teacher.exists():
        pytest.skip('原始老师产物不存在')
    assert detect_kind(Config.bert_teacher) == 'torch-bert'


def test_认不出的产物直接报错():
    """认不出时必须报错，不能猜一个实现。

    猜错会拿另一个模型的分数定阈值，而且不会有人发现。
    """
    with pytest.raises(ValueError, match='认不出'):
        detect_kind(PROJECT_ROOT / 'README.md')


def test_登记的实现在模块里都有注册():
    """_IMPLEMENTATIONS 登记的 kind，对应模块确实 @register 了它。

    漏登记模块路径时 build 会在线上第一次请求才 ImportError。
    KINDS 是惰性填充的，import 本文件时为空，所以只能验证「登记的能兑现」
    这个方向。
    """
    import importlib
    for kind, module_path in _IMPLEMENTATIONS.items():
        importlib.import_module(module_path)
        assert kind in KINDS, (
            f'{module_path} 导入了但注册表里没有 {kind!r}（@register 漏了？）'
        )


# 二、导出产物的溯源

# 防的是「重训了源模型，却忘了重新导出」：跑的是旧模型，所有数字自洽，
# 不报警就发现不了。见 infer/base.py 的 warn_if_export_stale。


def test_每个导出产物都带溯源指纹():
    """有 ONNX 的目录里必须有 export_source.json。

    没有指纹守卫就查不了。产物是部署件，会被拷来拷去，所以要连指纹一起拷；
    指纹存相对路径，换个目录也对得上。
    """
    from training.config import Config
    for path in (Config.textcnn_onnx, Config.bert_distilled_onnx,
                 Config.bert_teacher_onnx):
        if not path.exists():
            pytest.skip(f'产物不存在（还没导出）：{path}')
        assert (path / EXPORT_STAMP).exists(), (
            f'{path} 里没有 {EXPORT_STAMP} —— 重新导出一次就有了：\n'
            f'  textcnn  → python -m training.export_textcnn\n'
            f'  另外两个 → python -m training.model_quantize <名字>'
        )


def test_源没变时不报警(capsys):
    """指纹对得上时不许输出任何警告。

    假警报一多就没人看，真出事时也不会有人看。
    """
    from training.config import Config
    for path in (Config.textcnn_onnx, Config.bert_teacher_onnx):
        if not path.exists():
            continue
        warn_if_export_stale(path)
    assert '⚠' not in capsys.readouterr().out


def test_源变了才报警(tmp_path, capsys):
    """改错指纹里的 sha 必须报警，并给出重导命令。

    改指纹与改源对守卫等价，都是「对不上」，但前者可逆。
    """
    from training.config import Config
    if not Config.textcnn_onnx.exists():
        pytest.skip('产物不存在')
    stamp = json.loads((Config.textcnn_onnx / EXPORT_STAMP).read_text(encoding='utf-8'))
    for record in stamp['files'].values():
        record['sha256'] = '0' * 64
        # mtime 也要一起改：只改 sha 时守卫因 mtime 相符直接短路，
        # 走不到哈希那一步（有意的短路，见 warn_if_export_stale）。
        record['mtime'] = 0
    (tmp_path / EXPORT_STAMP).write_text(json.dumps(stamp, ensure_ascii=False),
                                         encoding='utf-8')

    warn_if_export_stale(tmp_path)
    out = capsys.readouterr().out
    assert '⚠' in out and '重新导出' in out, (
        f'应该报「源变了」并给出重导命令，实际输出：{out!r}'
    )


@pytest.mark.parametrize('case', ['没有指纹文件', '源不在本机', '指纹读不动'])
def test_三种情况必须闭嘴(tmp_path, capsys, case):
    """守卫不该响的三种情况：没有指纹文件、源不在本机、指纹读不动。

    部署镜像只挂载 model/quantized/，源模型不在容器里是正常状态；
    指纹读不动也不该把服务拦住。漏一种就会在部署环境刷假警报。
    """
    from training.config import Config
    if not Config.textcnn_onnx.exists():
        pytest.skip('产物不存在')
    if case == '没有指纹文件':
        pass
    elif case == '源不在本机':
        stamp = json.loads((Config.textcnn_onnx / EXPORT_STAMP)
                           .read_text(encoding='utf-8'))
        stamp['files'] = {'model/不存在的目录/model.safetensors':
                          {'size': 1, 'mtime': 0, 'sha256': 'x'}}
        (tmp_path / EXPORT_STAMP).write_text(json.dumps(stamp, ensure_ascii=False),
                                             encoding='utf-8')
    else:
        (tmp_path / EXPORT_STAMP).write_text('{ 这不是 json', encoding='utf-8')

    warn_if_export_stale(tmp_path)
    assert '⚠' not in capsys.readouterr().out, f'{case} 不该报警'


# 三、没有 torch 也能跑（部署洞回归）

_BLOCK_AND_LOAD = textwrap.dedent('''
    import sys

    # 让 torch「没装」，而不是让 import 它「报错」：两者不等价，
    # transformers 会 find_spec('torch') 探测，真实镜像里返回 None。
    # 若让 find_spec 抛 ImportError，会造出真机上不存在的故障。
    # sys.modules[name] = None 是 CPython「这个名字不可导入」的标准表示。
    for _name in [m for m in list(sys.modules)
                  if m == 'torch' or m.startswith('torch.')]:
        del sys.modules[_name]
    sys.modules['torch'] = None

    import infer
    from training.config import Config

    # 这四个路径即 docker-compose.yml 挂载的四个产物。
    # textcnn 必须用 textcnn_onnx：挂哪一份就测哪一份。
    SLOTS = {
        'fasttext': Config.fasttext_l1,
        'textcnn':  Config.textcnn_onnx,
        'student':  Config.bert_distilled_onnx,
        'teacher':  Config.bert_teacher_onnx,
    }
    texts = ['国足客场不敌日本，出线形势严峻', '某公司发布新款折叠屏手机']
    for name, path in SLOTS.items():
        if not path.exists():
            print(f'SKIP {name} {path}')
            continue
        model = infer.build(name, path)
        rows = model(texts, top_n=3)
        assert len(rows) == len(texts), f'{name} 返回条数不对'
        for row in rows:
            assert row and row[0]['label'], f'{name} 没给出 Top-1'
        # 走到这里还没炸，就说明这个槽位没有依赖 torch
    # 判据是「值不是 None」：上面把 sys.modules['torch'] 置为 None 作哨兵，
    # 用「键不在」会恒为假；非 None 说明真有东西把 torch 导了进来。
    assert sys.modules.get('torch') is None, (
        '加载过程中把 torch 拖进来了 —— 线上没有它'
    )
    print('OK')
''')


def test_四个模型都不依赖_torch():
    """在 torch 被挡住的环境里加载四个模型并推理。

    失败说明生产镜像里跑不起来；本地装了 torch，部署前怎么试都发现不了。
    """
    from training.config import Config
    missing = [str(p) for p in (Config.fasttext_l1, Config.textcnn_onnx,
                                Config.bert_distilled_onnx,
                                Config.bert_teacher_onnx) if not p.exists()]
    if missing:
        pytest.skip(f'产物不齐，跳过：{missing}')

    result = subprocess.run(
        [sys.executable, '-c', _BLOCK_AND_LOAD],
        cwd=PROJECT_ROOT, capture_output=True, text=True,
        encoding='utf-8', errors='replace',
        env={**__import__('os').environ, 'PYTHONIOENCODING': 'utf-8'},
    )
    assert result.returncode == 0, (
        f'在「没有 torch」的环境里加载失败 —— 生产镜像会以同样的方式失败。\n'
        f'--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}'
    )
    assert 'OK' in result.stdout


# 四、没有内容的输入必须弃权


@pytest.mark.parametrize('text, word_has, char_has', [
    # 纯标点：两种口径都没有内容，三级全弃权后拒识
    ('。。。？？？！！！', False, False),
    # 词级口径删掉整个【…】，字级口径看得见：一级弃权、二级仍能作答的样本
    ('【特朗普有望发布有关叙利亚的声明】', False, True),
    # 词级视图是 '! ! !'，非空但没有可分类内容
    ('!!!???', False, False),
    ('   ', False, False),
    ('', False, False),
    ('央行降准', True, True),
    ('123', True, True),
])
def test_两种预处理口径下的有无内容(text, word_has, char_has):
    """has_content 判的是「有没有字母或数字」，不是「字符串空不空」。

    '!!!???' 的词级视图是 '! ! !'，非空，只能用 Unicode 类别判；
    '【…】' 的两级口径看到的文本不同，所以有无内容必须按各自口径分别判。
    """
    from common.preprocess import clean_text_for_bert, has_content
    from infer.base import word_preprocessor

    assert has_content(word_preprocessor()(text)) is word_has
    assert has_content(clean_text_for_bert(text)) is char_has


class _StubTier(TierModel):
    """不加载权重的 TierModel，只用来观察 __call__ 如何分派。

    要验的是分派逻辑：谁被送进 _infer、调了几次，不是模型输出。
    """

    kind = 'stub'
    text_mode = 'word'

    def __init__(self):
        super().__init__('stub', Path('.'))
        self.loaded = 0
        self.seen = []                  # `_infer` 每次收到的文本

    def load(self):
        self.loaded += 1
        self._loaded = True

    @property
    def labels(self):
        return ['a', 'b']

    def prepare(self, texts):
        return list(texts)              # 原样返回，方便看送进去了什么

    def _infer(self, texts, top_n):
        self.seen.append(list(texts))
        return [[{'label': 'a', 'prob': 0.9}] for _ in texts]


def test_没有内容的样本弃权_且不许拆散批处理():
    """无内容样本返回空行，其余照常，且 _infer 只被调用一次。

    不弃权会让空串被 agree_gate 判成一致；弃权时逐条调用 _infer 会让
    BERT 掉到 batch=1，吞吐差一个数量级。正确解是挑出有内容的下标
    一次送进去，再按下标拼回去。
    """
    texts = ['央行降准', '。。。？？？！！！', '国足输球', '!!!???', '股市大涨']
    model = _StubTier()

    rows = model(texts, top_n=3)

    assert len(rows) == len(texts), '返回条数要和输入一一对应'
    assert rows[1] == [] and rows[3] == [], '没有内容的样本要弃权（空行）'
    for index in (0, 2, 4):
        assert rows[index] and rows[index][0]['label'] == 'a'

    assert model.loaded == 1, 'load() 只该调一次'
    assert model.seen == [['央行降准', '国足输球', '股市大涨']], (
        f'_infer 应当只被调一次、且只收到有内容的那几条，实际收到 {model.seen!r}'
    )


def test_一条有内容的都没有时_不进模型():
    model = _StubTier()
    assert model(['。。。？？？！！！', '!!!???']) == [[], []]
    assert model.seen == [], '全都没内容时不该调 _infer'


def test_空输入直接返回_连权重都不加载():
    model = _StubTier()
    assert model([]) == []
    assert model.loaded == 0
