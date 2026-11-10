"""
test_skeleton - 骨架自检

不测业务逻辑，测「配置和文件是否对得上」：配置里声明的路径 / 变量名，
实际的文件 / 键名是否存在，两侧是否引用同一份资源。

这类问题不跑就发现不了，而且报错信息离真正原因很远，所以把对账变成测试。

运行：
    pytest tests/test_skeleton.py -v
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 数据版本清单。数据本身不进版本库，靠它记录「这批数据是怎么来的」
MANIFEST = PROJECT_ROOT / 'data' / 'MANIFEST.txt'

# 全部用例不需要服务与模型，可用 `pytest -m skeleton` 单独执行。
pytestmark = pytest.mark.skeleton


# ==================== 一、配置里声明的路径必须存在 ====================

# 运行产物路径：生成之前不存在属正常状态
GENERATED = {
    'raw_file',           # 原始数据集，要跑 scripts/download_data.py 下载
    'l1_train_file', 'l1_valid_file', 'l1_test_file',   # 跑 data_clean 生成
    'l2_train_file', 'l2_valid_file', 'l2_test_file',
    'pre_dir',            # 预处理产物
    'model_dir',          # 模型产物
    'fasttext_l1', 'textcnn_l1', 'bert_student', 'bert_teacher',
    'bert_model',
    # 蒸馏产物，与 bert_student（蒸馏起点，预训练权重）不是一回事。
    'bert_distilled',
    # 二级类模型产物，与 L1 那套一样是训练产物。
    'fasttext_l2', 'textcnn_l2', 'bert_l2',
    # 量化产物：评测与线上都用这三个，三级全走 ONNX（镜像无 torch）。
    'textcnn_onnx', 'bert_distilled_onnx', 'bert_teacher_onnx',
}

# 非产物路径：必须存在，缺失即骨架不完整
def _training_paths():
    from training.config import Config
    return {k: v for k, v in vars(Config).items()
            if isinstance(v, Path) and not k.startswith('_')}


def _app_paths():
    from app.config import BaseConfig
    out = {}
    for name in dir(BaseConfig):
        if name.startswith('_'):
            continue
        val = getattr(BaseConfig, name)
        if isinstance(val, str) and str(PROJECT_ROOT) in val:
            out[name] = Path(val)
    return out


@pytest.mark.parametrize('name,path', sorted(_training_paths().items()))
def test_training_config_paths(name, path):
    """training/config.py 里声明的路径，非产物类必须存在

    产物类（GENERATED）只在真的不存在时才跳过，见下方的说明。
    """
    if name in GENERATED and not path.exists():
        pytest.skip(f'{name} 是运行产物，还没生成 —— 属正常')
    assert path.exists(), f'{name} 指向不存在的路径：{path}'


@pytest.mark.parametrize('name,path', sorted(_app_paths().items()))
def test_app_config_paths(name, path):
    """app/config.py 里声明的路径，非产物类必须存在

    同上：产物类只在不存在时跳过。
    """
    if name.lower() in {g.lower() for g in GENERATED} and not path.exists():
        pytest.skip(f'{name} 是运行产物（模型），还没训出来 —— 属正常')
    assert path.exists(), f'{name} 指向不存在的路径：{path}'


# ==================== 产物路径的检查口径 ====================

# 产物类路径只在存在时断言存在，不存在则跳过：否则产物齐全的机器上也会全部跳过。
# exists() 无法区分「还没训」与「路径拼错」，后者由 tests/test_levels.py 的路径冻结测试覆盖。


# ==================== 二、两侧引用的资源必须同一份 ====================

def test_shared_resources_not_duplicated():
    """训练侧和服务侧必须引用同一份停用词/用户词典

    存两份的话，改了其中一份很容易忘记另一份，而且不会报错 ——
    只会让离线训练和在线推理的口径悄悄不一致。
    """
    from training.config import Config as TC
    from app.config import BaseConfig as AC

    assert Path(TC.stopwords_file) == Path(AC.STOPWORDS_FILE), (
        f'停用词表两侧指向不同文件：\n'
        f'  训练侧 {TC.stopwords_file}\n'
        f'  服务侧 {AC.STOPWORDS_FILE}'
    )
    assert Path(TC.user_dict_file) == Path(AC.USER_DICT_FILE), (
        f'用户词典两侧指向不同文件：\n'
        f'  训练侧 {TC.user_dict_file}\n'
        f'  服务侧 {AC.USER_DICT_FILE}'
    )


def test_no_duplicate_stopwords_file():
    """data/ 下不该再有第二份停用词表"""
    stale = PROJECT_ROOT / 'data' / 'stopwords.txt'
    assert not stale.exists(), (
        f'{stale} 又出现了。停用词表统一放在 common/ 下，'
        f'否则两份会各自漂移，而且不会报错。'
    )


# ==================== 三、健康检查打的路由必须真实存在 ====================

def test_healthcheck_route_is_registered():
    """Dockerfile / compose 里健康检查打的路由，必须在 Flask 里注册过

    版本写错会让容器永远不健康、compose 起不来，而本地跑不受影响，很难发现。
    """
    from app import create_app

    app = create_app()
    routes = {str(r) for r in app.url_map.iter_rules()}

    sources = []
    for fname in ('Dockerfile', 'docker-compose.yml'):
        f = PROJECT_ROOT / fname
        if not f.exists():
            continue
        sources.extend(re.findall(r'/api/v\d+/', f.read_text(encoding='utf-8')))

    assert sources, 'Dockerfile / docker-compose.yml 里没找到健康检查路由，检查一下是不是被改掉了'

    for route in set(sources):
        assert route in routes, (
            f'健康检查打的是 {route}，但 Flask 里没有注册这个路由。\n'
            f'  已注册的：{sorted(r for r in routes if r.startswith("/api"))}\n'
            f'  后果：容器永远不健康，docker compose 起不来。'
        )


# ==================== 四、容器需要的文件不能被 gitignore / dockerignore 挡掉 ====================

def test_dockerignore_keeps_class_files():
    """类别清单和层级树必须能进 Docker 构建上下文

    若被 .dockerignore 排除，容器里 /labels 和 /classify 全 500，
    而健康检查仍然通过。
    """
    dockerignore = PROJECT_ROOT / '.dockerignore'
    if not dockerignore.exists():
        pytest.skip('.dockerignore 不存在')

    required = ['L1_labels.txt', 'L2_labels.txt', 'hierarchy.txt']
    for name in required:
        result = subprocess.run(
            ['git', 'check-ignore', '-q', f'data/{name}'],
            cwd=PROJECT_ROOT, capture_output=True,
        )
        assert result.returncode != 0, (
            f'data/{name} 被 .gitignore 忽略了，但它必须进版本库 '
            f'（类别编号是模型的一部分，编号错位会导致预测张冠李戴）'
        )

    # Dockerfile 里必须显式 COPY 它们
    dockerfile = (PROJECT_ROOT / 'Dockerfile').read_text(encoding='utf-8')
    for name in required:
        assert name in dockerfile, (
            f'Dockerfile 里没有 COPY {name}。\n'
            f'  后果：容器里 /app/data/ 是空的，/labels 和 /classify 全 500，\n'
            f'  而健康检查打的路由不碰这些文件，容器会显示「健康」——\n'
            f'  本地跑永远发现不了。'
        )


# ==================== 五、目录结构完整性 ====================

@pytest.mark.parametrize('rel', [
    'app/__init__.py', 'app/config.py', 'app/extensions.py', 'app/placeholder.py',
    'app/v1/prediction.py',
    # infer/ 是离线与在线共用的推理层。少了任何一个实现模块，
    # 对应那级模型就会在运行时报「没有注册名为 xxx 的实现」——
    # 而那是在第一次请求时才发生的，部署时才发现。
    'infer/__init__.py', 'infer/base.py', 'infer/fasttext_model.py',
    'infer/textcnn_model.py', 'infer/textcnn_net.py', 'infer/textcnn_spec.py',
    'infer/bert_model.py',
    'common/preprocess.py', 'common/taxonomy.py', 'common/stopwords.txt',
    'common/user_dict.txt', 'common/selectors.py', 'common/cascade.py',
    'eval/metrics.py', 'eval/risk_coverage.py', 'eval/calibration.py',
    'training/config.py', 'training/dataset.py', 'training/data_clean.py',
    'training/data_eda.py', 'training/model_train.py', 'training/model_eval.py',
    'training/selectors.py', 'training/model_compress.py', 'training/data_manifest.py',
    'training/model_quantize.py',
    'scripts/download_data.py', 'wsgi.py', 'run_pipeline.py',
    'requirements.txt', 'requirements-dev.txt', 'requirements-train.txt',
    '.env.example', '.coveragerc', '.github/workflows/ci.yml',
    'docs/方案.md', 'docs/架构.md', 'docs/技术债.md', 'docs/数据体检.md',
    'docs/实验记录.md', 'docs/部署说明.md', 'docs/阈值依据.md',
])
def test_expected_files_exist(rel):
    """骨架里的关键文件一个都不能少"""
    assert (PROJECT_ROOT / rel).exists(), f'缺少 {rel}'


# ==================== 六、接口暴露的类别清单必须和训练用的一致 ====================

def test_labels_endpoint_matches_class_file():
    """`/api/v1/labels` 返回的一级类清单，必须和 data/L1_labels.txt 逐项一致

    类别清单的行号就是类别编号；类别树只包含有父子关系的类，数量更少。
    用类别树代替清单会与模型输出编号错位，前端翻译类别名整体出错。
    """
    from app import create_app

    real = [ln.strip() for ln in
            (PROJECT_ROOT / 'data' / 'L1_labels.txt').read_text(encoding='utf-8').splitlines()
            if ln.strip() and not ln.startswith('#')]
    assert real, 'data/L1_labels.txt 是空的，先跑 python -m training.data_clean'

    data = create_app().test_client().get('/api/v1/labels').get_json()
    assert data['l1'] == real, (
        f"接口返回的 l1 和 L1_labels.txt 对不上：\n"
        f"  接口 {len(data['l1'])} 个，文件 {len(real)} 个\n"
        f"  接口前 3：{data['l1'][:3]}\n"
        f"  文件前 3：{real[:3]}"
    )

    # 类别树是子集，绝不能当类别清单用
    assert len(data['hierarchy']) < len(data['l1']), (
        '类别树的父节点数和类别数相等 —— 检查一下 /labels 是不是又拿树当清单用了'
    )


def test_placeholder_labels_are_real_classes():
    """占位结果里的标签名必须来自真实类别清单，不能是类别树的节点"""
    from app import create_app

    real = {ln.strip() for ln in
            (PROJECT_ROOT / 'data' / 'L1_labels.txt').read_text(encoding='utf-8').splitlines()
            if ln.strip() and not ln.startswith('#')}
    result = create_app().test_client().post(
        '/api/v1/classify', json={'text': '测试'}).get_json()['results'][0]

    for item in result['labels']:
        assert item['label'] in real, (
            f"占位结果里出现了不属于类别清单的标签：{item['label']}"
        )


# ==================== 七、数据版本清单 ====================

def test_manifest_must_be_versioned():
    """`data/MANIFEST.txt` 必须能进版本库

    数据本身很大、靠拷贝分发，这份清单是这批数据来源的唯一记录；
    被 ignore 掉后数据就没有版本可查了。
    """
    result = subprocess.run(['git', 'check-ignore', '-q', 'data/MANIFEST.txt'],
                            cwd=PROJECT_ROOT, capture_output=True)
    assert result.returncode != 0, (
        'data/MANIFEST.txt 被 .gitignore 忽略了。\n'
        '  数据不进版本库是有意的，但这份清单必须进 —— 它就是用来记录数据版本的。'
    )


def test_manifest_covers_every_required_file():
    """清单必须覆盖全部必需的数据文件

    漏掉的文件不会被校验，拷坏或拷到旧版都无人知晓。
    """
    if not MANIFEST.exists():
        pytest.skip('还没生成清单，跑 python -m training.data_clean')

    from training.config import Config
    from training.data_manifest import read

    # 期望清单独立列出，不从 data_manifest 读取：
    # 用被测对象自身的输出作期望值等于没有测试
    expected = {
        p.relative_to(PROJECT_ROOT).as_posix() for p in (
            Config.l1_train_file, Config.l1_valid_file, Config.l1_test_file,
            Config.l2_train_file, Config.l2_valid_file, Config.l2_test_file,
            Config.l1_class_file, Config.l2_class_file, Config.hierarchy_file,
        )
    }
    listed = {f['path'] for f in read()['files'] if f['required']}
    missing = expected - listed
    assert not missing, (
        f'清单漏了 {len(missing)} 个必需文件：{sorted(missing)}\n'
        f'  漏掉的文件不会被校验，拷坏了也不知道。'
    )


def test_data_on_disk_matches_manifest():
    """本地数据和清单必须对得上，包括「生成它的脚本没被改过」

    改了影响数据的代码却没重跑 data_clean 时这里会失败；这种状态不报错、
    不崩溃，只会在拿结果跟别人比较时才发现。
    """
    from training.config import Config

    if not Config.l1_train_file.exists():
        pytest.skip('数据还没拷过来，跑不了清单校验')

    assert MANIFEST.exists(), (
        '有数据但没有 data/MANIFEST.txt。\n'
        '  跑一次 python -m training.data_clean 生成它，并且**提交进版本库**。'
    )

    from training.data_manifest import verify

    assert verify(), '数据与清单对不上，原因见上面的输出'


def test_manifest_detects_stale_generator(tmp_path):
    """证明「脚本改了但数据没重洗」会被查出来

    测的是检查本身有没有失效 —— 永远返回通过的校验等于没有校验。
    """
    from training.config import Config

    if not MANIFEST.exists() or not Config.l1_train_file.exists():
        pytest.skip('清单或数据还没就位')

    from training.data_manifest import verify

    # 把清单里第一个「源文件」的哈希换掉，模拟「脚本被改过」
    lines, hit = [], False
    for ln in MANIFEST.read_text(encoding='utf-8').splitlines():
        if ln.startswith('源文件: ') and not hit:
            left, size, _ = ln[len('源文件: '):].split(' | ')
            ln = f'源文件: {left} | {size} | {"0" * 64}'
            hit = True
        lines.append(ln)
    assert hit, '清单里没有「源文件:」行 —— 格式被改过了？'

    fake = tmp_path / 'MANIFEST.txt'
    fake.write_text('\n'.join(lines) + '\n', encoding='utf-8')

    assert not verify(fake), (
        '把清单里的脚本哈希改成假的，verify 仍然通过了 ——\n'
        '  说明「代码改了但数据没重洗」这种情况查不出来，\n'
        '  而那是这份清单**最主要的作用**。'
    )


def test_manifest_ignores_timestamp_when_comparing():
    """只有时间戳变化不算数据变化，否则 git status 永远有噪声

    生成时间 / 生成提交每次都会变，参与比较会让重跑 data_clean 产生多余
    diff，哪怕数据逐字节相同。本测试同时守住两个方向：只动时间戳不能判成
    变了，数据真变了也不能判成没变，否则清单会安静过期。
    """
    from training.data_manifest import _strip_stamp

    base = ('版本: v1\n'
            '生成时间: 2026-09-23 14:59:08\n'
            '生成提交: 3a6beff\n'
            '数据文件: required | data/raw/L1_train.txt | 100 | 10 | abc\n')

    same_data_new_stamp = base.replace('14:59:08', '17:58:22') \
                              .replace('3a6beff', 'ac5ce37')
    assert _strip_stamp(base) == _strip_stamp(same_data_new_stamp), (
        '只有时间戳不同，却被判成「变了」——\n'
        '  数据一个字节没动也会重写清单，git status 从此永久带噪声。'
    )

    changed_data = base.replace('| 100 |', '| 101 |')
    assert _strip_stamp(base) != _strip_stamp(changed_data), (
        '数据真的变了，却被判成「没变」——\n'
        '  清单会停止更新，这比噪声严重得多：清单会安静地过期。'
    )


# ==================== 八、控制台编码 ====================

ENTRY_POINTS = [
    'training/data_clean.py', 'training/data_eda.py',
    'training/model_train.py', 'training/model_eval.py',
    'training/model_compress.py', 'training/data_manifest.py',
    'training/data_report.py',
]


@pytest.mark.parametrize('rel', ENTRY_POINTS)
def test_entry_script_calls_use_utf8_output(rel):
    """入口脚本的 main() 必须调 `use_utf8_output()`

    输出被重定向到文件或管道时，Windows 按本地编码（GBK）写入，GBK 装不下
    的字符会直接抛 UnicodeEncodeError。直接跑在控制台时走 WriteConsoleW
    不会暴露，只有 `> run.log`、接管道、CI 上才炸。
    """
    src = (PROJECT_ROOT / rel).read_text(encoding='utf-8')
    assert 'use_utf8_output()' in src, (
        f'{rel} 没有调 use_utf8_output()（见 common/console.py）。\n'
        f'  后果：`python -m ... > run.log` 时可能在打印中文的环节直接崩掉。'
    )


def test_utf8_output_survives_gbk_redirect():
    """把输出强制成 GBK，验证 use_utf8_output() 确实有效

    同时反证测试不是空的：下面会先证明不调它确实会崩。
    """
    env = {**os.environ, 'PYTHONIOENCODING': 'gbk'}
    chars = '− → ★ ✗'              # GBK 装不下这几个字符

    fixed = subprocess.run(
        [sys.executable, '-c',
         'from common.console import use_utf8_output; '
         f'use_utf8_output(); print({chars!r})'],
        cwd=PROJECT_ROOT, capture_output=True, env=env)
    assert fixed.returncode == 0, (
        '调了 use_utf8_output() 还是崩了：\n'
        + fixed.stderr.decode('utf-8', 'replace')
    )

    # 反证：不调它就该崩。不崩说明这个测试没模拟出真实场景，是空的
    plain = subprocess.run(
        [sys.executable, '-c', f'print({chars!r})'],
        cwd=PROJECT_ROOT, capture_output=True, env=env)
    assert plain.returncode != 0, (
        '不调 use_utf8_output() 竟然也没崩 —— 说明 GBK 重定向没被真正模拟出来，\n'
        '  这个测试是空的，起不到守卫作用。'
    )
