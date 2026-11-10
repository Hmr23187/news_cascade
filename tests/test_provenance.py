"""
test_provenance - 产物与类别清单的溯源校验

fastText 的 `.bin` 只存「第 N 号类」而不存类别清单：清单重排而模型未重训时，
`__label__N` 会指向另一个类，不报错但全部结果失效。条数不一致容易发现，
条数相同、顺序不同的错位才是核心用例。

运行：
    pytest tests/test_provenance.py -v
"""
import re
from pathlib import Path

import pytest

from common.provenance import (
    check_provenance, labels_digest, read_provenance, sidecar_path,
    write_provenance,
)

# 全是本模块自己的事：不碰模型、不碰服务、不碰真实产物，随时可跑。
pytestmark = pytest.mark.skeleton


LABELS = ['news_sports', 'news_finance', 'funny', 'news_tech']

_RETRAIN_CMD = 'python -m training.model_train fasttext'
_BACKFILL_CMD = 'python scripts/write_provenance.py'


def _artifact(tmp_path: Path, name: str = 'ft_L1.bin') -> Path:
    """假装一个产物。内容无所谓 —— 溯源认的是清单，不读产物本身。"""
    path = tmp_path / name
    path.write_bytes(b'not a real fasttext model')
    return path


def _label_file(tmp_path: Path, labels: list[str] | None = None) -> Path:
    path = tmp_path / 'L1_labels.txt'
    path.write_text('\n'.join(labels if labels is not None else LABELS) + '\n',
                    encoding='utf-8')
    return path


# ==================== 核心：顺序变了要报出来 ====================

def test_逐条一致时判ok(tmp_path):
    art, label_file = _artifact(tmp_path), _label_file(tmp_path)
    write_provenance(art, label_file, LABELS, 'l1')

    status, _ = check_provenance(art, label_file, LABELS, n_model=len(LABELS))
    assert status == 'ok'


def test_条数一样但顺序换过必须报出来(tmp_path):
    """条数相同、顺序不同的错位是最危险的一种

    模型能加载、能预测、指标也像正常数字，全程不报错。
    """
    art, label_file = _artifact(tmp_path), _label_file(tmp_path)
    write_provenance(art, label_file, LABELS, 'l1')

    # 0 号和 1 号对调 —— 条数一个没变
    swapped = [LABELS[1], LABELS[0], LABELS[2], LABELS[3]]
    _label_file(tmp_path, swapped)

    status, message = check_provenance(art, label_file, swapped,
                                       n_model=len(swapped))
    assert status == 'mismatch'
    assert len(swapped) == len(LABELS)              # 前提：条数确实没变

    # 报错要能直接照着修：指出是第几号、两边分别是什么
    assert re.search(r'第\s+0\s+号', message), message
    assert re.search(r'第\s+1\s+号', message), message
    assert LABELS[0] in message and LABELS[1] in message
    assert _RETRAIN_CMD in message


# ==================== 说不清的时候要承认说不清 ====================

def test_没有sidecar时只说证明不了而不是报错(tmp_path):
    art, label_file = _artifact(tmp_path), _label_file(tmp_path)

    status, message = check_provenance(art, label_file, LABELS,
                                       n_model=len(LABELS))
    assert status == 'unproven'
    assert '证明不了' in message
    # 要给出可执行的补救动作：补写 sidecar，而不是重训 ——
    # 重训会改动已有产物和写进文档的数字。
    assert _BACKFILL_CMD in message
    assert _RETRAIN_CMD not in message


def test_sidecar内容不是json时当没有(tmp_path):
    art, label_file = _artifact(tmp_path), _label_file(tmp_path)
    sidecar_path(art).write_text('这不是 json', encoding='utf-8')

    assert read_provenance(art) is None
    assert check_provenance(art, label_file, LABELS,
                            n_model=len(LABELS))[0] == 'unproven'


def test_sidecar位置是个目录时不崩(tmp_path):
    """docker-compose 的 sidecar 是单文件挂载，宿主缺文件时 Docker 会建目录

    于是「文件不存在」在这里表现为 IsADirectoryError —— 可选的溯源文件
    不该让服务起不来。
    """
    art, label_file = _artifact(tmp_path), _label_file(tmp_path)
    sidecar_path(art).mkdir()               # 是目录，不是文件

    assert read_provenance(art) is None
    assert check_provenance(art, label_file, LABELS,
                            n_model=len(LABELS))[0] == 'unproven'


# ==================== 三方对账：模型 / sidecar / 清单 ====================

def test_模型条数和清单对不上时先报这一档(tmp_path):
    """条数都对不上时，逐条索引本身就没有意义了 —— 先说这一档"""
    art, label_file = _artifact(tmp_path), _label_file(tmp_path)

    status, message = check_provenance(art, label_file, LABELS,
                                       n_model=len(LABELS) + 1)
    assert status == 'mismatch'
    assert '条数就对不上' in message


def test_sidecar不是这份产物的时要认出来(tmp_path):
    """sidecar 的类数和产物对不上 —— 那是别的产物留下的 sidecar

    拷贝、改名、拿错产物都会长这样：清单和产物互相一致，单看毫无问题。
    清单、sidecar、产物三者两两都可能不一致，少比一对就漏一种。
    """
    art, label_file = _artifact(tmp_path), _label_file(tmp_path)
    # sidecar 是别的产物留下的（313 类），而手上这个只有 4 类
    write_provenance(art, label_file, [f'cls_{i}' for i in range(313)], 'l2')

    status, message = check_provenance(art, label_file, LABELS,
                                       n_model=len(LABELS))
    assert status == 'mismatch'
    assert 'sidecar 不是这份产物的' in message


# ==================== 两条不变量 ====================

def test_不会把train记录降级成backfill(tmp_path):
    """训练当时的记录是硬证据，不能被后来的补写盖掉

    每次跑训练脚本都会走到「加载已有产物」分支，不挡住的话第二次跑就会
    用「某天核对过」覆盖唯一的证据，并且不报错。
    """
    art, label_file = _artifact(tmp_path), _label_file(tmp_path)
    write_provenance(art, label_file, LABELS, 'l1', source='train')

    assert write_provenance(art, label_file, LABELS, 'l1',
                            source='backfill') is None
    assert read_provenance(art)['source'] == 'train'


def test_清单换行符不同时仍然判ok(tmp_path):
    """锁住「哈希算清单内容、不算文件字节」的决定

    换行符（Windows 检出为 CRLF）和末尾空行都与映射无关，却会改变字节；
    按字节哈希会导致跨平台每次启动误报。`data/MANIFEST.txt` 问的是数据
    文件有没有被换过，按字节算，两者不是同一个问题。
    """
    from infer.base import read_label_list

    art, label_file = _artifact(tmp_path), _label_file(tmp_path)
    write_provenance(art, label_file, LABELS, 'l1')

    crlf = tmp_path / 'crlf_L1_labels.txt'
    crlf.write_bytes(('\r\n'.join(LABELS) + '\r\n').encode('utf-8'))
    read_back = read_label_list(crlf)

    assert read_back == LABELS                              # 映射没变
    assert labels_digest(read_back) == labels_digest(LABELS)
    assert check_provenance(art, crlf, read_back,
                            n_model=len(LABELS))[0] == 'ok'
