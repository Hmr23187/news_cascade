#!/usr/bin/env python3
"""下载并校验 int8 模型发布包。

用法（在项目根目录）：
    python scripts/download_models.py
    python scripts/download_models.py --force     # 覆盖已有 model/

从 GitHub Releases 下载，直连超时则依次尝试镜像；校验 zip 的 SHA256 后
解压到 model/，再按包内 SHA256SUMS.txt 逐文件校验。

环境变量：NEWS_CASCADE_OWNER / NEWS_CASCADE_REPO / NEWS_CASCADE_TAG。
"""
from __future__ import annotations

import hashlib
import os
import shutil
import stat
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / 'model'

OWNER = os.environ.get('NEWS_CASCADE_OWNER', 'Hmr23187')
REPO = os.environ.get('NEWS_CASCADE_REPO', 'news_cascade')
TAG = os.environ.get('NEWS_CASCADE_TAG', 'models-v1')
ASSET = 'news_cascade-models-int8-v1.zip'
SUMS = 'SHA256SUMS.txt'

# 顺序即尝试顺序：直连优先，镜像兜底。
CHANNELS = [
    'https://github.com/{owner}/{repo}/releases/download/{tag}/{name}',
    'https://gh-proxy.com/https://github.com/{owner}/{repo}/releases/download/{tag}/{name}',
    'https://ghproxy.net/https://github.com/{owner}/{repo}/releases/download/{tag}/{name}',
    'https://gh.ddlc.top/https://github.com/{owner}/{repo}/releases/download/{tag}/{name}',
    'https://ghproxy.cc/https://github.com/{owner}/{repo}/releases/download/{tag}/{name}',
]

EXPECTED = [
    'ft_L1.bin',
    'ft_L1.bin.meta.json',
    'ft_L2_ova.bin',
    'ft_L2_ova.bin.meta.json',
    'quantized/textcnn/model.onnx',
    'quantized/textcnn/textcnn_config.json',
    'quantized/textcnn/vocab.txt',
    'quantized/textcnn/export_source.json',
    'quantized/distilled/model_int8.onnx',
    'quantized/distilled/config.json',
    'quantized/distilled/label_list.txt',
    'quantized/distilled/special_tokens_map.json',
    'quantized/distilled/tokenizer.json',
    'quantized/distilled/tokenizer_config.json',
    'quantized/distilled/vocab.txt',
    'quantized/distilled/train_config.json',
    'quantized/distilled/export_source.json',
    'quantized/teacher/model_int8.onnx',
    'quantized/teacher/config.json',
    'quantized/teacher/label_list.txt',
    'quantized/teacher/special_tokens_map.json',
    'quantized/teacher/tokenizer.json',
    'quantized/teacher/tokenizer_config.json',
    'quantized/teacher/vocab.txt',
    'quantized/teacher/train_config.json',
    'quantized/teacher/export_source.json',
]

UA = {'User-Agent': 'Mozilla/5.0 (news_cascade model downloader)'}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as file_obj:
        while chunk := file_obj.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def download(name: str, dest: Path) -> bool:
    """依次尝试各下载通道，成功返回 True。"""
    for index, template in enumerate(CHANNELS, 1):
        url = template.format(owner=OWNER, repo=REPO, tag=TAG, name=name)
        try:
            request = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(request, timeout=300) as response:
                with open(dest, 'wb') as out:
                    shutil.copyfileobj(response, out, length=1 << 20)
            print(f'  [通道{index}] 成功：{dest.stat().st_size / 1024 / 1024:.1f} MiB')
            return True
        except Exception as exc:  # noqa: BLE001 - 逐个通道兜底，失败原因只打印
            print(f'  [通道{index}] 失败：{type(exc).__name__}')
    return False


def parse_sums(path: Path) -> dict[str, str]:
    """解析 SHA256SUMS，返回 {文件名: sha256}。"""
    result: dict[str, str] = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            result[parts[1].lstrip('*')] = parts[0].lower()
    return result


def safe_extract(zip_path: Path, target: Path) -> None:
    """解压并拒绝符号链接与越界路径。"""
    target = target.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            if stat.S_ISLNK(member.external_attr >> 16):
                raise SystemExit(f'压缩包包含符号链接，拒绝解压：{member.filename}')
            member_path = (target / member.filename).resolve()
            if not str(member_path).startswith(str(target) + os.sep):
                raise SystemExit(f'压缩包包含越界路径，拒绝解压：{member.filename}')
        zf.extractall(target)


def main() -> None:
    force = '--force' in sys.argv[1:]

    if '<' in OWNER or '<' in REPO:
        raise SystemExit(
            'OWNER / REPO 还是占位符。请先设置：\n'
            '    export NEWS_CASCADE_OWNER=你的GitHub用户名\n'
            '    export NEWS_CASCADE_REPO=news_cascade\n'
            '或直接修改本文件顶部的默认值。'
        )

    existing = [
        path for path in MODEL_DIR.rglob('*')
        if path.is_file() and path.name != '.gitkeep'
    ] if MODEL_DIR.exists() else []
    if existing and not force:
        raise SystemExit(
            f'{MODEL_DIR} 里已经有 {len(existing)} 个文件。\n'
            '  想覆盖请加 --force；想保留就先移走整个 model/ 目录。'
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix='news_cascade_dl_') as tmp:
        tmp_dir = Path(tmp)
        sums_path = tmp_dir / SUMS
        zip_path = tmp_dir / ASSET

        print(f'下载 {SUMS}')
        if not download(SUMS, sums_path):
            raise SystemExit(
                'SHA256SUMS.txt 下载失败（所有通道）。\n'
                '  请检查 Release 是否已发布、OWNER/REPO/TAG 是否正确，\n'
                '  或手动下载后放进 model/ 并自行核对。'
            )

        sums = parse_sums(sums_path)
        expected_hash = sums.get(ASSET)
        if not expected_hash:
            raise SystemExit(f'{SUMS} 里没有 {ASSET} 的记录，拒绝继续。')

        print(f'\n下载 {ASSET}')
        if not download(ASSET, zip_path):
            raise SystemExit(
                '模型包下载失败（所有通道）。\n'
                '  可手动从 Release 页面下载后解压到 model/。'
            )

        actual_hash = sha256_file(zip_path)
        if actual_hash != expected_hash:
            raise SystemExit(
                f'哈希不匹配，拒绝解压：\n'
                f'  期望 {expected_hash}\n'
                f'  实际 {actual_hash}'
            )
        print(f'  哈希校验通过：{actual_hash[:16]}…')

        print(f'\n解压到 {MODEL_DIR}')
        safe_extract(zip_path, MODEL_DIR)

        inner_sums = MODEL_DIR / SUMS
        if inner_sums.exists():
            inner = parse_sums(inner_sums)
            bad = []
            for rel, expected in inner.items():
                path = MODEL_DIR / rel
                if not path.is_file():
                    bad.append(f'{rel}（缺失）')
                elif sha256_file(path) != expected:
                    bad.append(f'{rel}（哈希不匹配）')
            if bad:
                raise SystemExit('包内文件校验失败：\n  ' + '\n  '.join(bad))
            print(f'  包内 {len(inner)} 个文件校验通过')

    missing = [name for name in EXPECTED if not (MODEL_DIR / name).is_file()]
    if missing:
        raise SystemExit('解压后仍缺文件：\n  ' + '\n  '.join(missing))

    print('\n完成。下一步：')
    print('    pytest -m skeleton')
    print('    USE_PLACEHOLDER=false python wsgi.py')


if __name__ == '__main__':
    main()
