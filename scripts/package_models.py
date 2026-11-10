#!/usr/bin/env python3
"""打包 int8 模型发布包。

用法（在项目根目录）：
    python scripts/package_models.py
    python scripts/package_models.py --no-zip     # 只生成 staging 并自检

产物：dist/news_cascade-models-int8-v1.zip 与 dist/SHA256SUMS.txt。

只拷贝线上实际加载的 26 个文件（不含 fp32 / train_state / 底座模型），
改写 JSON 里的本机绝对路径并扫描泄露，zip 内附逐文件 SHA256SUMS.txt。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / 'model'
DIST_DIR = BASE_DIR / 'dist'
ASSET_NAME = 'news_cascade-models-int8-v1.zip'

# 线上运行时真正需要的文件（相对 model/）。
FILES = [
    # 第一级：fastText + TextCNN
    'ft_L1.bin',
    'ft_L1.bin.meta.json',
    'quantized/textcnn/model.onnx',
    'quantized/textcnn/textcnn_config.json',
    'quantized/textcnn/vocab.txt',
    'quantized/textcnn/export_source.json',
    # 第二级：RBT3 蒸馏 int8
    'quantized/distilled/model_int8.onnx',
    'quantized/distilled/config.json',
    'quantized/distilled/label_list.txt',
    'quantized/distilled/special_tokens_map.json',
    'quantized/distilled/tokenizer.json',
    'quantized/distilled/tokenizer_config.json',
    'quantized/distilled/vocab.txt',
    'quantized/distilled/train_config.json',
    'quantized/distilled/export_source.json',
    # 第三级：BERT teacher int8
    'quantized/teacher/model_int8.onnx',
    'quantized/teacher/config.json',
    'quantized/teacher/label_list.txt',
    'quantized/teacher/special_tokens_map.json',
    'quantized/teacher/tokenizer.json',
    'quantized/teacher/tokenizer_config.json',
    'quantized/teacher/vocab.txt',
    'quantized/teacher/train_config.json',
    'quantized/teacher/export_source.json',
    # L2 并行输出头
    'ft_L2_ova.bin',
    'ft_L2_ova.bin.meta.json',
]

# JSON 里的本机绝对路径 → 可移植的相对值。
SANITIZE = {
    'quantized/distilled/config.json': {'_name_or_path': 'rbt3_student'},
    'quantized/teacher/config.json': {'_name_or_path': 'bert-base-chinese'},
    'quantized/teacher/train_config.json': {'base_model': 'bert-base-chinese'},
}

FORBIDDEN_PATH_MARKERS = ('C:\\', 'C:/', '/Users/', '/home/')
FIXED_ZIP_TIME = (2026, 1, 1, 0, 0, 0)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as file_obj:
        while chunk := file_obj.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def scan_for_local_paths(staging: Path) -> list[str]:
    """扫描包内所有 JSON，返回含本机绝对路径的文件。"""
    hits = []
    for path in staging.rglob('*.json'):
        text = path.read_text(encoding='utf-8', errors='replace')
        if any(marker in text for marker in FORBIDDEN_PATH_MARKERS):
            hits.append(str(path.relative_to(staging)))
    return hits


def build_staging(staging: Path) -> list[Path]:
    """把运行时文件拷到 staging，并清理 JSON 里的本机绝对路径。

    Args:
        staging: 临时打包目录。

    Returns:
        已拷贝的文件路径列表。

    Raises:
        SystemExit: 模型目录缺失或文件不全。
    """
    if not MODEL_DIR.is_dir():
        raise SystemExit(f'找不到模型目录：{MODEL_DIR}')

    missing = [name for name in FILES if not (MODEL_DIR / name).is_file()]
    if missing:
        raise SystemExit(
            '以下文件缺失，先确认 model/ 里是完整产物：\n  '
            + '\n  '.join(missing)
        )

    copied = []
    for name in FILES:
        src = MODEL_DIR / name
        dst = staging / name
        dst.parent.mkdir(parents=True, exist_ok=True)

        replacements = SANITIZE.get(name)
        if replacements:
            data = json.loads(src.read_text(encoding='utf-8'))
            for key, value in replacements.items():
                data[key] = value
            dst.write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + '\n',
                encoding='utf-8',
            )
        else:
            shutil.copy2(src, dst)
        copied.append(dst)
    return copied


def write_checksums(staging: Path) -> Path:
    """生成 staging 内所有文件的 SHA256SUMS.txt。"""
    lines = []
    for path in sorted(p for p in staging.rglob('*') if p.is_file()):
        rel = path.relative_to(staging).as_posix()
        if rel == 'SHA256SUMS.txt':
            continue
        lines.append(f'{sha256_file(path)}  {rel}')
    out = staging / 'SHA256SUMS.txt'
    # 固定 LF：CRLF 会让 Linux 上的 sha256sum -c 把 \r 当成文件名的一部分。
    out.write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
    return out


def make_zip(staging: Path, zip_path: Path) -> None:
    """把 staging 压成 zip，时间戳固定以保证可复现。"""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(p for p in staging.rglob('*') if p.is_file()):
            rel = path.relative_to(staging).as_posix()
            info = zipfile.ZipInfo(rel, date_time=FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            with open(path, 'rb') as src, zf.open(info, 'w') as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-zip', action='store_true', help='只生成 staging 并自检，不压缩')
    parser.add_argument('--keep-staging', action='store_true', help='保留 staging 目录')
    args = parser.parse_args()

    DIST_DIR.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix='news_cascade_models_'))
    staging = tmp_root / 'bundle'
    staging.mkdir()

    try:
        print(f'模型目录：{MODEL_DIR}')
        copied = build_staging(staging)
        print(f'已拷贝 {len(copied)} 个文件')

        hits = scan_for_local_paths(staging)
        if hits:
            raise SystemExit(
                '包内 JSON 仍含本机绝对路径，拒绝打包：\n  ' + '\n  '.join(hits)
            )
        print('路径检查：通过（未发现本机绝对路径）')

        total = sum(p.stat().st_size for p in staging.rglob('*') if p.is_file())
        print(f'未压缩体积：{total / 1024 / 1024:.1f} MiB')

        write_checksums(staging)

        if args.no_zip:
            print(f'staging 保留在：{staging}')
            return

        zip_path = DIST_DIR / ASSET_NAME
        make_zip(staging, zip_path)
        zip_size = zip_path.stat().st_size
        zip_hash = sha256_file(zip_path)

        outer = DIST_DIR / 'SHA256SUMS.txt'
        outer.write_text(f'{zip_hash}  {ASSET_NAME}\n', encoding='utf-8',
                         newline='\n')

        print(f'\n完成：{zip_path}')
        print(f'  体积：{zip_size / 1024 / 1024:.1f} MiB')
        print(f'  SHA256：{zip_hash}')
        print(f'  校验清单：{outer}')
    finally:
        if not args.keep_staging:
            shutil.rmtree(tmp_root, ignore_errors=True)
        else:
            print(f'staging 保留在：{staging}')


if __name__ == '__main__':
    main()
