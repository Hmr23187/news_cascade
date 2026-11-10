"""download_data - 下载并合并原始数据集

数据集不进版本库（压缩包 308 MB，解压后约 686 MB），由使用者自行下载。

运行：
    python scripts/download_data.py

数据集托管在 GitHub，国内直连常超时；脚本依次尝试多个镜像通道，
任一通道可用即继续。
"""
import os
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

REPO = 'hailiang-wang/toutiao-multilevel-text-classfication-dataset'
BRANCH = 'master'
PARTS = [f'mlc_dataset_part_{x}.zip' for x in ('aa', 'ab', 'ac', 'ad', 'ae')]

# 按顺序尝试；镜像会周期性失效，可用通道需前移。
CHANNELS = [
    'https://gh-proxy.com/https://raw.githubusercontent.com/{repo}/{br}/{path}',
    'https://ghproxy.net/https://raw.githubusercontent.com/{repo}/{br}/{path}',
    'https://cdn.jsdelivr.net/gh/{repo}@{br}/{path}',
    'https://gh.ddlc.top/https://raw.githubusercontent.com/{repo}/{br}/{path}',
    'https://ghproxy.cc/https://raw.githubusercontent.com/{repo}/{br}/{path}',
]

UA = {'User-Agent': 'Mozilla/5.0'}   # 不加 UA 有些通道会直接 403
RAW_DIR = Path(__file__).resolve().parent.parent / 'data' / 'raw'
OUT_FILE = RAW_DIR / 'mlc_dataset.txt'


def _download(path: str, dest: Path) -> bool:
    """依次尝试各镜像通道，成功返回 True"""
    for i, tpl in enumerate(CHANNELS, 1):
        url = tpl.format(repo=REPO, br=BRANCH, path=urllib.parse.quote(path))
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = resp.read()
            dest.write_bytes(data)
            print(f'      [通道{i}] 成功，{len(data) / 1024 ** 2:.1f} MB')
            return True
        except Exception as e:
            print(f'      [通道{i}] 失败：{type(e).__name__}')
    return False


def _extract(zip_path: Path, out_dir: Path) -> list[Path]:
    """解压 zip，返回解出的文件列表

    zip 内文件名可能是 GBK 编码（常见于 Windows 打包），未设置 UTF-8
    标志位时按 GBK 兜底解码。
    """
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if not info.flag_bits & 0x800:      # 没设 UTF-8 标志位 = 大概率是 GBK
                try:
                    info.filename = info.filename.encode('cp437').decode('gbk')
                except (UnicodeEncodeError, UnicodeDecodeError):
                    pass
        zf.extractall(out_dir)
        return [out_dir / i.filename for i in zf.infolist() if not i.is_dir()]


def main():
    if OUT_FILE.exists():
        print(f'已存在，跳过：{OUT_FILE}')
        print(f'  大小 {OUT_FILE.stat().st_size / 1024 ** 2:.1f} MB')
        print('  想重新下载就先删掉它。')
        return

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f'目标：{OUT_FILE}\n')

    extracted = []
    for name in PARTS:
        print(f'  下载 {name}')
        tmp = RAW_DIR / name
        if not _download(name, tmp):
            raise SystemExit(
                f'\n★ {name} 四个通道全部失败。\n'
                f'  多半是代理服务临时不可用，稍后重试；\n'
                f'  或者直接找组员拷一份解压好的 data/raw/mlc_dataset.txt。'
            )
        extracted.extend(_extract(tmp, RAW_DIR / '_parts'))
        tmp.unlink()                             # 解压完就删压缩包，省空间

    print(f'\n  合并 {len(extracted)} 个分片 → {OUT_FILE.name}')
    with open(OUT_FILE, 'w', encoding='utf-8') as out:
        for f in extracted:
            with open(f, encoding='utf-8', errors='replace') as src:
                out.write(src.read())

    size = OUT_FILE.stat().st_size / 1024 ** 2
    print(f'  完成，{size:.1f} MB')

    print('\n下一步：python -m training.data_clean')


if __name__ == '__main__':
    main()
