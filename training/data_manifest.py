"""数据版本清单：生成与校验 data/MANIFEST.txt，把数据与代码锚定。

数据文件不进版本库、靠拷贝分发，清单仅几 KB 需提交；清单记录数据文件指纹、
生成脚本 sha256 与清洗策略，--verify 可查出「代码改了但数据没重洗」。
"""
import hashlib
import subprocess
import sys
import time
from pathlib import Path

from common.console import use_utf8_output
from training.config import BASE_DIR, CleanPolicy, Config

MANIFEST_FILE = BASE_DIR / 'data' / 'MANIFEST.txt'

# 数据版本号：改了清洗策略、切分参数或解析逻辑时手动 +1 并提交，
# 否则新旧数据在清单里无法区分。这是清单中唯一人工维护的字段。
DATA_VERSION = 'v1'

# 决定数据内容是否变化的脚本；改 data_report.py（只画图）不应让数据作废。
SOURCE_FILES = (
    'training/data_clean.py',
    'training/config.py',
)

# 清单文件开头注释，解析时整行跳过。
_HEADER = """\
# news_cascade 数据版本清单
#
# 自动生成，需提交进版本库：数据本身几百 MB 不进库，靠这份清单锚定。
#
# 校验数据：python -m training.data_manifest --verify
# 重新生成：python -m training.data_clean（会覆盖本文件）
#
# 字段说明
#   源文件    洗出这批数据的脚本 + sha256；对不上说明代码改了但数据没重洗。
#   策略      清洗规则取值，来自 training/config.py 的 CleanPolicy。
#   数据文件  required 必须有；optional 有则校验。
#
# 字节数与 sha256 按换行归一化（CRLF 视同 LF）计算，避免不同检出设置下的假阳性。
#
# 文件行格式（供脚本解析，请勿手改）：
#   源文件:   <相对路径> | <字节数> | <sha256>
#   数据文件: <required|optional> | <相对路径> | <字节数> | <行数> | <sha256>
"""


def _norm_chunks(path: Path, chunk_size: int = 1 << 20):
    """按块产出换行归一化后的字节（CRLF → LF）。

    必须归一化：Windows 检出会把 LF 换成 CRLF，裸哈希会产生假阳性「脚本不一致」。
    分块读取避免大文件撑爆内存，并处理跨块 CRLF，否则哈希会随 chunk_size 变化。
    """
    pending_cr = False
    with open(path, 'rb') as file_obj:
        while True:
            block = file_obj.read(chunk_size)
            if not block:
                break
            if pending_cr:                      # 上一块结尾的 \r，先接回来
                block = b'\r' + block
                pending_cr = False
            if block.endswith(b'\r'):           # 本块结尾的 \r 留到下一块判断
                pending_cr = True
                block = block[:-1]
            yield block.replace(b'\r\n', b'\n')
    if pending_cr:
        yield b'\r'


def _fingerprint(path: Path, chunk_size: int = 1 << 20) -> tuple[int, str]:
    """一次读完，返回 (归一化后的字节数, sha256)。

    字节数也基于归一化内容，不能与 st_size 混用，否则 CRLF 检出会出现
    哈希对得上、大小对不上，verify 先比大小，报出的错误无法定位原因。
    """
    digest = hashlib.sha256()
    size = 0
    for block in _norm_chunks(path, chunk_size):
        size += len(block)
        digest.update(block)
    return size, digest.hexdigest()


def _sha256(path: Path) -> str:
    """计算文件内容的 sha256（换行归一化，见 _norm_chunks）。"""
    return _fingerprint(path)[1]


def _count_lines(path: Path) -> int:
    """统计行数；二进制模式迭代更快且无需关心编码。"""
    n = 0
    with open(path, 'rb') as file_obj:
        for _ in file_obj:
            n += 1
    return n


def _rel(path: Path) -> str:
    """绝对路径转相对项目根路径，使用正斜杠。

    清单需在 Windows 与 Linux 间传递，反斜杠和盘符在另一台机器上无效。
    """
    try:
        return path.relative_to(BASE_DIR).as_posix()
    except ValueError:
        return path.as_posix()


def _git_commit() -> str:
    """返回当前提交的短哈希；拿不到时返回「无」，使非 git 环境也能生成清单。"""
    try:
        out = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'],
                             cwd=BASE_DIR, capture_output=True, text=True,
                             encoding='utf-8', errors='replace', timeout=10)
        return out.stdout.strip() if out.returncode == 0 else '无（非 git 环境）'
    except (OSError, subprocess.SubprocessError):
        return '无（非 git 环境）'


def _targets() -> list[tuple[Path, bool]]:
    """返回要进清单的文件 [(路径, 是否必需), ...]。"""
    required = [
        Config.l1_train_file, Config.l1_valid_file, Config.l1_test_file,
        Config.l2_train_file, Config.l2_valid_file, Config.l2_test_file,
        Config.l1_class_file, Config.l2_class_file, Config.hierarchy_file,
    ]
    # 原始文件为可选：分发的是清洗后数据，对方不一定有原始文件；列出仅为「拷了也能验」。
    return [(f, True) for f in required] + [(Config.raw_file, False)]


def build() -> dict:
    """采集当前数据指纹，返回结构化字典。"""
    policy = CleanPolicy()

    sources = []
    for rel in SOURCE_FILES:
        path = BASE_DIR / rel
        size, digest = _fingerprint(path) if path.exists() else (0, '')
        sources.append({'path': rel, 'size': size, 'sha256': digest})

    files = []
    for path, required in _targets():
        if not path.exists():
            # 可选文件缺失正常；必需文件缺失说明顺序有误，交由 write() 打印，不在此抛异常。
            files.append({'path': _rel(path), 'required': required, 'size': -1,
                          'lines': -1, 'sha256': ''})
            continue
        size, digest = _fingerprint(path)
        files.append({
            'path': _rel(path), 'required': required,
            'size': size,                       # 归一化后的字节数，非 st_size
            'lines': _count_lines(path),
            'sha256': digest,
        })

    return {
        'version': DATA_VERSION,
        'time': time.strftime('%Y-%m-%d %H:%M:%S'),
        'commit': _git_commit(),
        'policy': policy,
        'sources': sources,
        'files': files,
    }


def _render(meta: dict) -> str:
    """把结构渲染为清单文本。"""
    p = meta['policy']
    out = [_HEADER, '']
    out.append(f'版本: {meta["version"]}')
    out.append(f'生成时间: {meta["time"]}')
    out.append(f'生成提交: {meta["commit"]}')
    out.append('策略: '
               f'drop_labels={",".join(p.drop_labels)} | '
               f'drop_sub_buckets={",".join(p.drop_sub_buckets)} | '
               f'min_class_count={p.min_class_count} | '
               f'max_labels={p.max_labels}')
    out.append(f'切分: seed={Config.seed} | '
               f'valid_ratio={Config.valid_ratio} | '
               f'test_ratio={Config.test_ratio}')
    out.append('')
    for s in meta['sources']:
        out.append(f'源文件: {s["path"]} | {s["size"]} | {s["sha256"]}')
    out.append('')
    for f in meta['files']:
        kind = 'required' if f['required'] else 'optional'
        out.append(f'数据文件: {kind} | {f["path"]} | '
                   f'{f["size"]} | {f["lines"]} | {f["sha256"]}')
    return '\n'.join(out) + '\n'


def _parse(text: str) -> dict:
    """清单文本转结构字典；只识别固定前缀，注释与空行跳过。"""
    meta = {'sources': [], 'files': []}
    for line in text.splitlines():
        if line.startswith('版本: '):
            meta['version'] = line[4:]
        elif line.startswith('生成时间: '):
            meta['time'] = line[6:]
        elif line.startswith('生成提交: '):
            meta['commit'] = line[6:]
        elif line.startswith('策略: '):
            meta['policy'] = line[4:]
        elif line.startswith('源文件: '):
            path, size, digest = line[5:].split(' | ')
            meta['sources'].append({'path': path, 'size': int(size),
                                    'sha256': digest})
        elif line.startswith('数据文件: '):
            kind, path, size, lines, digest = line[6:].split(' | ')
            meta['files'].append({'path': path, 'required': kind == 'required',
                                  'size': int(size), 'lines': int(lines),
                                  'sha256': digest})
    return meta


def read(manifest_file: Path = MANIFEST_FILE) -> dict:
    """读回清单并解析为结构字典。"""
    return _parse(manifest_file.read_text(encoding='utf-8'))


def _strip_stamp(text: str) -> list[str]:
    """去掉「生成时间」「生成提交」两行，其余内容用于比较。

    这两行天然每次都不同，不摘掉则永远判定为内容变化。
    """
    return [line for line in text.splitlines()
            if not line.startswith('生成时间: ')
            and not line.startswith('生成提交: ')]


def write(manifest_file: Path = MANIFEST_FILE, verbose: bool = True) -> dict:
    """采集并落盘，返回结构字典。

    数据内容未变时不覆盖文件：每次变化的生成时间与生成提交会让 git status 多出
    一条 diff，干扰「有没有该进没进的」自检。因此除这两行外内容一致即保持原文件，
    生成时间的含义变为「数据内容上次变化的时间」。
    """
    meta = build()
    new_text = _render(meta)

    if manifest_file.exists():
        old_text = manifest_file.read_text(encoding='utf-8')
        if _strip_stamp(old_text) == _strip_stamp(new_text):
            # 保持与盘上文件一致，避免调用方拿到过期的 meta。
            old = _parse(old_text)
            meta['time'] = old.get('time', meta['time'])
            meta['commit'] = old.get('commit', meta['commit'])
            if verbose:
                print(f'  {_rel(manifest_file)}  数据与清单一致，未改动')
            return meta

    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    manifest_file.write_text(new_text, encoding='utf-8', newline='\n')

    if verbose:
        print(f'  {_rel(manifest_file)}  {manifest_file.stat().st_size / 1024:.1f} KB')
        missing = [f for f in meta['files'] if f['size'] < 0]
        for f in meta['files']:
            flag = '缺失' if f['size'] < 0 else ('必需' if f['required'] else '可选')
            print(f'    {flag:<4}{f["path"]:<28}'
                  + ('' if f['size'] < 0 else
                     f'{_fmt_size(f["size"]):>10}  {f["lines"]:>10,} 行'))
        if missing:
            print(f'  ★ 有 {len(missing)} 个文件还没生成，清单里记为缺失')
        print(f'  ★ 清单要提交进版本库 —— 它是数据与代码之间的锚点')
    return meta


def _fmt_size(n: int) -> str:
    return f'{n / 1024 / 1024:.1f} MB' if n >= 1 << 20 else f'{n / 1024:.0f} KB'


def verify(manifest_file: Path = MANIFEST_FILE) -> bool:
    """校验本地数据与清单是否一致，全部通过返回 True。

    检查 required 文件的存在性、大小与 sha256；optional 文件存在才校验；
    并比对生成脚本的 sha256。脚本不一致算失败而非警告：数据本身可能正确，
    但与产出它的代码不匹配，跨人比较结果时才发现，难以排查。
    """
    if not manifest_file.exists():
        print(f'\n清单不存在：{_rel(manifest_file)}')
        print('先跑一次 python -m training.data_clean 生成它。')
        return False

    meta = read(manifest_file)
    print(f'\n校验数据清单：{_rel(manifest_file)}')
    print(f'  版本 {meta.get("version", "?")}   '
          f'生成于 {meta.get("time", "?")}   '
          f'提交 {meta.get("commit", "?")}')

    fail, skip, ok = [], [], 0

    # 检查 1：数据文件。
    print(f'\n  {"文件":<30}{"状态":<10}{"大小":>10}{"行数":>13}')
    print('  ' + '-' * 65)
    for f in meta['files']:
        path = BASE_DIR / f['path']
        if not path.exists():
            if f['required']:
                fail.append((f['path'], '缺失'))
                print(f'  {f["path"]:<30}{"缺失":<10}{"—":>10}{"—":>13}')
            else:
                skip.append(f['path'])
                print(f'  {f["path"]:<30}{"跳过":<10}{"—":>10}{"—":>13}')
            continue

        # 大小与哈希必须来自同一次归一化读取（见 _fingerprint），否则 CRLF 检出会报无法定位的大小不符。
        size, digest = _fingerprint(path)
        if size != f['size']:
            fail.append((f['path'], f'大小不符（应为 {f["size"]:,} 字节）'))
            print(f'  {f["path"]:<30}{"大小不符":<10}'
                  f'{_fmt_size(size):>10}{"—":>13}')
            continue

        if digest != f['sha256']:
            fail.append((f['path'], f'sha256 不符'))
            print(f'  {f["path"]:<30}{"内容不符":<10}'
                  f'{_fmt_size(size):>10}{"—":>13}')
            continue

        n = _count_lines(path)
        ok += 1
        print(f'  {f["path"]:<30}{"OK":<10}{_fmt_size(size):>10}{n:>13,}')

    # 检查 2：生成脚本的版本。
    stale = []
    for s in meta.get('sources', []):
        path = BASE_DIR / s['path']
        if not path.exists():
            stale.append((s['path'], s['sha256'][:8], '文件不存在'))
            continue
        if _sha256(path) != s['sha256']:
            stale.append((s['path'], s['sha256'][:8], _sha256(path)[:8]))

    if stale:
        print(f'\n  ★ 生成这份数据的脚本，和当前工作区**不一致**：')
        for path, was, now in stale:
            print(f'      {path:<28} 清单 {was}  当前 {now}')
        print('    → 说明代码改过了，但数据**没有重洗**。')
        print('      重跑一次 python -m training.data_clean 即可。')
        print('      （哪怕只改了注释也要重跑 —— 判断「这个改动影不影响数据」')
        print('        本身就要花时间，而重跑只有几分钟。）')
    else:
        print(f'\n  生成脚本与当前工作区一致（{len(meta.get("sources", []))} 个）')

    # 结论。
    # 脚本不一致算失败而非警告：警告会被忽略，而该状态在跨人比较结果时才暴露，排查成本高。
    n_req = sum(1 for f in meta['files'] if f['required'])
    if fail or stale:
        print(f'\n  结果：{n_req} 个必需文件，{ok} 个通过，'
              f'{len(fail)} 个文件失败，{len(stale)} 个脚本对不上')
        for path, why in fail:
            print(f'      ✗ {path}：{why}')
        for path, was, now in stale:
            print(f'      ✗ {path}：清单 {was}，当前 {now}')
        if fail:
            print('\n  文件失败说明手里的数据和清单不是同一份。'
                  '重新拷一次，或者问一下数据是谁在维护。')
        if stale:
            print('\n  脚本对不上说明代码改了但数据没重洗。'
                  '跑一次 python -m training.data_clean。')
        return False

    tail = f'，{len(skip)} 个可选文件跳过' if skip else ''
    print(f'\n  结果：{n_req} 个必需文件全部通过{tail}')
    print('  手里的数据与清单一致，可以开始训练。')
    return True


def main():
    use_utf8_output()
    if '--verify' in sys.argv:
        raise SystemExit(0 if verify() else 1)

    meta = build()
    print(f'\n当前数据的指纹（还没有写入 {_rel(MANIFEST_FILE)}）\n')
    print(_render(meta))


if __name__ == '__main__':
    main()
