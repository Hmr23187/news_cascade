"""统一控制台输出编码：Windows 默认 GBK 装不下部分符号，输出重定向时会崩溃。"""
import sys


def use_utf8_output() -> None:
    """把 stdout/stderr 切到 UTF-8。

    errors='replace' 兜底编码失败；line_buffering=True 让长任务日志按行落盘。
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8', errors='replace',
                               line_buffering=True)
        except (AttributeError, ValueError):
            # 流被替换过或环境不支持 —— 跳过
            pass
