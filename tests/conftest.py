"""pytest 全局钩子：在收集用例之前把标准输出切换为 UTF-8。

Windows 上 pytest 的输出重定向到文件时按 GBK 写，装不下的符号会抛
UnicodeEncodeError；崩的是输出环节而不是测试本身，所以全局设置挂在这里。
"""
from common.console import use_utf8_output

use_utf8_output()
