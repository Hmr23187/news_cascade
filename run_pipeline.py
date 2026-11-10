"""run_pipeline - 离线流水线编排

按顺序调用 training/ 下的各模块，把原始数据串到可部署模型。
每一步也可单独运行（python -m training.xxx）。

用法：
    python run_pipeline.py              # 全部（跳过长任务）
    python run_pipeline.py --from 3     # 从第 3 步开始
    python run_pipeline.py --with-slow  # 连同 BERT 长任务一起跑
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT))

# (名字, 模块, 函数, 是否长任务, 手动执行的确切命令)
# 函数名为 None 表示该步需指定目标，只打印确切命令、不自动执行——训练哪个模型不应替使用者决定。
# 长任务默认跳过，但仍列在表中，避免链路上出现缺口。
STEPS = [
    ('数据解析与切分', 'training.data_clean',    'main', False, ''),
    ('数据分布探查',   'training.data_eda',      'main', False, ''),
    ('第一级模型训练', 'training.model_train',   None,  False,
     'python -m training.model_train fasttext'),
    ('第三级 BERT',    'training.model_train',   None,  True,
     'python -m training.model_train bert'),
    # 蒸馏与量化拆成两步：耗时量级不同；量化依赖蒸馏产物，顺序不可换。
    ('蒸馏（BERT→RBT3）', 'training.model_compress', None, True,
     'python -m training.model_compress distill'),
    ('量化（ONNX+INT8）', 'training.model_quantize', None, False,
     'python -m training.model_quantize distilled'),
    ('评测与判据对比', 'training.model_eval',    'main', False, ''),
]


def run_step(index: int, with_slow: bool):
    name, module_path, func_name, slow, example = STEPS[index - 1]
    print(f'\n{"=" * 70}')
    print(f'  [Step {index}/{len(STEPS)}] {name}')
    print(f'{"=" * 70}')

    if slow and not with_slow:
        print('  这一步是长任务（小时量级），默认跳过。要跑的话：')
        print(f'      {example}               # 单独跑')
        print(f'      python run_pipeline.py --with-slow    # 或者连它一起跑')
        return

    if func_name is None:
        print('  这一步需要指定具体目标，手动执行：')
        print(f'      {example}')
        return

    import importlib
    module = importlib.import_module(module_path)
    getattr(module, func_name)()


def main():
    start = 1
    if '--from' in sys.argv:
        start = int(sys.argv[sys.argv.index('--from') + 1])
    with_slow = '--with-slow' in sys.argv

    for i in range(start, len(STEPS) + 1):
        run_step(i, with_slow)

    print(f'\n{"=" * 70}')
    print('  流水线结束')
    print(f'{"=" * 70}')
    print('''
  下一步：
    1. 起服务看看接口通不通：python wsgi.py
    2. 测一下接口：pytest tests/ -v
    3. 模型接入后，记得把 app/config.py 的 USE_PLACEHOLDER 改成 False
''')


if __name__ == '__main__':
    main()
