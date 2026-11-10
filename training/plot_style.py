"""出图配色与样式，项目内所有图表的唯一定义处。

单色阶 #2a78d6 → #104281 用于量级类图表，灰阶用于轴线与次要信息；定序色阶经过校验，
不要改成彩虹色（色觉障碍下会读错，且不编码量级）。文字用墨色，单系列图不放图例。
"""
import matplotlib
matplotlib.use('Agg')          # 无界面后端：只出图，不弹窗
import matplotlib.pyplot as plt

from training.config import BASE_DIR

SURFACE = '#fcfcfb'            # 图背景
INK = '#0b0b0b'                # 主文字
INK_2 = '#52514e'              # 次文字
MUTED = '#898781'              # 轴标签
GRID = '#e1e0d9'               # 网格线
AXIS = '#c3c2b7'               # 轴线

# 单色阶（浅 → 深），用于定序/量级
BLUE = ['#86b6ef', '#5598e7', '#2a78d6', '#104281']
BLUE_MAIN = '#2a78d6'

# 强调色只用于「选中的那个点」，不给系列用。
# 图上唯一需要突出的是阈值落在哪，全图只出现一次，用两次就不叫强调。
ACCENT = '#d1495b'

OUT_DIR = BASE_DIR / 'docs' / 'figures'


def setup() -> None:
    """设置中文字体与全局样式，画图前调用一次。"""
    for name in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'DejaVu Sans'):
        try:
            matplotlib.font_manager.findfont(name, fallback_to_default=False)
            plt.rcParams['font.sans-serif'] = [name]
            break
        except Exception:
            continue
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams.update({
        'figure.facecolor': SURFACE,
        'axes.facecolor': SURFACE,
        'axes.edgecolor': AXIS,
        'axes.labelcolor': INK_2,
        'text.color': INK,
        'xtick.color': MUTED,
        'ytick.color': MUTED,
        'grid.color': GRID,
        'grid.linewidth': 0.8,
        'axes.grid': True,
        'axes.axisbelow': True,
        'figure.dpi': 160,
    })


def style_axis(ax, xgrid: bool = False) -> None:
    """去掉上/右边框，只保留必要的轴，减少非数据元素。"""
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.spines['left'].set_color(AXIS)
    ax.spines['bottom'].set_color(AXIS)
    ax.xaxis.grid(xgrid)
    ax.yaxis.grid(not xgrid)


def save(fig, name: str) -> None:
    """存到 docs/figures/ 并打印体积"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    fig.savefig(path, bbox_inches='tight', facecolor=SURFACE)
    plt.close(fig)
    print(f'  {path.relative_to(BASE_DIR)}  ({path.stat().st_size / 1024:.0f} KB)')
