"""
taxonomy - 类别树（一级类 → 二级类）

类别以路径标注，项目只用前两层。树额外提供层级一致性信号：预测的 L2 是否为预测的 L1 的孩子；
该判据三档返回，只有确实建立矛盾时才报不一致。
"""
from pathlib import Path


class Taxonomy:
    """类别树：一级类 → 二级类

    提供 children_of / parent_of 查询，以及 is_consistent 层级一致性判断（三档返回值）。
    """

    def __init__(self, children: dict[str, list[str]],
                 valid_l1=None):
        # L1 → [L2, ...]，保持文件里的原始顺序（报告里要按这个顺序输出）
        self._children = children
        # L2 → L1 反查表，判断一致性时用
        self._parent = {l2: l1 for l1, l2s in children.items() for l2 in l2s}

        # valid_l1 是合法一级类清单，不同于「树里出现过的父节点」；不给则退回树说了算。
        # 只接受名字集合，不接受文件路径（str 可迭代，会把路径当成单字符类别名）。
        if valid_l1 is not None and isinstance(valid_l1, (str, Path)):
            raise TypeError(
                'valid_l1 要传一级类**名字**的集合/列表，不是文件路径；'
                '文件请由调用方读好后传进来')
        self._valid_l1 = set(children) if valid_l1 is None else set(valid_l1)

    @classmethod
    def load(cls, path: str | Path, valid_l1=None) -> 'Taxonomy':
        """从文本文件读类别树

        格式：一级类 \\t 二级类，一行一条，`#` 开头为注释行。
        valid_l1 建议传入，否则 is_consistent 只能依赖树本身，挡不住父节点不是合法一级类的情况。
        """
        children: dict[str, list[str]] = {}
        with open(path, encoding='utf-8') as file_obj:
            for line in file_obj:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split('\t')
                if len(parts) != 2:
                    continue
                l1, l2 = parts[0].strip(), parts[1].strip()
                children.setdefault(l1, []).append(l2)
        return cls(children, valid_l1=valid_l1)

    @property
    def parent_labels(self) -> list[str]:
        """树里出现过的父节点

        不等于合法一级类清单（后者是 valid_l1）；数据健康时两者一致，不一致即是有 bug。
        """
        return list(self._children)

    @property
    def valid_l1(self) -> set[str]:
        """合法的一级类（构造时传进来的那份；没传就是树的父节点）"""
        return set(self._valid_l1)

    @property
    def l2_labels(self) -> list[str]:
        """所有二级类（扁平顺序，报告里做逐类统计时用）"""
        return list(self._parent)

    def children_of(self, l1: str) -> list[str]:
        """某个一级类下所有二级类"""
        return self._children.get(l1, [])

    def parent_of(self, l2: str) -> str | None:
        """某个二级类的父类，查不到返回 None"""
        return self._parent.get(l2)

    def is_consistent(self, l1: str, l2: str) -> bool | None:
        """预测的 L2 是否属于预测的 L1

        True：l2 的父类是 l1 且 l1 合法；False：l2 的父类是另一个合法一级类，确实矛盾；
        None：判断依据不足（树里没有 l2，或 l2 的父类不是合法一级类）。
        把「不知道」报成「不一致」会导致误升级，是实打实的成本。
        """
        parent = self._parent.get(l2)
        if parent is None:
            return None
        if parent not in self._valid_l1:
            # 父类不是合法一级类时，无从比较
            return None
        return parent == l1

    def consistency_rate(self, l1_names, l2_names) -> float | None:
        """一批样本的层级一致率

        只统计判得出来的样本；一对都判不出来时返回 None，而不是 0.0 ——
        后者表示「全都矛盾」，前者表示「没测出来」。
        """
        judged = [self.is_consistent(l1, l2)
                  for l1, l2 in zip(l1_names, l2_names)]
        judged = [v for v in judged if v is not None]
        if not judged:
            return None
        return sum(judged) / len(judged)
