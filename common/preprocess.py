"""
preprocess - 文本预处理

词级口径（jieba 分词，供 fastText / TextCNN）与字级口径（只清洗不分词，供 BERT 系）并存；
两套文本表示使相邻两级的错误不相关，级联才有收益。
"""
import html
import re
import unicodedata
from pathlib import Path

import jieba

SPACE_PATTERN = re.compile(r'[\s　]+')
BRACE_PATTERN = re.compile(r'\[.*?\]|\(.*?\)|【.*?】|（.*?）|「.*?」')
MYURL_PATTERN = re.compile(r'https?://[^\s一-龥]+')
TOPIC_PATTERN = re.compile(r'#.*?#')
CHENN_PATTERN = re.compile(r'[^a-zA-Z0-9\s一-龥:,.?!;：，。？！；]+')

TAG_PATTERN = re.compile(r'<[^>]+>')
SCRIPT_PATTERN = re.compile(r'<(script|style)[^>]*>.*?</\1>', re.S | re.I)
EMOJI_PATTERN = re.compile(r'[\U00010000-\U0010ffff]')


def has_content(text: str) -> bool:
    """文本里是否有可分类的内容（字母或数字）

    纯标点会被词级模型滤成空串并返回相同默认标签，第一级反而据此高置信度采信；
    按 Unicode 类别判断，不写死码点段；只在决策层回答，不改预处理结果，调用方据此弃权。
    """
    return any(unicodedata.category(ch)[0] in 'LN' for ch in text)


class TextPreprocessor:
    """词级预处理器

    处理顺序：括号内容 → URL → 话题标签 → 非中英数字 → 空白归一 → 分词 → 去停用词；
    停用词表与 jieba 用户词典在构造时加载一次，之后复用。
    """

    def __init__(self, stopwords_file: str, user_dict_file: str | None = None):
        with open(stopwords_file, encoding='utf-8') as file_obj:
            self._stopwords = {line.strip() for line in file_obj if line.strip()}

        # 用户词典可选：缺失只影响分词质量，不应导致服务启动失败；但不能静默忽略。
        if user_dict_file:
            if Path(user_dict_file).exists():
                jieba.load_userdict(user_dict_file)
            else:
                print(f'[警告] 用户词典不存在，分词将使用 jieba 默认词典：{user_dict_file}')

    def __call__(self, text: str) -> str:
        text = BRACE_PATTERN.sub(' ', str(text))
        text = MYURL_PATTERN.sub(' ', text)
        text = TOPIC_PATTERN.sub(' ', text)
        text = CHENN_PATTERN.sub(' ', text)
        text = SPACE_PATTERN.sub(' ', text)
        words = jieba.lcut(text)
        return ' '.join(w for w in words if w.strip() and w not in self._stopwords)


def clean_text_for_bert(text: str) -> str:
    """字级清洗，不分词

    清掉训练时的噪声（HTML 实体与标签、script/style、emoji、控制字符），
    做 NFKC 归一化；保留字序、标点和大小写，因为它们对注意力模型是信息。
    """
    text = html.unescape(str(text))
    text = SCRIPT_PATTERN.sub(' ', text)
    text = TAG_PATTERN.sub(' ', text)
    text = EMOJI_PATTERN.sub('', text)
    text = unicodedata.normalize('NFKC', text)
    text = ''.join(ch for ch in text
                   if unicodedata.category(ch) not in ('Cc', 'Cf'))
    return SPACE_PATTERN.sub(' ', text).strip()
